"""Ground-state quantum-selected configuration interaction (QSCI)."""

from __future__ import annotations

import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg
import scipy.sparse.linalg
from openfermion import QubitOperator, count_qubits
from qibo import gates, get_backend

DEFAULT_HERMITICITY_TOL = 1e-10
# Max. number of elements in the temporary arrays used to project the Hamiltonian
PROJECTION_BLOCK = 2**22
# Subspace dimension from which the iterative sparse eigensolver is used, if the
# number of roots requested is at most 1% of the subspace dimension
SPARSE_SOLVER_MIN_DIM = 1000


@dataclass(frozen=True)
class QSCIConfig:
    """
    Configuration for ground-state QSCI.

    Args:
        r (int):
            Maximum dimension of the subspace, i.e. the number of most frequently
            sampled bitstrings that are kept.
        n_roots (int | None):
            Number of lowest-energy roots to return. Default: ``None``, which returns
            all the roots of the subspace, and always uses the dense eigensolver. The
            eigensolver used, and what is guaranteed about the roots returned, depends
            on ``n_roots`` and the subspace dimension; see :class:`QSCI` for details.
        n_shots (int | None):
            Number of shots used to sample the circuit in :meth:`QSCI.run_from_circuit`.
        n_electrons (int | None):
            Total number of electrons, used for post-selection.
        n_alpha (int | None):
            Number of spin-up electrons (even-numbered qubits), used for
            post-selection. Must be given together with ``n_beta``.
        n_beta (int | None):
            Number of spin-down electrons (odd-numbered qubits), used for
            post-selection. Must be given together with ``n_alpha``.
        postselect (bool):
            If ``True``, discard the sampled bitstrings that do not have the given
            ``n_electrons`` and/or (``n_alpha``, ``n_beta``). Default: ``False``
        seed (int | None):
            Seed for the Qibo backend, set before sampling the circuit.
    """

    r: int
    n_roots: int | None = None
    n_shots: int | None = None
    n_electrons: int | None = None
    n_alpha: int | None = None
    n_beta: int | None = None
    postselect: bool = False
    seed: int | None = None

    def __post_init__(self):
        if self.r <= 0:
            msg = "`r` must be a positive integer."
            raise ValueError(msg)
        if self.n_roots is not None and (self.n_roots <= 0 or self.n_roots > self.r):
            msg = "`n_roots` must be a positive integer and cannot exceed `r`."
            raise ValueError(msg)
        if self.n_shots is not None and self.n_shots <= 0:
            msg = "`n_shots` must be a positive integer when provided."
            raise ValueError(msg)
        if self.n_electrons is not None and self.n_electrons < 0:
            msg = "`n_electrons` must be non-negative when provided."
            raise ValueError(msg)
        if (self.n_alpha is None) != (self.n_beta is None):
            msg = "`n_alpha` and `n_beta` must either both be set or both be None."
            raise ValueError(msg)
        if self.n_alpha is not None and self.n_alpha < 0:
            msg = "`n_alpha` must be non-negative when provided."
            raise ValueError(msg)
        if self.n_beta is not None and self.n_beta < 0:
            msg = "`n_beta` must be non-negative when provided."
            raise ValueError(msg)
        if (
            self.n_alpha is not None
            and self.n_electrons is not None
            and self.n_alpha + self.n_beta != self.n_electrons
        ):
            msg = "`n_alpha + n_beta` must match `n_electrons` when all are provided."
            raise ValueError(msg)
        if self.postselect and self.n_electrons is None and self.n_alpha is None:
            msg = (
                "`postselect=True` requires `n_electrons` and/or (`n_alpha`, `n_beta`)."
            )
            raise ValueError(msg)


@dataclass(frozen=True)
class QSCIResult:
    """
    Subspace diagonalization output for ground-state QSCI.

    Note:
        For subspaces with 1000 or more states, repeated copies of degenerate
        energies may be missing from ``energies``, unless most/all of the roots were
        requested; see :class:`QSCI` for details.
    """

    energies: np.ndarray
    eigenvectors: np.ndarray
    selected_bitstrings: list[str]
    counts: dict[str, int]
    subspace_dimension: int
    n_shots_used: int

    @property
    def n_roots(self) -> int:
        """Number of eigenpairs returned."""
        return len(self.energies)

    @property
    def gs_energy(self) -> float:
        """Lowest-energy root in the selected subspace."""
        return float(np.real_if_close(self.energies[0]))

    @property
    def gs_coefficients(self) -> np.ndarray:
        """Coefficients of the lowest-energy root in the selected basis."""
        return self.eigenvectors[:, 0]

    def get_root(self, root_index: int) -> tuple[float, np.ndarray]:
        """Return ``(energy, coefficients)`` for the selected root index."""
        if root_index < 0 or root_index >= self.n_roots:
            msg = f"`root_index` must be in [0, {self.n_roots - 1}]."
            raise IndexError(msg)
        return float(np.real_if_close(self.energies[root_index])), self.eigenvectors[
            :, root_index
        ]

    def coefficients_dict(self, root_index: int = 0) -> dict[str, complex]:
        """Return coefficients of one root as ``{bitstring: coefficient}``."""
        _, coeffs = self.get_root(root_index)
        return {
            bitstring: coeffs[i] for i, bitstring in enumerate(self.selected_bitstrings)
        }

    def degenerate_groups(
        self, atol: float = 1e-8, rtol: float = 1e-5
    ) -> list[list[int]]:
        """
        Return index groups for numerically degenerate roots.

        Note:
            Only reliable if the dense eigensolver was used. The iterative sparse
            eigensolver, used when a few roots of a subspace with 1000 or more states
            are requested, may return only one of the roots of a degenerate energy
            level; see :class:`QSCI` for details.
        """
        if self.n_roots < 2:
            return []

        groups = []
        group_start = 0
        for idx in range(1, self.n_roots):
            if not np.isclose(
                self.energies[idx], self.energies[idx - 1], atol=atol, rtol=rtol
            ):
                if idx - group_start > 1:
                    groups.append(list(range(group_start, idx)))
                group_start = idx

        if self.n_roots - group_start > 1:
            groups.append(list(range(group_start, self.n_roots)))

        return groups


class QSCI:
    """
    Ground-state quantum-selected configuration interaction (QSCI).

    The Hamiltonian is projected onto the subspace spanned by (at most) the ``r`` most
    frequently sampled bitstrings, then diagonalized classically. The eigensolver used
    depends on the dimension of the subspace and the number of roots requested
    (``n_roots``):

    - **Small subspaces (fewer than 1000 states), or many roots** (``n_roots`` more
      than 1% of the subspace dimension, which includes the default
      ``n_roots=None``): Dense eigensolver. The energies returned are exactly the
      ``n_roots`` lowest eigenvalues of the projected Hamiltonian, with degenerate
      energy levels repeated according to their multiplicity. The memory needed for
      the dense matrix grows quadratically with the subspace dimension
      (e.g. 20 GB for 50000 states).
    - **Large subspaces (1000 states or more), and few roots** (``n_roots`` at most
      1% of the subspace dimension): Iterative sparse eigensolver
      (:func:`scipy.sparse.linalg.eigsh`). Every energy returned is an eigenvalue of
      the projected Hamiltonian and the lowest one is the ground state energy, but if
      ``n_roots > 1``, repeated copies of a degenerate energy level may be skipped in
      favour of higher energy levels. Hence, the energies are not guaranteed to be
      the ``n_roots`` lowest eigenvalues counted with their multiplicity, the index of
      an excited state may change with ``r`` or ``n_roots``, and
      :meth:`QSCIResult.degenerate_groups` cannot be relied on. If excited states
      are of interest, request a few more roots than needed, and identify the states
      by their energies instead of their index.

    Args:
        qubit_hamiltonian (:class:`openfermion.QubitOperator`):
            Hamiltonian of interest.
        n_qubits (int):
            Number of qubits, i.e. the length of the sampled bitstrings.
        config (:class:`QSCIConfig`):
            Configuration for QSCI.
    """

    def __init__(
        self, qubit_hamiltonian: QubitOperator, n_qubits: int, config: QSCIConfig
    ):
        if not isinstance(qubit_hamiltonian, QubitOperator):
            msg = "`qubit_hamiltonian` must be an `openfermion.QubitOperator`."
            raise TypeError(msg)
        if n_qubits <= 0:
            msg = "`n_qubits` must be a positive integer."
            raise ValueError(msg)
        if count_qubits(qubit_hamiltonian) > n_qubits:
            msg = (
                f"`qubit_hamiltonian` acts on {count_qubits(qubit_hamiltonian)} qubits,"
                f" but n_qubits={n_qubits}."
            )
            raise ValueError(msg)
        self.qubit_hamiltonian = qubit_hamiltonian
        self.n_qubits = n_qubits
        self.config = config

    def run_from_samples(self, samples: list[str]) -> QSCIResult:
        """Run ground-state QSCI from a list of measured bitstrings."""

        counts = _count_samples(samples, self.n_qubits)
        return self._run_from_counts(counts, n_shots_used=len(samples))

    def run_from_circuit(self, circuit: Any, n_shots: int | None = None) -> QSCIResult:
        """
        Run ground-state QSCI by sampling a Qibo circuit in the computational basis.
        """

        nshots = self.config.n_shots if n_shots is None else n_shots
        if nshots is None or nshots <= 0:
            msg = "`n_shots` must be provided either in config or method call."
            raise ValueError(msg)

        sampled_circuit = circuit.copy()
        circuit_nqubits = getattr(sampled_circuit, "nqubits", None)
        if circuit_nqubits is not None:
            if circuit_nqubits < self.n_qubits:
                msg = (
                    f"Circuit has fewer qubits than required by QSCI: "
                    f"circuit.nqubits={circuit_nqubits}, n_qubits={self.n_qubits}."
                )
                raise ValueError(msg)
            if circuit_nqubits > self.n_qubits:
                warnings.warn(
                    (
                        "Circuit has more qubits than `n_qubits`; "
                        "QSCI will use only the first `n_qubits` measured bits."
                    ),
                    UserWarning,
                    stacklevel=2,
                )

        if not sampled_circuit.measurements:
            sampled_circuit.add(gates.M(*range(self.n_qubits)))

        if self.config.seed is not None:
            get_backend().set_seed(self.config.seed)
        frequencies = sampled_circuit(nshots=nshots).frequencies(binary=True)

        counts = _validate_and_copy_counts(
            dict(frequencies), self.n_qubits, allow_truncation=True
        )
        return self._run_from_counts(counts, n_shots_used=nshots)

    def _run_from_counts(self, counts: dict[str, int], n_shots_used: int) -> QSCIResult:
        working_counts = dict(counts)
        if self.config.postselect:
            working_counts = _postselect_counts(
                working_counts,
                n_electrons=self.config.n_electrons,
                n_alpha=self.config.n_alpha,
                n_beta=self.config.n_beta,
            )

        if not working_counts:
            msg = (
                "No valid bitstrings available after applying selection/post-selection."
            )
            raise ValueError(msg)

        selected = _select_top_r(working_counts, self.config.r)
        projected_hamiltonian = _project_hamiltonian_subspace(
            self.qubit_hamiltonian, selected
        )

        dim = len(selected)
        n_roots = dim if self.config.n_roots is None else min(self.config.n_roots, dim)
        if dim >= SPARSE_SOLVER_MIN_DIM and 100 * n_roots <= dim:
            # Few roots of a large subspace: iterative solver on the sparse matrix.
            # May skip repeated copies of degenerate eigenvalues (see QSCI docstring)
            eigenvalues, eigenvectors = scipy.sparse.linalg.eigsh(
                projected_hamiltonian,
                k=n_roots,
                which="SA",
                v0=np.random.default_rng(0).random(dim),  # Deterministic start
            )
            order = np.argsort(eigenvalues)
            eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
        elif n_roots < dim:
            # Faster than a full diagonalization when only a few roots are needed
            eigenvalues, eigenvectors = scipy.linalg.eigh(
                projected_hamiltonian.toarray(), subset_by_index=(0, n_roots - 1)
            )
        else:
            eigenvalues, eigenvectors = np.linalg.eigh(projected_hamiltonian.toarray())
        energies = np.real_if_close(eigenvalues[:n_roots])
        root_vectors = eigenvectors[:, :n_roots]

        return QSCIResult(
            energies=energies,
            eigenvectors=root_vectors,
            selected_bitstrings=selected,
            counts={bitstring: working_counts[bitstring] for bitstring in selected},
            subspace_dimension=len(selected),
            n_shots_used=n_shots_used,
        )


def qsci_ground_state(
    qubit_hamiltonian: QubitOperator,
    n_qubits: int,
    samples: list[str] | None = None,
    circuit: Any | None = None,
    config: QSCIConfig | None = None,
    **config_kwargs,
) -> QSCIResult:
    """One-shot convenience wrapper for ground-state QSCI."""

    if config is not None and config_kwargs:
        msg = "Pass either `config` or `config_kwargs`, but not both."
        raise ValueError(msg)
    if config is None:
        config = QSCIConfig(**config_kwargs)

    if (samples is None) == (circuit is None):
        msg = "Provide exactly one of `samples` or `circuit`."
        raise ValueError(msg)

    runner = QSCI(qubit_hamiltonian=qubit_hamiltonian, n_qubits=n_qubits, config=config)
    if samples is not None:
        return runner.run_from_samples(samples)
    return runner.run_from_circuit(circuit)


def _count_samples(samples: list[str], n_qubits: int) -> dict[str, int]:
    if not samples:
        msg = "`samples` must contain at least one bitstring."
        raise ValueError(msg)
    counts = Counter(samples)
    return _validate_and_copy_counts(dict(counts), n_qubits)


def _validate_and_copy_counts(
    counts: dict[str, int], n_qubits: int, allow_truncation: bool = False
) -> dict[str, int]:
    validated = {}
    warned_truncation = False
    for bitstring, count in counts.items():
        if count <= 0:
            continue

        if allow_truncation and len(bitstring) > n_qubits:
            if not warned_truncation:
                warnings.warn(
                    (
                        "Measured bitstrings are longer than `n_qubits`; "
                        "truncating to the first `n_qubits` bits."
                    ),
                    UserWarning,
                    stacklevel=2,
                )
                warned_truncation = True
            bitstring = bitstring[:n_qubits]

        _validate_bitstring(bitstring, n_qubits)

        # Truncation can map multiple strings to the same key; aggregate counts.
        validated[bitstring] = validated.get(bitstring, 0) + int(count)
    return validated


def _validate_bitstring(bitstring: str, n_qubits: int):
    if len(bitstring) != n_qubits:
        msg = (
            f"Invalid bitstring length: expected {n_qubits}, got {len(bitstring)}"
            f" ({bitstring})."
        )
        raise ValueError(msg)
    if bitstring.strip("01"):
        msg = f"Bitstring must contain only 0/1 characters ({bitstring})."
        raise ValueError(msg)


def _postselect_counts(
    counts: dict[str, int],
    n_electrons: int | None,
    n_alpha: int | None,
    n_beta: int | None,
) -> dict[str, int]:
    filtered = {}
    for bitstring, count in counts.items():
        if n_electrons is not None and bitstring.count("1") != n_electrons:
            continue
        if n_alpha is not None and n_beta is not None:
            n_alpha_x, n_beta_x = _spin_resolved_popcount(bitstring)
            if n_alpha_x != n_alpha or n_beta_x != n_beta:
                continue
        filtered[bitstring] = count
    return filtered


def _spin_resolved_popcount(bitstring: str) -> tuple[int, int]:
    """Returns (n_alpha, n_beta) assuming interleaved spin-orbital indexing."""

    return bitstring[::2].count("1"), bitstring[1::2].count("1")


def _select_top_r(counts: dict[str, int], r: int) -> list[str]:
    sorted_by_freq = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [bitstring for bitstring, _ in sorted_by_freq[: min(r, len(sorted_by_freq))]]


def _project_hamiltonian_subspace(
    qubit_hamiltonian: QubitOperator, basis_bitstrings: list[str]
) -> scipy.sparse.csr_array:
    # A QubitOperator is Hermitian iff all of its coefficients are real
    if any(
        abs(coeff.imag) > DEFAULT_HERMITICITY_TOL
        for coeff in qubit_hamiltonian.terms.values()
    ):
        warnings.warn(
            (
                "Hamiltonian is not Hermitian within tolerance "
                f"({DEFAULT_HERMITICITY_TOL:.1e}); "
                "symmetrizing before diagonalization."
            ),
            UserWarning,
            stacklevel=2,
        )

    # Group the Pauli terms by the bits they flip, so that each connected determinant
    # is looked up only once per ket, instead of once per Pauli term.
    terms_by_flip = defaultdict(list)
    for pauli_term, coeff in qubit_hamiltonian.terms.items():
        flip, sign, phase = _pauli_term_masks(pauli_term)
        terms_by_flip[flip].append((sign, coeff.real * phase))

    dim = len(basis_bitstrings)
    # Reversed, so that bit `q` of each integer corresponds to qubit `q`
    kets = np.array(
        [int(bitstring[::-1], 2) for bitstring in basis_bitstrings],
        dtype=np.uint64 if len(basis_bitstrings[0]) <= 64 else object,
    )
    order = np.argsort(kets)
    sorted_kets = kets[order]

    rows, cols, values = [order[:0]], [order[:0]], [np.zeros(0, dtype=complex)]
    for flip, terms in terms_by_flip.items():
        # Locate the connected determinants of all kets in the (sorted) basis
        bras = kets ^ flip
        position = np.searchsorted(sorted_kets, bras)
        position[position == dim] = 0
        col = np.flatnonzero(sorted_kets[position] == bras)
        if not col.size:
            continue
        signs = np.array([sign for sign, _ in terms], dtype=kets.dtype)
        coeffs = np.array([coeff for _, coeff in terms])
        # Split into blocks to limit the memory used by the (kets, terms) sign array
        for block in np.array_split(col, 1 + col.size * signs.size // PROJECTION_BLOCK):
            parity = (np.bitwise_count(kets[block, None] & signs) & 1).astype(float)
            values.append((1.0 - 2.0 * parity) @ coeffs)
        rows.append(order[position[col]])
        cols.append(col)

    matrix = scipy.sparse.csr_array(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(dim, dim),
    )
    if np.allclose(matrix.data.imag, 0.0, atol=1e-12):
        matrix = matrix.real
    return matrix


def _pauli_term_masks(
    pauli_term: tuple[tuple[int, str], ...],
) -> tuple[int, int, complex]:
    """
    Returns ``(flip, sign, phase)`` such that P|x> = phase * (-1)^|x & sign| |x ^ flip>,
    where bit ``q`` of the integer ``x`` is the state of qubit ``q``. (Y = iXZ)
    """
    flip = sign = 0
    phase = 1.0
    for qubit, operator in pauli_term:
        if operator != "Z":
            flip |= 1 << qubit
        if operator != "X":
            sign |= 1 << qubit
        if operator == "Y":
            phase *= 1.0j
    return flip, sign, phase
