"""Quantum chemistry helpers for photonic simulations.

This module builds molecular fermionic Hamiltonians with OpenFermion/PySCF and maps
fixed-particle electronic-structure problems to bosonic Fock-space representations for
photonic qumode circuits.
"""

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from openfermion import FermionOperator, InteractionOperator, MolecularData

FermionState = tuple[int, ...]
"""Occupied spin-orbital indices of a Slater determinant in increasing order."""

FockState = tuple[int, ...]
"""Bosonic Fock occupation numbers of the ``n`` DMS modes."""

FockTerm = tuple[float, FockState, FockState]
"""Sparse Hamiltonian entry ``(coefficient, bra, ket)`` in the DMS bosonic basis."""


@dataclass(frozen=True)
class FockHamiltonian:
    """Molecular Hamiltonian in the DMS bosonic Fock basis, returned by :meth:`FermionToBosonMapper.mapping`.

    Total molecular energies are the eigenvalues of the operator given by ``terms`` plus
    ``energy_offset``. The object is deliberately not iterable: use ``terms`` for the entries.

    Args:
        terms: Sparse entries ``(coeff, bra_fock, ket_fock)`` in Hartree, without the constant offset.
        energy_offset: Scalar energy in Hartree (nuclear repulsion plus frozen-core energy) to add
            to every eigenvalue of ``terms``.
    """

    terms: list[FockTerm]
    energy_offset: float


def _is_strict_int(value: Any) -> bool:
    """Return True if ``value`` is an integer scalar and not a boolean."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_1d_sequence(value: Any) -> bool:
    """Return True if ``value`` is a non-string Sequence or a 1D NumPy array."""
    if isinstance(value, (str, bytes)):
        return False
    if isinstance(value, np.ndarray):
        return value.ndim == 1
    return isinstance(value, Sequence)


def _validate_non_negative_tol(value: Any, name: str) -> float:
    """Validate that a tolerance parameter is a finite non-negative real number (not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f'{name} must be a finite non-negative number.')
    tol = float(value)
    if tol < 0 or not math.isfinite(tol):
        raise ValueError(f'{name} must be a finite non-negative number.')
    return tol


def _normalize_geometry(
    geometry: Sequence[tuple[str, Sequence[float]]],
) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    """Validate and normalize molecular geometry into an immutable tuple."""
    if isinstance(geometry, (str, bytes)) or not isinstance(geometry, Sequence) or len(geometry) == 0:
        raise ValueError('geometry must be a non-empty sequence of (atom_symbol, (x, y, z)) entries.')
    normalized: list[tuple[str, tuple[float, float, float]]] = []
    for entry in geometry:
        if isinstance(entry, (str, bytes)) or not isinstance(entry, Sequence) or len(entry) != 2:
            raise ValueError('Each geometry entry must be a (atom_symbol, (x, y, z)) pair.')
        symbol, coords = entry
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError('Each atom symbol in geometry must be a non-empty string.')
        if not _is_1d_sequence(coords) or len(coords) != 3:
            raise ValueError(f'Coordinates for atom {symbol!r} must be a 3-element sequence of real numbers.')
        parsed_coords: list[float] = []
        for coord in coords:
            if isinstance(coord, bool) or not isinstance(coord, (int, float, np.integer, np.floating)):
                raise ValueError(f'Coordinates for atom {symbol!r} must be finite real numbers.')
            val = float(coord)
            if not math.isfinite(val):
                raise ValueError(f'Coordinates for atom {symbol!r} must be finite real numbers.')
            parsed_coords.append(val)
        normalized.append((symbol.strip(), (parsed_coords[0], parsed_coords[1], parsed_coords[2])))
    return tuple(normalized)


def _normalize_orbital_indices(indices: Sequence[int] | None, name: str) -> tuple[int, ...]:
    """Validate and normalize spatial orbital indices into a duplicate-free tuple."""
    if indices is None:
        return ()
    if not _is_1d_sequence(indices):
        raise ValueError(f'{name} must be a sequence of non-negative integers.')
    normalized: list[int] = []
    seen: set[int] = set()
    for idx in indices:
        if not _is_strict_int(idx) or int(idx) < 0:
            raise ValueError(f'All entries in {name} must be non-negative integers.')
        idx_int = int(idx)
        if idx_int in seen:
            raise ValueError(f'{name} must not contain duplicate orbital indices.')
        seen.add(idx_int)
        normalized.append(idx_int)
    return tuple(normalized)


def _apply_annihilation(state: tuple[int, ...], k: int) -> tuple[tuple[int, ...], int] | None:
    r"""Apply the annihilation operator :math:`f_k` to a Slater determinant.

    Args:
        state: An ordered tuple of occupied spin-orbital indices :math:`(p_1, \dots, p_N)`
            satisfying :math:`p_1 < p_2 < \dots < p_N`.
        k: Spin-orbital index to annihilate.

    Returns:
        ``(new_state, sign)`` if ``k`` is occupied, or ``None`` if the result vanishes.
    """
    if k not in state:
        return None
    pos = state.index(k)
    sign = -1 if pos % 2 else 1
    new_state = state[:pos] + state[pos + 1 :]
    return new_state, sign


def _apply_creation(state: tuple[int, ...], k: int) -> tuple[tuple[int, ...], int] | None:
    r"""Apply the creation operator :math:`f^\dagger_k` to a Slater determinant.

    Args:
        state: An ordered tuple of occupied spin-orbital indices :math:`(p_1, \dots, p_N)`
            satisfying :math:`p_1 < p_2 < \dots < p_N`.
        k: Spin-orbital index to create.

    Returns:
        ``(new_state, sign)`` if ``k`` is unoccupied, or ``None`` if the result vanishes.
    """
    if k in state:
        return None
    pos = sum(1 for p in state if p < k)
    sign = -1 if pos % 2 else 1
    new_state = state[:pos] + (k,) + state[pos:]
    return new_state, sign


def _apply_one_body(ket: tuple[int, ...], p: int, q: int) -> tuple[tuple[int, ...], float] | None:
    r"""Apply the one-body excitation :math:`f^\dagger_p f_q` to ``ket``."""
    step1 = _apply_annihilation(ket, q)
    if step1 is None:
        return None
    int1, sign1 = step1
    step2 = _apply_creation(int1, p)
    if step2 is None:
        return None
    final_state, sign2 = step2
    return final_state, float(sign1 * sign2)


def _apply_two_body(ket: tuple[int, ...], p: int, q: int, r: int, s: int) -> tuple[tuple[int, ...], float] | None:
    r"""Apply the two-body excitation :math:`f^\dagger_p f^\dagger_q f_r f_s` to ``ket``."""
    step1 = _apply_annihilation(ket, s)
    if step1 is None:
        return None
    int1, sign_s = step1
    step2 = _apply_annihilation(int1, r)
    if step2 is None:
        return None
    int2, sign_r = step2
    step3 = _apply_creation(int2, q)
    if step3 is None:
        return None
    int3, sign_q = step3
    step4 = _apply_creation(int3, p)
    if step4 is None:
        return None
    final_state, sign_p = step4
    return final_state, float(sign_p * sign_q * sign_r * sign_s)


def _extract_integrals(
    fermion_op: 'FermionOperator | InteractionOperator',
    *,
    imag_atol: float = 1e-12,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int, int, int], float], float]:
    r"""Extract real 0-, 1-, and 2-body integrals from a normal-ordered molecular Hamiltonian.

    Assumes ``fermion_op`` is a real-valued, particle-number-conserving, normal-ordered
    molecular Hamiltonian whose non-constant terms have the exact operator order
    :math:`f^\dagger_p f_q` (one-body) or :math:`f^\dagger_p f^\dagger_q f_r f_s` (two-body).
    Non-normal-ordered terms, unsupported body ranks, or complex coefficients with
    ``abs(imag) > imag_atol`` raise ``ValueError``.

    An ``InteractionOperator`` is read entry by entry, so every nonzero coefficient is kept,
    including a constant below OpenFermion's ``EQ_TOLERANCE``, which converting it to a
    ``FermionOperator`` would drop.

    Args:
        fermion_op: Input OpenFermion ``FermionOperator`` or ``InteractionOperator``.
        imag_atol: Tolerance below which tiny imaginary rounding noise is treated as zero.

    Returns:
        ``(one_body, two_body, constant)`` where ``one_body`` maps ``(p, q) -> h_pq``,
        ``two_body`` maps ``(p, q, r, s) -> v_pqrs``, and ``constant`` is the scalar offset.
    """
    imag_atol = _validate_non_negative_tol(imag_atol, 'imag_atol')

    one_body: dict[tuple[int, int], float] = {}
    two_body: dict[tuple[int, int, int, int], float] = {}
    constant = 0.0

    if hasattr(fermion_op, 'terms'):
        items = fermion_op.terms.items()
    else:
        items = ((term, fermion_op[term]) for term in fermion_op)
    for term, coeff in items:
        if coeff == 0:
            continue
        if abs(np.imag(coeff)) > imag_atol:
            raise ValueError(
                'Complex Hamiltonian coefficients are not supported; expected a real-valued molecular Hamiltonian.'
            )
        real_coeff = float(np.real(coeff))
        dag_pattern = tuple(dag for _, dag in term)

        if dag_pattern == ():
            constant += real_coeff
        elif dag_pattern == (1, 0):
            (p, _), (q, _) = term
            one_body[(p, q)] = one_body.get((p, q), 0.0) + real_coeff
        elif dag_pattern == (1, 1, 0, 0):
            (p, _), (q, _), (r, _), (s, _) = term
            two_body[(p, q, r, s)] = two_body.get((p, q, r, s), 0.0) + real_coeff
        else:
            raise ValueError(
                'fermion_op must be a normal-ordered molecular Hamiltonian containing only '
                '0-, 1-, and 2-body number-conserving terms; apply openfermion.normal_ordered(...) first if needed.'
            )

    return one_body, two_body, constant


def _compute_hamiltonian_matrix(
    fermion_op: 'FermionOperator | InteractionOperator',
    n: int,
    m: int,
    *,
    atol: float = 1e-8,
    imag_atol: float = 1e-12,
) -> tuple[np.ndarray, list[FermionState], float]:
    """Compute the real Hamiltonian matrix in the ``n``-particle, ``m``-spin-orbital subspace.

    The constant energy term of ``fermion_op`` is excluded from the returned matrix. All nonzero
    one- and two-body integrals are assembled, and the matrix is then symmetrized in place as
    :math:`(H + H^T) / 2` to remove rounding differences between Hermitian-conjugate terms. Matrix
    elements with magnitude at most ``atol`` are set to zero afterwards, so the result stays exactly
    symmetric and every element differs from the untruncated matrix by at most ``atol``.

    Args:
        fermion_op: Normal-ordered real OpenFermion molecular Hamiltonian, as a ``FermionOperator``
            or an ``InteractionOperator``.
        n: Number of active electrons.
        m: Number of active spin-orbitals.
        atol: Magnitude threshold at or below which matrix elements are set to zero.
        imag_atol: Tolerance for imaginary coefficient noise.

    Returns:
        ``(h_matrix, basis, constant)`` where ``h_matrix`` is a real symmetric array of shape
        ``(C(m, n), C(m, n))``, ``basis`` is the ordered list of ``n``-electron Slater determinants,
        and ``constant`` is the scalar term of ``fermion_op``.
    """
    h_integrals, v_integrals, constant = _extract_integrals(fermion_op, imag_atol=imag_atol)
    h_matrix, basis = _assemble_hamiltonian_matrix(h_integrals, v_integrals, n, m, atol=atol)
    return h_matrix, basis, constant


def _assemble_hamiltonian_matrix(
    h_integrals: dict[tuple[int, int], float],
    v_integrals: dict[tuple[int, int, int, int], float],
    n: int,
    m: int,
    *,
    atol: float = 0.0,
) -> tuple[np.ndarray, list[FermionState]]:
    r"""Assemble :math:`\sum h_{pq} f^\dagger_p f_q + \sum v_{pqrs} f^\dagger_p f^\dagger_q f_r f_s` in the subspace.

    The terms are given by spin-orbital index, and the matrix is symmetrized and truncated as in
    :func:`_compute_hamiltonian_matrix`.

    Returns:
        ``(h_matrix, basis)`` with the ordered ``n``-electron Slater determinants of ``m`` spin orbitals.
    """
    if not _is_strict_int(n) or n < 0:
        raise ValueError('The number of active electrons n must be a non-negative integer.')
    if not _is_strict_int(m) or m < n:
        raise ValueError('The number of active spin orbitals m must be an integer >= n.')
    atol = _validate_non_negative_tol(atol, 'atol')

    basis = list(combinations(range(m), n))
    basis_to_idx = {state: idx for idx, state in enumerate(basis)}
    dim = len(basis)
    h_matrix = np.zeros((dim, dim), dtype=np.float64)

    for (p, q), h_pq in h_integrals.items():
        if p < 0 or q < 0 or p >= m or q >= m:
            raise ValueError(f'One-body orbital indices {(p, q)} are out of range for m={m} spin orbitals.')
        for j, ket in enumerate(basis):
            applied = _apply_one_body(ket, p, q)
            if applied is not None:
                bra, sign = applied
                h_matrix[basis_to_idx[bra], j] += h_pq * sign

    for (p, q, r, s), v_pqrs in v_integrals.items():
        if min(p, q, r, s) < 0 or max(p, q, r, s) >= m:
            raise ValueError(f'Two-body orbital indices {(p, q, r, s)} are out of range for m={m} spin orbitals.')
        for j, ket in enumerate(basis):
            applied = _apply_two_body(ket, p, q, r, s)
            if applied is not None:
                bra, sign = applied
                h_matrix[basis_to_idx[bra], j] += v_pqrs * sign

    _symmetrize_and_truncate_inplace(h_matrix, atol)
    return h_matrix, basis


_INTEGRAL_NOISE_FACTOR = 1e3
"""Integrals at most ``_INTEGRAL_NOISE_FACTOR * eps * max|integral|`` are rounding noise of the
AO-to-MO transformation (about ``2e-13`` relative), e.g. integrals that vanish by symmetry."""


def _drop_integral_noise(integrals: np.ndarray) -> np.ndarray:
    """Set integrals at the double-precision noise level of the largest one to exactly zero."""
    if integrals.size == 0:
        return integrals
    floor = _INTEGRAL_NOISE_FACTOR * np.finfo(np.float64).eps * float(np.abs(integrals).max())
    integrals[np.abs(integrals) <= floor] = 0.0
    return integrals


def _active_space_integrals(
    pyscf_molecule: Any,
    scf: Any,
    frozen_orbitals: Sequence[int],
    active_orbitals: Sequence[int],
    *,
    two_body: bool,
) -> tuple[float, np.ndarray, np.ndarray | None]:
    """Compute the active-space integrals of the SCF orbitals with PySCF.

    The doubly occupied ``frozen_orbitals`` are folded into the constant and the one-body
    integrals through their Coulomb and exchange potential. Only the active orbitals are
    transformed for the two-body integrals, which are skipped when ``two_body`` is False. Apart from
    :func:`_drop_integral_noise`, no integral is truncated.

    Returns:
        ``(constant, h1, eri)``: nuclear repulsion plus frozen-core energy, the ``(n, n)`` one-body
        integrals and the ``(n, n, n, n)`` two-body integrals ``eri[p, q, r, s] = (ps|qr)`` (OpenFermion
        order, ``None`` unless ``two_body``) over the ``n`` active spatial orbitals.
    """
    from pyscf import ao2mo

    mo_coeff = scf.mo_coeff
    hcore = scf.get_hcore()
    constant = float(pyscf_molecule.energy_nuc())
    if frozen_orbitals:
        c_core = mo_coeff[:, list(frozen_orbitals)]
        dm_core = 2.0 * c_core @ c_core.T
        vj, vk = scf.get_jk(pyscf_molecule, dm_core)
        v_core = vj - 0.5 * vk
        constant += float(np.einsum('ij,ji->', dm_core, hcore + 0.5 * v_core))
        hcore = hcore + v_core
    c_act = mo_coeff[:, list(active_orbitals)]
    h1 = _drop_integral_noise(c_act.T @ hcore @ c_act)
    eri = None
    if two_body:
        n_act = c_act.shape[1]
        eri_source = scf._eri if getattr(scf, '_eri', None) is not None else pyscf_molecule
        eri_chem = ao2mo.restore(1, ao2mo.full(eri_source, c_act), n_act)
        eri = _drop_integral_noise(np.ascontiguousarray(eri_chem.transpose(0, 2, 3, 1)))
    return constant, h1, eri


def _spin_orbital_terms(
    h1: np.ndarray,
    eri: np.ndarray | None,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int, int, int], float]]:
    r"""Expand spatial integrals into the nonzero spin-orbital terms of the molecular Hamiltonian.

    Spin orbital ``2 * i`` is spin up and ``2 * i + 1`` spin down on spatial orbital ``i``, as in
    OpenFermion's ``get_molecular_hamiltonian``, whose ``InteractionOperator`` has the same terms
    except that it drops values below ``1e-8``. ``eri`` follows OpenFermion's ``(ps|qr)`` order.

    Returns:
        ``(one_body, two_body)`` mapping ``(p, q) -> h_pq`` and ``(p, q, r, s) -> v_pqrs`` for
        :math:`\sum h_{pq} f^\dagger_p f_q + \sum v_{pqrs} f^\dagger_p f^\dagger_q f_r f_s`.
    """
    one_body: dict[tuple[int, int], float] = {}
    for p, q in zip(*(idx.tolist() for idx in np.nonzero(h1)), strict=True):
        value = float(h1[p, q])
        one_body[(2 * p, 2 * q)] = value
        one_body[(2 * p + 1, 2 * q + 1)] = value
    two_body: dict[tuple[int, int, int, int], float] = {}
    if eri is not None:
        for p, q, r, s in zip(*(idx.tolist() for idx in np.nonzero(eri)), strict=True):
            value = 0.5 * float(eri[p, q, r, s])
            # Orbitals p and s carry one spin, q and r the other or the same one.
            for spin_ps, spin_qr in ((0, 1), (1, 0), (0, 0), (1, 1)):
                two_body[(2 * p + spin_ps, 2 * q + spin_qr, 2 * r + spin_qr, 2 * s + spin_ps)] = value
    return one_body, two_body


def _symmetrize_and_truncate_inplace(matrix: np.ndarray, atol: float) -> None:
    """Replace a square matrix by :math:`(A + A^T) / 2` and zero entries with magnitude at most ``atol``.

    Works row by row with O(dim) extra memory. Each mirrored pair receives the same value, so the
    result is exactly symmetric.
    """
    for i in range(matrix.shape[0]):
        avg = (matrix[i, i:] + matrix[i:, i]) * 0.5
        avg[np.abs(avg) <= atol] = 0.0
        matrix[i, i:] = avg
        matrix[i:, i] = avg


def _dms_bosonic_state(fermion_state: FermionState) -> FockState:
    r"""Map an ordered ``n``-electron Slater determinant to its DMS bosonic Fock occupation tuple.

    For occupied spin orbitals :math:`p_1 < p_2 < \dots < p_n`, the bosonic occupations are
    :math:`q_n = p_1` and :math:`q_j = p_{n-j+1} - p_{n-j} - 1` for :math:`j = 1, \dots, n-1`,
    i.e. the gaps between neighbouring occupied orbitals, starting from the highest one.

    See https://arxiv.org/pdf/2404.10222 Eq.(50), Eq.(51)
    """
    n = len(fermion_state)
    if n == 0:
        return ()
    q = [0] * n
    q[n - 1] = fermion_state[0]
    for j in range(1, n):
        q[j - 1] = fermion_state[n - j] - fermion_state[n - j - 1] - 1
    return tuple(q)


_FILTER_BLOCK_BYTES = 4 * 2**20
"""Approximate size of the row blocks that :func:`_get_dms_mapping` scans at a time."""


def _get_dms_mapping(
    h_f: np.ndarray,
    basis: Sequence[FermionState],
    *,
    atol: float = 0.0,
) -> tuple[list[FockTerm], dict[FermionState, FockState]]:
    """Convert a fermionic subspace Hamiltonian matrix to sparse DMS bosonic Fock transitions.

    An off-diagonal pair ``(k, j)`` and ``(j, k)`` is kept or dropped together, based on the larger
    magnitude of the two entries, so the selected transitions stay Hermitian. The matrix is scanned
    in blocks of rows of about ``_FILTER_BLOCK_BYTES``, so the temporary arrays stay that small
    whatever the size of ``h_f``. Entries are listed row by row in increasing column order.

    Args:
        h_f: Hamiltonian matrix whose rows and columns follow ``basis``.
        basis: Ordered Slater determinants of the fermionic subspace.
        atol: Magnitude threshold above which matrix elements are included.

    Returns:
        ``(fock_terms, state_map)`` where ``fock_terms`` lists ``(coeff, bra_fock, ket_fock)``
        entries and ``state_map`` maps each Slater determinant in ``basis`` to its Fock state.
    """
    atol = _validate_non_negative_tol(atol, 'atol')
    dim = len(basis)
    if h_f.shape != (dim, dim):
        raise ValueError(f'Expected h_f with shape {(dim, dim)}, got {h_f.shape}.')

    fock_basis = [_dms_bosonic_state(det) for det in basis]
    rows_per_block = max(1, _FILTER_BLOCK_BYTES // (h_f.itemsize * max(dim, 1)))
    fock_terms: list[FockTerm] = []
    for start in range(0, dim, rows_per_block):
        stop = min(start + rows_per_block, dim)
        block = h_f[start:stop]
        keep = np.abs(block) > atol
        keep |= np.abs(h_f[:, start:stop].T) > atol
        rows, cols = np.nonzero(keep)
        fock_terms.extend(
            (float(block[r, c]), fock_basis[start + r], fock_basis[c]) for r, c in zip(rows, cols, strict=True)
        )
    return fock_terms, dict(zip(basis, fock_basis, strict=True))


def _check_active_space(n_active_electrons: int, n_active_orbitals: int, multiplicity: int) -> None:
    """Check that an active space of spatial orbitals can hold the active electrons and spin."""
    if n_active_orbitals == 0:
        raise ValueError('The active space must contain at least one spatial orbital.')
    if 2 * n_active_orbitals < n_active_electrons:
        raise ValueError('The number of active spin orbitals must be at least the number of active electrons.')
    n_alpha = (n_active_electrons + multiplicity - 1) // 2
    if n_active_orbitals < n_alpha:
        raise ValueError(
            f'Active space has {n_active_orbitals} spatial orbital(s), which cannot hold {n_alpha} '
            f'majority-spin electron(s) for n_active={n_active_electrons} and multiplicity={multiplicity}.'
        )


def _check_matrix_size(n: int, m: int, max_memory_gib: float) -> None:
    """Raise before allocating a dense ``C(m, n) x C(m, n)`` float64 matrix above ``max_memory_gib``."""
    dim = math.comb(m, n)
    memory_gib = dim * dim * 8 / 2**30
    if memory_gib > max_memory_gib:
        raise ValueError(
            f'The {n}-electron subspace of {m} active spin orbitals has dimension {dim}, so the dense '
            f'Hamiltonian matrix needs {memory_gib:.3g} GiB, which exceeds max_memory_gib={max_memory_gib:g}. '
            'Choose a smaller active space with active_orbitals/frozen_orbitals or call '
            'construct_h_fermion(max_memory_gib=...) with a larger limit.'
        )


_ELEMENT_SYMBOLS = (  # noqa: SIM905 (one string keeps the 103 symbols readable)
    'H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr '
    'Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb '
    'Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr'
).split()
_ATOMIC_NUMBERS = {symbol: z for z, symbol in enumerate(_ELEMENT_SYMBOLS, start=1)}
"""Atomic numbers of the element symbols accepted by OpenFermion's ``MolecularData`` (H to Lr)."""


def _count_electrons(geometry: Sequence[tuple[str, Sequence[float]]], charge: int) -> int:
    """Return the electron count of a normalized geometry with net ``charge``."""
    n_protons = 0
    for symbol, _ in geometry:
        if symbol not in _ATOMIC_NUMBERS:
            raise ValueError(
                f'Unknown element symbol {symbol!r} in geometry; use a standard symbol from H to Lr '
                "with an upper-case first letter, e.g. 'H', 'Li', 'Cl'."
            )
        n_protons += _ATOMIC_NUMBERS[symbol]
    if charge > n_protons:
        raise ValueError(f'charge={charge} exceeds the {n_protons} protons of the molecule.')
    return n_protons - charge


_FCI_MEMORY_WARNING_GIB = 4.0
"""Estimated FCI solver memory in GiB above which :meth:`FermionToBosonMapper.fci_energy` warns."""


def _warn_fci_memory(norb: int, nelec: tuple[int, int], max_space: int) -> None:
    """Warn before a full-system FCI whose estimated Davidson memory exceeds ``_FCI_MEMORY_WARNING_GIB``.

    PySCF only logs a message, which ``verbose = 0`` hides, when less than about 7.5 CI vectors fit.
    """
    n_det = math.comb(norb, nelec[0]) * math.comb(norb, nelec[1])
    vector_gib = n_det * 8 / 2**30
    solver_gib = (2 * max_space + 4) * vector_gib
    if solver_gib > _FCI_MEMORY_WARNING_GIB:
        warnings.warn(
            f'The full-system FCI has {n_det} determinants ({nelec[0]} alpha and {nelec[1]} beta electrons in '
            f'{norb} orbitals): one CI vector needs {vector_gib:.3g} GiB and the PySCF Davidson solver about '
            f'{solver_gib:.3g} GiB. This is the cost of the FCI itself; it does not depend on the active space '
            'or max_memory_gib.',
            RuntimeWarning,
            stacklevel=3,
        )


def _validate_mapper_args(
    geometry: Sequence[tuple[str, Sequence[float]]],
    basis: str,
    multiplicity: int,
    charge: int,
    frozen_orbitals: Sequence[int] | None,
    active_orbitals: Sequence[int] | None,
) -> tuple[
    tuple[tuple[str, tuple[float, float, float]], ...],
    str,
    int,
    int,
    int,
    tuple[int, ...],
    tuple[int, ...] | None,
]:
    """Validate and normalize the molecular arguments of :class:`FermionToBosonMapper`.

    Returns:
        ``(geometry, basis, multiplicity, charge, n_electrons, frozen_orbitals, active_orbitals)``
        with immutable tuples for geometry and orbital indices, where ``n_electrons`` is derived
        from the element symbols and ``charge``.
    """
    geometry_norm = _normalize_geometry(geometry)
    if not isinstance(basis, str) or not basis.strip():
        raise ValueError('basis must be a non-empty string.')
    if not _is_strict_int(multiplicity) or int(multiplicity) < 1:
        raise ValueError('multiplicity must be an integer >= 1.')
    if not _is_strict_int(charge):
        raise ValueError('charge must be an integer.')

    multiplicity = int(multiplicity)
    charge = int(charge)
    n_electrons = _count_electrons(geometry_norm, charge)
    unpaired = multiplicity - 1
    if n_electrons < unpaired or (n_electrons - unpaired) % 2 != 0:
        raise ValueError(
            f'multiplicity={multiplicity} is incompatible with the {n_electrons} electron(s) given by '
            f'geometry and charge={charge}: the electron count minus (multiplicity - 1) must be a '
            'non-negative even integer.'
        )

    frozen = _normalize_orbital_indices(frozen_orbitals, 'frozen_orbitals')
    active = None if active_orbitals is None else _normalize_orbital_indices(active_orbitals, 'active_orbitals')
    if active is not None and set(frozen).intersection(active):
        raise ValueError('frozen_orbitals and active_orbitals must be disjoint.')

    n_active_electrons = n_electrons - 2 * len(frozen)
    if n_active_electrons < 0:
        raise ValueError(
            f'frozen_orbitals freezes {2 * len(frozen)} electrons, more than the {n_electrons} of the molecule.'
        )
    if n_active_electrons < unpaired:
        raise ValueError(
            f'Active space has {n_active_electrons} electron(s) after freezing {len(frozen)} '
            f'core orbital(s), which cannot accommodate {unpaired} unpaired electron(s) for '
            f'multiplicity={multiplicity}.'
        )
    if active is not None:
        _check_active_space(n_active_electrons, len(active), multiplicity)

    return geometry_norm, basis.strip(), multiplicity, charge, n_electrons, frozen, active


class FermionToBosonMapper:
    r"""Map molecular fermionic Hamiltonians to bosonic Fock-space representations.

    This class uses OpenFermion and PySCF (optional extra ``deepquantum[qchem]``) to compute
    the molecular electronic Hamiltonian and applies the Dhar-Mandal-Suryanarayana (DMS)
    bijection to map the fixed-particle fermionic subspace onto bosonic Fock states for
    photonic qumode simulations. An ``n``-electron Slater determinant of ``m`` spin orbitals
    maps to a Fock state of ``n`` qumodes with total photon number at most ``m - n``.

    See https://arxiv.org/pdf/hep-th/0509164 for the DMS bosonization and
    https://arxiv.org/pdf/2404.10222 Eq.(50), Eq.(51) for the state mapping of electronic structure.

    Coordinates in ``geometry`` are in angstrom (Å). ``h_matrix``, ``h_fock``, ``constant`` and
    :meth:`fci_energy` are in Hartree.

    Important semantics and boundaries:

    - **Constant energy offset**: The scalar constant term (nuclear repulsion plus frozen-core
      energy) is stored separately in ``self.constant``. It is **not** included on the diagonal of
      ``h_matrix`` or in the mapped Fock terms; :meth:`mapping` returns it as ``energy_offset``
      together with the terms. Total molecular eigenvalues are given by
      ``eigval(h_matrix) + self.constant``.
    - **Fixed electron number, unrestricted spin**: ``h_matrix`` acts on all ``n``-electron Slater
      determinants of the ``m`` active spin orbitals. It fixes the electron number but neither the
      spin projection nor the total spin, so its lowest eigenvalue can belong to a different spin
      state than ``multiplicity``. ``multiplicity`` only selects the SCF reference.
    - **SCF reference**: The molecular orbitals come from a PySCF RHF (``multiplicity == 1``) or
      ROHF calculation. If the SCF does not converge, a ``RuntimeWarning`` is emitted and
      ``self.scf_converged`` is ``False``. Orbital indices refer to these molecular orbitals, whose
      number can be smaller than the number of atomic basis functions when PySCF removes linearly
      dependent combinations.
    - **Matrix size**: ``h_matrix`` is dense with dimension ``C(m, n)``.
      :meth:`construct_h_fermion`, also when :meth:`mapping` calls it, raises ``ValueError`` before
      allocating it when it would exceed ``max_memory_gib``. :meth:`fci_energy` does not use
      ``h_matrix`` and is not subject to this limit.
    - **Active-space integrals**: :meth:`construct_h_fermion` computes the integrals of the active
      orbitals directly with PySCF, folding the frozen core into the constant and the one-body
      term; two-body integrals are skipped when ``n < 2``. Integrals at the double-precision noise
      level, at most ``1e3 * eps`` (about ``2e-13``) times the largest one, are treated as zero; no
      other integral is truncated, unlike OpenFermion's ``get_molecular_hamiltonian``, which drops
      values below ``1e-8``.
    - **Single truncation threshold**: :meth:`construct_h_fermion` assembles all these integrals
      and symmetrizes the matrix without truncating it, so ``h_matrix`` is exactly symmetric and
      complete. Small matrix elements are dropped only once, by the ``atol`` of :meth:`mapping`
      (default ``1e-8``), so its result does not depend on earlier calls.
    - **Read-only configuration**: The molecular arguments are validated once at construction and
      exposed as read-only properties, together with the derived ``n_electrons``, ``n`` and ``m``.
      Create a new mapper to use a different molecule or active space.

    Args:
        geometry: Molecular structure with coordinates in angstrom, e.g.
            ``[('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 0.74))]``. Atoms are given by their
            element symbols, ``'H'`` to ``'Lr'``.
        basis: Quantum chemistry basis set (e.g. ``'sto-3g'``, ``'6-31g'``).
        multiplicity: Spin multiplicity ``2S + 1`` (``1`` for closed-shell). Keyword-only.
        charge: Net charge of the molecule. The total electron count ``n_electrons`` is the sum of
            the atomic numbers minus ``charge``. Keyword-only. Default: ``0``
        frozen_orbitals: Spatial orbital indices frozen as doubly occupied core orbitals.
            Keyword-only. Default: ``None`` (no frozen core)
        active_orbitals: Spatial orbital indices that define the active space. When ``None``, all
            spatial orbitals outside ``frozen_orbitals`` are selected after running PySCF.
            Keyword-only. Default: ``None``
    """

    def __init__(
        self,
        geometry: Sequence[tuple[str, Sequence[float]]],
        basis: str,
        *,
        multiplicity: int,
        charge: int = 0,
        frozen_orbitals: Sequence[int] | None = None,
        active_orbitals: Sequence[int] | None = None,
    ) -> None:
        (
            self._geometry,
            self._basis,
            self._multiplicity,
            self._charge,
            self._n_electrons,
            self._frozen_orbitals,
            self._requested_active_orbitals,
        ) = _validate_mapper_args(geometry, basis, multiplicity, charge, frozen_orbitals, active_orbitals)
        # Filled from PySCF by construct_h_fermion() when active_orbitals is None.
        self._resolved_active_orbitals: tuple[int, ...] | None = None

        self.molecule: MolecularData | None = None
        self.scf_converged: bool | None = None
        self.constant: float | None = None
        # Active-space integrals (h1, eri) of construct_h_fermion(); eri is None until needed.
        self._h1: np.ndarray | None = None
        self._eri: np.ndarray | None = None
        self._hamiltonian: InteractionOperator | None = None
        self._fermion_op: FermionOperator | None = None
        self.basis_f: list[FermionState] | None = None
        self.h_matrix: np.ndarray | None = None
        self.h_fock: FockHamiltonian | None = None
        self.map_dic: dict[FermionState, FockState] | None = None
        self._fci_energy: float | None = None

    @property
    def geometry(self) -> tuple[tuple[str, tuple[float, float, float]], ...]:
        """Normalized molecular geometry."""
        return self._geometry

    @property
    def basis(self) -> str:
        """Quantum chemistry basis set."""
        return self._basis

    @property
    def multiplicity(self) -> int:
        """Spin multiplicity ``2S + 1``."""
        return self._multiplicity

    @property
    def charge(self) -> int:
        """Net molecular charge."""
        return self._charge

    @property
    def n_electrons(self) -> int:
        """Total number of electrons in the full molecular system, from ``geometry`` and ``charge``."""
        return self._n_electrons

    @property
    def frozen_orbitals(self) -> tuple[int, ...]:
        """Spatial orbital indices frozen as doubly occupied core orbitals."""
        return self._frozen_orbitals

    @property
    def active_orbitals(self) -> tuple[int, ...] | None:
        """Active spatial orbital indices.

        ``None`` until :meth:`construct_h_fermion` resolves them when they were not given.
        """
        if self._requested_active_orbitals is not None:
            return self._requested_active_orbitals
        return self._resolved_active_orbitals

    @property
    def n(self) -> int:
        """Number of active electrons."""
        return self._n_electrons - 2 * len(self._frozen_orbitals)

    @property
    def m(self) -> int | None:
        """Number of active spin orbitals, or ``None`` before the active space is resolved."""
        active = self.active_orbitals
        return None if active is None else 2 * len(active)

    @property
    def hamiltonian(self) -> 'InteractionOperator | None':
        """Active-space Hamiltonian as an OpenFermion ``InteractionOperator``, built on first access.

        It has the same integrals and constant as ``h_matrix`` and ``self.constant``, without
        OpenFermion's ``1e-8`` truncation. ``None`` before :meth:`construct_h_fermion`.
        """
        if self._hamiltonian is None and self._h1 is not None:
            from openfermion import InteractionOperator

            if self._eri is None:
                pyscf_data = self.molecule._pyscf_data
                self._eri = _active_space_integrals(
                    pyscf_data['mol'], pyscf_data['scf'], self.frozen_orbitals, self.active_orbitals, two_body=True
                )[2]
            one_body, two_body = _spin_orbital_terms(self._h1, self._eri)
            one_body_tensor = np.zeros((self.m, self.m))
            two_body_tensor = np.zeros((self.m,) * 4)
            for key, value in one_body.items():
                one_body_tensor[key] = value
            for key, value in two_body.items():
                two_body_tensor[key] = value
            self._hamiltonian = InteractionOperator(self.constant, one_body_tensor, two_body_tensor)
        return self._hamiltonian

    @property
    def fermion_op(self) -> 'FermionOperator | None':
        """:attr:`hamiltonian` as an OpenFermion ``FermionOperator``, built on first access.

        OpenFermion drops its coefficients below ``EQ_TOLERANCE`` (``1e-8``), including a small
        constant term. ``None`` before :meth:`construct_h_fermion`.
        """
        if self._fermion_op is None and self.hamiltonian is not None:
            from openfermion import get_fermion_operator

            self._fermion_op = get_fermion_operator(self.hamiltonian)
        return self._fermion_op

    def construct_h_fermion(self, max_memory_gib: float = 4.0) -> np.ndarray:
        """Build the molecular fermionic Hamiltonian matrix in the active ``n``-electron subspace.

        Runs an SCF calculation with PySCF (once per mapper, shared with :meth:`fci_energy`),
        computes the integrals of the active orbitals with PySCF, and assembles the real-valued
        subspace matrix. Only the active orbitals are transformed, and two-body integrals are
        skipped when ``n < 2``. The matrix is symmetrized as :math:`(H + H^T) / 2` but not
        truncated; small elements are dropped only by :meth:`mapping`. No FCI calculation is run
        here; see :meth:`fci_energy`. The scalar constant energy offset (nuclear repulsion plus
        frozen-core energy) is stored on ``self.constant`` and is **not** added to the diagonal of
        the returned matrix. When ``active_orbitals`` was omitted (``None``), all non-frozen
        molecular orbitals are selected and reported by ``self.active_orbitals`` and ``self.m``
        afterwards.

        Args:
            max_memory_gib: Upper bound in GiB on the dense float64 matrix of dimension
                ``C(m, n)``. A larger subspace raises ``ValueError`` before the matrix is
                allocated. Default: ``4.0``

        Returns:
            Real symmetric NumPy array of shape ``(C(m, n), C(m, n))`` representing the active-space
            fermionic Hamiltonian without the constant offset, in Hartree. It is ``self.h_matrix``
            itself, not a copy, and read-only, so :meth:`mapping` always uses the matrix as built;
            use e.g. ``h + c * np.eye(len(h))`` or ``h.copy()`` for a modified matrix.

        Warns:
            RuntimeWarning: If the PySCF SCF calculation does not converge.
        """
        max_memory_gib = _validate_non_negative_tol(max_memory_gib, 'max_memory_gib')
        if self._requested_active_orbitals is not None:
            _check_matrix_size(self.n, 2 * len(self._requested_active_orbitals), max_memory_gib)

        molecule = self._run_scf()
        n_orbitals = int(molecule.n_orbitals)
        for idx in self.frozen_orbitals:
            if idx >= n_orbitals:
                raise ValueError(f'frozen_orbitals entry {idx} is out of range for {n_orbitals} spatial orbitals.')

        if self._requested_active_orbitals is None:
            frozen_set = set(self.frozen_orbitals)
            active_orbitals = tuple(i for i in range(n_orbitals) if i not in frozen_set)
            _check_active_space(self.n, len(active_orbitals), self.multiplicity)
            _check_matrix_size(self.n, 2 * len(active_orbitals), max_memory_gib)
        else:
            for idx in self._requested_active_orbitals:
                if idx >= n_orbitals:
                    raise ValueError(f'active_orbitals entry {idx} is out of range for {n_orbitals} spatial orbitals.')
            active_orbitals = self._requested_active_orbitals
        m = 2 * len(active_orbitals)

        pyscf_data = molecule._pyscf_data
        constant, h1, eri = _active_space_integrals(
            pyscf_data['mol'], pyscf_data['scf'], self.frozen_orbitals, active_orbitals, two_body=self.n >= 2
        )
        h_matrix, basis_f = _assemble_hamiltonian_matrix(*_spin_orbital_terms(h1, eri), self.n, m)
        # Returned without copying, so it is read-only: an in-place change such as ``h += ...``
        # would otherwise also change the cached matrix used by later mapping() calls.
        h_matrix.flags.writeable = False

        self._resolved_active_orbitals = active_orbitals
        self.constant = constant
        self._h1, self._eri = h1, eri
        self._hamiltonian = self._fermion_op = None
        self.basis_f = basis_f
        self.h_matrix = h_matrix
        self.h_fock = None
        self.map_dic = None
        return h_matrix

    def _run_scf(self) -> 'MolecularData':
        """Run the PySCF SCF calculation once and return the cached ``MolecularData``.

        The molecular settings are read-only, so the result is shared by :meth:`construct_h_fermion`
        and :meth:`fci_energy`. It is stored on ``self.molecule`` and ``self.scf_converged``.

        This follows the SCF part of ``openfermionpyscf.run_pyscf`` but keeps the OpenFermion data
        in memory: ``run_pyscf`` always calls ``MolecularData.save()``, which first writes a
        randomly named HDF5 file to the current working directory and so fails when it is not
        writable. Nothing is written to the caller's working directory, which is never changed, and
        no OpenFermion HDF5 file is written or read. PySCF itself may still write temporary files
        to the system temporary directory, e.g. its SCF checkpoint file (``chkfile``) and, for
        large systems, intermediate integral files.
        """
        if self.molecule is not None:
            return self.molecule
        try:
            from openfermion.chem import MolecularData
            from openfermionpyscf import PyscfMolecularData, prepare_pyscf_molecule
            from openfermionpyscf import _run_pyscf as run_module
        except ImportError as exc:
            raise ImportError(
                'FermionToBosonMapper requires optional quantum chemistry dependencies. '
                "Install them with `pip install 'deepquantum[qchem]'`."
            ) from exc

        molecule = MolecularData(list(self.geometry), self.basis, self.multiplicity, self.charge)
        pyscf_molecule = prepare_pyscf_molecule(molecule)
        molecule.nuclear_repulsion = float(pyscf_molecule.energy_nuc())
        scf = run_module.compute_scf(pyscf_molecule)
        scf.verbose = 0
        scf.run()
        # PySCF drops linearly dependent combinations of basis functions, so there can be fewer
        # molecular orbitals than basis functions (run_pyscf uses the basis function count).
        molecule.n_orbitals = int(scf.mo_coeff.shape[1])
        molecule.n_qubits = 2 * molecule.n_orbitals
        molecule.hf_energy = float(scf.e_tot)
        molecule._pyscf_data = {'mol': pyscf_molecule, 'scf': scf}
        molecule.canonical_orbitals = scf.mo_coeff.astype(float)
        molecule.orbital_energies = scf.mo_energy.astype(float)
        molecule.overlap_integrals = scf.get_ovlp()
        # Same result type as run_pyscf. Its full-space one- and two-body integral properties are
        # computed from the in-memory PySCF data only when accessed; the mapper does not need them.
        pyscf_molecular_data = PyscfMolecularData.__new__(PyscfMolecularData)
        pyscf_molecular_data.__dict__.update(molecule.__dict__)
        molecule = pyscf_molecular_data

        scf_converged = bool(scf.converged)
        if not scf_converged:
            warnings.warn(
                f'The PySCF SCF calculation did not converge (E_HF = {molecule.hf_energy:.10g} Hartree); '
                'the Hamiltonian is expressed in unconverged molecular orbitals, so frozen-core and '
                'active-space results may be unreliable.',
                RuntimeWarning,
                stacklevel=3,
            )
        self.molecule = molecule
        self.scf_converged = scf_converged
        return molecule

    def mapping(self, atol: float = 1e-8) -> FockHamiltonian:
        """Map the fermionic subspace Hamiltonian to sparse DMS bosonic Fock-space terms.

        If ``self.h_matrix`` has not been built yet, :meth:`construct_h_fermion` is called first
        with its default arguments, including the ``max_memory_gib`` check. ``self.h_matrix`` is
        never truncated, so the result depends only on ``atol`` here. The result carries the
        constant offset ``self.constant`` as ``energy_offset`` next to the Fock terms, which do
        not include it, and is also stored on ``self.h_fock``.

        Args:
            atol: Magnitude threshold above which matrix elements of ``self.h_matrix`` are
                included in the sparse bosonic list. Mirrored off-diagonal elements are kept or
                dropped together. ``0.0`` keeps all nonzero entries. Default: ``1e-8``

        Returns:
            :class:`FockHamiltonian` whose ``terms`` are ``(coeff, bra_fock, ket_fock)`` tuples,
            where ``bra_fock`` and ``ket_fock`` are ``self.n``-mode bosonic Fock occupation tuples,
            and whose ``energy_offset`` equals ``self.constant``. ``self.map_dic`` maps each Slater
            determinant in ``self.basis_f`` to its Fock state.
        """
        atol = _validate_non_negative_tol(atol, 'atol')
        if self.h_matrix is None or self.basis_f is None:
            self.construct_h_fermion()
        terms, self.map_dic = _get_dms_mapping(self.h_matrix, self.basis_f, atol=atol)
        self.h_fock = FockHamiltonian(terms=terms, energy_offset=self.constant)
        return self.h_fock

    def fci_energy(self) -> float:
        """Return a full-system FCI energy in Hartree with the requested total spin, computed by PySCF on demand.

        The FCI runs over all electrons and spatial orbitals of the molecule in the SCF orbital
        basis, for total spin ``S = (multiplicity - 1) / 2``. The unconstrained solver is tried
        first; if it does not converge or ends in a state of another total spin (e.g. a nearby
        state in a stretched bond, or the triplet ground state of O2 when ``multiplicity=1``), the
        FCI is solved again constrained to ``S`` with PySCF's ``fci.addons.fix_spin_``. An energy is
        returned only when the solver has converged and ``<S^2>`` matches ``S``. It ignores
        ``frozen_orbitals`` and ``active_orbitals``, and the result is cached.

        Even then the energy is not guaranteed to be the lowest one with total spin ``S``. The
        PySCF Davidson solver follows a single root from its initial guess and can converge to an
        excited state of the same spin, e.g. F2 at 1.8 Angstrom in ``sto-3g`` with
        ``multiplicity=3`` gives an energy 0.021 Hartree above the lowest triplet. Where the lowest
        state matters, check the result independently, e.g. by exact diagonalization for a small
        system.

        With 64 or more spatial orbitals (e.g. H2 in ``def2-qzvpd`` with 66), PySCF may not support
        the FCI: its determinant-string helpers use 64-bit integers, so ``spin_square`` and
        ``fix_spin_`` raise ``NotImplementedError`` and the spin check cannot run, even when the
        unconstrained solver has converged.

        Only the SCF orbitals are needed, so it can be called on its own: it runs the SCF if
        needed (shared with :meth:`construct_h_fermion`), never builds ``h_matrix`` and is not
        limited by ``max_memory_gib``. It is a reference energy and in general differs from
        ``min(eigval(h_matrix)) + self.constant``: a frozen core or a truncated active space
        restricts the determinants in ``h_matrix``, and because ``h_matrix`` does not restrict the
        spin, its lowest eigenvalue may belong to another spin state, e.g. the singlet ground state
        of H2 when ``multiplicity=3``.

        The cost grows with the number of determinants ``C(norb, n_alpha) * C(norb, n_beta)`` of
        the whole molecule, whatever the active space. Before solving, the memory of the PySCF
        Davidson solver is estimated as ``2 * max_space + 4`` CI vectors of 8 bytes per determinant
        (``max_space = 12`` by default).

        Raises:
            RuntimeError: If the FCI solver does not converge or does not reach the requested
                total spin, also with the spin constraint. Nothing is cached in that case.
            NotImplementedError: From PySCF, if the molecule has 64 or more spatial orbitals (see
                above). Nothing is cached in that case.

        Warns:
            RuntimeWarning: Before solving, if the estimated solver memory exceeds
                ``_FCI_MEMORY_WARNING_GIB`` (4 GiB). The calculation still runs.
        """
        if self._fci_energy is None:
            pyscf_data = self._run_scf()._pyscf_data
            from pyscf import fci

            mol, mo_coeff = pyscf_data['mol'], pyscf_data['scf'].mo_coeff
            _warn_fci_memory(mo_coeff.shape[1], mol.nelec, fci.direct_spin1.FCISolver.max_space)
            spin = (self.multiplicity - 1) / 2
            target_ss = spin * (spin + 1)
            # The unconstrained solver converges to a state with the spin projection set by
            # ``multiplicity``, usually but not always the lowest one (see the docstring). Accept it
            # if it also has the requested total spin. Otherwise solve again with a penalty on other
            # spins, which is about twice as slow per iteration, so it is only used when needed.
            for constrained in (False, True):
                solver = fci.FCI(mol, mo_coeff)
                if constrained:
                    solver = fci.addons.fix_spin_(solver, ss=target_ss)
                solver.verbose = 0
                energy, civec = solver.kernel()
                ss = solver.spin_square(civec, mo_coeff.shape[1], mol.nelec)[0] if solver.converged else None
                if ss is not None and abs(ss - target_ss) <= 1e-3:
                    self._fci_energy = float(energy)
                    return self._fci_energy
            if ss is None:
                raise RuntimeError(
                    f'The PySCF FCI solver did not converge, also with the spin constraint (last energy '
                    f'{float(energy):.10g} Hartree, multiplicity={self.multiplicity}); no FCI energy is '
                    "returned or cached. Run pyscf.fci.FCI on self.molecule._pyscf_data['mol'] with a "
                    'larger max_cycle or max_space to obtain a reference energy for this system.'
                )
            raise RuntimeError(
                f'The spin-constrained PySCF FCI solver converged to a state with <S^2> = {ss:.6g}, but '
                f'multiplicity={self.multiplicity} requires <S^2> = {target_ss:.6g}; no FCI energy is '
                'returned or cached.'
            )
        return self._fci_energy
