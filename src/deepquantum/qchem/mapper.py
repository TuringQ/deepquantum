"""Map molecular Hamiltonians to bosonic Fock states with :class:`FermionToBosonMapper`."""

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
    """Sparse Hamiltonian returned by :meth:`FermionToBosonMapper.mapping`.

    Add ``energy_offset`` to each eigenvalue of the operator defined by ``terms``.

    Args:
        terms: Entries ``(coefficient, bra, ket)`` in Hartree. Each bra and ket is a Fock occupation tuple.
        energy_offset: Nuclear repulsion plus frozen-core energy in Hartree.
    """

    terms: list[FockTerm]
    energy_offset: float


class FermionToBosonMapper:
    """Map a molecular Hamiltonian to bosonic Fock states at fixed electron number.

    Install ``deepquantum[qchem]`` for the OpenFermion and PySCF dependencies.
    Call :meth:`mapping` for sparse Fock terms or :meth:`construct_h_fermion` for the dense fermionic
    matrix. The Dhar-Mandal-Suryanarayana (DMS) mapping encodes :math:`n` active electrons in
    :math:`m` spin orbitals as :math:`n` modes with at most :math:`m-n` photons in total.

    The active space includes all spin sectors at the specified electron number.
    Use :meth:`fci_energy` for a full-system reference at the requested spin.
    Molecular settings are read-only. Orbital indices refer to the spatial orbitals retained by PySCF.

    See https://arxiv.org/pdf/hep-th/0509164 and https://arxiv.org/pdf/2404.10222 Eq.(50), Eq.(51)

    Args:
        geometry: Element symbols (H to Lr) and positions in angstroms, e.g.
            ``[('H', (0, 0, 0)), ('H', (0, 0, 0.74))]``.
        basis: Orbital basis set, e.g. ``'sto-3g'``.
        multiplicity: Spin multiplicity :math:`2S+1`. PySCF uses RHF for singlets and ROHF otherwise.
        charge: Net molecular charge. Default: ``0``
        frozen_orbitals: Indices of doubly occupied core orbitals. Default: ``None`` (no frozen core)
        active_orbitals: Indices of active spatial orbitals. Default: ``None`` (all non-frozen orbitals)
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

    def construct_h_fermion(self, max_memory_gib: float = 4.0) -> np.ndarray:
        r"""Build the dense active-space Hamiltonian in the Slater determinant basis.

        The first call to this method or :meth:`fci_energy` runs the self-consistent field (SCF) calculation.
        This method resolves any unspecified active orbitals, folds the frozen core into the constant and
        one-body terms, and skips two-body integrals for fewer than two active electrons.
        Integrals within :math:`10^3\epsilon` of zero relative to the largest magnitude in each integral
        tensor are treated as roundoff, where :math:`\epsilon` is the float64 machine epsilon.

        Args:
            max_memory_gib: Memory limit in GiB for the dense matrix alone. Default: ``4.0``

        Returns:
            The read-only, symmetric float64 array ``h_matrix`` in Hartree, ordered by ``basis_f``.
            Its dimension is :math:`\binom{m}{n}`. Add ``self.constant`` to the eigenvalues for total energies.

        Raises:
            ValueError: If the matrix would exceed ``max_memory_gib`` or a requested orbital is unavailable.

        Warns:
            RuntimeWarning: If the SCF calculation fails to converge. The mapper sets ``scf_converged`` to
                ``False`` and uses the unconverged orbitals.
        """
        max_memory_gib = _validate_nonnegative(max_memory_gib, 'max_memory_gib')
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

    def mapping(self, atol: float = 1e-8) -> FockHamiltonian:
        """Convert the active-space matrix to sparse DMS Fock transitions.

        The first call builds the matrix with the default memory limit if needed.
        Each call filters the original matrix and saves the result in ``h_fock``.
        The dictionary ``map_dic`` maps each determinant in ``basis_f`` to its Fock occupation tuple.

        Args:
            atol: Keep matrix elements with absolute value strictly above this threshold in Hartree.
                Use ``0`` to retain all nonzero entries. Default: ``1e-8``

        Returns:
            A :class:`FockHamiltonian` with the selected terms and a separate energy offset.
        """
        atol = _validate_nonnegative(atol, 'atol')
        if self.h_matrix is None or self.basis_f is None:
            self.construct_h_fermion()
        terms, self.map_dic = _get_dms_mapping(self.h_matrix, self.basis_f, atol=atol)
        self.h_fock = FockHamiltonian(terms=terms, energy_offset=self.constant)
        return self.h_fock

    def fci_energy(self) -> float:
        r"""Compute and cache a full configuration interaction (FCI) energy in Hartree.

        PySCF uses all electrons and orbitals, regardless of the active space or ``max_memory_gib``.
        The calculation shares the SCF orbitals with :meth:`construct_h_fermion` and needs no dense
        Hamiltonian. Its cost grows with the full determinant count.

        If the first solve fails to converge or yields the wrong total spin, retry with a spin constraint.
        Only a converged result with :math:`\langle S^2\rangle` within :math:`10^{-3}` of :math:`S(S+1)`
        is cached. The solver can converge to an excited state of the requested spin.

        Raises:
            RuntimeError: If the retry fails to converge or misses the requested spin.
            NotImplementedError: If PySCF cannot check the spin with 64 or more spatial orbitals.

        Warns:
            RuntimeWarning: If the estimated Davidson solver memory exceeds 4 GiB. The solver still runs.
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
        """Total electron count before freezing core orbitals."""
        return self._n_electrons

    @property
    def frozen_orbitals(self) -> tuple[int, ...]:
        """Spatial orbital indices frozen as doubly occupied core orbitals."""
        return self._frozen_orbitals

    @property
    def active_orbitals(self) -> tuple[int, ...] | None:
        """Active spatial orbital indices, or ``None`` until an implicit active space is resolved."""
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
        """OpenFermion ``InteractionOperator`` for the active space, including the constant.

        Available after :meth:`construct_h_fermion`. First access computes any deferred two-body integrals.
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
        """OpenFermion ``FermionOperator`` for :attr:`hamiltonian`, or ``None`` before matrix construction.

        OpenFermion can drop coefficients below ``EQ_TOLERANCE`` (including the constant) during conversion.
        """
        if self._fermion_op is None and self.hamiltonian is not None:
            from openfermion import get_fermion_operator

            self._fermion_op = get_fermion_operator(self.hamiltonian)
        return self._fermion_op

    def _run_scf(self) -> 'MolecularData':
        """Cache the SCF solution in memory without writing an OpenFermion HDF5 file.

        PySCF may still use temporary files for checkpoints and intermediate integrals.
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


def _validate_nonnegative(value: Any, name: str) -> float:
    """Require a finite nonnegative number and reject booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f'{name} must be a finite non-negative number.')
    value = float(value)
    if value < 0 or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite non-negative number.')
    return value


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
    r"""Check the memory limit before allocating the dense matrix of dimension :math:`\binom{m}{n}`."""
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
    """Estimate Davidson storage from the full determinant count and the number of CI vectors."""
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
    """Validate the molecular settings and return immutable inputs with the total electron count."""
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
    r"""Fold the frozen core into the constant and one-body terms, then transform the active orbitals.

    Return ``(constant, h1, eri)`` in Hartree. The two-body tensor uses OpenFermion's
    :math:`V_{pqrs}=(ps\mid qr)` convention and is ``None`` when ``two_body=False``.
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
    """Expand spatial integrals into one- and two-body coefficients in spin-orbital order.

    Spatial orbital :math:`i` contributes spin-up and spin-down indices :math:`2i` and :math:`2i+1`.
    The two-body coefficients include the factor :math:`1/2`.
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


def _apply_annihilation(state: tuple[int, ...], k: int) -> tuple[tuple[int, ...], int] | None:
    """Return the determinant and sign after removing an electron from orbital ``k``, or ``None`` if empty."""
    if k not in state:
        return None
    pos = state.index(k)
    sign = -1 if pos % 2 else 1
    new_state = state[:pos] + state[pos + 1 :]
    return new_state, sign


def _apply_creation(state: tuple[int, ...], k: int) -> tuple[tuple[int, ...], int] | None:
    """Return the determinant and sign after filling orbital ``k``, or ``None`` if occupied."""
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


def _assemble_hamiltonian_matrix(
    h_integrals: dict[tuple[int, int], float],
    v_integrals: dict[tuple[int, int, int, int], float],
    n: int,
    m: int,
) -> tuple[np.ndarray, list[FermionState]]:
    r"""Assemble :math:`\sum h_{pq} f^\dagger_p f_q + \sum v_{pqrs} f^\dagger_p f^\dagger_q f_r f_s`.

    Return the symmetric matrix and the lexicographically ordered determinants of :math:`n` electrons
    in :math:`m` spin orbitals. Sum all contributions before applying any mapping threshold.
    """
    if not _is_strict_int(n) or n < 0:
        raise ValueError('The number of active electrons n must be a non-negative integer.')
    if not _is_strict_int(m) or m < n:
        raise ValueError('The number of active spin orbitals m must be an integer >= n.')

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

    _symmetrize_inplace(h_matrix)
    return h_matrix, basis


def _symmetrize_inplace(matrix: np.ndarray) -> None:
    """Compute :math:`(A + A^T)/2` one row at a time using linear extra space."""
    for i in range(matrix.shape[0]):
        avg = (matrix[i, i:] + matrix[i:, i]) * 0.5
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
    """Return sparse Fock terms in row-major order and the determinant-to-Fock map.

    Scan row blocks to limit temporary storage. Keep both entries of a mirrored pair when either
    magnitude exceeds ``atol``, so rounding at the threshold cannot split the pair.
    """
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
