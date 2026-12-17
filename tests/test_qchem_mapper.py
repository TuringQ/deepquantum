import builtins
import importlib.util
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

import deepquantum as dq
from deepquantum.qchem import FermionToBosonMapper, FockHamiltonian
from deepquantum.qchem.mapper import (
    _apply_annihilation,
    _apply_creation,
    _apply_one_body,
    _apply_two_body,
    _compute_hamiltonian_matrix,
    _dms_bosonic_state,
    _extract_integrals,
    _get_dms_mapping,
)

HAS_OPENFERMION = importlib.util.find_spec('openfermion') is not None
HAS_QCHEM = HAS_OPENFERMION and all(importlib.util.find_spec(name) for name in ('openfermionpyscf', 'pyscf'))
requires_openfermion = pytest.mark.skipif(not HAS_OPENFERMION, reason='requires openfermion')
requires_qchem = pytest.mark.skipif(not HAS_QCHEM, reason="requires the 'deepquantum[qchem]' extra")

H2_GEOM = [('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 0.74))]
MOLECULES = {
    'h2': {'geometry': H2_GEOM, 'basis': 'sto-3g', 'multiplicity': 1},
    'h2_stretched': {
        'geometry': [('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 3.0))],
        'basis': 'sto-3g',
        'multiplicity': 1,
    },
    'lih': {'geometry': [('Li', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 1.5))], 'basis': 'sto-3g', 'multiplicity': 1},
}


def make_mapper(molecule='h2', **overrides):
    return FermionToBosonMapper(**{**MOLECULES[molecule], **overrides})


def _mapper_settings(mapper):
    return (
        mapper.geometry,
        mapper.basis,
        mapper.multiplicity,
        mapper.charge,
        mapper.n_electrons,
        mapper.frozen_orbitals,
        mapper.active_orbitals,
    )


def test_exports():
    assert dq.FermionToBosonMapper is FermionToBosonMapper
    assert dq.qchem.FermionToBosonMapper is FermionToBosonMapper
    assert dq.qchem.FockHamiltonian is FockHamiltonian


def test_mapper_initialization_validation():
    mapper = make_mapper(basis=' sto-3g ', frozen_orbitals=[], active_orbitals=[0, 1])
    assert mapper.n == 2
    assert mapper.m == 4
    assert _mapper_settings(mapper) == (
        (('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 0.74))),
        'sto-3g',
        1,
        0,
        2,
        (),
        (0, 1),
    )

    # 1D NumPy arrays are accepted for coordinates and orbital indices.
    mapper_np = make_mapper(
        geometry=[('H', np.array([0.0, 0.0, 0.0])), ('H', np.array([0.0, 0.0, 0.74]))],
        frozen_orbitals=np.array([], dtype=int),
        active_orbitals=np.array([0, 1]),
    )
    assert _mapper_settings(mapper_np) == _mapper_settings(mapper)

    # Omitting active_orbitals defers active-space size until construct_h_fermion().
    mapper_full = make_mapper()
    assert mapper_full.frozen_orbitals == ()
    assert mapper_full.active_orbitals is None
    assert mapper_full.m is None

    # charge defaults to 0, and the electron count follows from the atoms and the charge.
    minimal = FermionToBosonMapper(H2_GEOM, 'sto-3g', multiplicity=1)
    assert (minimal.charge, minimal.n_electrons, minimal.n) == (0, 2, 2)
    lih_cation = make_mapper('lih', multiplicity=2, charge=1, frozen_orbitals=[0])
    assert (lih_cation.n_electrons, lih_cation.n) == (3, 1)


@requires_openfermion
def test_electron_count_matches_openfermion():
    from openfermion.chem import MolecularData
    from openfermion.chem.molecular_data import periodic_hash_table

    from deepquantum.qchem.mapper import _ATOMIC_NUMBERS

    # Same element symbols and atomic numbers as OpenFermion, apart from its '?' placeholder.
    assert {symbol: z for symbol, z in periodic_hash_table.items() if symbol != '?'} == _ATOMIC_NUMBERS
    for symbol, z in _ATOMIC_NUMBERS.items():
        geometry = [(symbol, (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 1.0))]
        multiplicity = 1 + (z + 1) % 2
        for charge in (0, 1):
            mult = multiplicity if charge == 0 else 3 - multiplicity
            mapper = FermionToBosonMapper(geometry, 'sto-3g', multiplicity=mult, charge=charge)
            molecule = MolecularData(geometry, 'sto-3g', mult, charge)
            assert mapper.n_electrons == molecule.n_electrons == z + 1 - charge


@pytest.mark.parametrize(
    'name',
    ['geometry', 'basis', 'multiplicity', 'charge', 'n_electrons', 'frozen_orbitals', 'active_orbitals', 'n', 'm'],
)
def test_mapper_settings_are_read_only(name):
    # Settings and the derived n, m cannot drift apart after validation.
    mapper = make_mapper('lih', frozen_orbitals=[0], active_orbitals=[1, 2])
    before = (_mapper_settings(mapper), mapper.n, mapper.m)
    with pytest.raises(AttributeError):
        setattr(mapper, name, getattr(mapper, name))
    assert (_mapper_settings(mapper), mapper.n, mapper.m) == before


@pytest.mark.parametrize(
    ('kwargs', 'match'),
    [
        ({'geometry': []}, 'non-empty sequence'),
        ({'geometry': [('H', (0.0, 0.0))]}, '3-element sequence'),
        ({'geometry': [('', (0.0, 0.0, 0.0))]}, 'atom symbol'),
        ({'geometry': [('H', (0.0, math.nan, 0.0))]}, 'finite real numbers'),
        ({'basis': '  '}, 'basis must be a non-empty string'),
        ({'multiplicity': 0}, 'multiplicity must be an integer >= 1'),
        ({'multiplicity': True}, 'multiplicity must be an integer >= 1'),
        ({'geometry': [('h', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 0.74))]}, "Unknown element symbol 'h'"),
        ({'geometry': [('Xx', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 0.74))]}, "Unknown element symbol 'Xx'"),
        ({'multiplicity': 2}, 'incompatible with the 2 electron'),
        ({'charge': 0.5}, 'charge must be an integer'),
        ({'charge': 3}, 'charge=3 exceeds the 2 protons'),
        ({'frozen_orbitals': [-1]}, 'non-negative integers'),
        ({'frozen_orbitals': [0, 0]}, 'duplicate orbital indices'),
        ({'active_orbitals': [0, 0]}, 'duplicate orbital indices'),
        ({'frozen_orbitals': [0], 'active_orbitals': [0, 1]}, 'disjoint'),
        ({'frozen_orbitals': [0, 1], 'active_orbitals': [2, 3]}, 'freezes 4 electrons, more than the 2'),
        ({'active_orbitals': []}, 'at least one spatial orbital'),
        # All electrons frozen and no active orbitals left.
        ({'frozen_orbitals': [0], 'active_orbitals': []}, 'at least one spatial orbital'),
        ({'charge': -2, 'active_orbitals': [0]}, 'at least the number of active electrons'),
        ({'frozen_orbitals': 123}, 'sequence of non-negative integers'),
        ({'frozen_orbitals': np.zeros((1, 1), dtype=int)}, 'sequence of non-negative integers'),
        (
            {'charge': -2, 'multiplicity': 3, 'frozen_orbitals': [0, 1], 'active_orbitals': [2, 3]},
            'unpaired electron',
        ),
        ({'multiplicity': 3, 'active_orbitals': [0]}, 'majority-spin electron'),
    ],
)
def test_mapper_rejects_invalid_inputs(kwargs, match):
    with pytest.raises(ValueError, match=match):
        make_mapper(**{'frozen_orbitals': [], 'active_orbitals': [0, 1], **kwargs})


def test_fermion_ladder_helpers():
    assert _apply_annihilation((0, 2, 3), 2) == ((0, 3), -1)
    assert _apply_annihilation((0, 2, 3), 1) is None
    assert _apply_creation((0, 3), 2) == ((0, 2, 3), -1)
    assert _apply_creation((0, 3), 0) is None
    assert _apply_one_body((0, 2), 1, 2) == ((0, 1), 1.0)
    assert _apply_one_body((0, 2), 3, 0) == ((2, 3), -1.0)
    assert _apply_two_body((0, 1), 2, 3, 1, 0) == ((2, 3), 1.0)
    assert _apply_two_body((0, 1), 2, 3, 0, 1) == ((2, 3), -1.0)


def test_dms_bosonic_states():
    # All six two-electron determinants of four spin orbitals.
    # See https://arxiv.org/pdf/2404.10222 Eq.(56)
    expected = {
        (0, 1): (0, 0),
        (0, 2): (1, 0),
        (0, 3): (2, 0),
        (1, 2): (0, 1),
        (1, 3): (1, 1),
        (2, 3): (0, 2),
    }
    assert {det: _dms_bosonic_state(det) for det in combinations(range(4), 2)} == expected
    # Two-electron states with more than four spin orbitals, see https://arxiv.org/pdf/2404.10222 Eq.(57)
    assert _dms_bosonic_state((2, 4)) == (1, 2)
    assert _dms_bosonic_state((1, 4)) == (2, 1)
    assert _dms_bosonic_state((2, 5)) == (2, 2)
    # Three electrons: q_3 = p_1, q_2 = p_2 - p_1 - 1, q_1 = p_3 - p_2 - 1.
    assert _dms_bosonic_state((0, 2, 5)) == (2, 1, 0)
    assert _dms_bosonic_state((1,)) == (1,)
    assert _dms_bosonic_state(()) == ()

    # The mapping is a bijection onto n-mode Fock states with sum(q) <= m - n.
    for n, m in [(0, 4), (1, 4), (2, 4), (3, 6)]:
        f_basis = list(combinations(range(m), n))
        b_states = [_dms_bosonic_state(p) for p in f_basis]
        assert len(set(b_states)) == len(f_basis)
        for q in b_states:
            assert len(q) == n
            assert all(x >= 0 for x in q)
            assert sum(q) <= m - n


def test_get_dms_mapping():
    # Zero-electron subspace (n=0) maps cleanly without IndexError.
    fock_terms, state_map = _get_dms_mapping(np.array([[2.5]]), [()])
    assert fock_terms == [(2.5, (), ())]
    assert state_map == {(): ()}

    basis_1e = [(0,), (1,)]
    # Mapping atol filters small entries and rejects mismatched shapes.
    h2 = np.array([[1.0, 1e-10], [1e-10, -2.0]], dtype=np.float64)
    fock_filtered, state_map = _get_dms_mapping(h2, basis_1e, atol=1e-9)
    assert fock_filtered == [(1.0, (0,), (0,)), (-2.0, (1,), (1,))]
    assert state_map == {(0,): (0,), (1,): (1,)}
    # Mirrored entries that differ only by rounding are kept or dropped together.
    h_pair = np.array([[0.0, 0.3], [0.1 + 0.2, 0.0]], dtype=np.float64)
    for atol, expected in [(0.3, {((0,), (1,)), ((1,), (0,))}), (0.1 + 0.2, set())]:
        fock_pair, _ = _get_dms_mapping(h_pair, basis_1e, atol=atol)
        assert {(bra, ket) for _, bra, ket in fock_pair} == expected
    with pytest.raises(ValueError, match='Expected h_f with shape'):
        _get_dms_mapping(h2, list(combinations(range(4), 2)))
    with pytest.raises(ValueError, match='atol must be a finite non-negative number'):
        _get_dms_mapping(h2, basis_1e, atol=True)  # type: ignore[arg-type]


def test_get_dms_mapping_scans_in_blocks(monkeypatch):
    import tracemalloc

    def reference_terms(h_f, basis, atol):
        fock = [_dms_bosonic_state(det) for det in basis]
        abs_h = np.abs(h_f)
        rows, cols = np.nonzero(np.maximum(abs_h, abs_h.T) > atol)
        return [(float(h_f[k, j]), fock[k], fock[j]) for k, j in zip(rows, cols, strict=True)]

    # A non-symmetric matrix gives the same entries in the same order as filtering it at once,
    # also with blocks of 3 rows that do not divide the 35 rows evenly.
    rng = np.random.default_rng(7)
    basis = list(combinations(range(7), 3))
    h_f = rng.normal(size=(35, 35)) * rng.choice([1e-12, 1e-3, 1.0], size=(35, 35))
    for block_bytes in (None, 3 * 35 * 8):
        if block_bytes is not None:
            monkeypatch.setattr(dq.qchem.mapper, '_FILTER_BLOCK_BYTES', block_bytes)
        for atol in (0.0, 1e-8, float(np.median(np.abs(h_f))), float(abs(h_f[3, 5])), 10.0):
            terms, state_map = _get_dms_mapping(h_f, basis, atol=atol)
            assert terms == reference_terms(h_f, basis, atol)
            assert state_map == {det: _dms_bosonic_state(det) for det in basis}
    # Filtering a 25 MiB matrix that yields no terms needs only block-sized temporary arrays
    # (1 MiB blocks here), instead of two more arrays of the size of the matrix.
    monkeypatch.setattr(dq.qchem.mapper, '_FILTER_BLOCK_BYTES', 2**20)
    basis = list(combinations(range(16), 4))
    h_big = rng.normal(size=(len(basis), len(basis)))
    h_big += h_big.T
    tracemalloc.start()
    try:
        terms, _ = _get_dms_mapping(h_big, basis, atol=1e9)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert terms == []
    assert peak < h_big.nbytes / 4


@requires_openfermion
def test_extract_integrals_and_matrix_boundaries():
    import openfermion as of
    from openfermion import FermionOperator

    # Valid normal-ordered real Hamiltonian (with tiny imaginary noise and constant).
    op = (
        FermionOperator((), 1.25 + 1e-15j)
        + FermionOperator('0^ 0', -0.5)
        + FermionOperator('1^ 1', -0.3)
        + FermionOperator('0^ 2', 0.2)
        + FermionOperator('2^ 0', 0.2)
        + FermionOperator('0^ 1^ 2 3', 0.15)
        + FermionOperator('3^ 2^ 1 0', 0.15)
    )
    one_body, two_body, constant = _extract_integrals(op)
    assert constant == pytest.approx(1.25)
    assert one_body[(0, 2)] == pytest.approx(0.2)
    assert two_body[(0, 1, 2, 3)] == pytest.approx(0.15)

    # Spectrum of h_matrix + constant matches OpenFermion's exact particle-conserving operator.
    h_mat, basis, h_constant = _compute_hamiltonian_matrix(op, n=2, m=4, atol=0.0)
    assert h_constant == constant
    assert h_mat.dtype == np.float64
    assert basis == list(combinations(range(4), 2))
    np.testing.assert_array_equal(h_mat, h_mat.T)
    eigs_ours = np.linalg.eigvalsh(h_mat) + constant
    h_sparse = of.get_number_preserving_sparse_operator(op, num_qubits=4, num_electrons=2).toarray()
    np.testing.assert_allclose(eigs_ours, np.linalg.eigvalsh(h_sparse), atol=1e-12)

    # An InteractionOperator gives the same integrals and keeps a constant below EQ_TOLERANCE,
    # which OpenFermion drops when converting it to a FermionOperator.
    one_body_tensor = np.zeros((4, 4))
    one_body_tensor[0, 0], one_body_tensor[0, 2], one_body_tensor[2, 0] = -0.5, 0.2, 0.2
    two_body_tensor = np.zeros((4, 4, 4, 4))
    two_body_tensor[0, 1, 2, 3] = two_body_tensor[3, 2, 1, 0] = 0.15
    interaction = of.InteractionOperator(3e-9, one_body_tensor, two_body_tensor)
    assert () not in of.get_fermion_operator(interaction).terms
    one_body, two_body, constant = _extract_integrals(interaction)
    assert constant == 3e-9
    assert one_body == {(0, 0): -0.5, (0, 2): 0.2, (2, 0): 0.2}
    assert two_body == {(0, 1, 2, 3): 0.15, (3, 2, 1, 0): 0.15}
    h_tensor, _, c_tensor = _compute_hamiltonian_matrix(interaction, n=2, m=4, atol=0.0)
    h_op, _, _ = _compute_hamiltonian_matrix(of.get_fermion_operator(interaction), n=2, m=4, atol=0.0)
    assert c_tensor == 3e-9
    np.testing.assert_array_equal(h_tensor, h_op)

    # Complex coefficients raise ValueError instead of being silently discarded.
    with pytest.raises(ValueError, match='Complex Hamiltonian coefficients'):
        _extract_integrals(FermionOperator('0^ 1', 0.5j))
    # Non-normal-ordered, non-number-conserving and 3-body terms raise ValueError.
    for bad_term in ['0 1^', '0^', '0^ 1^ 2^ 0 1 2']:
        with pytest.raises(ValueError, match='normal-ordered'):
            _extract_integrals(FermionOperator(bad_term, 0.5))
    # Out-of-range orbital indices raise ValueError.
    with pytest.raises(ValueError, match='out of range'):
        _compute_hamiltonian_matrix(FermionOperator('4^ 0', 0.5), n=2, m=4)


@requires_openfermion
def test_matrix_truncation_keeps_symmetry_and_error_bound():
    from openfermion import FermionOperator

    # Hermitian-conjugate coefficients that differ only by rounding, with atol between or at them.
    op_pair = FermionOperator('0^ 1', 0.1 + 0.2) + FermionOperator('1^ 0', 0.3)
    for atol in [0.0, 0.3, 0.1 + 0.2]:
        h_pair, _, _ = _compute_hamiltonian_matrix(op_pair, n=1, m=2, atol=atol)
        np.testing.assert_array_equal(h_pair, h_pair.T)

    # Terms below atol can add up to a matrix element above it: each diagonal element of a
    # two-electron determinant sums two one-body terms of 0.006.
    op_small = sum(FermionOperator(f'{p}^ {p}', 0.006) for p in range(4))
    h_small, _, _ = _compute_hamiltonian_matrix(op_small, n=2, m=4, atol=0.01)
    np.testing.assert_allclose(np.diag(h_small), 0.012)

    # Truncation changes each element by at most atol and keeps the matrix exactly symmetric.
    op = (
        FermionOperator('0^ 0', -0.5)
        + FermionOperator('1^ 1', -0.3)
        + FermionOperator('0^ 2', 0.2)
        + FermionOperator('2^ 0', 0.2)
        + FermionOperator('0^ 1^ 2 3', 0.15)
        + FermionOperator('3^ 2^ 1 0', 0.15)
        + FermionOperator('1^ 3', 0.04)
        + FermionOperator('3^ 1', 0.04)
    )
    h_full, _, _ = _compute_hamiltonian_matrix(op, n=2, m=4, atol=0.0)
    for atol in [0.05, 0.16, 0.25]:
        h_trunc, _, _ = _compute_hamiltonian_matrix(op, n=2, m=4, atol=atol)
        np.testing.assert_array_equal(h_trunc, h_trunc.T)
        assert np.abs(h_trunc - h_full).max() <= atol
        assert np.all((h_trunc == 0) | (np.abs(h_trunc) > atol))


@requires_qchem
def test_h2_end_to_end_matches_fci_and_dms_reconstruction():
    import openfermion as of

    mapper = make_mapper('h2_stretched', frozen_orbitals=[], active_orbitals=[0, 1])
    h_f = mapper.construct_h_fermion()
    assert mapper.scf_converged is True
    # Building the Hamiltonian does not run a full-system FCI.
    assert 'fci' not in mapper.molecule._pyscf_data
    assert h_f.shape == (6, 6)
    assert h_f.dtype == np.float64
    np.testing.assert_array_equal(h_f, h_f.T)
    assert mapper.constant == pytest.approx(mapper.hamiltonian.constant, abs=1e-15)

    # All orbitals are active, so the lowest eigenvalue is the singlet FCI energy.
    eigs = np.linalg.eigvalsh(h_f) + mapper.constant
    assert eigs[0] == pytest.approx(mapper.fci_energy(), abs=1e-10)
    h_ref = of.get_number_preserving_sparse_operator(mapper.fermion_op, num_qubits=4, num_electrons=2).toarray()
    np.testing.assert_allclose(eigs, np.linalg.eigvalsh(h_ref), atol=1e-10)

    # Reconstruct the dense bosonic matrix from the sparse DMS mapping and compare with h_f.
    h_fock = mapper.mapping()
    assert isinstance(h_fock, FockHamiltonian)
    assert h_fock is mapper.h_fock
    assert h_fock.energy_offset == mapper.constant
    assert list(mapper.map_dic) == mapper.basis_f
    fock_to_idx = {mapper.map_dic[det]: idx for idx, det in enumerate(mapper.basis_f)}
    reconstructed = np.zeros_like(h_f)
    for coeff, bra_b, ket_b in h_fock.terms:
        reconstructed[fock_to_idx[bra_b], fock_to_idx[ket_b]] += coeff
    np.testing.assert_array_equal(reconstructed, h_f)
    # The Fock terms plus energy_offset give the total molecular energy.
    assert np.linalg.eigvalsh(reconstructed)[0] + h_fock.energy_offset == pytest.approx(mapper.fci_energy(), abs=1e-10)
    # The result is not a list of terms, so code that iterates it directly fails loudly.
    with pytest.raises(TypeError):
        iter(h_fock)
    with pytest.raises(TypeError):
        len(h_fock)

    # Omitting active_orbitals uses the full orbital space and gives identical results.
    mapper_auto = make_mapper('h2_stretched')
    h_auto = mapper_auto.construct_h_fermion()
    assert mapper_auto.active_orbitals == (0, 1)
    assert mapper_auto.m == 4
    np.testing.assert_allclose(h_auto, h_f, atol=1e-15)


@requires_qchem
def test_returned_matrix_is_read_only_cache():
    mapper = make_mapper()
    h = mapper.construct_h_fermion()
    expected = mapper.mapping()
    # The cached matrix itself is returned, without a copy, and cannot be changed in place, so
    # adding the constant cannot leak into the Fock terms that already carry energy_offset.
    assert h is mapper.h_matrix
    assert not h.flags.writeable
    with pytest.raises(ValueError, match='read-only'):
        h += mapper.constant * np.eye(len(h))
    shifted = h + mapper.constant * np.eye(len(h))
    assert shifted.flags.writeable
    assert not np.shares_memory(shifted, h)
    result = mapper.mapping()
    assert result.terms == expected.terms
    assert result.energy_offset == expected.energy_offset == mapper.constant


@requires_qchem
def test_constant_below_openfermion_tolerance_is_kept():
    # At this bond length nuclear repulsion and frozen-core energy almost cancel. OpenFermion
    # drops the 3.9e-9 Hartree constant when building the FermionOperator.
    h2 = [('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 0.214705986))]
    mapper = make_mapper(geometry=h2, frozen_orbitals=[0])
    h_f = mapper.construct_h_fermion()
    assert () not in mapper.fermion_op.terms
    assert 0 < abs(mapper.hamiltonian.constant) < 1e-8
    assert mapper.constant == mapper.hamiltonian.constant
    assert mapper.mapping().energy_offset == mapper.hamiltonian.constant
    # No active electrons: the single 0-electron state has energy 0 plus the constant.
    np.testing.assert_array_equal(h_f, np.zeros((1, 1)))


@requires_qchem
def test_integrals_below_openfermion_tolerance_are_kept():
    # HeH+ at 5 Angstrom: the exchange-type integral (01|10) = 2.7e-9 Hartree couples |01> and
    # |23>. OpenFermion's get_molecular_hamiltonian drops it, the mapper keeps it.
    mapper = make_mapper(geometry=[('He', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 5.0))], charge=1)
    h_fock = mapper.mapping(atol=0)
    integral = mapper.molecule.two_body_integrals[0, 0, 1, 1]
    assert 0 < integral < 1e-8
    assert (mapper.basis_f[0], mapper.basis_f[-1]) == ((0, 1), (2, 3))
    assert mapper.h_matrix[0, -1] == pytest.approx(integral, rel=1e-10)
    bra, ket = mapper.map_dic[(0, 1)], mapper.map_dic[(2, 3)]
    assert any((b, k) == (bra, ket) for _, b, k in h_fock.terms)
    assert mapper.hamiltonian.two_body_tensor[0, 1, 3, 2] == pytest.approx(0.5 * integral, rel=1e-10)
    h_openfermion, _, _ = _compute_hamiltonian_matrix(
        mapper.molecule.get_molecular_hamiltonian(), mapper.n, mapper.m, atol=0.0
    )
    assert h_openfermion[0, -1] == 0


@requires_qchem
@pytest.mark.parametrize(
    ('molecule', 'overrides'),
    [
        ('h2', {'multiplicity': 3}),
        ('h2', {'geometry': [('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 1.0))], 'multiplicity': 2, 'charge': 1}),
        ('lih', {}),
        ('lih', {'frozen_orbitals': [0], 'active_orbitals': [1, 2, 5]}),
        ('lih', {'multiplicity': 3, 'frozen_orbitals': [0]}),
    ],
)
def test_active_space_integrals_match_openfermion(molecule, overrides):
    # PySCF active-space integrals reproduce OpenFermion's get_molecular_hamiltonian apart from its
    # 1e-8 truncation, including frozen-core folding and open shells.
    mapper = make_mapper(molecule, **overrides)
    h_f = mapper.construct_h_fermion()
    reference = mapper.molecule.get_molecular_hamiltonian(
        occupied_indices=list(mapper.frozen_orbitals) or None, active_indices=list(mapper.active_orbitals)
    )
    h_ref, _, _ = _compute_hamiltonian_matrix(reference, mapper.n, mapper.m, atol=0.0)
    np.testing.assert_allclose(h_f, h_ref, rtol=0, atol=1e-8)
    assert mapper.constant == pytest.approx(reference.constant, abs=1e-12)
    np.testing.assert_allclose(mapper.hamiltonian.one_body_tensor, reference.one_body_tensor, rtol=0, atol=1e-8)
    np.testing.assert_allclose(mapper.hamiltonian.two_body_tensor, reference.two_body_tensor, rtol=0, atol=1e-8)


@requires_qchem
def test_orbital_count_follows_scf_with_linear_dependencies():
    # H2 at 0.30 Angstrom in aug-cc-pVTZ: PySCF keeps 45 molecular orbitals of 46 basis functions.
    mapper = make_mapper(geometry=[('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 0.30))], basis='aug-cc-pvtz')
    # The default active space has 2 * 45 spin orbitals, so C(90, 2) = 4005 determinants.
    with pytest.raises(ValueError, match='dimension 4005'):
        mapper.construct_h_fermion(max_memory_gib=1e-3)
    assert mapper.molecule.n_orbitals == mapper.molecule._pyscf_data['scf'].mo_coeff.shape[1] == 45
    assert mapper.molecule._pyscf_data['mol'].nao_nr() == 46
    assert mapper.fci_energy() < mapper.molecule.hf_energy
    with pytest.raises(ValueError, match='active_orbitals entry 45 is out of range for 45'):
        make_mapper(geometry=mapper.geometry, basis='aug-cc-pvtz', active_orbitals=[44, 45]).construct_h_fermion()


@requires_qchem
def test_integrals_are_computed_on_demand(monkeypatch):
    from pyscf import ao2mo

    # fci_energy() needs neither the full-space integrals of OpenFermion nor the mapper's ones.
    mapper = make_mapper('lih', basis='6-31g')
    mapper.fci_energy()
    assert mapper.molecule._one_body_integrals is None
    assert mapper.molecule._two_body_integrals is None
    assert mapper._h1 is None

    # A small active space transforms only its own orbitals.
    lih = make_mapper('lih', frozen_orbitals=[0], active_orbitals=[1, 2])
    lih.construct_h_fermion()
    assert lih._eri.shape == (2, 2, 2, 2)
    assert lih.molecule._two_body_integrals is None

    # With one active electron the two-body integrals cannot contribute and are not computed,
    # until the full Hamiltonian is requested.
    real_full = ao2mo.full

    def no_two_body(*args, **kwargs):
        raise AssertionError('two-body integrals are not needed')

    cation = make_mapper('lih', multiplicity=2, charge=1, frozen_orbitals=[0], active_orbitals=[1, 2, 3])
    monkeypatch.setattr(ao2mo, 'full', no_two_body)
    h_cation = cation.construct_h_fermion()
    assert cation.n == 1
    assert cation._eri is None
    monkeypatch.setattr(ao2mo, 'full', real_full)
    assert np.count_nonzero(cation.hamiltonian.two_body_tensor) > 0
    h_from_operator, _, _ = _compute_hamiltonian_matrix(cation.hamiltonian, cation.n, cation.m, atol=0.0)
    np.testing.assert_allclose(h_cation, h_from_operator, rtol=0, atol=1e-14)


@requires_qchem
def test_mapping_and_fci_energy_can_be_called_on_their_own(monkeypatch):
    import openfermionpyscf._run_pyscf as run_module

    real_compute_scf = run_module.compute_scf
    scf_runs = []

    def counting_compute_scf(*args, **kwargs):
        scf_runs.append(1)
        return real_compute_scf(*args, **kwargs)

    monkeypatch.setattr(run_module, 'compute_scf', counting_compute_scf)
    reference = make_mapper()
    reference.construct_h_fermion()
    expected = reference.mapping()
    scf_runs.clear()

    # fci_energy() only needs the SCF orbitals and builds no matrix.
    mapper = make_mapper()
    energy = mapper.fci_energy()
    assert energy == pytest.approx(reference.fci_energy(), abs=1e-12)
    assert mapper.h_matrix is None
    # mapping() builds the matrix on demand and reuses the SCF, as does a later construct_h_fermion().
    h_fock = mapper.mapping()
    assert h_fock.terms == expected.terms
    assert h_fock.energy_offset == expected.energy_offset
    mapper.construct_h_fermion()
    assert len(scf_runs) == 1
    assert mapper._fci_energy == energy

    # LiH/cc-pVDZ: the 73815-dimensional matrix exceeds max_memory_gib, but the FCI does not need it.
    lih = make_mapper('lih', basis='cc-pvdz')
    with pytest.raises(ValueError, match='dimension 73815'):
        lih.mapping()
    assert lih.h_matrix is None
    assert lih.fci_energy() == pytest.approx(-8.01311056, abs=1e-7)


@requires_qchem
def test_mapping_atol_is_the_only_truncation():
    # H2/sto-3g has 10 nonzero matrix elements; a larger threshold used earlier must not
    # remove any of them from a later mapping(atol=0).
    direct = make_mapper().mapping(atol=0)
    assert len(direct.terms) == 10
    mapper = make_mapper()
    mapper.construct_h_fermion()
    assert len(mapper.mapping(atol=0.2).terms) == 6
    assert mapper.mapping(atol=0).terms == direct.terms

    # h_matrix is the symmetrized matrix without truncation. LiH/sto-3g has a few nonzero
    # elements at or below 1e-8: mapping(atol=0) keeps them and the default mapping() drops them.
    lih = make_mapper('lih')
    h_lih = lih.construct_h_fermion()
    h_ref, _, _ = _compute_hamiltonian_matrix(lih.hamiltonian, lih.n, lih.m, atol=0.0)
    # Same terms summed in another order.
    np.testing.assert_allclose(h_lih, h_ref, rtol=0, atol=1e-14)
    n_tiny = np.count_nonzero((h_lih != 0) & (np.abs(h_lih) <= 1e-8))
    assert n_tiny > 0
    assert len(lih.mapping(atol=0).terms) == np.count_nonzero(h_lih)
    assert len(lih.mapping().terms) == np.count_nonzero(h_lih) - n_tiny


@requires_qchem
def test_lih_active_space_and_open_shell_h2_plus():
    import openfermion as of

    lih = make_mapper('lih', frozen_orbitals=[0], active_orbitals=[1, 2])
    h_lih = lih.construct_h_fermion()
    assert h_lih.shape == (6, 6)
    eigs_lih = np.linalg.eigvalsh(h_lih) + lih.constant
    h_lih_ref = of.get_number_preserving_sparse_operator(lih.fermion_op, num_qubits=4, num_electrons=2).toarray()
    np.testing.assert_allclose(eigs_lih, np.linalg.eigvalsh(h_lih_ref), atol=1e-10)
    # A frozen core and a truncated active space restrict the determinants above the full FCI.
    assert eigs_lih[0] > lih.fci_energy()
    assert len(lih.mapping().terms) > 0

    # Open-shell H2+ (1 electron, doublet).
    h2p = make_mapper(
        geometry=[('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 1.0))],
        multiplicity=2,
        charge=1,
    )
    h_h2p = h2p.construct_h_fermion()
    assert h_h2p.shape == (4, 4)
    assert np.linalg.eigvalsh(h_h2p)[0] + h2p.constant == pytest.approx(h2p.fci_energy(), abs=1e-10)


@requires_qchem
def test_triplet_h2_and_spin_unrestricted_matrix():
    # Building the triplet Hamiltonian used to fail while OpenFermion saved the FCI result.
    triplet = make_mapper(multiplicity=3)
    h_triplet = triplet.construct_h_fermion()
    assert h_triplet.shape == (6, 6)
    # In a minimal basis the only Sz = 1 determinant is the ROHF reference itself.
    assert triplet.fci_energy() == pytest.approx(triplet.molecule.hf_energy, abs=1e-10)

    # h_matrix fixes the electron number but not the spin, so its lowest eigenvalue is the
    # singlet ground state, below the triplet FCI reference.
    singlet = make_mapper()
    singlet.construct_h_fermion()
    lowest = np.linalg.eigvalsh(h_triplet)[0] + triplet.constant
    assert lowest == pytest.approx(singlet.fci_energy(), abs=1e-8)
    assert lowest < triplet.fci_energy() - 0.5


@requires_qchem
def test_scf_not_converged_warns(monkeypatch):
    import openfermionpyscf._run_pyscf as run_module

    compute_scf = run_module.compute_scf

    def single_cycle_scf(pyscf_molecule):
        scf = compute_scf(pyscf_molecule)
        scf.max_cycle = 1
        return scf

    monkeypatch.setattr(run_module, 'compute_scf', single_cycle_scf)
    mapper = make_mapper('lih', frozen_orbitals=[0], active_orbitals=[1, 2])
    with pytest.warns(RuntimeWarning, match='SCF calculation did not converge'):
        mapper.construct_h_fermion()
    assert mapper.scf_converged is False


@requires_qchem
def test_working_directory_is_not_written(monkeypatch, tmp_path):
    import os

    from openfermion.chem import MolecularData
    from pyscf import lib

    # OpenFermion's save() writes a temporary HDF5 file to the working directory, and its lazy
    # properties read arrays back from the file. Neither may happen, so an unwritable working
    # directory does not matter.
    def no_openfermion_file(*args, **kwargs):
        raise AssertionError('no OpenFermion HDF5 file may be written or read')

    monkeypatch.setattr(MolecularData, 'save', no_openfermion_file)
    monkeypatch.setattr(MolecularData, 'get_from_file', no_openfermion_file)
    monkeypatch.chdir(tmp_path)
    for multiplicity in (1, 3):
        mapper = make_mapper('lih', multiplicity=multiplicity, frozen_orbitals=[0], active_orbitals=[1, 2])
        mapper.fci_energy()
        mapper.construct_h_fermion()
        assert len(mapper.mapping().terms) > 0
        # PySCF keeps its SCF checkpoint file in its temporary directory, not the working one.
        chkfile = mapper.molecule._pyscf_data['scf'].chkfile
        assert not chkfile or os.path.samefile(os.path.dirname(chkfile), lib.param.TMPDIR)
    assert list(tmp_path.iterdir()) == []
    assert Path.cwd() == tmp_path


@requires_qchem
def test_scf_matches_run_pyscf(monkeypatch, tmp_path):
    from openfermion.chem import MolecularData
    from openfermionpyscf import PyscfMolecularData, run_pyscf

    # The upstream run_pyscf() reference writes a temporary HDF5 file to the working directory,
    # so run it in tmp_path; the test then also passes from an unwritable working directory.
    monkeypatch.chdir(tmp_path)
    # The SCF reproduces openfermionpyscf.run_pyscf without its file, within SCF rounding noise
    # (two run_pyscf calls on LiH already differ by about 1e-14).
    for name, multiplicity in (('h2', 1), ('h2', 3), ('lih', 1)):
        mapper = make_mapper(name, multiplicity=multiplicity)
        ours = mapper._run_scf()
        ref = run_pyscf(
            MolecularData(list(mapper.geometry), mapper.basis, multiplicity, 0, filename=str(tmp_path / name)),
            run_scf=True,
        )
        assert type(ours) is PyscfMolecularData
        assert ours.n_orbitals == ref.n_orbitals
        assert ours.n_qubits == ref.n_qubits
        assert ours.nuclear_repulsion == ref.nuclear_repulsion
        assert ours.hf_energy == pytest.approx(ref.hf_energy, abs=1e-10)
        np.testing.assert_allclose(ours.orbital_energies, ref.orbital_energies, atol=1e-10)
        np.testing.assert_allclose(ours.one_body_integrals, ref.one_body_integrals, atol=1e-10)
        np.testing.assert_allclose(ours.two_body_integrals, ref.two_body_integrals, atol=1e-10)
        np.testing.assert_allclose(ours.overlap_integrals, ref.overlap_integrals, atol=1e-12)
        h_ours, h_ref = ours.get_molecular_hamiltonian(), ref.get_molecular_hamiltonian()
        assert h_ours.constant == pytest.approx(h_ref.constant, abs=1e-12)
        np.testing.assert_allclose(h_ours.two_body_tensor, h_ref.two_body_tensor, atol=1e-10)


@requires_qchem
def test_fci_energy_targets_requested_spin_and_requires_convergence(monkeypatch):
    from pyscf import fci

    # Stretched N2: singlet, triplet, quintet and septet lie within about 5e-5 Hartree, and the
    # unconstrained Davidson solver either does not converge or converges to the triplet.
    n2 = [('N', (0.0, 0.0, 0.0)), ('N', (0.0, 0.0, 3.25))]
    mapper = FermionToBosonMapper(n2, 'sto-3g', multiplicity=1, frozen_orbitals=range(6), active_orbitals=[6, 7])
    mapper.construct_h_fermion()

    real_fci = fci.FCI

    def one_cycle_fci(*args, **kwargs):
        solver = real_fci(*args, **kwargs)
        solver.max_cycle = 1
        return solver

    with monkeypatch.context() as patch:
        patch.setattr(fci, 'FCI', one_cycle_fci)
        with pytest.raises(RuntimeError, match='FCI solver did not converge'):
            mapper.fci_energy()
    assert mapper._fci_energy is None

    # Singlet ground state from an independent sparse eigensolver (scipy eigsh on the PySCF FCI
    # Hamiltonian), not the triplet energy -107.43815469.
    assert mapper.fci_energy() == pytest.approx(-107.43820441, abs=1e-7)


@requires_qchem
def test_fci_energy_warns_about_memory_before_solving(monkeypatch):
    import warnings

    from pyscf import fci

    # H2O/cc-pVDZ: the mapped 6 x 6 active space is small, but the full-system FCI has
    # C(24, 5)**2 determinants and one CI vector needs 13.5 GiB.
    h2o = [('O', (0.0, 0.0, 0.0)), ('H', (0.757, 0.586, 0.0)), ('H', (-0.757, 0.586, 0.0))]
    mapper = make_mapper(geometry=h2o, basis='cc-pvdz', frozen_orbitals=range(4), active_orbitals=[4, 5])
    assert mapper.construct_h_fermion().shape == (6, 6)

    def no_solver(*args, **kwargs):
        raise AssertionError('the FCI solver must not start in this test')

    monkeypatch.setattr(fci, 'FCI', no_solver)
    with (
        pytest.warns(RuntimeWarning, match=r'1806590016 determinants .* one CI vector needs 13\.5 GiB'),
        pytest.raises(AssertionError, match='must not start'),
    ):
        mapper.fci_energy()
    assert mapper._fci_energy is None
    monkeypatch.undo()

    # A small FCI does not warn.
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        make_mapper('lih').fci_energy()


@requires_qchem
def test_fci_energy_falls_back_to_spin_constraint_only_when_needed(monkeypatch):
    from pyscf import fci

    real_fix_spin = fci.addons.fix_spin_
    targets = []

    def recording_fix_spin(solver, ss=None, **kwargs):
        targets.append(ss)
        return real_fix_spin(solver, ss=ss, **kwargs)

    monkeypatch.setattr(fci.addons, 'fix_spin_', recording_fix_spin)
    o2 = [('O', (0.0, 0.0, 0.0)), ('O', (0.0, 0.0, 1.21))]

    # The triplet ground state of O2 comes straight from the unconstrained solver.
    triplet = FermionToBosonMapper(o2, 'sto-3g', multiplicity=3, frozen_orbitals=range(7), active_orbitals=[7, 8, 9])
    triplet.construct_h_fermion()
    assert triplet.fci_energy() == pytest.approx(-147.74478939, abs=1e-7)
    assert targets == []

    # With multiplicity=1 the unconstrained solver still converges to the triplet (<S^2> = 2),
    # so the singlet is solved again with the spin constraint.
    singlet = FermionToBosonMapper(o2, 'sto-3g', multiplicity=1, frozen_orbitals=range(7), active_orbitals=[7, 8, 9])
    singlet.construct_h_fermion()

    # If the constrained solver also ends in the wrong spin, its energy (which then includes the
    # spin penalty) is rejected and nothing is cached.
    def triplet_fix_spin(solver, ss=None, **kwargs):
        return real_fix_spin(solver, ss=2.0, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(fci.addons, 'fix_spin_', triplet_fix_spin)
        with pytest.raises(RuntimeError, match=r'<S\^2> = 2'):
            singlet.fci_energy()
    assert singlet._fci_energy is None

    assert singlet.fci_energy() == pytest.approx(-147.70661449, abs=1e-7)
    assert targets == [0.0]
    assert singlet.fci_energy() > triplet.fci_energy()


@requires_qchem
def test_matrix_size_is_checked_before_allocation(monkeypatch):
    import openfermionpyscf._run_pyscf as run_module

    # With explicit active_orbitals the size is checked before PySCF runs.
    def fail_compute_scf(*args, **kwargs):
        raise AssertionError('the SCF should not run')

    with monkeypatch.context() as patch:
        patch.setattr(run_module, 'compute_scf', fail_compute_scf)
        mapper = make_mapper(frozen_orbitals=[], active_orbitals=[0, 1])
        with pytest.raises(ValueError, match='exceeds max_memory_gib'):
            mapper.construct_h_fermion(max_memory_gib=1e-9)
        assert mapper.h_matrix is None
        with pytest.raises(ValueError, match='max_memory_gib must be a finite non-negative number'):
            mapper.construct_h_fermion(max_memory_gib=-1.0)

    # Without active_orbitals the active space is only known after SCF, e.g. LiH/cc-pVDZ has a
    # 73815-dimensional 4-electron subspace (about 40.6 GiB).
    mapper = make_mapper('lih', basis='cc-pvdz')
    with pytest.raises(ValueError, match='dimension 73815'):
        mapper.construct_h_fermion()
    assert mapper.h_matrix is None


@requires_qchem
def test_construct_h_fermion_runtime_validation():
    # Out-of-range active_orbitals for H2/sto-3g (only 2 spatial orbitals: 0, 1).
    with pytest.raises(ValueError, match='out of range'):
        make_mapper(active_orbitals=[0, 2]).construct_h_fermion()

    # Freezing every orbital leaves no active space once PySCF reports the orbital count.
    helium = FermionToBosonMapper([('He', (0.0, 0.0, 0.0))], 'sto-3g', multiplicity=1, frozen_orbitals=[0])
    with pytest.raises(ValueError, match='at least one spatial orbital'):
        helium.construct_h_fermion()


def test_missing_qchem_optional_dependencies_error(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith('openfermion'):
            raise ImportError(f"No module named '{name}'")
        return real_import(name, *args, **kwargs)

    mapper = make_mapper(active_orbitals=[0, 1])
    monkeypatch.setattr(builtins, '__import__', fake_import)
    with pytest.raises(ImportError, match=r'deepquantum\[qchem\]'):
        mapper.construct_h_fermion()
