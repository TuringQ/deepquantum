"""Capacity planning and safe casts at the native Bargmann boundary."""

import math

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.state import _memory_bytes


def _dense_bytes(state):
    return sum(t.numel() * t.element_size() for t in (state.mat_a, state.vec_b, state.coeff_c))


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_bosonic_bridge_checks_new_output_before_conversion(device, monkeypatch):
    level = torch.tensor(8.0, device=device)
    rho = dqp.GKPResource('+i', squeezing_db=level).to_dm()
    native = dqp.qec.bargmann_to_bosonic(rho)
    size = sum(t.numel() * t.element_size() for t in native.buffers())
    for state in (
        dqp.GKPResource(rho, backend='bosonic', max_memory=size).state,
        dqp.qec.bargmann_to_bosonic(rho, max_memory=size),
    ):
        assert state._max_memory == size
        torch.testing.assert_close(state.weight, native.weight)

    limited = dqp.GKPResource(rho, backend='auto', max_memory=size - 1).state
    monkeypatch.setattr(dqp.qec.bridge, '_basis', lambda *args: pytest.fail('conversion started before budget check'))
    with pytest.raises(MemoryError, match=str(size)):
        dqp.GKPResource(rho, backend='bosonic', max_memory=size - 1)
    with pytest.raises(MemoryError, match=str(size)):
        dqp.qec.bargmann_to_bosonic(limited, max_memory=size)
    assert rho._max_memory is None


def test_memory_units():
    assert _memory_bytes(None) is None
    assert _memory_bytes(782) == 782
    assert _memory_bytes('8GB') == 8_000_000_000
    assert _memory_bytes('8 GiB') == 8 * 1024**3
    assert _memory_bytes('0.5kib') == 512
    for invalid in (0, -1, True, 1.5, '0B', '1 XB', '8', '-3GB', 'nan'):
        with pytest.raises(ValueError, match='max_memory'):
            _memory_bytes(invalid)


@pytest.mark.parametrize('dtype', [torch.cfloat, torch.cdouble])
def test_density_bytes_and_mixed_broadcasting(dtype, monkeypatch):
    # The two auxiliary dimensions appear twice in a ket outer product.
    a = torch.zeros(3, 2, 3, 3, dtype=dtype)
    psi = dqp.BargmannState(dqp.BargmannPolyExp(a, a[..., 0], a.new_ones(3, 2, 2, 3)))
    rho = psi.to_dm()
    assert psi.estimate_dm_bytes() == rho.estimate_dm_bytes() == _dense_bytes(rho)
    assert psi.to_dm(max_memory=psi.estimate_dm_bytes()).den_mat
    other = dqp.BargmannState([1]).to(dtype=a.real.dtype).to_dm()
    pair_size = _dense_bytes(psi.tensor_product(other))
    assert other.tensor_product(psi, max_memory=pair_size).estimate_dm_bytes() == pair_size

    # No intermediate promotions may happen before checking the full output.
    def forbidden(*args, **kwargs):
        pytest.fail('Product allocation started before checking the memory budget')

    monkeypatch.setattr(dqp.BargmannPolyExp, 'tensor_product', forbidden)
    with pytest.raises(MemoryError, match=str(psi.estimate_dm_bytes())):
        psi.to_dm(max_memory=psi.estimate_dm_bytes() - 1)
    with pytest.raises(MemoryError, match=str(pair_size)):
        psi.tensor_product(other, max_memory=pair_size - 1)
    with pytest.raises(MemoryError, match=str(pair_size)):
        other.tensor_product(psi, max_memory=pair_size - 1)


def test_inherited_limit_checks_implicit_expansions():
    vacuum = dqp.BargmannState('vac').to(torch.double)
    right = vacuum.tensor_product(vacuum, max_memory='256B')
    state = vacuum.tensor_product(right, max_memory='1MiB')
    assert _dense_bytes(state) == 208
    assert state.estimate_dm_bytes() == 688
    circuit = dqp.QumodeCircuit(3, state)
    circuit.ps(0, 0.1)
    circuit.to(torch.double)
    evolved = circuit()
    for call in (evolved.norm, evolved.to_dm, evolved.photon_number_mean_var, lambda: evolved.partial_trace(0)):
        with pytest.raises(MemoryError, match='688 bytes'):
            call()
    with pytest.raises(MemoryError, match='ket'):
        right.tensor_product(vacuum, max_memory=207)
    # No limit leaked back into the operands.
    assert vacuum.tensor_product(vacuum).to_dm().den_mat


@pytest.mark.parametrize('method', ['grid', 'qunaught_bs', 'controlled'])
@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
@pytest.mark.parametrize('normalize', [True, False])
def test_quadrature_mean_without_promotion(method, device, normalize):
    level = torch.tensor(7.5, device=device, dtype=torch.double, requires_grad=True)
    if method == 'grid':
        state = dqp.GKPResource.batch(['0', '+i'], squeezing_db=level, max_memory='4KiB').state
        # Break parity to check both quadratures with a nonzero mean.
        state.coeff_c = state.coeff_c * (1 + (0.1 + 0.3j) * state.vec_b[..., 0])
    else:
        state = dqp.qec.gkp_bell(level, method=method, max_memory='16KiB')
    with pytest.raises(MemoryError):
        state.to_dm()
    ref = dqp.BargmannState(state.polyexp)
    wires = list(reversed(range(state.nmode)))
    phi = level.new_tensor([[0.31, -0.2][: state.nmode]], requires_grad=True)
    expected = ref.quadrature_mean(wires, phi, normalize=normalize)
    actual = state.quadrature_mean(wires, phi, normalize=normalize)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=0)
    torch.testing.assert_close(
        state.quadrature_mean(normalize=normalize), ref.quadrature_mean(normalize=normalize), atol=1e-10, rtol=0
    )
    grad = torch.autograd.grad(actual.sum(), (phi, level), retain_graph=True)
    torch.testing.assert_close(grad, torch.autograd.grad(expected.sum(), (phi, level)), atol=1e-9, rtol=0)
    if method != 'grid':
        state.coeff_c = state.coeff_c * 0.8
        with pytest.raises(MemoryError):
            state.quadrature_mean(normalize=normalize)


def test_resource_budget_and_same_lattice_promotion():
    resource = dqp.GKPResource('qunaught', squeezing_db=10, backend='bargmann', max_memory='1KiB')
    assert _dense_bytes(resource.state) < 1024 < resource.estimate_dm_bytes()
    assert resource.for_circuit() is resource.state
    with pytest.raises(MemoryError, match='1024'):
        resource.for_circuit(loss=True)
    assert not resource.conversions
    # Promotion preserves the grid frequencies, but a DM cannot use the pure-comb kernel.
    source = dqp.GKPResource('qunaught', squeezing_db=10, backend='bargmann')
    density = source.for_circuit(loss=True)
    assert density.den_mat and not getattr(density, '_gkp_grid', False)
    torch.testing.assert_close(dqp.qec.gkp_quality(density)['stabilizers'], source.quality()['stabilizers'])


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_comb_product_checks_range_before_expansion(monkeypatch, device):
    # The joint ket fits at 15 dB, but its smallest nonzero density coefficients do not.
    source = dqp.GKPResource('0', squeezing_db=15).to(device).state
    pair = source.tensor_product(source)
    rho = source.to_dm()
    factored = dqp.qec.GKPProduct(source, source)
    torch.testing.assert_close(factored.norm(), source.norm().square())
    torch.testing.assert_close(factored.photon_number_mean_var()[0], source.photon_number_mean_var()[0].expand(1, 2))
    monkeypatch.setattr(dqp.BargmannPolyExp, 'tensor_product', lambda *args: pytest.fail('Unsafe allocation'))
    for read in (
        pair.to_dm,
        pair.norm,
        pair.photon_number_mean_var,
        lambda: rho.tensor_product(source),
        lambda: factored.to_bargmann(den_mat=True),
    ):
        with pytest.raises(ValueError, match='underflow'):
            read()
    with pytest.raises(MemoryError):
        pair.to_dm(max_memory=1)


def test_three_mode_resource_budget(monkeypatch):
    data = dqp.GKPResource('+i', squeezing_db=15, force_bargmann=True).state
    with pytest.warns(RuntimeWarning, match='precision'):
        bell = dqp.qec.gkp_bell(15)
    joint = data.tensor_product(bell, max_memory='8GiB')
    # Six free variables, no auxiliaries, one complex matrix, vector and scalar per term.
    size = joint.polyexp.nlin**2 * (6**2 + 6 + 1) * 16
    assert joint.estimate_dm_bytes() == size > 8 * 1024**3
    monkeypatch.setattr(dqp.BargmannPolyExp, 'tensor_product', lambda *args: pytest.fail('Unsafe allocation'))
    with pytest.raises(MemoryError, match=str(size)):
        joint.to_dm()


def test_product_range_check_preserves_native_input_errors():
    left = dqp.GKPResource.batch(['0', '1'], squeezing_db=7).state
    right = dqp.GKPResource.batch(['0', '1', '+'], squeezing_db=7).state
    with pytest.raises(ValueError, match='broadcast'):
        left.tensor_product(right)
    with pytest.raises(ValueError, match='dtype and device'):
        left.tensor_product(dqp.BargmannState([1]))
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match='dtype and device'):
            left.tensor_product(dqp.GKPResource('0', squeezing_db=7).cuda().state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_cuda_guard_before_impossible_gkp_expansion(monkeypatch):
    # Choose a small ket whose dense DM alone would exceed this GPU's total memory.
    limit = torch.cuda.get_device_properties('cuda').total_memory
    count = math.isqrt(limit // (7 * 16)) + 1
    a = torch.zeros(1, count, 1, 1, device='cuda', dtype=torch.cdouble)
    state = dqp.BargmannState(dqp.BargmannPolyExp(a, a[..., 0], a.new_ones(1, count)))
    state._gkp_finite = True
    assert state.estimate_dm_bytes() > limit
    monkeypatch.setattr(dqp.BargmannPolyExp, 'tensor_product', lambda *args: pytest.fail('Unsafe allocation'))
    with pytest.raises(MemoryError, match=str(limit)):
        state.norm()
    with pytest.raises(MemoryError, match=str(limit)):
        state.to_dm()


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_circuit_cast_rejected_before_shared_state_mutation(device):
    resource = dqp.GKPResource('+i', squeezing_db=10).to(device)
    state = resource.state
    circuit = dqp.QumodeCircuit(1, state)
    before = tuple(state.buffers())
    with pytest.raises(ValueError, match='double precision'):
        circuit.to(torch.float32)
    assert circuit.init_state is state
    assert all(a is b for a, b in zip(before, state.buffers(), strict=True))
    torch.testing.assert_close(state.norm(), torch.ones(1, device=device, dtype=torch.double))
    with pytest.raises(ValueError, match='double precision'):
        state.to_dm().to(torch.float32)
    vacuum = dqp.BargmannState('vac').to(device=device, dtype=torch.double)
    with pytest.raises(ValueError, match='double precision'):
        vacuum.tensor_product(state).float()
    assert vacuum.float().mat_a.dtype == torch.cfloat


def test_batch_and_checkpoint_preserve_stricter_budget():
    limited = dqp.GKPResource('+i', squeezing_db=10, max_memory='2KiB')
    other = dqp.GKPResource('-i', squeezing_db=10)
    for pair in ([limited.state, other.state], [other.state, limited.state]):
        joined = dqp.BargmannState._cat_batch(pair)
        assert joined._max_memory == 2048 and joined._gkp_finite
        with pytest.raises(MemoryError):
            joined.to_dm()
    limited.load_state_dict(other.state_dict())
    assert limited.max_memory == 2048
    with pytest.raises(MemoryError):
        limited.to_dm()
    assert other.state._max_memory is None


def test_budget_survives_both_native_bridges():
    source = dqp.GKPResource('+i', squeezing_db=8, max_memory=20000).state
    bosonic = dqp.GKPResource(source, backend='bosonic')
    assert bosonic.max_memory == 20000
    native = dqp.qec.bargmann_to_bosonic(source)
    for density in (bosonic.to_dm(), dqp.qec.bosonic_to_bargmann(native)):
        with pytest.raises(MemoryError, match='20000'):
            density.tensor_product(dqp.BargmannState('vac'))
    with pytest.raises(MemoryError):
        dqp.GKPResource(native, backend='auto', max_memory=12000).to_dm()
    assert native._max_memory == 20000


@pytest.mark.parametrize('label', ['0', 'qunaught', ['+', '-i'] * 16])
def test_grid_budget_checked_before_dense_kernel(label, monkeypatch):
    kwargs = dict(squeezing_db=10, backend='bargmann')
    size = _dense_bytes(dqp.GKPResource(label, **kwargs).state)
    assert _dense_bytes(dqp.GKPResource(label, **kwargs, max_memory=size).state) == size
    monkeypatch.setattr(dqp.BargmannPolyExp, '_from_tensors', lambda *args: pytest.fail('Allocated the dense kernel'))
    with pytest.raises(MemoryError, match=str(size)):
        dqp.GKPResource(label, **kwargs, max_memory=size - 1)
