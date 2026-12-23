"""Capacity planning, conversion diagnostics, and memory limits for native GKP resources."""

import math

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec import GKPResource, QECBargmannState, QECBosonicState
from deepquantum.photonic.qec._state import _memory_bytes


def _dense_bytes(state):
    return sum(t.numel() * t.element_size() for t in (state.mat_a, state.vec_b, state.coeff_c))


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_bosonic_bridge_checks_new_output_before_conversion(device, monkeypatch):
    level = torch.tensor(8.0, device=device)
    rho = GKPResource('+i', squeezing_db=level).to_dm()
    native = dqp.qec.bargmann_to_bosonic(rho)
    size = sum(t.numel() * t.element_size() for t in native.buffers())
    for state in (
        GKPResource(rho, backend='bosonic', max_memory=size).state,
        dqp.qec.bargmann_to_bosonic(rho, max_memory=size),
    ):
        assert state._max_memory == size
        torch.testing.assert_close(state.weight, native.weight)

    limited = GKPResource(rho, backend='auto', max_memory=size - 1).state
    monkeypatch.setattr(dqp.qec.bridge, '_basis', lambda *args: pytest.fail('conversion started before budget check'))
    with pytest.raises(MemoryError, match=str(size)):
        GKPResource(rho, backend='bosonic', max_memory=size - 1)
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
    psi = QECBargmannState(dqp.BargmannPolyExp(a, a[..., 0], a.new_ones(3, 2, 2, 3)))
    rho = psi.to_dm()
    assert psi.estimate_dm_bytes() == rho.estimate_dm_bytes() == _dense_bytes(rho)
    assert psi.to_dm(max_memory=psi.estimate_dm_bytes()).den_mat
    other = QECBargmannState([1]).to(dtype=a.real.dtype).to_dm()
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
    vacuum = QECBargmannState('vac').to(torch.double)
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
        state = GKPResource.batch(['0', '+i'], squeezing_db=level, max_memory='4KiB').state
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
    resource = GKPResource('qunaught', squeezing_db=10, backend='bargmann', max_memory='1KiB')
    assert _dense_bytes(resource.state) < 1024 < resource.estimate_dm_bytes()
    assert resource.for_circuit() is resource.state
    with pytest.raises(MemoryError, match='1024'):
        resource.for_circuit(loss=True)
    assert not resource.conversions
    # Promotion preserves the grid frequencies, but a DM cannot use the pure-comb kernel.
    source = GKPResource('qunaught', squeezing_db=10, backend='bargmann')
    density = source.for_circuit(loss=True)
    assert density.den_mat and not getattr(density, '_gkp_grid', False)
    torch.testing.assert_close(dqp.qec.gkp_quality(density)['stabilizers'], source.quality()['stabilizers'])


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_comb_product_checks_range_before_expansion(monkeypatch, device):
    # The joint ket fits at 15 dB, but its smallest nonzero density coefficients do not.
    source = GKPResource('0', squeezing_db=15).to(device).state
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
    data = GKPResource('+i', squeezing_db=15, force_bargmann=True).state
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
    left = GKPResource.batch(['0', '1'], squeezing_db=7).state
    right = GKPResource.batch(['0', '1', '+'], squeezing_db=7).state
    with pytest.raises(ValueError, match='broadcast'):
        left.tensor_product(right)
    with pytest.raises(ValueError, match='dtype and device'):
        left.tensor_product(dqp.BargmannState([1]))
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match='dtype and device'):
            left.tensor_product(GKPResource('0', squeezing_db=7).cuda().state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_cuda_guard_before_impossible_gkp_expansion(monkeypatch):
    # Choose a small ket whose dense DM alone would exceed this GPU's total memory.
    limit = torch.cuda.get_device_properties('cuda').total_memory
    count = math.isqrt(limit // (7 * 16)) + 1
    a = torch.zeros(1, count, 1, 1, device='cuda', dtype=torch.cdouble)
    state = QECBargmannState(dqp.BargmannPolyExp(a, a[..., 0], a.new_ones(1, count)))
    state._gkp_finite = True
    assert state.estimate_dm_bytes() > limit
    monkeypatch.setattr(dqp.BargmannPolyExp, 'tensor_product', lambda *args: pytest.fail('Unsafe allocation'))
    with pytest.raises(MemoryError, match=str(limit)):
        state.norm()
    with pytest.raises(MemoryError, match=str(limit)):
        state.to_dm()


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_circuit_cast_rejected_before_shared_state_mutation(device):
    resource = GKPResource('+i', squeezing_db=10).to(device)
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
    vacuum = QECBargmannState('vac').to(device=device, dtype=torch.double)
    with pytest.raises(ValueError, match='double precision'):
        vacuum.tensor_product(state).float()
    assert vacuum.float().mat_a.dtype == torch.cfloat


def test_batch_and_checkpoint_preserve_stricter_budget():
    limited = GKPResource('+i', squeezing_db=10, max_memory='2KiB')
    other = GKPResource('-i', squeezing_db=10)
    for pair in ([limited.state, other.state], [other.state, limited.state]):
        joined = QECBargmannState._cat_batch(pair)
        assert joined._max_memory == 2048 and joined._gkp_finite
        with pytest.raises(MemoryError):
            joined.to_dm()
    limited.load_state_dict(other.state_dict())
    assert limited.max_memory == 2048
    with pytest.raises(MemoryError):
        limited.to_dm()
    assert other.state._max_memory is None


def test_budget_survives_both_native_bridges():
    source = GKPResource('+i', squeezing_db=8, max_memory=20000).state
    bosonic = GKPResource(source, backend='bosonic')
    assert bosonic.max_memory == 20000
    native = dqp.qec.bargmann_to_bosonic(source)
    for density in (bosonic.to_dm(), dqp.qec.bosonic_to_bargmann(native)):
        with pytest.raises(MemoryError, match='20000'):
            density.tensor_product(dqp.BargmannState('vac'))
    with pytest.raises(MemoryError):
        GKPResource(native, backend='auto', max_memory=12000).to_dm()
    assert native._max_memory == 20000


@pytest.mark.parametrize('label', ['0', 'qunaught', ['+', '-i'] * 16])
def test_grid_budget_checked_before_dense_kernel(label, monkeypatch):
    kwargs = dict(squeezing_db=10, backend='bargmann')
    size = _dense_bytes(GKPResource(label, **kwargs).state)
    assert _dense_bytes(GKPResource(label, **kwargs, max_memory=size).state) == size
    monkeypatch.setattr(dqp.BargmannPolyExp, '_from_tensors', lambda *args: pytest.fail('Allocated the dense kernel'))
    with pytest.raises(MemoryError, match=str(size)):
        GKPResource(label, **kwargs, max_memory=size - 1)


def test_product_rejects_before_native_allocation(monkeypatch):
    """Either input can veto a product regardless of the requested budget."""
    grid = GKPResource('qunaught', squeezing_db=10, backend='bosonic', max_memory='32KiB').state
    other = GKPResource('qunaught', squeezing_db=10, backend='bosonic').state
    # One shared real covariance and 373 squared complex means and weights.
    size = 4**2 * 8 + 373**2 * (4 + 1) * 16
    monkeypatch.setattr(dqp.BosonicState, 'tensor_product', lambda *args: pytest.fail('Unexpected native allocation'))
    for left, right in ((grid, other), (other, grid), (grid, grid)):
        with pytest.raises(MemoryError) as error:
            left.tensor_product(right, max_memory='16MiB')
        assert error.value.stage == 'bosonic.tensor_product'
        assert error.value.required_bytes == size
        assert error.value.budget_bytes == 32 * 1024
        assert error.value.excess_bytes == size - 32 * 1024
    assert other._max_memory is None


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
@pytest.mark.parametrize('shared_cov', [True, False])
def test_product_exact_budget_and_shared_buffers(device, shared_cov):
    """Use distinct storage axes, batches and native mixed-dtype promotion rules."""
    covs, means = (1, 3) if shared_cov else (3, 1)
    cov = torch.eye(2, dtype=torch.float32, device=device).expand(2, covs, 2, 2)
    mean = torch.zeros(2, means, 2, 1, dtype=torch.cfloat, device=device)
    weight = torch.full((1, 3), 1 / 3, dtype=torch.cfloat, device=device, requires_grad=True)
    left = QECBosonicState([cov, mean, weight])
    right = dqp.BosonicState(
        [
            torch.eye(4, dtype=torch.double, device=device).expand(2, 1, 4, 4),
            torch.zeros(2, 1, 4, 1, dtype=torch.cdouble, device=device),
            torch.full((1, 2), 0.5, dtype=torch.cdouble, device=device),
        ]
    )
    native = dqp.BosonicState.tensor_product(left, right)
    size = sum(t.numel() * t.element_size() for t in native.buffers())
    assert left.estimate_product_bytes(right) == size
    with pytest.raises(MemoryError) as error:
        left.tensor_product(right, max_memory=size - 1)
    assert error.value.excess_bytes == 1
    result = left.tensor_product(right, max_memory=size)
    assert result._max_memory == size and left._max_memory is None
    for actual, expected in zip(result.buffers(), native.buffers(), strict=True):
        torch.testing.assert_close(actual, expected)
    result.weight.real.sum().backward()
    torch.testing.assert_close(weight.grad, torch.ones_like(weight))


def test_shape_only_and_density_preflight(monkeypatch):
    """A three-mode ket fits, but its outer product must not be allocated."""
    data = GKPResource('+i', squeezing_db=10)
    pair = dqp.qec.gkp_bell(10, factorized=True)
    product = dqp.qec.GKPProduct(data, pair, max_memory=None)
    joint = product.to_bargmann()
    assert joint.polyexp.nlin == 1815

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected preparation or allocation')

    monkeypatch.setattr(GKPResource, '__init__', forbidden)
    monkeypatch.setattr(dqp.qec.FactorizedBell, 'to_bargmann', forbidden)
    monkeypatch.setattr(dqp.BargmannPolyExp, 'tensor_product', forbidden)
    rng = torch.random.get_rng_state()
    size = dqp.qec.estimate_bargmann_bytes(3, 15 * 121, den_mat=True)
    assert dqp.qec.estimate_bargmann_bytes(3, 15 * 121) == product.estimate_bytes() == _dense_bytes(joint) == 377520
    assert size == product.estimate_dm_bytes() == joint.estimate_dm_bytes() == 2266426800
    assert torch.equal(rng, torch.random.get_rng_state())

    with pytest.raises(dqp.qec.QECMemoryError) as error:
        joint.to_dm(max_memory='1GiB')
    assert error.value.stage == 'bargmann.to_dm'
    assert error.value.required_bytes == size and error.value.budget_bytes == 2**30
    assert error.value.excess_bytes == 1192684976
    assert joint._check_product(True, '3GiB') == 3 * 2**30
    with pytest.raises(MemoryError):
        product.to_bargmann(den_mat=True, max_memory='1GiB')
    assert product.last_conversion['stage'] == 'product.to_bargmann'
    assert product.last_conversion['excess_bytes'] == error.value.excess_bytes
    assert product.last_conversion['status'] == 'failed'
    assert data.last_conversion is None and not data.conversions


@pytest.mark.parametrize('dtype', [torch.cfloat, torch.cdouble])
@pytest.mark.parametrize('aux', [(), (1,), (2, 1), (2, 3)])
def test_shape_estimate_includes_normalized_auxiliary_axes(dtype, aux):
    """The abstract shape follows the native kernel's elimination of singleton axes."""
    n = 1 + len(aux)
    a = torch.zeros(2, 3, n, n, dtype=dtype)
    kernel = dqp.BargmannPolyExp(a, a[..., 0], a.new_ones(2, 3, *aux))
    state = QECBargmannState(kernel)
    for output in (state, state.to_dm()):
        estimate = dqp.qec.estimate_bargmann_bytes(1, 3, aux_shape=aux, batch=2, dtype=dtype, den_mat=output.den_mat)
        assert estimate == _dense_bytes(output)


@pytest.mark.parametrize('kwargs', [dict(batch=True), dict(dtype=torch.float32), dict(aux_shape=(0,)), dict(den_mat=1)])
def test_shape_rejects_invalid_specs(kwargs):
    """An invalid shape or dtype must not produce a misleading estimate."""
    with pytest.raises(ValueError):
        dqp.qec.estimate_bargmann_bytes(2, 3, **kwargs)


def test_conversion_reports_count_actual_terms_and_preserve_history():
    """Distinguish realized, failed and unchanged paths without replaying them."""
    source = GKPResource('0', squeezing_db=4, amp_cutoff=0.01)
    product = dqp.qec.GKPProduct(source, dqp.BargmannState('vac', nmode=2).double())
    ket = product.to_bargmann()
    assert product.last_conversion['output_components'] == 3 and _dense_bytes(ket) == 624
    dm = product.to_bargmann(den_mat=True)
    assert product.last_conversion['output_components'] == 9 and _dense_bytes(dm) == 6192
    with pytest.raises(ValueError):
        product.to_bargmann(max_memory=-1)
    assert product.last_conversion['status'] == 'failed'
    source.for_circuit(loss=True)
    previous = list(source.conversions)
    assert source.last_conversion['reason'] == 'loss' and source.last_conversion['status'] == 'success'
    with pytest.raises(MemoryError):
        source.to_dm('retry', max_memory=1)
    assert source.conversions == previous
    assert source.last_conversion['status'] == 'failed' and source.last_conversion['reason'] == 'retry'
    assert source.last_conversion['excess_bytes'] == source.estimate_dm_bytes() - 1
    mixed = GKPResource(source.to_dm())
    assert mixed.to_dm() is mixed.state and mixed.last_conversion['status'] == 'unchanged'
    combo = dqp.qec.GKPProduct(mixed, source)
    assert combo.to_bargmann().den_mat and combo.last_conversion['reason'] == 'mixed_input'


def test_bosonic_integer_weight_uses_promoted_dtype():
    """A 64-bit integer weight does not promote single-precision optical buffers."""
    raw = dqp.BosonicState(
        [torch.eye(2, dtype=torch.float32), torch.zeros(2, 1, dtype=torch.cfloat), torch.tensor([1])]
    )
    source = GKPResource(raw, backend='auto')
    product = dqp.qec.GKPProduct(raw)
    assert source.estimate_dm_bytes() == product.estimate_bytes() == 56
    assert _dense_bytes(product.to_bargmann(max_memory=56)) == _dense_bytes(source.to_dm(max_memory=56)) == 56


def test_nonphysical_external_moments():
    """Unit trace alone does not make negative photon moments physical."""
    dm = dqp.BargmannState(torch.diag(torch.tensor([1.2, -0.2], dtype=torch.double)), nmode=1, cutoff=2, den_mat=True)
    with pytest.raises(ValueError, match='photon number'):
        GKPResource(dm).quality()


@pytest.mark.parametrize('db', [8, 10, 15])
def test_squeezing_direction_and_precision_guards(db):
    """Test each direction separately when the ket cross terms exceed floating-point range."""
    source = GKPResource('+i', squeezing_db=db, backend='bosonic')
    back = dqp.qec.bargmann_to_bosonic(source.to_dm())
    torch.testing.assert_close(dqp.qec.gkp_quality(back), source.quality(), atol=1e-9, rtol=0)
    ket = GKPResource('+i', squeezing_db=db).state
    before = ket.coeff_c.clone()
    if db == 8:
        torch.testing.assert_close(dqp.qec.gkp_quality(dqp.qec.bargmann_to_bosonic(ket)), dqp.qec.gkp_quality(ket))
    else:
        with pytest.raises(ValueError, match='out of range'):
            dqp.qec.bargmann_to_bosonic(ket)
    assert torch.equal(ket.coeff_c, before)


def test_failed_bridge_retains_input_and_cause():
    """A refused promotion must remain distinguishable from a missing request."""
    source = GKPResource('0', squeezing_db=16, backend='bosonic')
    with pytest.raises(ValueError, match='out of range'):
        source.to_dm('diagnostic')
    assert not source.conversions
    assert source.last_conversion['source'] == 'bosonic'
    assert source.last_conversion['error_type'] == 'ValueError'
    assert 'out of range' in source.last_conversion['error']
    assert torch.isfinite(source.quality()['photon_mean']).all()


def test_joint_batch_preflight_includes_padding(monkeypatch):
    """A larger auxiliary axis can push the entire padded batch over its budget."""
    left = QECBargmannState(torch.tensor([0, 1], dtype=torch.cdouble), nmode=1)
    right = QECBargmannState(torch.tensor([0, 0, 1], dtype=torch.cdouble), nmode=1)
    size = _dense_bytes(left._cat_batch([left, right]))
    wrapped = GKPResource(left, max_memory=size - 1)
    monkeypatch.setattr(dqp.BargmannState, '_cat_batch', lambda *args: pytest.fail('Unexpected concatenation'))
    with pytest.raises(dqp.qec.QECMemoryError) as error:
        wrapped.state._cat_batch([wrapped.state, right])
    assert error.value.stage == 'bargmann.cat_batch' and error.value.excess_bytes == 1
