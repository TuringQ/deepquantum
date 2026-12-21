"""Optical checkpoint validation across shared, wrapped and native GKP sources."""

import io
import math

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.bargmann import fock_to_bargmann
from deepquantum.photonic.qec import GKPProduct, GKPResource, QECBargmannState, QECBosonicState, gkp_bell, gkp_quality

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


def _fixed_fock(x):
    # Storage-view tests need a fixed Fock axis even when the last amplitude is zero.
    return dqp.BargmannState(fock_to_bargmann(x.unsqueeze(0), 1), nmode=1, cutoff=len(x))


def _snapshot(module):
    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    buf.seek(0)
    return torch.load(buf, weights_only=True)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('assign', [False, True])
def test_bell_alias_conflict_rejected_before_any_copy(device, assign):
    def bell(level, method='qunaught_bs'):
        return gkp_bell(torch.tensor(float(level), device=device), method=method, factorized=True)

    first, shared, a = bell(6), bell(9), bell(8)
    target = GKPProduct(first, shared, shared)
    before = target.photon_number_mean_var()
    for different in (bell(12), bell(8, 'controlled')):
        source = GKPProduct(bell(5), a, different, max_memory=128)
        with pytest.raises(ValueError, match='shared factor'):
            target.load_state_dict(_snapshot(source), assign=assign)
        torch.testing.assert_close(target.photon_number_mean_var(), before)
        assert target.max_memory == 1 << 30
        independent = GKPProduct(bell(6), bell(9), bell(9))
        independent.load_state_dict(_snapshot(source), assign=assign)
        torch.testing.assert_close(independent.photon_number_mean_var(), source.photon_number_mean_var())
    same = GKPProduct(first, a, a)
    target.load_state_dict(_snapshot(same), assign=assign)
    torch.testing.assert_close(target.photon_number_mean_var(), same.photon_number_mean_var())


def test_alias_below_two_resource_wrappers():
    state = GKPResource('0', squeezing_db=8).state
    target = GKPProduct(GKPResource(state), GKPResource(state))
    assert target.factors[0].state is target.factors[1].state
    source = GKPProduct(GKPResource('0', squeezing_db=8), GKPResource('0', squeezing_db=10))
    before = state.coeff_c.clone()
    with pytest.raises(ValueError, match='shared factor'):
        target.load_state_dict(_snapshot(source))
    torch.testing.assert_close(state.coeff_c, before)


def test_shared_native_and_wrapped_input_roundtrip():
    resource = GKPResource(dqp.BargmannState([1]))
    product = GKPProduct(resource, resource.state)
    expected = product.photon_number_mean_var()
    product.load_state_dict(_snapshot(product))
    torch.testing.assert_close(product.photon_number_mean_var(), expected)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('wrapped', [False, True])
@pytest.mark.parametrize('assign', [False, True])
@pytest.mark.parametrize('layout', ['same', 'partial', 'adjacent', 'interleaved'])
def test_product_checkpoint_fock_views(device, wrapped, assign, layout):
    def factor(x):
        state = _fixed_fock(x)
        return GKPResource(state) if wrapped else state

    zero = torch.tensor([1, 0], dtype=torch.cdouble, device=device)
    # For partial overlap the two vacuum kets need different values at the shared entry.
    source = GKPProduct(factor(zero), factor(zero.clone() if layout == 'partial' else zero.flip(0)))
    if layout == 'same':
        data = zero.clone()
        left = right = data
    elif layout == 'partial':
        data = zero.new_tensor([0, 1, 0])
        left, right = data[:2], data[1:]
    elif layout == 'adjacent':
        data = zero.repeat(2)
        left, right = data[:2], data[2:]
    else:
        data = zero.repeat_interleave(2)
        left, right = data[::2], data[1::2]
    target = GKPProduct(factor(left), factor(right))
    before = data.clone()
    target.load_state_dict(_snapshot(source), assign=assign)
    torch.testing.assert_close(target.norm(), source.norm())
    torch.testing.assert_close(target.photon_number_mean_var(), source.photon_number_mean_var())
    if assign or layout in ('same', 'partial'):
        torch.testing.assert_close(data, before)
    else:
        torch.testing.assert_close(left, zero)
        torch.testing.assert_close(right, zero.flip(0))


def test_partial_product_restore_keeps_omitted_neighbor():
    def factor(x):
        return _fixed_fock(x)

    zero = torch.tensor([1, 0], dtype=torch.cdouble)
    target = GKPProduct(factor(zero), factor(zero))
    source = GKPProduct(factor(zero.flip(0)), factor(zero.clone()))
    saved = _snapshot(source)
    del saved['factors.1.coeff_c']
    target.load_state_dict(saved, strict=False)
    torch.testing.assert_close(target.photon_number_mean_var(), source.photon_number_mean_var())


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('assign', [False, True])
@pytest.mark.parametrize('density', [False, True])
def test_restore_padded_fock_checkpoint(device, assign, density):
    # Old snapshots have an eight-level auxiliary axis. Current inputs drop the trailing zeros.
    x = torch.zeros(8, device=device, dtype=torch.cdouble)
    x[1] = 1
    data = torch.outer(x, x.conj()) if density else x
    old = fock_to_bargmann(data[None], data.ndim)
    saved = _snapshot(GKPResource(dqp.BargmannState(old, nmode=1, den_mat=density, cutoff=3)))
    target = GKPResource(QECBargmannState(data, nmode=1, den_mat=density, cutoff=3))
    assert target.state.coeff_c.shape[-1] == 2
    target.load_state_dict(saved, assign=assign)
    torch.testing.assert_close(target.state.to_fock(8), data[None])
    assert target.state.polyexp.aux_shape == target.metadata['aux_shape'] == data.shape


@pytest.mark.parametrize('invalid', ['oversized', 'partial', 'evolved'])
def test_fock_resize_rejects_incompatible_snapshot_before_copy(invalid):
    x = torch.tensor([1, 0], dtype=torch.cdouble)
    target = GKPProduct(dqp.BargmannState([1]), GKPResource(dqp.BargmannState(x, nmode=1, cutoff=20)))
    y = torch.tensor([0, 1, 0] if invalid == 'oversized' else [0, 1], dtype=x.dtype)
    saved = _snapshot(GKPProduct(dqp.BargmannState([1]), GKPResource(_fixed_fock(y))))
    saved['factors.0.coeff_c'].zero_()
    if invalid == 'partial':
        del saved['factors.1.state.mat_a']
    elif invalid == 'evolved':
        saved['factors.1.state.vec_b'][..., 0] = 0.1
    before = _snapshot(target)
    with pytest.raises(RuntimeError, match='size mismatch'):
        target.load_state_dict(saved, strict=False)
    after = target.state_dict()
    key = 'factors.1._extra_state'
    assert after.pop(key) == before.pop(key)
    torch.testing.assert_close(after, before)


def test_interleaved_restore_keeps_the_longest_span_in_each_column():
    data = torch.zeros(6, 3, dtype=torch.cdouble)
    # The last slice still overlaps the first, even after the shorter slice has ended.
    views = [data[:, 0], data[:2, 0], data[:, 1], data[4:, 0]]
    factors = [_fixed_fock(x) for x in views]
    source = GKPProduct(*(dqp.BargmannState([len(x) - 1]).double() for x in views))
    target = GKPProduct(*factors)
    target.load_state_dict(_snapshot(source))
    for actual, expected in zip(factors, source.factors, strict=True):
        torch.testing.assert_close(actual.coeff_c, expected.coeff_c)
    assert data[:, 0].count_nonzero() == 0
    assert data[-1, 1] == 1


def test_resource_probabilities_sharing_storage_restore_independently():
    def factor(p):
        return GKPResource(dqp.BargmannState([0]), probability=p)

    source = GKPProduct(factor(0.25), factor(0.75))
    p = source.factors[0].probability.new_tensor([0.5])
    target = GKPProduct(factor(p), factor(p))
    assert target.factors[0].probability is target.factors[1].probability is p
    target.load_state_dict(_snapshot(source))
    for actual, expected in zip(target.factors, source.factors, strict=True):
        torch.testing.assert_close(actual.probability, expected.probability)
    torch.testing.assert_close(p, p.new_tensor([0.5]))


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('field', ['mean', 'weight'])
def test_bosonic_checkpoint_preserves_interference_or_rejects_before_copy(device, field):
    grid = GKPResource('1', squeezing_db=8) if field == 'mean' else GKPResource('+i', squeezing_db=6, amp_cutoff=0.2)
    ket = grid.to(device).state
    source = GKPResource(ket, backend='bosonic')
    state = source.state
    # An equally weighted sum of vacuum states has the right shape but one real buffer.
    cov = torch.eye(2, dtype=torch.double, device=device) * (dqp.hbar / (4 * dqp.kappa**2))
    mean = torch.zeros_like(state.mean.real if field == 'mean' else state.mean)
    weights = state.weight.real if field == 'weight' else state.weight
    weight = torch.full_like(weights, 1 / weights.shape[1])
    receiver = GKPResource(QECBosonicState([cov.expand_as(state.cov).clone(), mean, weight]), backend='bosonic')
    with pytest.raises(ValueError, match=rf'{field}.*imaginary'):
        receiver.state.load_state_dict(_snapshot(state))
    assert mean.count_nonzero() == 0
    zero = torch.tensor([1, 0], dtype=torch.cdouble, device=device)
    first = _fixed_fock(zero.clone())
    target = GKPProduct(first, receiver)
    saved = _snapshot(GKPProduct(_fixed_fock(zero.flip(0)), source))
    with pytest.raises(ValueError, match=rf'factors\.1\.state\.{field}.*imaginary'):
        target.load_state_dict(saved)
    torch.testing.assert_close(first.coeff_c.flatten(), zero)
    assert mean.count_nonzero() == 0
    target.load_state_dict(saved, assign=True)
    torch.testing.assert_close(receiver.quality()['stabilizers'], gkp_quality(ket)['stabilizers'])


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('label,db,amp,order', [('1', 8, 1e-4, 3), ('0', 9, 0.15, 2)])
def test_bosonic_weight_underflow_keeps_higher_harmonics_and_other_factors(device, label, db, amp, order):
    # The 9 dB case leaves nonzero subnormal weights, but changes the second harmonic by almost 2%.
    ket = GKPResource(label, squeezing_db=db, amp_cutoff=amp, backend='bargmann').to(device)
    source = GKPResource(ket.state, backend='bosonic')
    state = source.state
    k = [0.0, 2 * order * math.sqrt(math.pi)]
    reference = GKPProduct(ket).characteristic(k)
    assert reference.abs().item() > 0.01
    zero = torch.tensor([1, 0], device=device, dtype=torch.cdouble)
    first = _fixed_fock(zero)
    product = GKPProduct(first, source)
    before = _snapshot(product)
    for module in (state, source, product):
        with pytest.raises(ValueError, match='weights would underflow'):
            module.float()
    for name, tensor in product.named_buffers():
        torch.testing.assert_close(tensor, before[name], atol=0, rtol=0)
    torch.testing.assert_close(GKPProduct(source).characteristic(k), reference)

    # The receiving buffers are complex, but complex64 still loses interference terms.
    cov = state.cov.float().clone()
    mean = torch.zeros_like(state.mean, dtype=torch.cfloat)
    weights = torch.full_like(state.weight, 1 / state.weight.shape[-1], dtype=torch.cfloat)
    receiver = GKPResource(dqp.BosonicState([cov, mean, weights]), backend='bosonic')
    target = GKPProduct(_fixed_fock(zero.flip(0)), receiver)
    saved = _snapshot(target)
    with pytest.raises(ValueError, match='weights would underflow'):
        target.load_state_dict(before)
    for name, tensor in target.named_buffers():
        torch.testing.assert_close(tensor, saved[name], atol=0, rtol=0)
    target.load_state_dict(before, assign=True)
    torch.testing.assert_close(GKPProduct(receiver).characteristic(k), reference)
    native = GKPResource(label, squeezing_db=db, amp_cutoff=amp, backend='bosonic').to(device)
    expected = GKPProduct(native).characteristic(k)
    torch.testing.assert_close(GKPProduct(native.float()).characteristic(k), expected, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('circuit', [False, True])
@pytest.mark.parametrize('backend', ['bosonic', 'bargmann'])
def test_qec_state_checkpoint_preflights_precision(device, circuit, backend):
    def owner(state):
        return dqp.QumodeCircuit(1, state) if circuit else state

    if backend == 'bosonic':
        ket = GKPResource('1', squeezing_db=8).to(device)
        state = GKPResource(ket.state, backend='bosonic').state
        mean = torch.zeros_like(state.mean, dtype=torch.cfloat)
        weights = torch.full_like(state.weight, 1 / state.weight.shape[1], dtype=torch.cfloat)
        receiver = QECBosonicState([state.cov.float().clone(), mean, weights])
    else:
        state = GKPResource('+i', squeezing_db=15).to(device).state
        a = torch.zeros_like(state.mat_a, dtype=torch.cfloat)
        receiver = QECBargmannState(dqp.BargmannPolyExp(a, a[..., 0].clone(), a[..., 0, 0] + 1 / a.shape[1]))
    k = [0.0, 6 * math.sqrt(math.pi)]
    expected = GKPProduct(state).characteristic(k)
    if backend == 'bosonic':
        assert expected.abs().item() > 0.01
    source = _snapshot(owner(state))
    target = owner(receiver)
    before = _snapshot(target)
    assert source.keys() == before.keys()
    with pytest.raises(ValueError, match='underflow'):
        target.load_state_dict(source)
    torch.testing.assert_close(target.state_dict(), before)
    target.load_state_dict(source, assign=True)
    torch.testing.assert_close(GKPProduct(receiver).characteristic(k), expected)
    with pytest.raises(ValueError, match='underflow'):
        target.float()
    torch.testing.assert_close(GKPProduct(receiver).characteristic(k), expected)


def test_non_gkp_bosonic_cast_keeps_native_behavior():
    cov = torch.eye(2, dtype=torch.double)
    mean = torch.tensor([[0, 0], [1, 0]], dtype=torch.cdouble)
    mixture = dqp.BosonicState([cov, mean, torch.tensor([1.0, 1e-40], dtype=torch.cdouble)])
    for state in (mixture, dqp.CatState(r=6.7, theta=0.0, p=1)):
        expected = state.weight.cfloat().clone()
        dqp.QumodeCircuit(1, state).double().float()
        torch.testing.assert_close(state.weight, expected, rtol=0, atol=0)


@pytest.mark.parametrize('device', DEVICES)
def test_probability_cast_checks_all_factors_before_mutating(device):
    def resource(p):
        return GKPResource(dqp.BargmannState([1]).double().to(device), probability=p)

    first, last = resource(1e-5), resource(1e-50)
    product = GKPProduct(first, last)
    before = _snapshot(product)
    with pytest.raises(ValueError, match='probability'):
        last.float()
    with pytest.raises(ValueError, match='probability'):
        product.to(torch.float32)
    for name, tensor in product.named_buffers():
        torch.testing.assert_close(tensor, before[name], atol=0, rtol=0)
    first.float()
    assert first.probability.dtype == torch.float32
    assert first.probability.item() == pytest.approx(1e-5)


@pytest.mark.parametrize('previous', [None, 0.2])
def test_checkpoint_preflights_tiny_heralding_probability(previous):
    source = GKPResource(dqp.BargmannState([1]).double(), probability=1e-50)
    target = GKPResource(dqp.BargmannState([1]), probability=previous)
    before = target.probability
    saved = _snapshot(source)
    with pytest.raises(ValueError, match='probability'):
        target.load_state_dict(saved)
    assert target.probability is before
    if previous is not None:
        assert target.probability.item() == pytest.approx(previous)
    target.load_state_dict(saved, assign=True)
    torch.testing.assert_close(target.probability, source.probability, rtol=0, atol=0)


@pytest.mark.parametrize('method', ['qunaught_bs', 'controlled'])
@pytest.mark.parametrize('assign', [False, True])
def test_bell_width_only_restore_refreshes_support(method, assign):
    target = gkp_bell(8, method=method, factorized=True, target_accuracy=1e-6)
    assert target.estimated_error is not None
    source = gkp_bell(15, method=method, factorized=True, amp_cutoff=target.amp_cutoff)
    saved = _snapshot(GKPProduct(source))
    del saved['factors.0._extra_state']
    result = GKPProduct(target).load_state_dict(saved, strict=False, assign=assign)
    assert result.missing_keys == ['factors.0._extra_state']
    assert target.input_components == source.input_components
    assert target.estimated_error is target.target_accuracy is None
    torch.testing.assert_close(target.photon_number_mean_var(), source.photon_number_mean_var())
    torch.testing.assert_close(target.characteristic([0, 0, 0, 0]), target.width.new_ones(()), atol=1e-12, rtol=0)


@pytest.mark.parametrize('bad_width', [0.0, float('nan'), 1e-30])
def test_invalid_bell_width_rejected_before_any_product_write(bad_width):
    pair = gkp_bell(8, factorized=True)
    target = GKPProduct(gkp_bell(9, factorized=True), pair)
    before = target.photon_number_mean_var()
    saved = _snapshot(GKPProduct(gkp_bell(12, factorized=True), pair, max_memory=128))
    del saved['factors.1._extra_state']
    saved['factors.1.width'][0] = bad_width
    with pytest.raises(ValueError, match='comb'):
        target.load_state_dict(saved, strict=False)
    assert target.max_memory == 1 << 30
    torch.testing.assert_close(target.photon_number_mean_var(), before)


def test_incompatible_factor_type_rejected_before_copy():
    grid = GKPResource('0', squeezing_db=8)
    pair = gkp_bell(8, factorized=True)
    for source, target in ((grid, pair), (pair, grid)):
        before = GKPProduct(target).photon_number_mean_var()
        with pytest.raises(ValueError, match='checkpoint'):
            GKPProduct(target).load_state_dict(_snapshot(GKPProduct(source)))
        torch.testing.assert_close(GKPProduct(target).photon_number_mean_var(), before)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('wrapped', [True, False])
def test_native_factor_restores_calibration_and_stricter_limit(device, wrapped):
    source = GKPResource('qunaught', squeezing_db=10, cutoff=19, max_memory='2KiB').to(device)
    target = GKPResource('0', squeezing_db=13.5, cutoff=5).to(device)
    src = GKPProduct(source if wrapped else source.state)
    dst = GKPProduct(target if wrapped else target.state)
    dst.load_state_dict(_snapshot(src))
    native = dst.to_bargmann()
    assert native._max_memory == 2048 and native.cutoff == 19
    torch.testing.assert_close(gkp_quality(native), source.quality())
    with pytest.raises(MemoryError, match='2048'):
        dst.to_bargmann(den_mat=True)
    # A later checkpoint must not lift an existing limit.
    unlimited = GKPResource('qunaught', squeezing_db=10).to(device)
    src.load_state_dict(_snapshot(GKPProduct(unlimited if wrapped else unlimited.state)))
    assert src.to_bargmann()._max_memory == 2048


@pytest.mark.parametrize('device', DEVICES)
def test_native_checkpoint_preflights_cast_before_writing(device):
    source = GKPResource('0', squeezing_db=15, max_memory='2KiB').to(device).state
    a = torch.zeros_like(source.mat_a, dtype=torch.cfloat)
    state = dqp.BargmannState(dqp.BargmannPolyExp(a, a[..., 0], a[..., 0, 0] + 1 / a.shape[1]))
    target = GKPProduct(state)
    snapshot = _snapshot(GKPProduct(source))
    before = _snapshot(target)
    with pytest.raises(ValueError, match='double precision'):
        target.load_state_dict(snapshot)
    torch.testing.assert_close(target.state_dict(), before)
    target.load_state_dict(snapshot, assign=True)
    assert state._max_memory == 2048 and state._gkp_finite and state.mat_a.dtype == torch.cdouble
    torch.testing.assert_close(target.norm(), source.norm())


def test_native_legacy_product_keeps_receiving_calibration():
    grid = GKPResource('qunaught', squeezing_db=10, max_memory='2KiB').state
    target = GKPProduct(grid)
    saved = _snapshot(target)
    saved['_extra_state'].pop('native')
    with pytest.warns(UserWarning, match='Legacy'):
        target.load_state_dict(saved)
    assert target.to_bargmann()._max_memory == 2048
    assert '_extra_state' not in grid.state_dict()


def test_incompatible_shape_preserves_calibration():
    target = GKPResource('0', squeezing_db=8, cutoff=8)
    saved = _snapshot(GKPResource('qunaught', squeezing_db=15, cutoff=30))
    before = _snapshot(target)
    with pytest.raises(RuntimeError, match='size mismatch'):
        target.load_state_dict(saved)
    restored = target.state_dict()
    assert restored.pop('_extra_state') == before.pop('_extra_state')
    torch.testing.assert_close(restored, before)


@pytest.mark.parametrize('backend', ['bargmann', 'bosonic', 'bell'])
def test_restore_does_not_reuse_receiver_derivatives(backend):
    def build(level):
        if backend == 'bell':
            return gkp_bell(level, factorized=True)
        return GKPResource('+i', squeezing_db=level, backend=backend)

    db = torch.tensor(10.0, dtype=torch.double, requires_grad=True)
    target = build(db)
    # Both sides prepare differentiable grids, which keep zero-amplitude sites.
    source = build(db.new_tensor(12.0 if backend == 'bell' else 10.0001, requires_grad=True))
    with pytest.warns(UserWarning, match='Rebuild'):
        target.load_state_dict(_snapshot(source))
    restored = GKPProduct(target).photon_number_mean_var()[0]
    torch.testing.assert_close(restored, GKPProduct(source).photon_number_mean_var()[0])
    assert not restored.requires_grad
    assert torch.autograd.grad(GKPProduct(build(db)).photon_number_mean_var()[0].sum(), db)[0].isfinite()
