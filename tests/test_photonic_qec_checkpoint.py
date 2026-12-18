"""Optical checkpoint validation across shared, wrapped and native GKP sources."""

import io

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec import GKPProduct, GKPResource, gkp_bell, gkp_quality

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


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
        state = dqp.BargmannState(x, nmode=1, cutoff=2)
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
        return dqp.BargmannState(x, nmode=1, cutoff=2)

    zero = torch.tensor([1, 0], dtype=torch.cdouble)
    target = GKPProduct(factor(zero), factor(zero))
    source = GKPProduct(factor(zero.flip(0)), factor(zero.clone()))
    saved = _snapshot(source)
    del saved['factors.1.coeff_c']
    target.load_state_dict(saved, strict=False)
    torch.testing.assert_close(target.photon_number_mean_var(), source.photon_number_mean_var())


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
