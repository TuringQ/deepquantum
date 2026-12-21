"""QEC state adapters must keep native modules unchanged."""

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec import GKPResource, QECBargmannState, QECBosonicState, gkp_quality
from deepquantum.photonic.qec._state import as_qec


@pytest.mark.parametrize('native', [dqp.BargmannState, dqp.BosonicState])
def test_qec_state_view_shares_only_buffers(native):
    source = native('vac', cutoff=9)
    view = as_qec(source)
    assert isinstance(view, native) and as_qec(view) is view
    assert view is not source and view.cutoff == 9
    assert all(x is y for x, y in zip(source.buffers(), view.buffers(), strict=True))
    view._max_memory = 2048
    assert not hasattr(source, '_max_memory')
    result = view.tensor_product(source)
    assert result._max_memory == 2048
    assert not hasattr(source.tensor_product(source), '_max_memory')


@pytest.mark.parametrize('density', [False, True])
@pytest.mark.parametrize('cutoff', [2, 4, 7])
def test_fock_readout_slices_and_pads_without_recurrence(monkeypatch, density, cutoff):
    def forbidden(*args, **kwargs):
        pytest.fail('Unchanged Fock inputs should not use a Taylor recurrence')

    data = torch.randn(2, *((4, 4) if density else (4,)), dtype=torch.cdouble, requires_grad=True)
    state = QECBargmannState(data, nmode=1, den_mat=density)
    monkeypatch.setattr(dqp.BargmannPolyExp, 'to_fock', forbidden)
    result = state.to_fock(cutoff)
    expected = data.new_zeros((2,) + (cutoff,) * (1 + density))
    extent = (slice(None),) + (slice(min(4, cutoff)),) * (1 + density)
    expected[extent] = data[extent]
    torch.testing.assert_close(result, expected)
    (gradient,) = torch.autograd.grad(result.real.sum(), data)
    mask = torch.zeros_like(data)
    mask[extent] = 1
    torch.testing.assert_close(gradient, mask)


@pytest.mark.parametrize('backend', ['bargmann', 'bosonic'])
def test_qec_state_checkpoint_retains_qunaught_calibration(backend):
    source = GKPResource('qunaught', squeezing_db=10, backend=backend).state
    if backend == 'bargmann':
        kernel = dqp.BargmannPolyExp(*(value.clone() for value in source.buffers()))
        target = QECBargmannState(kernel)
    else:
        target = QECBosonicState([value.clone() for value in source.buffers()])
    source._max_memory = 1 << 20
    target._max_memory = 2 << 20
    target.load_state_dict(source.state_dict())
    assert target._max_memory == source._max_memory
    torch.testing.assert_close(gkp_quality(target), gkp_quality(source))
    target._max_memory = 1 << 19
    target.load_state_dict(source.state_dict())
    assert target._max_memory == 1 << 19


def test_qec_native_fock_fallback_after_inference():
    def amplitudes(alpha):
        a = torch.zeros(1, 1, 1, 1, dtype=torch.cdouble)
        b = alpha.to(a.dtype).reshape(1, 1, 1)
        c = (-alpha.square() / 2).exp().to(a.dtype).reshape(1, 1)
        return QECBargmannState(dqp.BargmannPolyExp(a, b, c)).to_fock(13)

    alpha = torch.tensor(0.3, dtype=torch.double, requires_grad=True)
    with torch.inference_mode():
        amplitudes(alpha)
    result = amplitudes(alpha)
    (gradient,) = torch.autograd.grad(result[0, 1].real, alpha)
    torch.testing.assert_close(gradient, (1 - alpha.square()) * (-alpha.square() / 2).exp())


def test_fock_padding_checks_work_before_allocation(monkeypatch):
    from deepquantum.photonic import bargmann

    state = QECBargmannState([1], den_mat=True)
    monkeypatch.setattr(bargmann, '_max_work_bytes', 4096)
    with pytest.raises(MemoryError):
        state.to_fock(64)


@pytest.mark.parametrize('reverse', [False, True])
def test_bosonic_tensor_product_validates_and_retains_units(monkeypatch, reverse):
    from deepquantum.photonic.qec import bosonic_to_bargmann

    grid = GKPResource('qunaught', squeezing_db=4, backend='bosonic').state
    vacuum = QECBosonicState('vac').double()
    left, right = (vacuum, grid) if reverse else (grid, vacuum)
    joint = left.tensor_product(right)
    monkeypatch.setattr(dqp, 'hbar', dqp.hbar * 2)
    with pytest.raises(ValueError, match='units'):
        bosonic_to_bargmann(joint)
    with pytest.raises(ValueError, match='units'):
        QECBosonicState('vac').double().tensor_product(grid)
