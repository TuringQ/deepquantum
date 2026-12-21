"""Bell diagnostics compared to independent, full density-kernel contractions."""

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec import GKPProduct, gkp_bell

_DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


def _generic(state):
    # A plain kernel deliberately drops the preparation marker and workspace limit.
    ref = dqp.BargmannState(state.polyexp)
    return ref.norm(), *ref.photon_number_mean_var()


def _direct(state):
    return state.norm(), *state.photon_number_mean_var()


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('method', ['qunaught_bs', 'controlled'])
def test_bell_readout_and_gradients(device, method):
    levels = torch.tensor([8.2, 10.1], dtype=torch.double, device=device, requires_grad=True)
    state = gkp_bell(tuple(levels), method=method)
    # Perturb the superposition, including its phases. Cached input
    # moments or a hardcoded unit norm would give the wrong result.
    z = torch.linspace(-0.2, 0.4, state.polyexp.nlin, dtype=levels.dtype, device=device)
    state.coeff_c = state.coeff_c * (1 + torch.complex(z, z.square()))
    expected = _generic(state)
    actual = _direct(state)
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=0)

    def score(values):
        weight, mean, var = values
        return weight.sum() + mean[0, 0] - 0.4 * mean[0, 1] + 0.3 * var[0, 0] + var[0, 1]

    grad = torch.autograd.grad(score(actual), levels, retain_graph=True)[0]
    reference = torch.autograd.grad(score(expected), levels)[0]
    torch.testing.assert_close(grad, reference, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('method', ['qunaught_bs', 'controlled'])
def test_truncated_bell_readout(device, method):
    with pytest.warns(RuntimeWarning, match='Bell comb truncated'):
        state = gkp_bell(torch.tensor(15.0, device=device), method=method)
    torch.testing.assert_close(_direct(state), _generic(state), atol=1e-8, rtol=0)


def test_chunked_bell_readout():
    state = gkp_bell((8, 10), method='controlled', max_memory='128KiB')
    with pytest.raises(MemoryError):
        state.to_dm()
    reference = _generic(state)
    torch.testing.assert_close(_direct(state), reference, atol=1e-9, rtol=0)
    for wires in ([1], [1, 0]):
        selected = state.photon_number_mean_var(wires)
        torch.testing.assert_close(selected, tuple(value[:, wires] for value in reference[1:]), atol=1e-9, rtol=0)


def test_modified_bell_widths_use_the_full_kernel():
    state = gkp_bell(8)
    state.mat_a = state.mat_a.clone()
    # Break the common-width precondition after preparation.
    state.mat_a[0, state.polyexp.nlin // 2, 0, 0] *= 0.8
    torch.testing.assert_close(_direct(state), _generic(state), atol=1e-9, rtol=0)


@pytest.mark.parametrize('leaf', [True, False])
def test_independently_trainable_bell_widths(leaf):
    state = gkp_bell(8)
    # The widths agree in value but have independent derivatives.
    delta = torch.zeros_like(state.mat_a, requires_grad=True)
    state.mat_a = state.mat_a.detach().clone().requires_grad_() if leaf else state.mat_a + delta
    ref = dqp.BargmannState(state.polyexp)
    grad = torch.autograd.grad(state.norm().sum(), state.mat_a)[0]
    expected = torch.autograd.grad(ref.norm().sum(), state.mat_a)[0]
    torch.testing.assert_close(grad, expected)


def test_zero_weight_bell_readout():
    state = gkp_bell(8)
    state.coeff_c.zero_()
    torch.testing.assert_close(state.norm(), state.coeff_c.real.new_zeros(1))
    with pytest.raises(ValueError, match='positive'):
        state.photon_number_mean_var()


@pytest.mark.parametrize('device', _DEVICES)
def test_equal_squeezing_independent_bell_curvature(device):
    # At balance, a zero off-diagonal element of I-AA† still has a nonzero tangent.
    x = torch.zeros((), dtype=torch.double, device=device, requires_grad=True)

    def read(offset, factorized=False):
        pair = gkp_bell((8 + offset, 8 - offset), factorized=factorized)
        product = GKPProduct(pair)
        return torch.stack(
            (
                product.norm().sum(),
                product.photon_number_mean_var()[0].sum(),
                product.characteristic([0.2, 0.1, 0.25, 0.13]).real.sum(),
            )
        )

    def curvature(values):
        def grad(v):
            return torch.autograd.grad(v, x, create_graph=True, retain_graph=True)[0]

        return torch.stack([grad(grad(v)) for v in values])

    expected = curvature(read(x, True))
    torch.testing.assert_close(curvature(read(x)), expected, atol=1e-9, rtol=1e-9)
    h = 0.002
    with torch.no_grad():
        a, b, c, d, e = (read(x + i * h) for i in range(-2, 3))
    torch.testing.assert_close((-a + 16 * b - 30 * c + 16 * d - e) / (12 * h * h), expected, atol=2e-7, rtol=0)
