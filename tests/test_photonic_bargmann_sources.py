"""Finite Gaussian superpositions and the boundary of termwise state conversion."""

import pytest
import torch

import deepquantum.photonic as dqp


@pytest.fixture(autouse=True)
def double_precision():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def _cat_fock(r, theta, p, cutoff):
    n = torch.arange(cutoff)
    phase = torch.exp(1j * torch.pi * p)
    amplitude = r * torch.exp(1j * theta)
    coeff = torch.exp(-0.5 * (r.square() + torch.lgamma(n.double() + 1)))
    norm = (2 * (1 + phase.real * (-2 * r.square()).exp())).sqrt()
    return coeff * amplitude**n * (1 + phase * (-1) ** n) / norm


@pytest.mark.parametrize('p', [0.0, 1.0, 0.37])
def test_complex_gaussian_coherences_and_gradients(p, monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', 1.3)
    monkeypatch.setattr(dqp, 'kappa', 0.8)
    r, angle, phase = (torch.tensor(x, requires_grad=True) for x in (0.87, -0.54, p))
    state = dqp.CatState(r, angle, phase, cutoff=14)
    kernel = state.to_bargmann()
    assert kernel.den_mat and kernel.polyexp.nlin == 4
    torch.testing.assert_close(kernel.norm(), torch.ones(1))
    expected = _cat_fock(r, angle, phase, 14)
    density = torch.outer(expected, expected.conj())
    torch.testing.assert_close(kernel.to_fock()[0], density, atol=1e-12, rtol=1e-10)
    bos = kernel.to_bosonic()
    torch.testing.assert_close(bos.mean, state.mean)
    torch.testing.assert_close(bos.weight, state.weight)
    actual = bos.to_bargmann().to_fock()[0]
    torch.testing.assert_close(actual, density)
    variables = (r, angle, phase)

    def gradient(rho):
        return torch.autograd.grad(rho[0, 2].imag + rho[1, 3].real + rho[0, 1].imag, variables)

    torch.testing.assert_close(gradient(actual), gradient(density), atol=1e-11, rtol=1e-10)


def test_batched_gaussians_and_weighted_roundtrip():
    prepare = dqp.QumodeCircuit(2, 'vac', backend='bargmann')
    prepare.s2([0, 1], encode=True)
    prepare.bs([0, 1], [0.37, 0.4])
    prepare.d(1, 0.4, -0.6)
    state = prepare.double()(torch.tensor([[0.2, 0.6], [0.41, 0.25]]))
    bosonic = state.to_bosonic()
    assert bosonic.cov.shape == (2, 1, 4, 4)
    torch.testing.assert_close(bosonic.to_bargmann().to_fock(4), state.to_dm().to_fock(4))
    weighted = dqp.BosonicState([bosonic.cov, bosonic.mean, torch.tensor([[0.2], [0.6]])])
    native = weighted.to_bargmann()
    torch.testing.assert_close(native.norm(), torch.tensor([0.2, 0.6]))
    torch.testing.assert_close(native.to_bosonic().weight.real, weighted.weight)


def test_conversion_preserves_the_truncated_gkp_expansion():
    source = dqp.GKPState(1.07, 0.63, amp_cutoff=0.025, epsilon=0.3)
    kernel = source.to_bargmann()
    assert kernel.polyexp.nlin == source.weight.shape[1]
    torch.testing.assert_close(kernel.norm(), torch.ones(1))
    restored = kernel.to_bosonic()
    torch.testing.assert_close(restored.cov, source.cov.expand_as(restored.cov))
    torch.testing.assert_close(restored.mean, source.mean)
    torch.testing.assert_close(restored.weight, source.weight)
    torch.testing.assert_close(restored.to_bargmann().to_fock(15), kernel.to_fock(15), atol=1e-12, rtol=1e-10)


def test_bosonic_conversion_rejects_polynomials_and_complex_covariances():
    with pytest.raises(ValueError, match='auxiliary derivatives'):
        dqp.BargmannState([1]).to_bosonic()
    # Cross terms between differently squeezed kets have complex covariances.
    mat_a = torch.tensor([[[[0.0]], [[0.4j]]]])
    state = dqp.BargmannState(dqp.BargmannPolyExp(mat_a, mat_a.new_zeros(1, 2, 1), mat_a.new_ones(1, 2)))
    with pytest.raises(ValueError, match='real positive-definite'):
        state.to_bosonic()
