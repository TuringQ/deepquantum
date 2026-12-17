"""Tests for the Gaussian-sum and Bargmann resource conversions."""

import math

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec.bridge import bargmann_to_bosonic, bosonic_to_bargmann


@pytest.mark.parametrize('hbar,kappa', [(1.0, 2**-0.5), (2.0, 0.5)])
@pytest.mark.parametrize(
    'device',
    ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA'))],
)
def test_batched_multimode_gaussian_bridge(monkeypatch, hbar, kappa, device):
    monkeypatch.setattr(dqp, 'hbar', hbar)
    monkeypatch.setattr(dqp, 'kappa', kappa)
    base = torch.arange(8, dtype=torch.double, device=device).reshape(2, 4, 1) / 10
    cov = torch.eye(4, dtype=base.dtype, device=device) * hbar / (4 * kappa**2) + base @ base.mT
    weight = base.new_tensor([[1.0], [0.3]])
    state = dqp.BosonicState([cov[:, None], base[:, None], weight], cutoff=3)
    converted = bosonic_to_bargmann(state)
    reference = dqp.BargmannState([cov, base], den_mat=True, cutoff=3)
    assert converted.den_mat and converted.nmode == 2 and converted.cutoff == 3
    torch.testing.assert_close(converted.to_fock(), reference.to_fock() * weight.reshape(2, 1, 1, 1, 1))
    back = bargmann_to_bosonic(converted)
    torch.testing.assert_close(back.cov, cov[:, None])
    torch.testing.assert_close(back.mean, base[:, None] + 0j)
    torch.testing.assert_close(back.weight, weight + 0j)


@pytest.mark.parametrize('db', [8, 10, 12, 15])
def test_gkp_shared_covariance_bridge(db):
    epsilon = math.atanh(10 ** (-db / 10))
    state = dqp.GKPState(theta=0.7, phi=-0.4, amp_cutoff=1e-8, epsilon=epsilon).to(torch.double)
    converted = bosonic_to_bargmann(state)
    assert converted.polyexp.nlin == state.weight.shape[1]
    cov, mean = converted.quadrature_moments()
    weights = state.weight[..., None, None] / state.weight.sum(1)[:, None, None, None]
    expected = (weights * state.mean).sum(1)
    centered = state.mean - expected[:, None]
    torch.testing.assert_close(mean, expected.real)
    torch.testing.assert_close(cov, (weights * (state.cov + centered @ centered.mT)).sum(1).real)
    back = bargmann_to_bosonic(converted)
    torch.testing.assert_close(back.cov, state.cov.expand_as(back.cov))
    torch.testing.assert_close(back.mean, state.mean)
    torch.testing.assert_close(back.weight, state.weight)


def test_coherent_cross_terms_and_fock_overlap():
    alpha = torch.tensor([0.4 + 0.5j, -0.6 + 0.2j], dtype=torch.cdouble)
    coeff = torch.tensor([1, 0.3 + 0.7j], dtype=torch.cdouble) * torch.exp(-alpha.abs().square() / 2)
    ket = dqp.BargmannState(dqp.BargmannPolyExp(alpha.new_zeros(1, 2, 1, 1), alpha[None, :, None], coeff[None]))
    bosonic = bargmann_to_bosonic(ket)
    expected_weight = coeff[:, None] * coeff.conj() * (alpha[:, None] * alpha.conj()).exp()
    torch.testing.assert_close(bosonic.weight, expected_weight.reshape(1, 4))
    assert bosonic.mean.imag.abs().max() > 0
    density = bosonic_to_bargmann(bosonic)
    assert density.den_mat and not ket.den_mat
    n = torch.arange(16, dtype=torch.double)
    psi = (coeff[:, None] * alpha[:, None].pow(n)).sum(0) / ((n + 1).lgamma() / 2).exp()
    rho = density.to_fock(16)[0]
    torch.testing.assert_close(rho, torch.outer(psi, psi.conj()))
    torch.testing.assert_close(psi.conj() @ rho @ psi, torch.vdot(psi, psi).square())


def test_bridge_gradients():
    def convert(x):
        cov = torch.eye(2, dtype=x.dtype) * (1 + x.square())
        mean = torch.stack([x + 0.3j, 0.4j * x]).reshape(2, 1)
        state = dqp.BosonicState([cov, mean, (1 + 1j * x).reshape(1)])
        kernel = bosonic_to_bargmann(state)
        back = bargmann_to_bosonic(kernel)
        return kernel.mat_a, kernel.vec_b, kernel.coeff_c, back.cov, back.mean, back.weight

    assert torch.autograd.gradcheck(convert, torch.tensor(0.27, dtype=torch.double, requires_grad=True))


def test_unsupported_gaussian_expansions_are_not_silently_modified():
    with pytest.raises(ValueError, match='Auxiliary derivatives'):
        bargmann_to_bosonic(dqp.BargmannState([1]))
    # An asymmetric ket/bra squeezing term has a complex covariance.
    mat = torch.tensor([[[[0.2, 0.0], [0.0, 0.0]]]], dtype=torch.cdouble)
    kernel = dqp.BargmannPolyExp(mat, mat.new_zeros(1, 1, 2), mat.new_ones(1, 1))
    state = dqp.BargmannState(kernel, den_mat=True)
    with pytest.raises(ValueError, match='complex covariance'):
        bargmann_to_bosonic(state)
    torch.testing.assert_close(state.mat_a, mat)
    with pytest.raises(ValueError, match='positive definite'):
        bosonic_to_bargmann(dqp.BosonicState([-torch.eye(2), torch.zeros(2, 1), [1.0]]))
    with pytest.raises(ValueError, match='out of range'):
        bosonic_to_bargmann(dqp.BosonicState([torch.eye(2), torch.full((2, 1), 100.0), [1.0]]))
