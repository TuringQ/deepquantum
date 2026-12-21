"""Tests for the Gaussian-sum and Bargmann resource conversions."""

import math

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec import GKPResource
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


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_bridge_at_strong_squeezing_and_tight_threshold(device):
    db = torch.tensor(14.0, dtype=torch.double, device=device, requires_grad=True)
    source = GKPResource('+i', backend='bosonic', squeezing_db=db, amp_cutoff=1e-6)
    dm = source.to_dm()
    expected, actual = source.quality(), dqp.qec.gkp_quality(dm)
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=0)
    local = dqp.qec.GKPProduct(dm).characteristic([2 * math.sqrt(math.pi), 0])
    torch.testing.assert_close(local, expected['stabilizers'][:, 0], atol=1e-10, rtol=0)
    for field in ('stabilizers', 'photon_var'):
        grad = torch.autograd.grad(actual[field].real.sum(), db, retain_graph=True)[0]
        reference = torch.autograd.grad(expected[field].real.sum(), db, retain_graph=True)[0]
        torch.testing.assert_close(grad, reference, atol=1e-9, rtol=0)
    outside = GKPResource('0', backend='bosonic', squeezing_db=db + 2)
    with pytest.raises(ValueError, match='out of range'):
        outside.to_dm()
    assert not outside.conversions
    assert torch.isfinite(outside.quality()['photon_mean']).all()


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_bridge_reserves_range_for_variance_gradient(device):
    # The trace fits, but derivatives of fourth-order moments with respect to c overflow.
    db = torch.tensor(15.0, dtype=torch.double, device=device, requires_grad=True)
    source = GKPResource('qunaught', backend='bosonic', squeezing_db=db, amp_cutoff=1e-5)
    with pytest.raises(ValueError, match='out of range'):
        source.to_dm()
    assert not source.conversions
    ref = source.quality()
    assert torch.isfinite(torch.autograd.grad(ref['photon_var'].sum(), db)[0])
    with torch.no_grad():
        torch.testing.assert_close(dqp.qec.gkp_quality(source.to_dm()), ref, atol=1e-9, rtol=0)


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
