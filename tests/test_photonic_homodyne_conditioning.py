"""Calibrated continuous records on native kernels, including photon-counted inputs."""

import math

import pytest
import torch

import deepquantum.photonic as dqp


@pytest.fixture(autouse=True)
def double_precision():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def _normal(x, variance):
    return torch.exp(-0.5 * x.square() / variance) / (2 * math.pi * variance) ** 0.5


@pytest.mark.parametrize(
    'device',
    ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))],
)
@pytest.mark.parametrize('noisy', [False, True])
def test_heralded_photon_then_homodyne(noisy, device, monkeypatch):
    """Project a split single photon. The off-diagonal entry tests LO phase and signed gain."""
    monkeypatch.setattr(dqp, 'hbar', 1.3)
    monkeypatch.setattr(dqp, 'kappa', 0.8)
    v = dqp.hbar / (4 * dqp.kappa**2)
    r, theta, phi, y = (torch.tensor(x, device=device, requires_grad=True) for x in (0.54, 0.63, 0.28, -0.2))
    eta, gain, bias, noise = (0.63, -1.25, 0.3, 0.14) if noisy else (1.0, 1.0, 0.0, 0.0)
    cir = dqp.QumodeCircuit(3, 'vac', backend='bargmann', cutoff=2)
    cir.s2([0, 1], r)
    cir.bs([1, 2], [theta, theta.new_tensor(0.4)])
    cir.double().to(device)()
    herald, p, info = cir.post_select(0, 1, keep=[2, 1], return_info=True)
    assert info['remaining_wires'] == (2, 1)
    assert herald.device == r.device and herald.dtype == torch.complex128
    q = r.tanh().square()
    torch.testing.assert_close(p, ((1 - q) * q).reshape(1))

    def observe(initial, normalize):
        step = dqp.QumodeCircuit(2, initial)
        step.homodyne(1, phi)
        model = dqp.HardwareModel().homodyne().efficiency(eta)
        model.homodyne().readout(gain, bias, noise)
        step.set_hardware_model(model)
        step.double().to(device)()
        return step.post_select_homodyne(samples=y, normalize=normalize, return_info=True)

    state, density, meta = observe(herald, True)
    assert state.den_mat == noisy
    assert meta['remaining_wires'] == (0,)
    var = gain**2 * v + noise
    x = (y - bias) / var**0.5
    u = gain * (eta * v / var) ** 0.5 * torch.exp(-1j * phi)
    a, b = theta.cos(), theta.sin() * torch.exp(theta.new_tensor(0.4) * 1j)
    offdiag = a * x * u * b.conj()
    diagonal = a.square() * (1 + u.abs().square() * (x.square() - 1))
    rho = torch.stack([diagonal, offdiag, offdiag.conj(), b.abs().square()]).reshape(1, 2, 2)
    mass = rho[0].trace().real
    expected = _normal(y - bias, var) * mass
    actual = state.to_dm().to_fock(2)
    torch.testing.assert_close(density, expected.reshape(1), rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(actual, rho / mass, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(state.norm(), torch.ones_like(p))
    weighted, _ = cir.post_select(0, 1, keep=[2, 1], normalize=False)
    joint, value, meta = observe(weighted, False)
    torch.testing.assert_close(meta['input_weight'], p)
    torch.testing.assert_close(meta['conditional_density'], density)
    torch.testing.assert_close(value, p * density)
    torch.testing.assert_close(joint.norm(), value)
    torch.testing.assert_close(joint.to_dm().to_fock(2), actual * value)
    variables = (r, theta, phi, y)
    grad = torch.autograd.grad(value.sum() + actual[0, 0, 1].imag, variables)
    ref = torch.autograd.grad((1 - q) * q * expected + (offdiag / mass).imag, variables)
    torch.testing.assert_close(grad, ref, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize('backend', ['gaussian', 'bargmann'])
@pytest.mark.parametrize('submodes', [False, True])
def test_batched_conditioning_matches_gaussian_regression(backend, submodes):
    data = torch.tensor([[0.3, -0.2], [0.5, 0.1]], requires_grad=True)
    gain, noise, eta = (torch.tensor(x, requires_grad=True) for x in (-1.4, 0.23, 0.7))
    cir = dqp.QumodeCircuit(4, 'vac', backend=backend)
    cir.s2([0, 1], encode=True)
    cir.bs([1, 2], [0.5, 0.8])
    cir.d(0, 0.5, 0.2)
    cir.d(3, 0.3, 0.5)
    cir.homodyne(2, 0.2)
    cir.homodyne(0, 0.1)
    model = dqp.HardwareModel().homodyne(0).efficiency(eta)
    model.homodyne(2).readout(gain, 0.5, noise)
    model.homodyne(0).phi.gaussian(mu=0.2, sigma=0.0)
    if submodes:
        model.input().submodes([1.0, 1j])
        model.s2().submodes([1.0, 0.3j])
    cir.set_hardware_model(model)
    out = cir.double()(data)
    lo = torch.tensor([[0.7, 0.4j], [0.3j, 0.8]]) if submodes else None
    records = torch.tensor([[0.2, -0.8], [0.3, 0.1]])
    selected, density, info = cir.post_select_homodyne(samples=records, lo=lo, keep=[3, 1], return_info=True)
    assert info['remaining_wires'] == (3, 1)
    assert cir.state is out
    d = 2 if submodes else 1
    if submodes:
        out = out.to_joint()
    cov, mean = out if backend == 'gaussian' else out.quadrature_moments()
    rows = torch.zeros(2, 4 * d, dtype=torch.cdouble)
    rows[0, 2 * d : 3 * d], rows[1, :d] = lo.conj() if submodes else torch.ones(2, 1)
    rows = torch.nn.functional.normalize(rows, dim=-1) * torch.exp(-1j * torch.tensor([0.2, 0.3]))[:, None]
    rows = torch.cat([rows.real, -rows.imag], -1) * torch.stack([gain, eta.sqrt()])[:, None]
    keep = [port * d + k for port in (3, 1, 7, 5) for k in range(d)]
    var = rows @ cov @ rows.T + torch.stack([noise, 1 - eta]).diag()
    center = rows @ mean + torch.tensor([[0.5], [0.0]])
    cross = cov[:, keep] @ rows.T
    reg = torch.linalg.solve(var, cross.mT).mT
    expected_cov = cov[:, keep][:, :, keep] - reg @ cross.mT
    expected_mean = mean[:, keep] + reg @ (records[..., None] - center)
    expected = torch.distributions.MultivariateNormal(center[..., 0], var).log_prob(records).exp()
    torch.testing.assert_close(cir.homodyne_moments(lo=lo), (var, center))
    torch.testing.assert_close(density, expected)
    conditional = selected.quadrature_moments()
    torch.testing.assert_close(conditional, (expected_cov, expected_mean))
    variables = (data, gain, noise, eta)
    actual = torch.autograd.grad(density.sum() + sum(x.sum() for x in conditional), variables, retain_graph=True)
    ref = torch.autograd.grad(expected.sum() + expected_cov.sum() + expected_mean.sum(), variables)
    torch.testing.assert_close(actual, ref, rtol=1e-8, atol=1e-10)


def test_threshold_then_terminal_record_and_ordered_marginal():
    cir = dqp.QumodeCircuit(3, 'vac', backend='bargmann')
    cir.s2([0, 1], 0.45)
    cir.d(2, 0.7, 0.0)
    cir.double()()
    selected, prob = cir.post_select(0, 1, detector='threshold')
    next_cir = dqp.QumodeCircuit(2, selected)
    next_cir()
    y = torch.tensor(-0.3)
    conditional, density = next_cir.post_select_homodyne(0, y)
    q = torch.tensor(0.45).tanh() ** 2
    expected = (_normal(y, (1 + q) / (1 - q)) - (1 - q) * _normal(y, 1.0)) / q
    torch.testing.assert_close(prob, q[None])
    torch.testing.assert_close(density, expected[None])
    torch.testing.assert_close(conditional.quadrature_mean(0), torch.full((1, 1, 1), 1.4))
    nothing, both = next_cir.post_select_homodyne([1, 0], [0.4, y])
    assert nothing is None
    torch.testing.assert_close(both, density * _normal(torch.tensor(-1.0), 1.0))
    vacuum, _ = cir.post_select_homodyne(2, 0.4, keep=0)
    assert vacuum.nmode == 1 and vacuum.den_mat
    torch.testing.assert_close(vacuum.norm(), torch.ones(1))


def test_record_validation_and_zero_density():
    cir = dqp.QumodeCircuit(2, [1, 0], backend='bargmann')
    cir.double()()
    with pytest.raises(ValueError, match='zero-density'):
        cir.post_select_homodyne(0, 0.0)
    state, density = cir.post_select_homodyne(0, 0.0, normalize=False)
    torch.testing.assert_close(density, torch.zeros(1))
    torch.testing.assert_close(state.norm(), density)
    for samples in (None, 0.4j, [0.1, 0.2], float('nan')):
        with pytest.raises(ValueError, match='samples'):
            cir.post_select_homodyne(0, samples)
    with pytest.raises(ValueError, match='unmeasured'):
        cir.post_select_homodyne(0, 0.3, keep=0)
    with pytest.raises(ValueError, match='orthogonal'):
        cir.post_select_homodyne(0, 0.3, lo=[1])
