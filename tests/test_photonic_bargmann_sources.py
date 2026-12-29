"""Finite Gaussian superpositions and the boundary of termwise state conversion."""

import math

import pytest
import torch

import deepquantum.photonic as dqp

DEVICES = [
    'cpu',
    pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')),
    pytest.param('mps', marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason='MPS unavailable')),
]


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


def test_bosonic_covariance_precision_and_validation():
    mean = torch.tensor([[0.2], [0.4]], dtype=torch.float32)
    weight = torch.tensor([0.8], dtype=torch.float32)
    real = torch.tensor([[1.6, 0.2], [0.2, 1.2]])
    kernel = dqp.BosonicState([real.cdouble(), mean, weight]).to_bargmann()
    assert kernel.dtype == torch.cdouble
    torch.testing.assert_close(kernel.to_bosonic().cov[0, 0], real, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(kernel.norm(), weight.double())
    for invalid in (real + 0.1j, real.tril(), -real, real * torch.inf):
        with pytest.raises(ValueError, match='real positive-definite'):
            dqp.BosonicState([invalid, mean, weight]).to_bargmann()


def test_conversion_preserves_the_truncated_gkp_expansion():
    source = dqp.GKPStateBosonic(1.07, 0.63, amp_cutoff=0.025, epsilon=0.3)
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


@pytest.mark.parametrize('den_mat', [False, True])
@pytest.mark.parametrize('p', [0, 1, 0.37])
def test_native_cat_and_repeated_backward(den_mat, p):
    r = torch.nn.Parameter(torch.tensor(0.72))
    angle = torch.tensor(-0.63, requires_grad=True)
    cir = dqp.QumodeCircuit(1, 'vac', backend='bargmann', den_mat=den_mat, cutoff=1)
    cir.cat(0, r, angle, p)
    assert next(cir.parameters()) is r
    for _ in range(2):
        state = cir()
        assert state.polyexp.nlin == (4 if den_mat else 2)
        expected = _cat_fock(r, angle, torch.tensor(p), 12)
        expected_dm = torch.outer(expected, expected.conj())
        actual = state.to_dm().to_fock(12)[0]
        torch.testing.assert_close(actual, expected_dm, atol=1e-13, rtol=1e-10)
        torch.testing.assert_close(state.norm(), torch.ones(1))
        torch.testing.assert_close(
            torch.autograd.grad(actual[1, 3].imag + actual[0, 2].real, (r, angle)),
            torch.autograd.grad(expected_dm[1, 3].imag + expected_dm[0, 2].real, (r, angle)),
        )
    cir.cat(0, 0.0, 0.0, p=1)
    with pytest.raises(ValueError, match='odd cat'):
        cir()


def _comb_fock(theta, phi, epsilon, radius, cutoff=128):
    """Number filter applied directly to Hermite values on the ideal square-lattice comb."""
    k = torch.arange(-radius, radius + 1)
    q = k.double() * math.sqrt(torch.pi)
    zero = (theta / 2).cos().to(torch.cdouble)
    one = (theta / 2).sin() * torch.exp(-1j * phi)
    logical = torch.where(k % 2 == 0, zero, one)
    hermite = [(-q.square() / 2).exp()]
    hermite.append(math.sqrt(2) * q * hermite[0])
    for n in range(2, cutoff):
        hermite.append(math.sqrt(2 / n) * q * hermite[-1] - math.sqrt((n - 1) / n) * hermite[-2])
    coeff = torch.stack(hermite).to(logical) @ logical
    damped = coeff * torch.exp(-epsilon * torch.arange(cutoff))
    return damped / damped.norm()


@pytest.mark.parametrize('den_mat', [False, True])
def test_native_damped_gkp_converges_to_fock_comb(den_mat):
    theta, phi, eps = (torch.tensor(v, requires_grad=True) for v in (1.07, 0.63, 0.3))
    oracle = _comb_fock(theta, phi, eps, 14)
    exact = torch.outer(oracle[:22], oracle[:22].conj())
    errors = []
    for threshold, radius in [(0.1, 2), (0.001, 3), (1e-6, 5)]:
        cir = dqp.QumodeCircuit(1, 'vac', backend='bargmann', den_mat=den_mat, cutoff=1)
        cir.gkp(0, theta, phi, env_cutoff=threshold, epsilon=eps)
        state = cir()
        assert state.polyexp.nlin == (2 * radius + 1) ** (2 if den_mat else 1)
        torch.testing.assert_close(state.norm(), torch.ones(1))
        rho = state.to_dm().to_fock(22)[0]
        reference = _comb_fock(theta, phi, eps, radius)[:22]
        torch.testing.assert_close(rho, torch.outer(reference, reference.conj()), atol=1e-12, rtol=1e-10)
        errors.append((rho - exact).abs().max())
    assert errors[0] > errors[1] > errors[2] and errors[2] < 1e-10
    variables = (theta, phi, eps)
    torch.testing.assert_close(
        torch.autograd.grad(rho[0, 2].imag + rho[2, 2].real, variables),
        torch.autograd.grad(exact[0, 2].imag + exact[2, 2].real, variables),
        atol=1e-9,
        rtol=1e-8,
    )


def _comb_density(x, theta, phi, epsilon, radius):
    """Coherent sum of normalized real-space peak wavefunctions, including their overlap."""
    k = torch.arange(-radius, radius + 1)
    v = dqp.hbar / (4 * dqp.kappa**2)
    variance = v * epsilon.tanh()
    centers = math.sqrt(2 * torch.pi * v) * k / epsilon.cosh()
    logical = torch.where(k % 2 == 0, (theta / 2).cos() + 0j, (theta / 2).sin() * torch.exp(-1j * phi))
    weights = logical * torch.exp(-0.5 * torch.pi * k.square() * epsilon.tanh())
    gram = torch.exp(-(centers[:, None] - centers).square() / (8 * variance))
    norm = torch.vdot(weights, gram.to(weights) @ weights).real
    wave = (weights * torch.exp(-(x - centers).square() / (4 * variance))).sum()
    return wave.abs().square() / ((2 * torch.pi * variance).sqrt() * norm)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('den_mat', [False, True])
def test_outer_gkp_peaks_are_finite(dtype, den_mat):
    cir = dqp.QumodeCircuit(1, 'vac', backend='bargmann', den_mat=den_mat)
    theta, phi, eps = (torch.tensor(v) for v in (1.07, 0.63, 0.05))
    cir.gkp(0, theta, phi)
    cir.to(dtype)()
    for k in [0, 1, 4, 5, 8, 10]:
        x = math.sqrt(2 * torch.pi) * k / eps.cosh()
        _, density = cir.post_select_homodyne(0, x)
        expected = _comb_density(x, theta, phi, eps, 10)
        torch.testing.assert_close(density[0].double(), expected, rtol=2e-4 if dtype == torch.float else 1e-10, atol=0)


def test_mixed_sources_keep_coherences_and_weight_across_conditioning():
    theta, phi, eps = (torch.tensor(v) for v in (1.07, 0.63, 0.3))
    theta_bs = torch.tensor(0.34, requires_grad=True)
    prepare = dqp.QumodeCircuit(2, 'vac', backend='bargmann', cutoff=2)
    prepare.cat(0, 0.63, 0.0, p=1)
    prepare.gkp(1, theta, phi, env_cutoff=0.001, epsilon=eps)
    prepare.bs([0, 1], [theta_bs, 0.0])
    state = prepare()
    assert state.polyexp.nlin == 14
    conditional, p = prepare.post_select(0, 1)
    torch.testing.assert_close(conditional.norm(), torch.ones(1))
    torch.testing.assert_close(conditional.to_fock(8) * p.sqrt(), state.to_fock(8)[:, 1, :])
    counted, _ = prepare.post_select(0, 1, normalize=False)
    reader = dqp.QumodeCircuit(1, counted)
    reader()
    _, joint = reader.post_select_homodyne(0, 0.22, phi=0.37)
    marginal = conditional.marginal(0, phi=0.37, xrange=[0, 0.44], npoints=3, plot=False)[:, 1]
    torch.testing.assert_close(joint, p * marginal)
    torch.testing.assert_close(
        torch.autograd.grad(joint, theta_bs, retain_graph=True),
        torch.autograd.grad(p * marginal, theta_bs, retain_graph=True),
    )
    y1, y2 = torch.tensor([0.9, -0.37])
    weighted, d1 = prepare.post_select_homodyne(0, y1, normalize=False)
    second = dqp.QumodeCircuit(1, weighted)
    second()
    _, joint, info = second.post_select_homodyne(0, y2, return_info=True)
    torch.testing.assert_close(info['input_weight'], d1)
    x = theta_bs.cos() * y1 + theta_bs.sin() * y2
    y = -theta_bs.sin() * y1 + theta_bs.cos() * y2
    wave = torch.exp(-((x - 1.26) ** 2) / 4) - torch.exp(-((x + 1.26) ** 2) / 4)
    cat = wave.square() / (math.sqrt(2 * torch.pi) * 2 * (1 - math.exp(-2 * 0.63**2)))
    expected = cat * _comb_density(y, theta, phi, eps, 3)
    torch.testing.assert_close(joint[0], expected, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(joint, theta_bs), torch.autograd.grad(expected, theta_bs))


def test_invalid_grid_input_keeps_the_previous_source():
    cir = dqp.QumodeCircuit(1, 'vac', backend='bargmann')
    cir.cat(0, 0.72, 0.35)
    before = cir()
    invalid = torch.tensor(-0.1, requires_grad=True)
    for threshold, epsilon in [(0, 0.1), (1, 0.1), (0.1, 0), (0.001, 1e-6), (0.1, invalid)]:
        with pytest.raises(ValueError, match='epsilon|env_cutoff'):
            cir.gkp(0, label='+i', env_cutoff=threshold, epsilon=epsilon)
        assert cir.state is before


@pytest.mark.parametrize('den_mat', [False, True])
def test_weak_cat_cancellation(den_mat):
    cat = dqp.QumodeCircuit(1, 'vac', backend='bargmann', den_mat=den_mat)
    cat.cat(0, 0.001, 0.2, p=1)
    with pytest.raises(ValueError, match='cancellation'):
        cat.float()()
    state = cat.double()()
    torch.testing.assert_close(state.norm(), torch.ones(1))
    torch.testing.assert_close(state.to_dm().to_fock(2)[0, 1, 1].real, torch.tensor(1.0), atol=1e-10, rtol=0)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('den_mat', [False, True])
def test_scaled_grid_after_conditioning_on_a_qunaught(den_mat, device):
    pair = dqp.QumodeCircuit(2, 'vac', backend='bargmann', den_mat=den_mat)
    pair.qunaught(0, 0.34, env_cutoff=0.03)
    pair.gkp(1, label='+i')
    joint = pair.float().to(device)()
    assert joint.polyexp.log_scale is not None
    retained, p = pair.post_select_homodyne(0, 0.25, phi=0.15)
    reference = dqp.QunaughtStateBargmann(0.34, env_cutoff=0.03)
    expected = reference.marginal(0, phi=0.15, xrange=[0, 0.5], npoints=3, plot=False)
    assert p.device.type == retained.device.type == device
    torch.testing.assert_close(p.cpu().double(), expected[:, 1], rtol=1e-4, atol=1e-7)
    torch.testing.assert_close(retained.norm(), torch.ones_like(p), atol=1e-5, rtol=1e-4)
    # The retained comb's tenth peak is beyond the range of unscaled complex64 coefficients.
    eps = torch.tensor(0.05)
    x = 10 * math.sqrt(2 * torch.pi) / eps.cosh()
    next_step = dqp.QumodeCircuit(1, retained)
    next_step()
    _, outer = next_step.post_select_homodyne(0, x)
    exact = _comb_density(x, torch.tensor(math.pi / 2), torch.tensor(-math.pi / 2), eps, 10)
    torch.testing.assert_close(outer[0].cpu().double(), exact, atol=0, rtol=2e-4)


def test_trainable_grid_draws_missing_angles_only_once():
    cir = dqp.QumodeCircuit(1, 'vac', backend='bargmann')
    epsilon = torch.nn.Parameter(torch.tensor(0.32), requires_grad=False)
    cir.gkp(0, epsilon=epsilon)
    first = cir().to_fock(5)
    epsilon.requires_grad_()
    second = cir().to_fock(5)
    torch.testing.assert_close(first, second)
    assert torch.isfinite(torch.autograd.grad(second.real.sum(), epsilon)[0])


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('source', ['gkp', 'label', 'qunaught'])
def test_grid_controls_are_live_across_forward_and_backward(source, device):
    cir = dqp.QumodeCircuit(1, 'vac', backend='bargmann')
    epsilon = torch.nn.Parameter(torch.tensor(0.32))
    theta = torch.tensor(0.63, requires_grad=True)
    if source == 'gkp':
        cir.gkp(0, theta, 0.24, epsilon=epsilon, env_cutoff=0.02)
    elif source == 'label':
        cir.gkp(0, label='+i', epsilon=epsilon, env_cutoff=0.02)
    else:
        cir.qunaught(0, epsilon, env_cutoff=0.02)
    assert next(cir.parameters()) is epsilon
    cir.to(device)
    epsilon = next(cir.parameters())
    variables = (epsilon, theta) if source == 'gkp' else (epsilon,)
    for damping in (0.32, 0.48):
        with torch.no_grad():
            epsilon.fill_(damping)
        cir()
        _, density = cir.post_select_homodyne(0, 0.27, phi=0.37)
        assert density.device.type == epsilon.device.type == device
        eps = epsilon.cpu().double()
        if source == 'qunaught':
            expected = dqp.QunaughtStateBargmann(eps, env_cutoff=0.02)
        else:
            angles = (theta, 0.24) if source == 'gkp' else (math.pi / 2, -math.pi / 2)
            expected = dqp.GKPStateBargmann(*angles, eps, env_cutoff=0.02)
        reference = expected.marginal(0, phi=0.37, xrange=[0.0, 0.54], npoints=3, plot=False)[:, 1]
        torch.testing.assert_close(density.cpu(), reference.to(density.dtype))
        grads = torch.autograd.grad(density, variables)
        for actual, target in zip(grads, torch.autograd.grad(reference, variables), strict=True):
            torch.testing.assert_close(actual.to(density.dtype), target.to(density.dtype))
