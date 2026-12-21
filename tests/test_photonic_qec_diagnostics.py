"""Direct single-mode resource diagnostics on native states."""

import math

import pytest
import torch
from scipy.special import eval_genlaguerre, eval_laguerre

import deepquantum.photonic as dqp
from deepquantum.photonic import bargmann
from deepquantum.photonic.qec import (
    GKPProduct,
    GKPResource,
    QECBargmannState,
    _diagnostics,
    circuit_output,
    gkp_quality,
)
from deepquantum.photonic.qec._diagnostics import _fixed_displacements, bosonic_moments, fock_moments

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('backend', ['bargmann', 'bosonic', 'fock1'])
def test_complete_loss_readout_gradients(device, backend):
    if backend == 'fock1':
        source = dqp.BargmannState([1], den_mat=True).to(device=device, dtype=torch.double)
    else:
        db = torch.tensor(8.0, device=device, dtype=torch.double)
        source = GKPResource('+i', squeezing_db=db, backend=backend).for_circuit(loss=True)
    initial = GKPProduct(source)
    cov, mean = initial.quadrature_moments()
    second = (cov + mean @ mean.mT)[0] * (2 * dqp.kappa**2 / dqp.hbar)
    photons = initial.photon_number_mean_var()[0].sum()
    circuit = dqp.QumodeCircuit(1, source)
    # Supply an initial control so constructing the encoder does not consume
    # the global RNG. The forward pass replaces it with the tested powers.
    circuit.loss_t(0, inputs=0.5, encode=True)
    power = torch.tensor([[0.0], [0.52]], device=device, dtype=torch.double, requires_grad=True)
    out = circuit.to(device=device, dtype=torch.double)(power)
    if backend == 'bosonic':
        out = circuit_output(circuit)
    product = GKPProduct(out)
    data = gkp_quality(state=out)

    def check(value, slope):
        grad = torch.autograd.grad(value[0].real.sum(), power, retain_graph=True)[0]
        torch.testing.assert_close(grad[:, 0], torch.stack((slope, slope.new_zeros(()))), atol=1e-8, rtol=0)

    # For pure loss, chi_T(k) = exp(-(1-T) k²/4) chi_in(sqrt(T) k).
    k = 2 * math.sqrt(math.pi)
    for i, vector in enumerate(([k, 0], [0, k], [0.8, -0.7])):
        z = power.new_tensor(vector)
        vacuum = z.square().sum() / 4
        expected = (vacuum - z @ second @ z / 2) * (-vacuum).exp()
        if i < 2:
            if backend == 'fock1':
                torch.testing.assert_close(expected, power.new_tensor(-2 * math.pi * math.exp(-math.pi)))
            check(data['stabilizers'][:, i], expected)
        check(product.characteristic(z), expected)
    for value in (data['photon_mean'], data['photon_var'], *product.photon_number_mean_var()):
        check(value, photons)


@pytest.mark.parametrize('device', DEVICES)
def test_complete_loss_retains_a_physical_linear_field(device):
    circuit = dqp.QumodeCircuit(1, 'vac', backend='bargmann', den_mat=True)
    circuit.d(0, 0.5, 0.0)
    circuit.loss_t(0, inputs=0.5, encode=True)
    power = torch.zeros(1, dtype=torch.double, device=device, requires_grad=True)
    out = circuit.to(device=device, dtype=torch.double)(power)
    chi = GKPProduct(out).characteristic([1.0, 0.0])
    slope = torch.autograd.grad(chi.real.sum(), power, retain_graph=True)[0]
    torch.testing.assert_close(slope, power.new_tensor([-0.25 * math.exp(-0.25)]))
    assert torch.isposinf(torch.autograd.grad(chi.imag.sum(), power)[0]).all()


@pytest.mark.parametrize('backend', ['bosonic', 'bargmann'])
@pytest.mark.parametrize('angle', [False, True])
def test_loss_slope_survives_conversion_and_composition(backend, angle):
    source = GKPResource('+i', squeezing_db=8, backend=backend).for_circuit(loss=True)
    cov, mean = GKPProduct(source).quadrature_moments()
    q2 = (cov[0, 0, 0] + mean[0, 0, 0].square()) * (2 * dqp.kappa**2 / dqp.hbar)
    k = 1.2
    expected = (0.25 - 0.5 * q2) * k**2 * math.exp(-(k**2) / 4)
    circuit = dqp.QumodeCircuit(1, source)
    control = torch.tensor([math.pi if angle else 0.0], dtype=torch.double, requires_grad=True)
    (circuit.loss if angle else circuit.loss_t)(0, inputs=0.5, encode=True)
    out = circuit.double()(control)
    if backend == 'bosonic':
        # Hand off the loss fields through the QEC interface before a second circuit.
        stage = dqp.QumodeCircuit(1, circuit_output(circuit))
        stage.ps(0, 0.0)
        stage.double()()
        state = circuit_output(stage)
        # The loss field belongs to the second factor of the joint kernel.
        product = GKPProduct(dqp.BargmannState('vac').double(), state)
        chi = GKPProduct(product.to_bargmann()).characteristic([0.0, k, 0.0, 0.0])
    else:
        state = dqp.qec.bargmann_to_bosonic(out)
        chi = GKPProduct(state).characteristic([k, 0.0])
    grad = dqp.transmittance_grad(chi.real, control) if angle else torch.autograd.grad(chi.real, control)[0]
    torch.testing.assert_close(grad[0], expected, atol=1e-9, rtol=0)


@pytest.mark.parametrize('device', DEVICES)
def test_density_preserves_high_gkp_harmonics_and_gradients(device):
    db = torch.tensor(15.0, device=device, dtype=torch.double, requires_grad=True)
    ket = GKPResource('0', squeezing_db=db, backend='bargmann')
    assert not ket.metadata['precision_limited']
    dm = ket.to_dm()
    k = db.new_tensor([1.0, 11.0], requires_grad=True) * (2 * math.sqrt(math.pi))
    expected = ket.quality(frequencies=k)['stabilizers']
    actual = gkp_quality(dm, frequencies=k)['stabilizers']
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=0)
    torch.testing.assert_close(GKPProduct(dm).characteristic([0, k[1]]), expected[:, 1], atol=1e-11, rtol=0)
    ref = torch.autograd.grad(expected.real.sum(), (k, db), retain_graph=True)
    torch.testing.assert_close(torch.autograd.grad(actual.real.sum(), (k, db)), ref, atol=1e-9, rtol=0)


def _moments(state, freq):
    quality = dqp.qec.gkp_quality(state, frequencies=freq)
    return quality['stabilizers'], quality['photon_mean'], quality['photon_var']


def _kernel_reference(dm, freq):
    values = []
    for k, phase in zip(freq, (math.pi / 2, math.pi), strict=True):
        op = dqp.Displacement([k / math.sqrt(2), k.new_tensor(phase)]).get_bargmann()
        joint = dm.polyexp.tensor_product(op)
        values.append(joint.contract([(0, 3), (1, 2)]).evaluate())
    return torch.stack(values, -1), *dm.photon_number_mean_var()


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize(('hbar', 'kappa'), [(1.0, 2**-0.5), (2.0, 0.5)])
def test_bosonic_interference_and_units(monkeypatch, device, hbar, kappa):
    monkeypatch.setattr(dqp, 'hbar', hbar)
    monkeypatch.setattr(dqp, 'kappa', kappa)
    freq = torch.tensor([2 * math.pi / 1.86, 1.86], dtype=torch.double, device=device)
    cat = dqp.CatState(r=torch.tensor(0.7, dtype=torch.double), theta=torch.tensor(0.4, dtype=torch.double))
    cat.to(device=device, dtype=torch.double)
    assert cat.mean.imag.abs().max() > 0
    # A phase rotation of conjugate interference weights keeps the density Hermitian.
    weights = cat.weight * torch.exp(0.2j * cat.mean.imag[:, :, 0, 0])
    weights = weights / weights.sum(-1, keepdim=True)
    state = dqp.BosonicState([cat.cov, cat.mean, weights])
    assert state.weight.imag.abs().max() > 0
    reference = _kernel_reference(dqp.qec.bosonic_to_bargmann(state), freq)
    torch.testing.assert_close(_moments(state, freq), reference, rtol=1e-10, atol=1e-10)


def test_bosonic_broadcast_weights_and_gradients(monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', 1.0)
    monkeypatch.setattr(dqp, 'kappa', 2**-0.5)
    weights = torch.tensor([0.75, 0.25], dtype=torch.double)
    cov = torch.eye(2, dtype=torch.double).expand(2, 1, 2, 2) / 2
    centers = torch.tensor([[0.1, 0.0], [0.0, 0.3], [0.2, -0.1], [0.4, -0.2]], dtype=torch.double)
    centers = centers.reshape(2, 2, 2, 1).requires_grad_()
    freq = torch.tensor([3.1, 2.3], dtype=torch.double, requires_grad=True)

    def evaluate(x, k):
        return _moments(dqp.BosonicState([cov, x, weights]), k)

    z, mean, var = evaluate(centers, freq)
    assert z.shape == (2, 2)
    assert mean.shape == var.shape == (2, 1)
    n = centers.square().sum(-2) / 2
    torch.testing.assert_close(mean, (weights[:, None] * n).sum(1))
    torch.testing.assert_close(var, (weights[:, None] * (n + n.square())).sum(1) - mean.square())
    assert torch.autograd.gradcheck(evaluate, (centers, freq))
    invalid = dqp.BosonicState([cov + 0.3j, centers, weights])
    with pytest.raises(ValueError, match='real covariance'):
        bosonic_moments(invalid, freq)


@pytest.mark.parametrize(('dtype', 'amplitude'), [(torch.float32, 1e4), (torch.float64, 1e9)])
def test_bright_coherent_state_variance(monkeypatch, dtype, amplitude):
    monkeypatch.setattr(dqp, 'hbar', 1.0)
    monkeypatch.setattr(dqp, 'kappa', 2**-0.5)
    cov = torch.eye(2, dtype=dtype) / 2
    mean = cov.new_tensor([[amplitude], [0.0]])
    state = dqp.BosonicState([cov, mean, cov.new_ones(1)])
    _, number, var = _moments(state, (2.3, 1.7))
    # Subtraction of raw second moments can round this Poisson variance to zero.
    torch.testing.assert_close(number, cov.new_full((1, 1), amplitude**2 / 2))
    torch.testing.assert_close(var, number)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('shared', [False, True])
def test_bosonic_correlations_and_block_gradients(monkeypatch, device, shared):
    monkeypatch.setattr(dqp, 'hbar', 1.0)
    monkeypatch.setattr(dqp, 'kappa', 2**-0.5)
    cov = torch.tensor([[0.7, 0.16], [0.16, 0.6]], device=device, dtype=torch.double, requires_grad=True)
    centers = cov.new_tensor([[0.9, 0.1], [0.1, 0.4]]).reshape(1, 2, 2, 1).requires_grad_()
    weights = cov.new_tensor([0.2, 0.3, 0.5, 0.7], requires_grad=True)
    probs = torch.stack((weights, 1 - weights), -1)
    freq = cov.new_tensor([2.7, 2.0], requires_grad=True)
    matrices = cov[None, None] if shared else torch.stack((cov, 1.2 * cov))[None]
    state = dqp.BosonicState([matrices, centers, probs])
    reference = _kernel_reference(dqp.qec.bosonic_to_bargmann(state), freq)
    monkeypatch.setattr(_diagnostics, '_BOSONIC_BLOCK_BYTES', 1)
    actual = _moments(state, freq)
    torch.testing.assert_close(actual, reference, rtol=1e-10, atol=1e-10)

    def derivatives(obs):
        z, n, var = obs
        loss = z.real.sum() + z.imag.sum() + n.sum() + var.sum()
        return torch.autograd.grad(loss, (cov, centers, weights, freq), retain_graph=True)

    torch.testing.assert_close(derivatives(actual), derivatives(reference), rtol=1e-9, atol=1e-9)


def test_bosonic_invalid_imaginary_moment():
    state = dqp.BosonicState([torch.eye(2), torch.tensor([[0.2 + 0.1j], [0.0]]), [1.0]])
    with pytest.raises(ValueError, match='real'):
        _moments(state, (1.0, 1.0))


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.cfloat, torch.cdouble])
def test_fock_moments_match_batched_kernel(device, dtype):
    generator = torch.Generator().manual_seed(1701)
    a = torch.randn(3, 6, 6, dtype=dtype, generator=generator).to(device)
    rho = a @ a.mH
    rho = rho / rho.diagonal(dim1=1, dim2=2).sum(-1).real[:, None, None]
    dm = dqp.BargmannState(rho, nmode=1, cutoff=6, den_mat=True)
    freq = rho.real.new_tensor([1.73, 2 * math.pi / 1.73])
    torch.testing.assert_close(_moments(dm, freq), _kernel_reference(dm, freq), atol=1e-5, rtol=1e-5)


def _oscillator_waves(x, n):
    first = math.pi**-0.25 * (-x.square() / 2).exp()
    second = math.sqrt(2) * x * first
    yield first
    yield second
    for j in range(1, n - 1):
        first, second = second, (math.sqrt(2) * x * second - math.sqrt(j) * first) / math.sqrt(j + 1)
        yield second


def test_high_fock_coherences_from_quadrature_integrals():
    # Avoid a truncated exponential of the ladder matrices, particularly at the upper edge.
    n = 100
    psi = torch.zeros(n, dtype=torch.cdouble)
    psi[-4], psi[-1] = 0.6, 0.8j
    dm = dqp.BargmannState(torch.outer(psi, psi.conj()), nmode=1, cutoff=n, den_mat=True)
    freq = psi.real.new_tensor([2 * math.sqrt(math.pi), 1.86])
    stabilizers, mean, var = _moments(dm, freq)
    x = torch.linspace(-22, 22, 2049, dtype=torch.double)
    waves = list(_oscillator_waves(x, n))
    for axis, k in enumerate(freq):
        wave = sum(psi[j] * (-1j) ** (axis * j) * waves[j] for j in (n - 4, n - 1))
        expected = torch.trapezoid(wave.abs().square() * (1j * k * x).exp(), x)
        torch.testing.assert_close(stabilizers[0, axis], expected, atol=1e-11, rtol=0)
    assert mean.item() == pytest.approx(96 * 0.36 + 99 * 0.64)
    assert var.item() == pytest.approx(9 * 0.36 * 0.64)


def test_scaled_fock_harmonic_with_one_probe_memory_budget(monkeypatch):
    # exp(-55**2 / 4) underflows even in float64, but the harmonic is about 0.041.
    x = torch.linspace(-35, 35, 4097, dtype=torch.double)
    wave = list(_oscillator_waves(x, 401))[-1]
    k = torch.tensor(55.0, dtype=torch.double, requires_grad=True)
    expected = torch.trapezoid(wave.square() * (1j * k * x).exp(), x)
    state = dqp.BargmannState([400]).double()
    circuit = dqp.QumodeCircuit(1, state)
    circuit.ps(0, 0.25)
    evolved = circuit.double()()
    monkeypatch.setattr(bargmann, '_max_work_bytes', 40 << 20)
    actual = gkp_quality(state, frequencies=(55.0, 55.0))['stabilizers']
    torch.testing.assert_close(actual, expected.expand_as(actual), atol=1e-11, rtol=0)
    chi = GKPProduct(evolved).characteristic([k, 0.0])[0]
    torch.testing.assert_close(chi, expected, atol=1e-11, rtol=0)
    slope = torch.autograd.grad(chi.real, k)[0]
    torch.testing.assert_close(slope, torch.autograd.grad(expected.real, k)[0], atol=1e-10, rtol=0)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('n,dtype', [(30, torch.cfloat), (96, torch.cdouble)])
def test_fock_displacement_is_independent_of_readout_cutoff(device, n, dtype):
    # A Fock lift stores the full tensor even if the default readout cutoff is 5.
    psi = torch.zeros(n + 1, device=device, dtype=dtype)
    psi[-1] = 1
    rho = torch.outer(psi, psi.conj())
    radius = 2 * math.sqrt(math.pi)
    x = radius**2 / 2
    expected = math.exp(-x / 2) * eval_laguerre(n, x)
    slope = -radius * (expected / 2 + math.exp(-x / 2) * eval_genlaguerre(n - 1, 1, x))
    direction = torch.tensor([0.6, -0.8], device=device, dtype=torch.double)
    tol = 2e-5 if dtype == torch.cfloat else 1e-10
    for data, cutoff in ((psi, None), (rho, None), (rho, n + 4)):
        state = dqp.BargmannState(data, nmode=1, den_mat=data.ndim == 2, cutoff=cutoff)
        stabilizers = gkp_quality(state)['stabilizers']
        torch.testing.assert_close(stabilizers, torch.full_like(stabilizers, expected), atol=tol, rtol=0)
        k = (radius * direction).requires_grad_()
        value = GKPProduct(state).characteristic(k)
        torch.testing.assert_close(value, value.new_tensor([expected]), atol=tol, rtol=0)
        torch.testing.assert_close(torch.autograd.grad(value.real.sum(), k)[0], slope * direction, atol=tol, rtol=0)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype,n,k', [(torch.cfloat, 128, 21.0), (torch.cdouble, 96, 2 * math.sqrt(math.pi))])
def test_fock_phase_and_loss_characteristic_gradients(device, dtype, n, k):
    # Pure loss thins |n> binomially. Rotation leaves the number state unchanged.
    psi = torch.zeros(n + 1, device=device, dtype=dtype)
    psi[-1] = 1
    state = dqp.BargmannState(torch.outer(psi, psi.conj()), nmode=1, den_mat=True)
    circuit = dqp.QumodeCircuit(1, state)
    circuit.ps(0, encode=True)
    circuit.loss_t(0, 0.5, encode=True)
    params = psi.real.new_tensor([0.25, 0.875], requires_grad=True)
    out = circuit.to(device=device, dtype=params.dtype)(params)
    value = GKPProduct(out).characteristic([k, 0.0])
    x = k**2 / 2
    expected = math.exp(-x / 2) * eval_laguerre(n, 0.875 * x)
    slope = -x * math.exp(-x / 2) * eval_genlaguerre(n - 1, 1, 0.875 * x)
    tol = 3e-5 if dtype == torch.cfloat else 1e-10
    torch.testing.assert_close(value, value.new_tensor([expected]), atol=tol, rtol=0)
    stabilizers = gkp_quality(out, frequencies=(k, k))['stabilizers']
    torch.testing.assert_close(stabilizers, torch.full_like(stabilizers, expected), atol=tol, rtol=0)
    grad = torch.autograd.grad(value.real.sum(), params)[0]
    torch.testing.assert_close(grad, params.new_tensor([0, slope]), atol=tol, rtol=tol)


@pytest.mark.parametrize('density', [False, True])
def test_batched_fock_zero_frequency_coherences_and_gradients(density, monkeypatch):
    # Independent, unnormalized kets with different quadrature means.
    psi = torch.tensor([[1, 1j, 0], [2, 2, 0]], dtype=torch.cdouble, requires_grad=True)
    data = psi[..., None] * psi.conj()[:, None, :] if density else psi
    state = dqp.BargmannState(data, nmode=1, den_mat=density)
    monkeypatch.setattr(state, 'to_dm', lambda: pytest.fail('Unexpected outer product'))
    chi = GKPProduct(state).characteristic
    k = torch.zeros(2, dtype=torch.double, requires_grad=True)
    value, tangent = torch.func.jvp(chi, (k,), (k.new_tensor([2, -1]),))
    torch.testing.assert_close(value, torch.ones_like(value))
    torch.testing.assert_close(tangent, value.new_tensor([-1j, 2j]) / math.sqrt(2))
    torch.testing.assert_close(torch.autograd.grad(chi(k).imag.sum(), k)[0], torch.ones_like(k) / math.sqrt(2))
    assert torch.autograd.grad(chi([0.8, -0.2]).real.sum(), psi)[0].abs().sum() > 0


def test_fock_product_rejects_invalid_trace_and_magnitude():
    for weights, message in (([1j, 1], 'imaginary'), ([2, -1], 'magnitude')):
        rho = torch.tensor(weights, dtype=torch.cdouble).diag()
        state = dqp.BargmannState(rho, nmode=1, den_mat=True)
        with pytest.raises(ValueError, match=message):
            GKPProduct(state).characteristic([1.0, 0.0])


def test_fock_coherence_after_trainable_squeezing_and_rotation():
    # <exp(i(q X + p P))> for (|0> + i |1>) / sqrt(2), evaluated in the input frame.
    ket = dqp.BargmannState(torch.tensor([1, 1j], dtype=torch.cdouble) / math.sqrt(2), nmode=1)
    params = torch.tensor([0.18, 0.31], dtype=torch.double, requires_grad=True)
    r, theta = params
    circuit = dqp.QumodeCircuit(1, ket)
    circuit.s(0, r, 0.0)
    circuit.ps(0, theta)
    value = GKPProduct(circuit.double()()).characteristic([1.0, 0.0])[0]
    q, p = (-r).exp() * theta.cos(), -r.exp() * theta.sin()
    x = (q.square() + p.square()) / 4
    expected = (-x).exp() * (1 - x + 1j * p / math.sqrt(2))
    torch.testing.assert_close(value, expected)
    for part in ('real', 'imag'):
        grad = torch.autograd.grad(getattr(value, part), params, retain_graph=True)[0]
        reference = torch.autograd.grad(getattr(expected, part), params, retain_graph=True)[0]
        torch.testing.assert_close(grad, reference)


def test_rectangular_pair_coefficients_retain_diagonal_derivatives():
    # Compare at a vanishing quadratic term with the general low-order Hermite recurrence.
    matrix = torch.tensor([[[0, 0.6j], [0.6j, -0.2]]], dtype=torch.cdouble, requires_grad=True)
    linear = matrix.new_tensor([[0.4, -0.7j]])
    scale = matrix.new_tensor([0.9])
    shape = (5, 3)
    actual = _diagnostics._pair_coefficients(shape, linear, scale, matrix)
    reference = bargmann._fock_coefficients(matrix, linear, scale, shape)
    torch.testing.assert_close(actual, reference)
    grad = torch.autograd.grad(actual.real.sum(), matrix)[0]
    expected = torch.autograd.grad(reference.real.sum(), matrix)[0]
    torch.testing.assert_close(grad + grad.mT, expected + expected.mT)


def test_fock_operator_cache_and_gradients():
    def evaluate(theta, k):
        psi = torch.stack([theta.cos(), 1j * theta.sin()])
        rho = torch.outer(psi, psi.conj())
        return _moments(dqp.BargmannState(rho, nmode=1, cutoff=2, den_mat=True), k)

    theta = torch.tensor(0.3, dtype=torch.double, requires_grad=True)
    freq = torch.tensor([1.2, 2.3], dtype=torch.double)
    _fixed_displacements.cache_clear()
    with torch.inference_mode():
        evaluate(theta, freq)
    assert torch.autograd.gradcheck(lambda x: evaluate(x, freq), theta)
    assert _fixed_displacements.cache_info().hits > 0
    evaluate(theta, freq.flip(0))
    assert _fixed_displacements.cache_info().misses == 2
    info = _fixed_displacements.cache_info()
    assert torch.autograd.gradcheck(evaluate, (theta, freq.requires_grad_()))
    assert _fixed_displacements.cache_info() == info


def test_fock_diagnostics_preserve_forward_tangents_at_identity():
    rho = torch.tensor([[0.5, 0.5j], [-0.5j, 0.5]], dtype=torch.cdouble)
    state = dqp.BargmannState(rho, nmode=1, cutoff=2, den_mat=True)

    def rotate(theta):
        circuit = dqp.QumodeCircuit(1, state)
        circuit.ps(0, theta)
        return _moments(circuit.double()(), (1.0, 1.0))[0][0, 0].imag

    def change_frequency(k):
        return _moments(state, torch.stack((k, k)))[0][0, 0].real

    for observable, point in ((rotate, 0.0), (change_frequency, 1.0)):
        x = torch.tensor(point, dtype=torch.double)
        _, actual = torch.func.jvp(observable, (x,), (torch.ones_like(x),))
        expected = (observable(x + 1e-6) - observable(x - 1e-6)) / 2e-6
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=0)


def test_fock_diagnostics_transform_does_not_cache_wrapped_operators():
    def contrast(theta):
        psi = torch.stack([theta.cos(), 1j * theta.sin()])
        state = dqp.BargmannState(torch.outer(psi, psi.conj()), nmode=1, cutoff=2, den_mat=True)
        return _moments(state, (1.0, 1.0))[0].real.sum()

    theta = torch.tensor(0.3, dtype=torch.double)
    info = _fixed_displacements.cache_info()
    _, actual = torch.func.jvp(contrast, (theta,), (torch.ones_like(theta),))
    assert _fixed_displacements.cache_info() == info
    torch.testing.assert_close(actual, (contrast(theta + 1e-6) - contrast(theta - 1e-6)) / 2e-6)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.cfloat, torch.cdouble])
def test_fock_number_readout_uses_actual_support_without_projector(device, dtype, monkeypatch):
    data = torch.zeros(2, 97, dtype=dtype, device=device)
    data[0, 95], data[0, 96], data[1, 96] = 3, 4j, 2
    state = QECBargmannState(data, nmode=1, cutoff=5)
    expected = data.real.new_tensor([[95.64], [96]])
    variance = data.real.new_tensor([[0.2304], [0]])

    def forbidden(*args, **kwargs):
        pytest.fail('Direct Fock number readout should not form a density kernel')

    monkeypatch.setattr(dqp.BargmannPolyExp, 'tensor_product', forbidden)
    torch.testing.assert_close(state.norm(), expected.new_tensor([25, 4]))
    product = GKPProduct(state, state)
    mean, var = product.photon_number_mean_var([1, 0])
    torch.testing.assert_close(mean, expected.expand(-1, 2))
    torch.testing.assert_close(var, variance.expand(-1, 2))
    cov, first = state.photon_number_moments()
    torch.testing.assert_close(first, expected)
    torch.testing.assert_close(cov, variance.diag_embed())
    limited = GKPResource(dqp.BargmannState(data / state.norm().sqrt()[:, None], nmode=1), max_memory=4096)
    torch.testing.assert_close(limited.state.photon_number_mean_var(), (expected, variance))
    with pytest.raises(MemoryError):
        limited.to_dm()
    zero = torch.zeros(2, dtype=dtype, device=device, requires_grad=True)
    with pytest.raises(ValueError, match='positive'):
        QECBargmannState(zero, nmode=1).photon_number_mean_var()


def test_fock_number_gradients_at_zero_amplitude_and_zero_displacement():
    def mean(x):
        ket = torch.stack([torch.ones_like(x), 1j * x])
        return dqp.BargmannState(ket, nmode=1).photon_number_mean_var()[0].sum()

    zero = torch.zeros((), dtype=torch.double, requires_grad=True)
    first = torch.autograd.grad(mean(zero), zero, create_graph=True)[0]
    torch.testing.assert_close(torch.autograd.grad(first, zero)[0], zero.new_tensor(2.0))

    def displaced(x):
        state = dqp.BargmannState(torch.ones(2, dtype=torch.cdouble), nmode=1)
        circuit = dqp.QumodeCircuit(1, state)
        circuit.d(0, x, 0.0)
        return circuit.double()().photon_number_mean_var()[0].sum()

    # At the identity the kernel looks like a Fock lift, yet its displacement tangent is nonzero.
    torch.testing.assert_close(torch.autograd.grad(displaced(zero), zero)[0], zero.new_tensor(1.0))
    _, tangent = torch.func.jvp(displaced, (zero.detach(),), (torch.ones_like(zero),))
    torch.testing.assert_close(tangent, zero.new_tensor(1.0))


def test_evolved_or_differentiable_kernel_is_not_raw_fock():
    dm = dqp.BargmannState(torch.eye(3, dtype=torch.double) / 3, nmode=1, cutoff=3, den_mat=True)
    freq = torch.tensor([1.2, 2.3], dtype=torch.double)
    assert fock_moments(dm, freq) is not None
    circuit = dqp.QumodeCircuit(1, dm)
    circuit.d(0, 0.3, 0.1)
    circuit.to(torch.double)
    evolved = circuit()
    assert evolved.polyexp.aux_shape == dm.polyexp.aux_shape
    assert fock_moments(evolved, freq) is None
    dm.vec_b.requires_grad_()
    assert fock_moments(dm, freq) is None
