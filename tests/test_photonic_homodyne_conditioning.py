"""Calibrated continuous records on native kernels, including photon-counted inputs."""

import math
from functools import cache

import numpy as np
import pytest
import torch

import deepquantum.photonic as dqp

pytestmark = pytest.mark.usefixtures('double_precision')


def _normal(x, variance):
    return torch.exp(-0.5 * x.square() / variance) / (2 * math.pi * variance) ** 0.5


@pytest.mark.parametrize('noisy', [False, True])
def test_heralded_photon_then_homodyne(noisy, torch_device, nondefault_photonic_units):
    """Project a split single photon. The off-diagonal entry tests LO phase and signed gain."""
    device = torch_device
    v = dqp.hbar / (4 * dqp.kappa**2)
    dtype = torch.float if device == 'mps' else torch.double
    variables = tuple(torch.tensor(x, requires_grad=True) for x in (0.54, 0.63, 0.28, -0.2))
    r, theta, phi, y = (x.to(dtype).to(device) for x in variables)
    eta, gain, bias, noise = (0.63, -1.25, 0.3, 0.14) if noisy else (1.0, 1.0, 0.0, 0.0)
    cir = dqp.QumodeCircuit(3, 'vac', backend='bargmann', cutoff=2)
    cir.s2([0, 1], r, r.new_zeros(()))
    cir.bs([1, 2], [theta, theta.new_tensor(0.4)])
    cir.to(dtype).to(device)()
    herald, p, info = cir.post_select(0, 1, keep=[2, 1], return_info=True)
    assert info['remaining_wires'] == (2, 1)
    assert herald.device == r.device and herald.dtype == (r + 0j).dtype

    def observe(initial, normalize):
        step = dqp.QumodeCircuit(2, initial)
        step.homodyne(1, phi)
        model = dqp.HardwareModel().homodyne().efficiency(eta)
        model.homodyne().readout(gain, bias, noise)
        step.set_hardware_model(model)
        step.to(dtype).to(device)()
        return step.post_select_homodyne(samples=y, normalize=normalize, return_info=True)

    state, density, meta = observe(herald, True)
    assert state.den_mat == noisy
    assert meta['remaining_wires'] == (0,)
    actual = state.to_dm().to_fock(2)
    torch.testing.assert_close(state.norm(), torch.ones_like(p))
    weighted, _ = cir.post_select(0, 1, keep=[2, 1], normalize=False)
    joint, value, meta = observe(weighted, False)
    torch.testing.assert_close(meta['input_weight'], p)
    torch.testing.assert_close(meta['conditional_density'], density)
    torch.testing.assert_close(value, p * density)
    torch.testing.assert_close(joint.norm(), value)
    torch.testing.assert_close(joint.to_dm().to_fock(2), actual * value)
    grad = torch.autograd.grad(value.sum() + actual[0, 0, 1].imag, variables)

    # Evaluate the analytic density, coherences and slopes in CPU double precision.
    r, theta, phi, y = variables
    q = r.tanh().square()
    var = gain**2 * v + noise
    x = (y - bias) / var**0.5
    u = gain * (eta * v / var) ** 0.5 * torch.exp(-1j * phi)
    a, b = theta.cos(), theta.sin() * torch.exp(theta.new_tensor(0.4) * 1j)
    offdiag = a * x * u * b.conj()
    diagonal = a.square() * (1 + u.abs().square() * (x.square() - 1))
    rho = torch.stack([diagonal, offdiag, offdiag.conj(), b.abs().square()]).reshape(1, 2, 2)
    mass = rho[0].trace().real
    expected = _normal(y - bias, var) * mass
    rtol, atol = (2e-5, 2e-6) if dtype == torch.float else (1e-10, 1e-12)
    torch.testing.assert_close(p.cpu().double(), ((1 - q) * q).reshape(1), rtol=rtol, atol=atol)
    torch.testing.assert_close(density.cpu().double(), expected.reshape(1), rtol=rtol, atol=atol)
    torch.testing.assert_close(actual.cpu().cdouble(), rho / mass, rtol=rtol, atol=atol)
    ref = torch.autograd.grad((1 - q) * q * expected + (offdiag / mass).imag, variables)
    torch.testing.assert_close(grad, ref, rtol=max(rtol, 1e-9), atol=max(atol, 1e-11))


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
    lo = torch.tensor([[0.7, 0.4j], [0.3j, 0.8]], requires_grad=True) if submodes else None
    records = torch.tensor([[0.2, -0.8], [0.3, 0.1]], requires_grad=True)
    selected, density, info = cir.post_select_homodyne(
        samples=[list(row) for row in records], lo=lo.unbind() if submodes else None, keep=[3, 1], return_info=True
    )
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
    variables = (data, gain, noise, eta, records)
    if submodes:
        variables += (lo,)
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
    for samples in (None, 0.4j, [np.complex128(0.4j)], [0.1, 0.2], float('nan')):
        with pytest.raises(ValueError, match='samples'):
            cir.post_select_homodyne(0, samples)
    with pytest.raises(ValueError, match='unmeasured'):
        cir.post_select_homodyne(0, 0.3, keep=0)
    with pytest.raises(ValueError, match='orthogonal'):
        cir.post_select_homodyne(0, 0.3, lo=[1])


def test_calibrated_mzis_to_heralded_feedback_with_fresh_inputs():
    """The third mode becomes local wire 0, and the surviving wire feeds the first loop bin."""
    theta, angle, amplitude = (torch.tensor(x, requires_grad=True) for x in (0.41, -0.36, 0.28))
    cir = dqp.QumodeCircuit(3, [1, 1, 0], backend='bargmann')
    cir.mzi([0, 1], [0.36, 0.17])
    cir.mzi([0, 1], [theta, 0.68])
    cir.d(2, 0.21, 0.5)
    cir.bs([1, 2], [0.46, 0.13])
    cir.set_hardware_model(dqp.HardwareModel().on(cir.operators[0]).theta.quantize(step=0.1))
    cir.double()()
    selected, prob = cir.post_select(0, 1, keep=[2, 1])
    reader = dqp.QumodeCircuit(2, selected)
    reader()
    memory, density = reader.post_select_homodyne(0, 0.48, phi=angle)
    prepare = dqp.QumodeCircuit(1, 'vac', backend='bargmann')
    prepare.d(0, amplitude, 0.2)
    fresh = prepare.double()()
    records = torch.tensor([-0.1, 0.6])
    auto = dqp.QumodeCircuitTDM(1, fresh, backend='bargmann', den_mat=False)
    auto.delay(0, inputs=[0.57, 0.34])
    auto.homodyne(0, 0.37)
    auto.double()
    result = auto(samples=records, memory=memory)
    final = auto.tdm_memory(result)
    assert not final.den_mat
    torch.testing.assert_close(auto.get_samples(0), records[None])
    joint = prob * density * auto.densities.prod(-1)

    full = auto.global_circuit(2)
    full(state=memory.tensor_product(fresh).tensor_product(fresh))
    expected, both = full.post_select_homodyne(samples=records, keep=0)
    torch.testing.assert_close(auto.densities.prod(-1), both, atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(final.to_fock(7), expected.to_fock(7), atol=1e-11, rtol=1e-10)
    torch.testing.assert_close(final.norm(), torch.ones(1))
    variables = (theta, angle, amplitude)
    actual = torch.autograd.grad(joint.sum() + final.quadrature_mean(0).sum(), variables, retain_graph=True)
    oracle = torch.autograd.grad((prob * density * both).sum() + expected.quadrature_mean(0).sum(), variables)
    assert all(x.abs() > 1e-5 for x in actual)
    torch.testing.assert_close(actual, oracle, atol=1e-10, rtol=1e-9)


def _submode_feedback(backend, device, dtype):
    cir = dqp.QumodeCircuitTDM(2, 'vac', backend=backend)
    cir.s(0, 0.3, 0.2)
    cir.s2([0, 1], 0.27, -0.19)
    cir.qp(1, encode=True)
    cir.delay(0, ntau=2, inputs=[0.57, 0.2])
    cir.bs([1, 0], [0.35, 0.18])
    cir.homodyne(1, 0.41)
    cir.homodyne(0, -0.3)
    model = dqp.HardwareModel().s(0).submodes(relative_r=[1.0, 0.35])
    model.s2().submodes([0.8, -0.6j])
    model.homodyne(1).efficiency(0.78)
    model.homodyne(0).readout(-1.2, 0.27, 0.14)
    model.on(cir.measurements[0]).phi.gaussian(mu=0.2, sigma=0.0)
    cir.set_hardware_model(model)
    cir.to(dtype).to(device)
    data = torch.linspace(0.2, 0.4, 6, dtype=dtype, device=device).reshape(2, 3, 1).requires_grad_()
    records = torch.linspace(-0.6, 0.5, 12, dtype=dtype, device=device).reshape(2, 2, 3)
    lo = torch.tensor(
        [[0.7, 0.3j], [0.6j, 0.8]], dtype=torch.cdouble if dtype == torch.double else torch.cfloat, device=device
    )
    final = cir(data, samples=records, lo=lo)
    assert isinstance(final, dqp.SubmodeResult) and final.nsubmode == 2
    torch.testing.assert_close(cir.get_samples([0, 1]), records.flip(1))
    memory = cir.tdm_memory(final)
    cov, mean = memory.quadrature_moments() if backend == 'bargmann' else memory
    densities = cir.densities.prod(-1)
    (grad,) = torch.autograd.grad(densities.log().sum() + cov.sum() + mean.sum(), data)
    if device == 'cpu' and dtype == torch.double:
        full = cir.global_circuit(3)
        full(data.flatten(1))
        # The two-bin delay has rotated once after three steps.
        expected, density = full.post_select_homodyne(
            samples=records.transpose(1, 2).flatten(1), lo=lo.repeat(3, 1), keep=[1, 0]
        )
        var, mu = expected.quadrature_moments()
        torch.testing.assert_close(densities, density, atol=1e-13, rtol=1e-9)
        torch.testing.assert_close((cov, mean), (var, mu), atol=1e-10, rtol=1e-9)
        ref = torch.autograd.grad(density.log().sum() + var.sum() + mu.sum(), data)[0]
        torch.testing.assert_close(grad, ref, atol=1e-9, rtol=1e-8)
    return tuple(x.detach().cpu().double() for x in (cov, mean, densities.log(), grad))


@cache
def _submode_reference(backend):
    # Compare the unrolled circuit once per backend and share only the detached tensors across devices.
    return _submode_feedback(backend, 'cpu', torch.double)


@pytest.mark.parametrize('backend', ['gaussian', 'bargmann'])
def test_submode_fixed_records_and_gradients(backend, torch_device):
    reference = _submode_reference(backend)
    actual = _submode_feedback(backend, torch_device, torch.float)
    torch.testing.assert_close(actual, reference, atol=4e-5, rtol=3e-4)


def _assert_memory_close(actual, expected, cutoff):
    if isinstance(expected, dqp.BargmannState):
        actual, expected = actual.to_fock(cutoff), expected.to_fock(cutoff)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('backend', ['gaussian', 'bargmann'])
def test_submode_sampling_replays_the_same_instrument_records(backend):
    cir = dqp.QumodeCircuitTDM(1, 'vac', backend=backend)
    cir.s(0, 0.41, -0.3)
    cir.delay(0, inputs=[0.46, -0.1])
    cir.homodyne(0, 0.5)
    model = dqp.HardwareModel().s(0).submodes(relative_r=[1.0, 0.3])
    model.homodyne().efficiency(0.83)
    model.homodyne().readout(-0.7, 0.3, 0.15)
    cir.set_hardware_model(model)
    cir.double()
    lo = [0.6, 0.8j]
    torch.manual_seed(94)
    drawn = cir.tdm_memory(cir(nstep=3, lo=lo))
    assert cir.densities is None
    records = cir.samples
    replay = cir.tdm_memory(cir(samples=records, lo=lo))
    assert cir.densities.shape == (1, 3)
    _assert_memory_close(replay, drawn, cutoff=3)


def test_bargmann_sampled_single_photon_and_saved_collapse():
    cir = dqp.QumodeCircuit(2, [1, 0], backend='bargmann', cutoff=1)
    cir.double()()
    torch.manual_seed(11)
    samples = cir.measure_homodyne(4096, wires=0)
    assert cir.state_measured is None and samples.shape == (4096,)
    assert abs(samples.var() - 3) < 0.16
    assert abs(samples.pow(4).mean() - 15) < 1.5
    cir.bs([0, 1], [0.61, 0.2])
    cir.homodyne(0, 0.3)
    model = dqp.HardwareModel().homodyne(0).efficiency(0.75)
    model.homodyne().readout(-1.1, 0.4, 0.18)
    cir.set_hardware_model(model)
    cir.double()()
    samples = cir.measure_homodyne(5)
    saved = cir.state_measured.to_fock(2)
    assert 'state_measured' not in cir._modules
    for current, y in zip(saved, samples, strict=True):
        expected, _ = cir.post_select_homodyne(samples=y)
        torch.testing.assert_close(current[0, :, 0, :], expected.to_fock(2)[0])
        torch.testing.assert_close(current[1], torch.zeros_like(current[1]))


@pytest.mark.parametrize('backend', ['gaussian', 'bargmann'])
def test_tdm_record_precision_and_reusing_an_earlier_trajectory(backend):
    torch.set_default_dtype(torch.float32)
    cir = dqp.QumodeCircuitTDM(1, 'vac', backend=backend, den_mat=False)
    cir.s(0, 0.42, -0.1)
    cir.delay(0, inputs=[0.61, 0.27])
    cir.homodyne(0, 0.13)
    cir.double()
    records = torch.tensor([0.3, 0.62], dtype=torch.double)
    first = cir(samples=records[:1].tolist())
    torch.testing.assert_close(cir.samples, records[:1], rtol=0, atol=0)
    expected = cir.tdm_memory(cir(samples=records))
    earlier = cir.tdm_memory(first)
    if backend == 'bargmann':
        assert not earlier.den_mat
    record = records[1].requires_grad_()
    actual = cir.tdm_memory(cir(memory=earlier, samples=[record]))
    assert torch.autograd.grad(cir.densities.sum(), record)[0].abs() > 0
    _assert_memory_close(actual, expected, cutoff=5)
    with pytest.raises(ValueError, match='real quadrature'):
        cir(samples=[0.3j])


@pytest.mark.parametrize('backend', ['gaussian', 'bosonic'])
@pytest.mark.parametrize('calibrated', [False, True])
def test_terminal_delay_homodyne_samples_only_spatial_outputs(backend, calibrated):
    def build(delay):
        cir = dqp.QumodeCircuit(2, 'vac', backend=backend)
        if delay:
            cir.delay(0, inputs=[0.32, 0.45])
        cir.d(0, 2.0, 0.0)
        cir.d(1, 3.0, torch.pi / 2)
        if calibrated:
            cir.set_hardware_model(dqp.HardwareModel().homodyne(1).readout(gain=1.5, bias=0.1))
        cir.double()()
        return cir

    delayed, spatial = build(True), build(False)
    angles = [torch.pi / 2, 0.0]
    torch.testing.assert_close(delayed.homodyne_moments([1, 0], angles), spatial.homodyne_moments([1, 0], angles))
    for phi in (None, angles):
        torch.manual_seed(7)
        samples = delayed.measure_homodyne(16, [1, 0], phi=phi)
        torch.manual_seed(7)
        reference = spatial.measure_homodyne(16, [1, 0], phi=phi)
        torch.testing.assert_close(samples, reference)


@pytest.mark.parametrize('backend', ['gaussian', 'bargmann'])
def test_zero_efficiency_gradient_survives_tensor_product_and_feedback(backend):
    power = torch.tensor(0.0, requires_grad=True)
    r = 0.4
    cir = dqp.QumodeCircuit(2, 'vac', backend=backend)
    cir.s2([0, 1], r, 0.0)
    cir.set_hardware_model(dqp.HardwareModel().homodyne(0).efficiency(power))
    cir.double()()
    memory, _ = cir.post_select_homodyne(0, 0.35)
    joint = dqp.BargmannState('vac').tensor_product(memory)
    converted = memory.to_bosonic()
    reader = dqp.QumodeCircuit(1, converted)
    reader()
    # V_1|y = cosh(2r) - eta * sinh(2r)^2 / [1 + eta * (cosh(2r) - 1)].
    slope = power.new_tensor(-(math.sinh(2 * r) ** 2))
    for state, wire in ((joint, 1), (reader, 0), (converted.to_bargmann(), 0)):
        var = state.quadrature_moments([wire], 0.0)[0].squeeze()
        torch.testing.assert_close(var, power.new_tensor(math.cosh(2 * r)))
        torch.testing.assert_close(torch.autograd.grad(var, power, retain_graph=True)[0], slope)

    # Independent conditional means are linear in the same field. Their product is linear in power.
    second, _ = cir.post_select_homodyne(0, 0.3)
    for pair in (memory.tensor_product(second), converted.tensor_product(second.to_bosonic()).to_bargmann()):
        cross = pair.quadrature_moments(phi=[0.0, 0.0], centered=False)[0][0, 0, 1]
        torch.testing.assert_close(torch.autograd.grad(cross, power, retain_graph=True)[0], -slope * 0.35 * 0.3)

    loop = dqp.QumodeCircuitTDM(1, 'vac', backend='bargmann')
    loop.delay(0, inputs=[0.52, 0.0])
    loop.homodyne(0, 0.0)
    loop.double()
    final = loop.tdm_memory(loop(memory=memory, samples=[0.0]))
    expanded = loop.global_circuit(1)
    expanded(state=memory.tensor_product(dqp.BargmannState('vac')))
    expected, density = expanded.post_select_homodyne(samples=0.0)
    actual = final.quadrature_moments([0], 0.0)[0].sum() + loop.densities.sum()
    reference = expected.quadrature_moments([0], 0.0)[0].sum() + density.sum()
    grad = torch.autograd.grad(actual, power, retain_graph=True)[0]
    assert grad.abs() > 0.1
    torch.testing.assert_close(grad, torch.autograd.grad(reference, power)[0])


@pytest.mark.parametrize('backend', ['gaussian', 'bargmann'])
@pytest.mark.parametrize('herald', [False, True])
def test_shared_efficiency_across_conditional_states(backend, herald):
    eta = torch.tensor(0.0, requires_grad=True)
    records = torch.tensor([0.35, 0.3])
    if herald:
        source = dqp.QumodeCircuit(3, 'vac', backend=backend)
        source.s2([0, 1], 0.52, 0.0)
        source.bs([1, 2], [0.46, 0.0])
        source()
        pair, _ = source.post_select(0, 1, keep=[2, 1])
        cir = dqp.QumodeCircuit(2, pair)
        slope = (math.sin(0.46) * records[0] + math.cos(0.46) * records[1]) ** 2 - 1
    else:
        cir = dqp.QumodeCircuit(2, 'vac', backend=backend)
        cir.s2([0, 1], 0.4, 0.0)
        partials = (math.cosh(0.8) - 1) * (records.square() - 1) / 2
        slope = partials.sum() + math.sinh(0.8) * records.prod()
    cir.set_hardware_model(dqp.HardwareModel().homodyne().efficiency(eta))

    def last_density(retained, second):
        reader = dqp.QumodeCircuit(1, retained)
        reader.set_hardware_model(dqp.HardwareModel().homodyne().efficiency(second))
        reader()
        return reader.post_select_homodyne(0, records[1])[1]

    for normalize in (True, False):
        cir()
        _, joint = cir.post_select_homodyne([0, 1], records)
        retained, first = cir.post_select_homodyne(0, records[0], normalize=normalize)
        last = last_density(retained, eta)
        density = first * last if normalize else last
        torch.testing.assert_close(density, joint)
        torch.testing.assert_close(torch.autograd.grad(density.log(), eta)[0], slope)
    if not herald:
        other = torch.zeros_like(eta, requires_grad=True)
        retained, _ = cir.post_select_homodyne(0, records[0], normalize=False)
        gradients = torch.autograd.grad(last_density(retained, other).log(), (eta, other))
        torch.testing.assert_close(torch.stack(gradients), partials)
        with torch.no_grad():
            eta.fill_(0.25)
        torch.testing.assert_close(last_density(retained, eta), last_density(retained, eta.detach().clone()))


@pytest.mark.parametrize('backend', ['gaussian', 'bargmann'])
@pytest.mark.parametrize('submodes', [False, True])
def test_zero_efficiency_shared_across_homodyne_records(backend, submodes):
    power = torch.tensor(0.0, requires_grad=True)
    cir = dqp.QumodeCircuitTDM(1, 'vac', backend=backend)
    cir.s(0, 0.4, 0.0)
    cir.delay(0, inputs=[0.52, 0.01])
    cir.homodyne(0, 0.02)
    model = dqp.HardwareModel().homodyne(0).efficiency(power)
    if submodes:
        model.s(0).submodes(relative_r=[1.0, 0.3])
    cir.set_hardware_model(model)
    cir.double()
    records = torch.tensor([0.35, 0.3])
    lo = [0.8, 0.6j] if submodes else None
    whole = cir.tdm_memory(cir(samples=records, lo=lo))
    density = cir.densities.prod()
    first = cir.tdm_memory(cir(samples=records[:1], lo=lo))
    p1 = cir.densities.prod()
    memory = first
    if backend == 'gaussian':
        # Both copied and repacked moments contribute their curvature exactly once.
        memory = tuple(first) if submodes else [x.clone() for x in first]
    resumed = cir.tdm_memory(cir(samples=records[1:], memory=memory, lo=lo))
    split = p1 * cir.densities.prod()
    _assert_memory_close(resumed, whole, cutoff=3)

    def variance_grad(memory):
        cov = memory.quadrature_moments()[0] if backend == 'bargmann' else memory[0]
        return torch.autograd.grad(cov[0, 0, 0], power, retain_graph=True)[0]

    torch.testing.assert_close(variance_grad(resumed), variance_grad(whole))
    if backend == 'gaussian' and not submodes:
        # The derivative of the squared mean also depends on the readout's own cotangent.
        def mean_square_grad(state):
            return torch.autograd.grad(state[1][0, 0, 0].square(), power, create_graph=True)[0]

        torch.testing.assert_close(mean_square_grad(resumed), mean_square_grad(whole))
    torch.testing.assert_close(split, density)
    full = cir.global_circuit(2)
    full()
    cov, _ = full.quadrature_moments(full.wires_homodyne, 0.02, lo=lo)
    # The instrument covariance is I + eta * (cov - I), including the off-diagonal term.
    change = cov[0] - torch.eye(2)
    assert change[0, 1].abs() > 1e-3
    slope = (records @ change @ records - change.trace()) / 2
    _, joint = full.post_select_homodyne(samples=records, lo=lo)
    torch.testing.assert_close(density, joint.squeeze())
    torch.testing.assert_close(torch.autograd.grad(split.log(), power, create_graph=True)[0], slope)
    for value in (density, split, joint):
        torch.testing.assert_close(torch.autograd.grad(value.log(), power)[0], slope)
    if backend == 'gaussian':
        first[1] = first[1] + 0.45
        feedback = cir.tdm_memory(cir(samples=records[1:], memory=first, lo=lo))
        expected = cir.tdm_memory(cir(samples=records[1:], memory=[x.detach() for x in first], lo=lo))
        torch.testing.assert_close(feedback, expected)


@pytest.mark.parametrize('source', ['cat', 'gkp', 'qunaught'])
def test_fresh_bargmann_sources_match_two_step_conditioning(source):
    control = torch.tensor(0.36, requires_grad=True)
    loop = dqp.QumodeCircuitTDM(1, 'vac', backend='bargmann')
    if source == 'cat':
        loop.cat(0, control, 0.82, p=1)
    elif source == 'gkp':
        loop.gkp(0, theta=1.08, phi=control, epsilon=0.45, env_cutoff=0.1)
    else:
        loop.qunaught(0, epsilon=control, env_cutoff=0.1)
    loop.delay(0, inputs=[0.4, -0.24])
    loop.homodyne(0, 0.13)
    records = torch.tensor([0.3, 0.105])
    memory = loop.tdm_memory(loop(samples=records))
    weight = loop.densities.prod(-1)
    full = loop.global_circuit(2)
    full()
    retained, joint = full.post_select_homodyne(samples=records)
    torch.testing.assert_close(weight, joint)
    torch.testing.assert_close(memory.to_fock(5), retained.to_fock(5))
    torch.testing.assert_close(torch.autograd.grad(weight, control), torch.autograd.grad(joint, control))
