"""Independent conditional-state, recovery, and boundary tests for single-round Knill GKP."""

import math
import pickle

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic import qec

pytestmark = pytest.mark.usefixtures('gkp_units', 'double_precision')
DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
SPACING = math.sqrt(math.pi)
BRANCHES = [(0, 0), (1, 0), (0, 1), (1, 1)]
METHODS = ['qunaught_bs', 'controlled']
TOL = dict(atol=1e-10, rtol=1e-10)
TOL32 = dict(atol=2e-5, rtol=2e-5)


@pytest.fixture(params=[torch.float32, torch.float64], ids=['fp32', 'fp64'])
def bell_dtype(request, double_precision):
    torch.set_default_dtype(request.param)
    return request.param


def _circuit(label, method='qunaught_bs', epsilon=0.5, *, bell_epsilon=None, amp_cutoff=1e-5):
    cir = dqp.QumodeCircuit(3, 'vac', backend='bosonic')
    if isinstance(label, tuple):
        cir.gkp(0, *label, epsilon=epsilon, amp_cutoff=amp_cutoff)
    else:
        cir.gkp(0, label=label, epsilon=epsilon, amp_cutoff=amp_cutoff)
    width = epsilon if bell_epsilon is None else bell_epsilon
    cir.gkp_bell([1, 2], method=method, epsilon=width, amp_cutoff=amp_cutoff)
    return cir


def _input(*args, **kwargs):
    return dqp.BosonicState(_circuit(*args, **kwargs)())


def _sample_cpu(ec, state, seed):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        return ec(state)


def _conditional_reference(state, data, a1, keep, raw):
    """Evaluate the joint Bell density and posterior analytically in double precision."""
    n = state.nmode
    eye = torch.eye(2 * n, dtype=torch.double)
    obs = torch.stack([eye[data] - eye[a1], eye[n + data] + eye[n + a1]]) / math.sqrt(2)
    rest = eye[keep + [n + w for w in keep]]
    cov, mean = state.cov.double(), state.mean.cdouble()
    noise = obs @ cov @ obs.T
    cross = rest @ cov @ obs.T
    gain = torch.linalg.solve(noise, cross.mT).mT
    delta = raw[:, None] - obs.to(mean.dtype) @ mean
    expected_cov = rest @ cov @ rest.T - gain @ cross.mT
    expected_mean = rest.to(mean.dtype) @ mean + gain.to(mean.dtype) @ delta
    exponent = (delta.mT @ torch.linalg.solve(noise.to(mean.dtype), delta))[..., 0, 0]
    likelihood = (-0.5 * exponent).exp() / (2 * math.pi * torch.linalg.det(noise).sqrt())
    weighted = state.weight * likelihood
    density = weighted.sum()
    assert density.real > 0 and density.imag.abs() < 1e-12
    return (expected_cov, expected_mean, weighted / density), density


def _check_state(state, expected, dtype=torch.double):
    assert state.cov.dtype == dtype
    assert state.mean.dtype == state.weight.dtype == (torch.cdouble if dtype == torch.double else torch.cfloat)
    tol = TOL if dtype == torch.double else TOL32
    torch.testing.assert_close((state.cov, state.mean, state.weight), expected, check_dtype=False, **tol)
    torch.testing.assert_close(state.weight.sum(), state.weight.new_tensor(1.0), **tol)


def _port_density(terms, wire, reading):
    cov, mean, weight = terms
    var = cov[..., wire, wire]
    delta = reading - mean[..., wire, 0]
    return (weight * (-0.5 * delta.square() / var).exp() / (2 * math.pi * var).sqrt()).sum()


@pytest.mark.parametrize('data,a1', [(0, 2), (2, 0)])
def test_bell_ports_and_readout_scale(data, a1):
    ec = qec.KnillGKP(data, a1, 1)
    vacuum = dqp.BosonicState('vac', nmode=3)
    _, base = _sample_cpu(ec, vacuum, 64)
    for i, wire in enumerate((data, a1, data + 3, a1 + 3)):
        shift = torch.zeros(6, 1)
        shift[wire] = 0.3
        _, rec = _sample_cpu(ec, [vacuum.cov, shift, vacuum.weight], 64)
        expected = torch.zeros(2)
        expected[i // 2] = -0.3 if i == 1 else 0.3
        torch.testing.assert_close(rec.raw_samples - base.raw_samples, expected / math.sqrt(2), **TOL)
        torch.testing.assert_close(rec.scaled_samples, math.sqrt(2) * rec.raw_samples, **TOL)


def test_squeezed_bell_readout():
    # Equal squeezing of both measured modes rescales the readings but leaves the posterior unchanged.
    cov = torch.eye(6, dtype=torch.float32)
    cov[1, 2] = cov[2, 1] = math.sqrt(3) / 2
    cov[4, 5] = cov[5, 4] = -math.sqrt(3) / 2
    scale = cov.new_tensor([1e4, 1e4, 1, 1e-4, 1e-4, 1])
    ec = qec.KnillGKP(0, 1, 2)
    mean, weight = cov.new_zeros(6, 1), cov.new_ones(1)
    ref, base = _sample_cpu(ec, [cov, mean, weight], 0)
    out, record = _sample_cpu(ec, [cov * scale[:, None] * scale, mean, weight], 0)
    torch.testing.assert_close(record.raw_samples / scale[::3], base.raw_samples, **TOL32)
    _check_state(out, (ref.cov, ref.mean, ref.weight), torch.float32)


@pytest.mark.parametrize('axes', ['q', 'p', 'qp'])
def test_bell_projection_cancels_correlated_noise(axes):
    dqp.set_hbar(2.0)
    eye = torch.eye(6, dtype=torch.float32)
    cov = eye.clone()
    # Common q noise and opposite p noise cancel in the two measured quadratures.
    for axis, noise in [('q', eye[0] + eye[1]), ('p', eye[3] - eye[4])]:
        if axis in axes:
            cov += (2**24 - 1) * torch.outer(noise, noise)
    bell = torch.stack([eye[0] - eye[1], eye[3] + eye[4]]).double()
    torch.testing.assert_close(bell @ cov.double() @ bell.T / 2, torch.eye(2))

    ec = qec.KnillGKP(0, 1, 2, recovery='active')
    mean, weight = eye.new_zeros(6, 1), eye.new_ones(1)
    _, ref = _sample_cpu(ec, [eye, mean, weight], 18)
    _, rec = _sample_cpu(ec, [cov, mean, weight], 18)
    torch.testing.assert_close(rec.raw_samples, ref.raw_samples, check_dtype=False, **TOL32)
    torch.testing.assert_close(rec.parity, ref.parity)
    torch.testing.assert_close(rec.displacement, ref.displacement, check_dtype=False)


@pytest.mark.parametrize('method', METHODS)
def test_joint_and_sequential_conditioning(method, bell_dtype):
    prep = _circuit('0', method)
    prep.loss_t(0, 0.9)
    state = dqp.BosonicState(prep())
    assert (state.weight.real < 0).any()
    ec = qec.KnillGKP(0, 1, 2)
    sampled, record = _sample_cpu(ec, state, 27)
    raw = record.raw_samples
    expected, density = _conditional_reference(state, 0, 1, [2], raw)
    _check_state(sampled, expected, bell_dtype)

    # A cached result for a different input must not replace the declared sources.
    prep(state='vac')
    gates = tuple(prep.operators)
    for _ in range(2):
        out, rec = _sample_cpu(ec, prep, 27)
        torch.testing.assert_close(rec.raw_samples, raw)
        _check_state(out, expected, bell_dtype)
    assert tuple(prep.operators) == gates and not prep.measurements

    cir = dqp.QumodeCircuit(3, state)
    cir.bs([0, 1], inputs=torch.tensor([math.pi / 4, 0.0]))
    cir.ps(1, inputs=torch.tensor(-math.pi / 2))
    ports = dqp.qmath.align_shape(*cir())
    after_q = dqp.Homodyne(0.0, nmode=3, wires=0)(ports, samples=raw[0])
    chain = _port_density(ports, 0, raw[0]) * _port_density(after_q, 1, raw[1])
    tol = TOL if bell_dtype == torch.double else TOL32
    torch.testing.assert_close(chain, density, atol=0, rtol=tol['rtol'], check_dtype=False)

    with pytest.raises(ValueError, match='conditional'):
        ec(state, samples=torch.tensor([0.0, 1e4]))


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('double_source', [False, True], ids=['fp32', 'fp64_source'])
def test_mixed_precision_after_mode_swap(device, double_source):
    torch.set_default_dtype(torch.float32)
    source = dqp.QumodeCircuit(1, 'vac', backend='bosonic')
    source.s(0, r=1.4, theta=math.pi / 2)
    if double_source:
        source.double()
    spectator = dqp.BosonicState(source())
    joint = dqp.BosonicState('vac', nmode=3).tensor_product(spectator).to(device)
    ec = qec.KnillGKP(0, 1, 2)
    tol = TOL if double_source else TOL32

    def sample(state):
        with torch.random.fork_rng(devices=[joint.cov.device] if joint.cov.is_cuda else []):
            out, rec = ec(state)
            return out, rec.raw_samples

    before, _ = sample(joint)
    prep = dqp.QumodeCircuit(4, joint)
    prep.bs([2, 3], inputs=joint.cov.new_tensor([math.pi / 2, 0.0]))
    swapped, _ = sample(prep)
    torch.testing.assert_close(before.cov[..., 1::2, 1::2], spectator.cov.to(before.cov))
    torch.testing.assert_close(swapped.cov[..., ::2, ::2], before.cov[..., 1::2, 1::2])
    prep.ps(2, inputs=joint.cov.new_tensor(0.2))
    rotated, _ = sample(prep)
    torch.testing.assert_close(rotated.cov[..., ::2, ::2], prep()[0][..., 2::4, 2::4].to(rotated.cov), **tol)

    # The swapped mode remains independent of both Bell readings.
    prep.s(2, r=joint.cov.new_tensor(0.17), theta=joint.cov.new_tensor(0.6))
    squeezed, raw = sample(prep)
    terms = prep()
    actual = squeezed.cov[..., ::2, ::2]
    torch.testing.assert_close(actual, terms[0][..., 2::4, 2::4].to(actual), **tol)
    if double_source:
        torch.testing.assert_close(actual.det().item(), 0.25, **TOL)
    for prepared in (terms, dqp.BosonicState(terms)):
        replay, readings = sample(prepared)
        torch.testing.assert_close(readings, raw)
        _check_state(replay, (squeezed.cov, squeezed.mean, squeezed.weight), squeezed.cov.dtype)

    for angle in (0.9, -0.9):
        prep.ps(2, inputs=joint.cov.new_tensor(angle))
    restored, readings = sample(prep)
    torch.testing.assert_close((restored.cov, readings), (squeezed.cov, raw), **tol)


def test_knill_correlated_bell_covariance():
    dqp.set_hbar(2.0)
    # Pure Gaussian. The unscaled Bell block is [[1, 6], [6, 38.125]].
    # The second measurement divides by 38.125 - 6**2, leaving det = 1.
    cov = torch.tensor(
        [
            [2.375, 1.875, 0, 14.25, -11.25, 1.875],
            [1.875, 2.375, 0, 11.25, -14.25, 1.875],
            [0, 0, 2.125, 0.9375, 0.9375, 0],
            [14.25, 11.25, 0.9375, 87.03125, -67.96875, 11.25],
            [-11.25, -14.25, 0.9375, -67.96875, 87.03125, -11.25],
            [1.875, 1.875, 0, 11.25, -11.25, 2.125],
        ]
    )
    ec = qec.KnillGKP(0, 1, 2)
    out, _ = _sample_cpu(ec, [cov, torch.zeros(6, 1), torch.ones(1)], 91)
    torch.testing.assert_close(out.cov[0, 0], torch.diag(torch.tensor([8 / 17, 17 / 8])), **TOL)

    # Opposite shears on the measured modes preserve the exact conditional
    # covariance. Roundoff in the sequential updates can hide this deficit.
    shear = torch.eye(6)
    shear[3, 0], shear[4, 1] = 39, -39
    cov = shear @ cov @ shear.T
    cov[2, 2] -= 2**-40
    with pytest.raises(qec.KnillMeasurementError, match='covariance'):
        _sample_cpu(ec, [cov, torch.zeros(6, 1), torch.ones(1)], 91)


def test_knill_displaced_gaussian_mixture():
    dqp.set_hbar(2.0)
    # a**2 - c**2 = 1 exactly. Each posterior is a displaced vacuum.
    a, c = 128 + 1 / 512, 128 - 1 / 512
    cov = torch.eye(6)
    cov[1, 1] = cov[2, 2] = cov[4, 4] = cov[5, 5] = a
    cov[1, 2] = cov[2, 1] = c
    cov[4, 5] = cov[5, 4] = -c
    means = torch.zeros(2, 6)
    means[:, 2] = torch.tensor([-1.0, 1.0]) * 2**-23
    out, _ = _sample_cpu(qec.KnillGKP(0, 1, 2), [cov, means, torch.ones(2) / 2], 91)
    torch.testing.assert_close(out.cov[0, 0], torch.eye(2), **TOL)
    torch.testing.assert_close(out.weight.real, torch.full((1, 2), 0.5))


@pytest.mark.parametrize('theta', [1.0, 1.5])
def test_knill_conditional_vacuum(theta):
    # Conditioning a two-mode squeezed pair on vacuum leaves a displaced vacuum.
    prep = dqp.QumodeCircuit(3, 'vac', backend='bosonic')
    prep.s2([1, 2], r=2.5, theta=theta)
    out, _ = _sample_cpu(qec.KnillGKP(0, 1, 2), prep, 91)
    torch.testing.assert_close(out.cov[0, 0], torch.eye(2) / 2, **TOL)


def test_knill_covariance_precision_boundary():
    # One FP32 step below vacuum. Only internal promotion retains the input precision.
    mode = dqp.BosonicState('vac').float()
    var = mode.cov[..., 0, 0]
    var.copy_(var.nextafter(var.new_zeros(())))
    joint = dqp.BosonicState('vac', nmode=2).tensor_product(mode)
    ec = qec.KnillGKP(0, 1, 2)
    out, rec = _sample_cpu(ec, [joint.cov.float(), joint.mean, joint.weight], 9)
    torch.testing.assert_close(out.cov, mode.cov.double(), rtol=0, atol=0)
    with pytest.raises(qec.KnillMeasurementError, match='covariance') as exc:
        _sample_cpu(ec, joint, 9)
    torch.testing.assert_close(exc.value.raw_samples, rec.raw_samples)


@pytest.mark.parametrize(
    'gate,value', [('phase_shifts', 0.2), ('identity_bs', 0.0), ('squeeze', 0.0), ('squeeze', 1.7), ('squeeze', 2.5)]
)
def test_knill_independent_modes_preserve_uncertainty_bound(gate, value):
    # A squeezed input cannot relax the uncertainty bound on an independent output.
    cov = torch.eye(6)
    cov[0, 0] = cov[3, 3] = 32 + 1 / 128
    cov[0, 3] = cov[3, 0] = 32 - 1 / 128
    if gate == 'identity_bs':
        cov[0, 0] -= 2**-18
    cov[2, 2] -= 3e-4 if gate == 'phase_shifts' else 1e-4
    prep = dqp.QumodeCircuit(3, [cov / 2, torch.zeros(6, 1), torch.ones(1)], backend='bosonic')
    if gate == 'identity_bs':
        prep.bs([0, 2], inputs=[value, 0.0])
    elif gate == 'squeeze':
        # A local symplectic transformation preserves the unphysical determinant.
        prep.s(2, r=value, theta=math.pi / 2)
    else:
        prep.ps(2, inputs=value)
        prep.ps(0, inputs=value)
    terms = prep()
    for state in (prep, terms, dqp.BosonicState(terms)):
        with pytest.raises(qec.KnillMeasurementError, match='covariance'):
            _sample_cpu(qec.KnillGKP(0, 1, 2), state, 91)


def test_conditional_moments_under_displacement_and_squeezing():
    ec = qec.KnillGKP(0, 1, 2)
    shifted = dqp.QumodeCircuit(3, _input('0', epsilon=0.32))
    shifted.x(2, inputs=1000.0)
    out, rec = _sample_cpu(ec, shifted(), 14)
    expected, _ = _conditional_reference(shifted.init_state, 0, 1, [2], rec.raw_samples)
    expected[1][..., 0, 0] += 1000
    _check_state(out, expected)

    squeezed = dqp.QumodeCircuit(3, 'vac', backend='bosonic')
    squeezed.gkp(0, label='0', epsilon=0.32, amp_cutoff=1e-5)
    squeezed.s(0, r=0.2, theta=0.4)  # Correlate the measured quadratures.
    squeezed.s2([1, 2], r=3.5, theta=1.0)
    squeezed.s(2, r=0.3, theta=2.0)
    state = dqp.BosonicState(squeezed())
    raw = torch.tensor([0.83, -1.71])
    out, _ = ec(state, samples=raw)
    _check_state(out, _conditional_reference(state, 0, 1, [2], raw)[0])


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize(
    'label,axis,sign',
    [
        ('0', (1, 0), 1),
        ('1', (1, 0), -1),
        ('+', (0, -1), 1),
        ('-', (0, -1), -1),
        ('+i', (1, -1), 1),
        ('-i', (1, -1), -1),
    ],
)
def test_knill_four_branches_preserve_logical_axes(method, label, axis, sign, bell_dtype):
    state = _input(label, method)
    vector = torch.tensor(axis, dtype=bell_dtype) * (math.pi / SPACING)
    ec = qec.KnillGKP(0, 1, 2)
    for bits in BRANCHES:
        raw = torch.tensor(bits) * math.sqrt(math.pi / 2)
        out, rec = ec(state, samples=raw)
        assert tuple(rec.frame_delta.tolist()) == bits
        phase = (-1) ** (axis[0] * bits[0] + axis[1] * bits[1])
        envelope = (-0.5 * (vector @ out.cov @ vector)).exp()
        angles = out.mean[..., 0] @ vector.to(out.mean.dtype)
        assert (envelope * (1j * angles).exp() * out.weight).sum().real * sign * phase > 0


@pytest.mark.parametrize('method,bits', [('qunaught_bs', bits) for bits in BRANCHES] + [('controlled', (1, 1))])
def test_active_or_frame_once(bits, method, bell_dtype):
    state = _input('+i', method)
    shift = torch.tensor(bits) * SPACING
    residual = torch.tensor([0.13, -0.21])
    raw = (shift + residual) / math.sqrt(2)
    frame_out, pending = qec.KnillGKP(0, 1, 2)(state, samples=raw)
    active_out, rec = qec.KnillGKP(0, 1, 2, recovery='active')(state, samples=raw)
    assert isinstance(rec, qec.KnillRecord) and rec.raw_samples.dtype == bell_dtype
    assert not pending.feedback_applied and not pending.displacement.any()
    assert rec.feedback_applied and not rec.frame_delta.any()
    assert pending.output_wire == rec.output_wire == 0
    torch.testing.assert_close(pending.frame_delta, torch.tensor(bits))
    torch.testing.assert_close(rec.syndrome, residual)
    torch.testing.assert_close(rec.displacement, shift)
    _check_state(frame_out, _conditional_reference(state, 0, 1, [2], raw)[0], bell_dtype)
    tail = dqp.QumodeCircuit(1, frame_out)
    tail.x(0, inputs=shift[0])
    tail.z(0, inputs=shift[1])
    _check_state(active_out, tuple(tail()), bell_dtype)


@pytest.mark.parametrize('data,a1,a2,keep', [(3, 0, 4, [1, 2, 4]), (2, 4, 1, [0, 1, 3])])
def test_output_wire_spectators_and_continuation(data, a1, a2, keep):
    source = dqp.QumodeCircuit(5, 'vac', backend='bosonic')
    source.s2([keep[0], data], r=0.43, theta=0.2)
    source.s2([a1, a2], r=0.42, theta=-0.3)
    cov = source()[0][0, 0]
    state = dqp.BosonicState(
        [
            torch.stack([cov, cov * 1.3]),
            torch.linspace(-0.5, 0.8, 20).reshape(2, 10) + 0j,
            torch.tensor([0.35, 0.65]) + 0j,
        ],
        cutoff=13,
    )
    raw = torch.tensor([1.3, -1.1])
    out, rec = qec.KnillGKP(data, a1, a2, recovery='active')(state, samples=raw)
    wire = keep.index(a2)
    assert out.nmode == 3 and rec.output_wire == wire and out.cutoff == 13
    (exp_cov, exp_mean, exp_weight), _ = _conditional_reference(state, data, a1, keep, raw)
    assert exp_cov[0, 0, 0, wire].abs() > 0.1
    exp_mean[..., [wire, 3 + wire], 0] += SPACING
    _check_state(out, (exp_cov, exp_mean, exp_weight))

    tail = dqp.QumodeCircuit(out.nmode, out)
    tail.ps(rec.output_wire, inputs=out.cov.new_tensor(0.31))
    assert tail()[0].shape[-2:] == (6, 6)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_knill_midpoints(dtype):
    ec = qec.KnillGKP(0, 1, 2, spacing=math.sqrt(2))
    cov = torch.eye(6, dtype=dtype) / 2
    state = [cov, cov.new_zeros(6, 1), cov.new_ones(1)]
    ties = cov.new_tensor([-0.5, 0.5])
    eps = torch.finfo(dtype).eps
    for offset, expected in [(-eps, [-1, 0]), (0, [0, 1]), (eps, [0, 1])]:
        _, rec = ec(state, samples=ties + offset)
        assert rec.peak_index.tolist() == expected
    with pytest.raises(ValueError, match='parity'):
        qec.KnillGKP(0, 1, 2, spacing=eps / 4)(state, samples=ties)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('hbar,kappa', [(1.0, 2**-0.5), (2.0, 2**-0.5), (2.0, 0.5)])
@pytest.mark.parametrize('double_cov', [True, False])
def test_knill_units_and_mixed_precision(device, hbar, kappa, double_cov):
    dqp.set_hbar(hbar)
    dqp.set_kappa(kappa)
    spacing = math.sqrt(math.pi * hbar / 2) / kappa
    cov = torch.eye(6, device=device, dtype=torch.double if double_cov else torch.float) * (hbar / (4 * kappa**2))
    mean = torch.zeros(6, 1, device=device, dtype=torch.float if double_cov else torch.double)
    state = [cov, mean, torch.ones(1, device=device, dtype=torch.float)]
    before = [t.clone() for t in state]
    samples = torch.tensor([-spacing, 2 * spacing], device=device, dtype=torch.double) / math.sqrt(2)
    out, rec = qec.KnillGKP(0, 1, 2, recovery='active')(state, samples=samples)
    assert math.isclose(rec.spacing, spacing) and rec.peak_index.tolist() == [-1, 2] and rec.parity.tolist() == [1, 0]
    assert rec.scaled_samples.dtype == out.cov.dtype == torch.double and out.cov.device == mean.device
    torch.testing.assert_close(out.mean.flatten(), out.mean.new_tensor([spacing, 0]), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(state, before)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('autocast', [False, True])
def test_knill_correlated_readout_precision(device, autocast):
    # Vacuum data, a two-mode squeezed pair (r = log 2) and a vacuum spectator.
    dqp.set_hbar(2.0)
    cov = torch.eye(8, dtype=torch.float32, device=device)
    cov[1, 1] = cov[2, 2] = cov[5, 5] = cov[6, 6] = 17 / 8
    cov[1, 2] = cov[2, 1] = 15 / 8
    cov[5, 6] = cov[6, 5] = -15 / 8
    state = [cov, cov.new_zeros(8, 1), cov.new_ones(1)]
    with torch.random.fork_rng(devices=[cov.device] if cov.is_cuda else []), torch.autocast(device, enabled=autocast):
        out, rec = qec.KnillGKP(0, 1, 2, recovery='active')(state)
    assert rec.raw_samples.dtype == out.cov.dtype
    torch.testing.assert_close(out.cov[0, 0], torch.eye(4, dtype=out.cov.dtype, device=device))
    expected = rec.displacement - (3 * math.sqrt(2) / 5) * rec.raw_samples
    torch.testing.assert_close(out.mean[0, 0, ::2, 0].real, expected)


@pytest.fixture
def tf32(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip('CUDA TF32')
    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, 'fp32_precision'):
        monkeypatch.setattr(torch.backends, 'fp32_precision', 'none')
        monkeypatch.setattr(matmul, 'fp32_precision', 'tf32')
    else:
        monkeypatch.setattr(matmul, 'allow_tf32', True)
    torch.set_default_dtype(torch.float32)


def test_knill_tf32_input_precision(tf32):
    dqp.set_kappa(0.7)  # The vacuum variance rounds down in float32.
    prep = dqp.QumodeCircuit(3, 'vac', backend='bosonic').cuda()
    terms = prep()
    ec = qec.KnillGKP(0, 1, 2)

    def sample(state):
        with torch.random.fork_rng(devices=[terms[0].device]):
            torch.cuda.manual_seed(91)
            return ec(state)

    expected, record = sample(terms)
    for state in (prep, dqp.BosonicState(terms)):
        out, replay = sample(state)
        torch.testing.assert_close(replay.raw_samples, record.raw_samples)
        _check_state(out, (expected.cov, expected.mean, expected.weight))


def test_knill_tf32_preserves_shared_circuit(tf32):
    prep = dqp.QumodeCircuit(4, 'vac', backend='bosonic')
    prep.thermal([2, 3], nbar=0.4, requires_grad=True)
    prep.ps(3, inputs=0.2)
    prep.add(prep.operators[0], wires=[2])
    prep.opa(2, r=1.0, theta=0.0, loss=torch.pi)
    prep.cuda()
    angle, amplitude = prep.operators[0].theta, prep.sources['2'].amplitude
    with pytest.raises(MemoryError, match='measurement'):
        qec.KnillGKP(0, 1, 2, max_bytes=655)(prep)
    assert prep.state is None
    with torch.random.fork_rng(devices=[angle.device]):
        out, rec = qec.KnillGKP(0, 1, 2)(prep)
    assert rec.raw_samples.dtype == out.cov.dtype == torch.double
    assert prep.operators[0].theta is prep.operators[1].theta is angle
    assert prep.sources['2'].amplitude is prep.sources['3'].amplitude is amplitude
    assert prep()[0].dtype == torch.float32
    # Full loss replaces the output by vacuum, leaving the thermal spectator intact.
    torch.testing.assert_close(out.cov[0, 0], out.cov.new_tensor([0.5, 0.9, 0.5, 0.9]).diag())
    with torch.random.fork_rng(devices=[angle.device]):
        reference, _ = qec.KnillGKP(0, 1, 2)(prep.double())
    torch.testing.assert_close(out.cov, reference.cov)


@pytest.mark.parametrize(
    'q,p,kappa',
    [
        ((2e7, 2e7), (0, 0), 2**-0.5),
        ((0, 0), (3e7, 2 - 3e7), 2**-0.5),
        ((3e6, -3e6), (0, 0), 2**-0.5),
        ((5000, 5000), (0, 0), 0.7),  # Vacuum variance rounds down in float32.
    ],
)
def test_large_bell_displacements(q, p, kappa):
    dqp.set_kappa(kappa)
    vacuum = dqp.BosonicState('vac', nmode=3)
    shifted = dqp.BosonicState('vac', nmode=3).float()
    shifted.mean[0, 0, [0, 1, 3, 4], 0] = shifted.mean.new_tensor([*q, *p])
    ec = qec.KnillGKP(0, 1, 2, recovery='active')
    _, reference = _sample_cpu(ec, vacuum, 14)
    out, record = _sample_cpu(ec, shifted, 14)
    expected = reference.raw_samples + torch.tensor([q[0] - q[1], sum(p)], dtype=torch.double) / math.sqrt(2)
    bits = (expected * math.sqrt(2) / ec.spacing + 0.5).floor().long().remainder(2)
    torch.testing.assert_close(record.raw_samples, expected, atol=5e-8, rtol=0, check_dtype=False)
    torch.testing.assert_close(record.parity, bits)
    torch.testing.assert_close(out.mean.real.flatten(), bits * ec.spacing, check_dtype=False)


@pytest.mark.parametrize('variance,spacing', [(0.5, 1e-6), (3e12, SPACING)])
def test_large_sample_to_spacing_ratio(variance, spacing):
    state = dqp.BosonicState('vac', nmode=3).float()
    state.cov[0, 0, [0, 1, 3, 4], [0, 1, 3, 4]] = variance
    out, rec = _sample_cpu(qec.KnillGKP(0, 1, 2, recovery='active', spacing=spacing), state, 14)
    y = rec.raw_samples.double() * math.sqrt(2)
    peaks = (y / spacing + 0.5).floor().long()
    torch.testing.assert_close(rec.peak_index, peaks)
    torch.testing.assert_close(rec.syndrome, y - peaks.double() * spacing, atol=0, rtol=1e-10)
    torch.testing.assert_close(out.mean.real.flatten(), peaks.remainder(2).to(out.cov) * spacing, atol=0, rtol=1e-6)


def test_bell_readout_precision_limits():
    shifted = dqp.BosonicState('vac', nmode=3).float()
    shifted.mean[0, 0, :2, 0] = 2e7
    with pytest.raises(MemoryError, match='measurement'):
        qec.KnillGKP(0, 1, 2, max_bytes=399)(shifted)
    shifted.mean[0, 0, :2, 0] = 2e8
    with pytest.raises(ValueError, match='precision'):
        qec.KnillGKP(0, 1, 2)(shifted)


def test_active_displacement_matches_output():
    state = dqp.BosonicState('vac', nmode=3).float()
    state.mean[0, 0, 2, 0] = 1e8
    ec = qec.KnillGKP(0, 1, 2, recovery='active')
    raw = torch.tensor([1.3, 0.0])
    with pytest.raises(ValueError, match='displacement'):
        ec(state, samples=raw)
    out, rec = ec(state.double(), samples=raw)
    assert rec.parity.tolist() == [1, 0]
    torch.testing.assert_close(out.mean.flatten().real - state.mean[0, 0, [2, 5], 0].real, rec.displacement)


@pytest.mark.parametrize('rank', [2, 3, 4])
def test_knill_snapshot_units(rank):
    # Even vacuum exceeds the joint logical bound at this nonstandard spacing.
    ec = qec.KnillGKP(0, 1, 2, spacing=3.0)
    cov = torch.eye(6, dtype=torch.double).reshape((1,) * (rank - 2) + (6, 6)) / 2
    tensors = [cov, torch.zeros(6, 1), torch.ones(1)]
    raw = cov.new_tensor([-1.4, 0.1])
    before = raw.clone()
    rng = torch.random.get_rng_state()
    out, rec = ec(tensors, samples=raw)
    assert torch.equal(rng, torch.random.get_rng_state()) and out.cutoff == 5
    raw.zero_()
    torch.testing.assert_close(rec.raw_samples, before)
    torch.testing.assert_close(qec.gkp_decode(rec.scaled_samples, rec.spacing).syndrome, rec.syndrome)
    dqp.set_hbar(2.0)
    for prior in (tensors, out):
        with pytest.raises(ValueError, match='units changed'):
            ec(prior)


def test_knill_pickle():
    active = qec.KnillGKP(0, 1, 2, recovery='active')
    state = dqp.BosonicState('vac', nmode=3, cutoff=13)
    first, first_rec = _sample_cpu(active, state, 73)
    restored = pickle.loads(pickle.dumps(active))
    second, second_rec = _sample_cpu(restored, [state.cov, state.mean, state.weight], 73)
    assert first.cutoff == 13 and second.cutoff == 5
    torch.testing.assert_close(second.mean, first.mean)
    torch.testing.assert_close(second_rec.scaled_samples, first_rec.scaled_samples)


def _bin_mass(state, axis, edges):
    direction = torch.tensor(axis, dtype=torch.double)
    direction /= direction.norm()
    mu = state.mean[0, :, :, 0].real.double() @ direction
    std = (direction @ state.cov[0].double() @ direction).sqrt()
    cdf = torch.special.ndtr((torch.as_tensor(edges, dtype=torch.double)[:, None] - mu) / std)
    return cdf.diff(dim=0) @ state.weight[0].real.double()


def test_knill_marginal_probabilities():
    dqp.set_hbar(2.0)
    joint = _input('+i')
    out, _ = qec.KnillGKP(0, 1, 2)(joint, samples=torch.tensor([1.0, 3.0]))
    # Integrate each Gaussian over adjacent half-unit bins, including [-1.5, -1].
    edges = torch.arange(-4.0, 5.0, 0.5)
    for axis in [(1, 0), (0, 1)]:
        assert (_bin_mass(out, axis, edges) >= -1e-12).all()


def test_knill_grid_normalization():
    dqp.set_hbar(2.0)
    angles = (3 * math.pi / 4, math.pi)
    ec = qec.KnillGKP(0, 1, 2)
    prep = _circuit(angles, epsilon=3.3, bell_epsilon=0.32)
    raw = torch.tensor([4.1, 0.2])
    with pytest.raises(ValueError, match='normalization'):
        ec(prep, samples=raw)
    # The same strongly cancelling logical input is well resolved at a finer cutoff.
    prep.gkp(0, *angles, epsilon=3.3, amp_cutoff=1e-12)
    out, _ = ec(prep, samples=raw)
    assert _bin_mass(out, (1, 0), [0, 0.5]).item() == pytest.approx(0.00678616, abs=1e-7)


def test_knill_rare_reading_under_truncation(bell_dtype):
    dqp.set_hbar(2.0)
    ec = qec.KnillGKP(0, 1, 2)
    samples = torch.tensor([3.4, 5.0], dtype=bell_dtype)
    with pytest.raises(qec.KnillMeasurementError, match='probability') as exc:
        ec(_input('0'), samples=samples)
    torch.testing.assert_close(exc.value.raw_samples, samples)
    out, _ = ec(_input('0', amp_cutoff=1e-8), samples=samples)
    assert _bin_mass(out, (1, 0), [0, 0.5]).item() > 0


@pytest.mark.parametrize(
    'method,label,data_eps,bell_eps,cutoff,readings,axis,edges',
    [
        ('qunaught_bs', '0', 0.5, 0.5, 1e-7, [3.4, 5.0], (1, 0), [5.06, 6.16]),  # Spans several bins.
        ('qunaught_bs', '0', 0.32, 0.65, 1e-5, [2.75, 0.0], (0, 1), [2.73, 3.43]),
        ('qunaught_bs', '0', 0.32, 0.65, 1e-5, [-3.01907, 2.23794], (1, math.sqrt(3)), [3.74, 4.31]),
        ('qunaught_bs', (1.14, 0.7), 0.65, 0.65, 1e-5, [3.050003, -1.81813], (math.sqrt(2) - 1, 1), [-1.54, -1.48]),
        ('controlled', '0', 0.5, 0.8, 1e-5, [4.125, 5.25], (1, -1), [-1.0, -0.5]),
    ],
)
def test_knill_negative_intervals(method, label, data_eps, bell_eps, cutoff, readings, axis, edges):
    dqp.set_hbar(2.0)
    state = _input(label, method, data_eps, bell_epsilon=bell_eps, amp_cutoff=cutoff)
    raw = torch.tensor(readings)
    expected, _ = _conditional_reference(state, 0, 1, [2], raw)
    assert _bin_mass(dqp.BosonicState(list(expected)), axis, edges).item() < -1e-5
    ec = qec.KnillGKP(0, 1, 2)
    with pytest.raises(qec.KnillMeasurementError, match='probability'):
        ec(state, samples=raw)
    if axis == (0, 1):  # Expanding a shared covariance must not change the verdict.
        cov = state.cov.expand(1, state.weight.numel(), 6, 6).clone()
        with pytest.raises(qec.KnillMeasurementError, match='probability'):
            ec([cov, state.mean, state.weight], samples=raw)


def test_knill_negative_tail():
    dqp.set_hbar(2.0)
    # Negative q mass beyond five vacuum standard deviations.
    with pytest.raises(qec.KnillMeasurementError, match='probability'):
        qec.KnillGKP(0, 1, 2)(_input('1', epsilon=0.22), samples=torch.tensor([6.8, 2.7]))


def test_knill_squeezed_spectator_covariance():
    torch.set_default_dtype(torch.float32)
    circuit = dqp.QumodeCircuit(4, 'vac', backend='bosonic')
    circuit.s(3, r=2.31, theta=math.pi / 2)
    cov, mean, weight = circuit()
    # Seven identical components represent the same squeezed vacuum.
    for v in (cov, cov.expand(1, 7, 8, 8).clone()):
        out, _ = qec.KnillGKP(0, 1, 2)([v, mean, weight.expand(1, 7) / 7], samples=cov.new_zeros(2))
        spectator = out.cov[..., 1::2, 1::2]
        torch.testing.assert_close(spectator, cov[..., 3::4, 3::4].expand_as(spectator))

    # An independent mixture on wire 2 leaves the spectator on wire 3 untouched.
    v = cov.repeat(1, 2, 1, 1)
    v[0, 1].diagonal()[2::4] += 0.5
    m = mean.cdouble().repeat(1, 2, 1, 1)
    for weights in ([0.5, 0.5], [0.0, 1.0]):
        if weights[0] == 0:  # A discarded component can differ on both wires.
            m[0, 0, 3, 0] += 1
            v[0, 0, 3, 3] += 0.5
        out, _ = _sample_cpu(qec.KnillGKP(0, 1, 2), [v, m, v.new_tensor(weights)], 91)
        torch.testing.assert_close(out.cov[0, 1, 1::2, 1::2], cov[0, 0, 3::4, 3::4].double())


@pytest.mark.parametrize(
    'count,amplitude,slope',
    [(20, 4400, 1), (3, 11590, 1.5), (5, 2.2e8, 1.5)],
)
def test_knill_correlated_spectator(count, amplitude, slope):
    dqp.set_hbar(2.0)
    cov = torch.eye(8, dtype=torch.float32)
    mean, weight = cov.new_zeros(count, 8), cov.new_full((count,), 1 / count)
    direction = cov.new_tensor([1.0, slope])
    mean[:, 3::4] = torch.linspace(-amplitude, amplitude, count, dtype=cov.dtype)[:, None] * direction
    ec = qec.KnillGKP(0, 1, 2)
    out, _ = ec([cov, mean, weight], samples=cov.new_zeros(2))
    torch.testing.assert_close(out.mean[0, :, 1::2, 0].real, mean[:, 3::4])
    # The same displacements cannot make a singular covariance physical.
    cov[3::4, 3::4] = torch.outer(direction, direction)
    with pytest.raises(qec.KnillMeasurementError, match='covariance'):
        ec([cov, mean, weight], samples=cov.new_zeros(2))


def test_knill_signed_bosonic_input_does_not_bypass_native_checks(set_photonic_units):
    set_photonic_units(2.0, 2**-0.5)
    torch.set_default_dtype(torch.float32)
    cir = _circuit('+i', epsilon=math.atanh(0.1), amp_cutoff=0.1)
    ec = qec.KnillGKP(0, 1, 2)
    with pytest.raises(ValueError, match='amp_cutoff'):
        ec(cir, samples=(4.35, 1.45))
    joint = dqp.BosonicState(cir())
    assert joint.cov.dtype == torch.float32
    for readings in [(4.35, 1.45), (0.0, 0.71), (0.0, 0.0)]:
        with pytest.raises(qec.KnillMeasurementError) as exc:
            ec(joint, samples=readings)
        torch.testing.assert_close(exc.value.raw_samples, torch.tensor(readings))


def test_knill_coarse_grid_at_10db():
    dqp.set_hbar(2.0)
    joint = _input('+i', epsilon=math.atanh(0.1), amp_cutoff=0.1)
    ec = qec.KnillGKP(0, 1, 2, recovery='active')
    for readings, reason in [
        ([4.35, 1.45], 'characteristic'),  # Z
        ([1.45, 4.35], 'characteristic'),  # X
        ([0.5, -2.5], 'characteristic'),  # q - p
        ([0.7, -1.1], 'characteristic'),  # q + p
        ([4.7, -2.0], 'characteristic'),  # All individual magnitudes pass, but their joint bound fails.
        ([0.0, 0.71], 'covariance'),
        ([0.0, 0.0], 'probability'),
    ]:
        raw = torch.tensor(readings)
        with pytest.raises(qec.KnillMeasurementError, match=reason) as exc:
            ec(joint, samples=raw)
        raw.zero_()
        torch.testing.assert_close(exc.value.raw_samples, torch.tensor(readings))
    # With explicit physical spacing, only the joint bound using q + p fails here.
    with pytest.raises(qec.KnillMeasurementError, match='characteristic'):
        qec.KnillGKP(0, 1, 2, spacing=ec.spacing)(joint, samples=torch.tensor([4.8, -2.1]))
    # Even a zero reading leaves negative q mass in this externally supplied state.
    expected, _ = _conditional_reference(joint, 0, 1, [2], torch.zeros(2))
    assert _bin_mass(dqp.BosonicState(list(expected)), (1, 0), [-1.33, -1.19]).item() < -1e-5


def test_knill_output_uncertainty():
    ec = qec.KnillGKP(0, 1, 2)
    mean4 = torch.zeros(4, 8)
    mean4[2:, 0], mean4[:, 3] = torch.tensor([1.0, -1.0]) * math.sqrt(2), torch.tensor([2.0, -2.0, 1.0, -1.0])
    spectator_bad = dqp.BosonicState([torch.eye(8) / 2, mean4 + 0j, torch.tensor([-0.1, -0.1, 0.6, 0.6]) + 0j])
    with pytest.raises(ValueError, match='amp_cutoff'):
        ec(spectator_bad, samples=torch.zeros(2))

    invalid = dqp.BosonicState('vac', nmode=3)
    invalid.mean[..., 2, 0] = 1j
    with pytest.raises(ValueError, match='moment'):
        ec(invalid, samples=torch.zeros(2))
    invalid.mean.zero_()
    _, record = _sample_cpu(ec, invalid, 73)
    invalid.cov[..., 5, 2] = 1.0
    with pytest.raises(qec.KnillMeasurementError, match='covariance') as exc:
        _sample_cpu(ec, invalid, 73)
    torch.testing.assert_close(exc.value.raw_samples, record.raw_samples)

    # A zero-weight term with a large imaginary mean leaves the vacuum unchanged.
    mean = torch.zeros(2, 6) + 0j
    mean[1, 2] = -1000j
    out, _ = _sample_cpu(ec, [torch.eye(6) / 2, mean, torch.tensor([1.0, 0.0])], 73)
    torch.testing.assert_close(out.cov[0, 0], torch.eye(2) / 2)

    # A component excluded by the Bell reading cannot relax the symmetry bound.
    cov = torch.eye(6).repeat(2, 1, 1) / 2
    cov[0, 2, 5], cov[1, 2, 2] = 1e-10, 1e8
    mean = torch.zeros(2, 6)
    mean[1, 0] = 100.0
    with pytest.raises(ValueError, match='symmetric'):
        ec([cov, mean, torch.tensor([0.999, 0.001])], samples=torch.zeros(2))


@pytest.mark.parametrize(
    'dtype,qq,pp,qp,skew',
    [
        (torch.float64, (1 - 2.3e-7) / 2, 0.5, 0.0, 0),
        (torch.float64, 32.0, 0.9997 / 128, 0.0, 0),
        # Strong correlation alone cannot explain a determinant below the vacuum bound.
        *((torch.float64, 30.123 / 2, 30.123 / 2, math.sqrt(30.123**2 - d) / 2, 0) for d in (0.9999, 0.99985)),
        (torch.float64, 0.5 - 2**-20, 0.5, 0.0, 0),
        (torch.float16, 0.49, 0.5, 0.0, 0),
        (torch.bfloat16, 0.49, 0.5, 0.0, 0),
        (torch.float32, 1000.0, 1000.0, 1000.0, 0),
        (torch.float32, 1457.0, 1802.0, 1620.34375, 0),
        *((torch.float64, 2**25 + 0.59375, 2**25 - 0.59375, 2**25 - 2**-27, d) for d in (0, 2**-27, -(2**-27))),
    ],
)
def test_knill_correlated_output_uncertainty(dtype, qq, pp, qp, skew):
    cov = torch.eye(6, dtype=dtype) / 2
    cov[2::3, 2::3] = cov.new_tensor([[qq, qp + skew], [qp - skew, pp]])
    # Factor the difference of squares to avoid subtracting large rounded products.
    mid = (qq + pp) / 2
    assert (mid - qp) * (mid + qp) - ((qq - pp) / 2) ** 2 < 0.25
    state = [cov, cov.new_zeros(6, 1), cov.new_ones(1)]
    ec = qec.KnillGKP(0, 1, 2)
    for joint in (state, dqp.BosonicState(state)):
        with pytest.raises(qec.KnillMeasurementError, match='covariance'):
            ec(joint, samples=cov.new_zeros(2))
    cov[2, 2] += 1 / pp  # Raise the determinant by one without removing the strong correlation.
    out, _ = ec(state, samples=cov.new_zeros(2))
    torch.testing.assert_close(out.cov[0, 0], cov[2::3, 2::3].to(torch.promote_types(dtype, torch.float32)))


def test_knill_conditional_density():
    ec = qec.KnillGKP(0, 1, 2)
    raw = torch.tensor([2.5, -2.0])
    with pytest.raises(qec.KnillMeasurementError, match='density') as exc:
        ec(_input('0', epsilon=0.32, amp_cutoff=0.005), samples=raw)
    torch.testing.assert_close(exc.value.raw_samples, raw)
    neg_q = torch.zeros(2, 6)
    neg_q[1, 0], neg_q[1, 4] = 2.0, 5.0
    with pytest.raises(qec.KnillMeasurementError, match='density') as exc:
        ec(
            dqp.BosonicState([torch.eye(6) / 2, neg_q + 0j, torch.tensor([-1.0, 2.0]) + 0j]),
            samples=torch.tensor([0.0, 5 / math.sqrt(2)]),
        )
    torch.testing.assert_close(exc.value.raw_samples, torch.zeros(1))
    nonreal = dqp.BosonicState([torch.eye(6) / 2, torch.zeros(2, 6) + 0j, torch.tensor([0.5 + 1j, 0.5 - 1j])])
    nonreal.mean[0, 0, 0, 0] = 1.0
    with pytest.raises(ValueError, match='density'):
        ec(nonreal, samples=torch.zeros(2))

    cov = torch.eye(6) / 2
    eps = torch.finfo(cov.dtype).eps
    with pytest.raises(ValueError, match='cancellation'):
        ec([cov, cov.new_zeros(2, 6), cov.new_tensor([1.0, -1.0 + eps])], samples=cov.new_zeros(2))
    mean_proj = cov.new_zeros(3, 6)
    mean_proj[2, 4] = 16.0
    with pytest.raises(ValueError, match='density|cancellation'):
        ec([cov, mean_proj, cov.new_tensor([1.0, -1.0 + eps, 1.0])], samples=cov.new_zeros(2))

    vac3 = dqp.BosonicState('vac', nmode=3)
    tail_out, _ = ec(vac3, samples=torch.tensor([12.0, 0.0]))
    torch.testing.assert_close(tail_out.weight, torch.ones(1, 1, dtype=torch.cdouble))


def test_knill_circuit_limits_before_expansion():
    ec = qec.KnillGKP(0, 1, 2)
    prep = _circuit('0')
    with pytest.raises(MemoryError):
        qec.KnillGKP(0, 1, 2, max_bytes=400)(prep)
    assert prep.state is None
    for wire in (0, 2):
        prep = _circuit('0')
        if wire == 0:
            prep.gkp(0, label='0', epsilon=0.5, amp_cutoff=0.1)
        else:
            prep.qunaught(2, epsilon=0.5, amp_cutoff=0.1)
        with pytest.raises(ValueError, match='amp_cutoff'):
            ec(prep)
        assert prep.state is None

    # Independent 10.5 dB sources fit separately but exceed the random readout limit together.
    prep = _circuit('+i', epsilon=math.atanh(10**-1.05))
    with pytest.raises(ValueError, match='16777216'):
        ec(prep)
    assert prep.state is None


def test_knill_restored_grid_settings():
    # These preparations have the same tensor shapes despite different truncations.
    ec = qec.KnillGKP(0, 1, 2)
    fine = _circuit('+i', epsilon=0.6)
    coarse = _circuit('+i', epsilon=0.4, amp_cutoff=1e-4)
    restored = _circuit('+i', epsilon=0.4, amp_cutoff=1e-4)
    restored.load_state_dict(fine.state_dict())
    _sample_cpu(ec, restored, 0)
    for wire in ('0', '1'):
        restored.sources[wire].load_state_dict(coarse.sources[wire].state_dict())
        with pytest.raises(ValueError, match='amp_cutoff'):
            ec(restored)
        restored.sources[wire].load_state_dict(fine.sources[wire].state_dict())

    legacy = {k: v for k, v in fine.state_dict().items() if not k.endswith(('epsilon', 'amp_cutoff'))}
    restored.load_state_dict(legacy)
    torch.testing.assert_close(restored(), fine())
    with pytest.raises(ValueError, match='Unknown grid'):
        ec(restored)

    incomplete = fine.state_dict()
    del incomplete['sources.0.epsilon']
    with pytest.raises(RuntimeError, match=r'sources\.0\.epsilon'):
        restored.load_state_dict(incomplete)
    assert restored.load_state_dict(incomplete, strict=False).missing_keys == ['sources.0.epsilon']

    # Neither failed nor shape-filtered loads may relabel old peaks with a finer cutoff.
    partial = _circuit('+i', epsilon=0.3).state_dict()
    with pytest.raises(RuntimeError, match='size mismatch'):
        fine.load_state_dict(partial, strict=False)
    original = coarse.state_dict()
    coarse.load_state_dict({k: v for k, v in partial.items() if v.shape == original[k].shape}, strict=False)
    for state in (restored, fine, coarse):
        with pytest.raises(ValueError, match='Unknown grid'):
            ec(state)


def test_knill_budget_includes_gate_precision():
    torch.set_default_dtype(torch.float32)
    prep = _circuit('+i')
    prep.loss_t(0, torch.tensor(0.9, dtype=torch.double))
    terms = math.prod(s.weight.numel() for s in prep.sources.values())
    with pytest.raises(MemoryError):
        qec.KnillGKP(0, 1, 2, max_bytes=200 * terms)(prep)
    assert prep.state is None


def test_knill_invalid_inputs_before_sampling():
    ec = qec.KnillGKP(0, 1, 2)
    oversized = dqp.BosonicState('vac', nmode=3)
    oversized.weight = oversized.weight.expand(1, 2**24 + 1)
    with pytest.raises(ValueError, match='16777216'):
        qec.KnillGKP(0, 1, 2, max_bytes=1)(oversized)

    rng = torch.random.get_rng_state()
    for field, value in [('recovery', 'frmae'), ('output_wire', 0), ('bell_wire', -1)]:
        changed = qec.KnillGKP(0, 1, 2)
        setattr(changed, field, value)
        with pytest.raises(ValueError, match='recovery|wire'):
            changed(dqp.BosonicState('vac', nmode=3))
    for wires in [(0, 1, 1), (-1, 1, 2), (0, True, 2), (0, 1.5, 2)]:
        with pytest.raises(ValueError, match='wire'):
            qec.KnillGKP(*wires)
    for sp in (0.0, -2, math.nan, math.inf, True, torch.tensor([2.0])):
        with pytest.raises(ValueError, match='spacing'):
            qec.KnillGKP(0, 1, 2, spacing=sp)
    with pytest.raises(ValueError, match='recovery'):
        qec.KnillGKP(0, 1, 2, recovery='both')
    with pytest.raises(TypeError, match='Bosonic'):
        ec(dqp.GaussianState('vac', nmode=3))
    with pytest.raises(ValueError, match='wire'):
        ec(dqp.BosonicState('vac', nmode=2))
    for bad in (
        [torch.tensor(0.0), torch.zeros(6, 1), torch.ones(1)],
        [torch.eye(6), torch.zeros(1, 6), torch.tensor(1.0)],
        [torch.eye(7), torch.zeros(7, 1), torch.ones(1)],
        [torch.eye(6).view(2, 3, 6), torch.zeros(1, 1, 6), torch.ones(1)],
        [torch.eye(6), torch.zeros(1, 2, 3), torch.ones(1)],
        [torch.eye(6), torch.zeros(6, 1), torch.ones(1, 1, 1)],
        [torch.eye(6), torch.full((6, 1), math.inf), torch.ones(1)],
        [torch.eye(6), torch.zeros(6, 1), torch.zeros(1)],
        [torch.eye(6)[None, None].expand(2, 1, 6, 6), torch.zeros(2, 1, 6, 1), torch.ones(2, 1)],
        [torch.eye(6)[None, None].expand(1, 2, 6, 6), torch.zeros(1, 3, 6, 1), torch.ones(1, 3)],
        [torch.eye(6, dtype=torch.int64), torch.zeros(6, 1), torch.ones(1)],
    ):
        with pytest.raises(ValueError):
            ec(bad)
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match='device'):
            ec([torch.eye(6), torch.zeros(6, 1, device='cuda'), torch.ones(1)])
    with pytest.raises(ValueError, match='spacing'):
        qec.KnillGKP(0, 1, 2, spacing=1e-50)(dqp.BosonicState('vac', nmode=3).float())
    dqp.set_kappa(0.0)
    with pytest.raises(ValueError, match='kappa'):
        ec(dqp.BosonicState('vac', nmode=3))
    assert torch.equal(torch.random.get_rng_state(), rng)
