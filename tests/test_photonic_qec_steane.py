"""Independent conditional-state and replay tests for square GKP correction."""

import math
import pickle

import pytest
import torch

import deepquantum as dq
import deepquantum.photonic as dqp
from deepquantum.photonic import qec

pytestmark = pytest.mark.usefixtures('gkp_units')
DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


def test_qec_public_api():
    assert set(qec.__all__) == {
        'SteaneGKP',
        'KnillGKP',
        'KnillMeasurementError',
        'KnillRecord',
        'gkp_decode',
        'DecodeResult',
        'GaussianShiftDecoder',
    }


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.float, torch.double])
def test_decode_snapshots_reused_measurement_buffer(device, dtype):
    buffer = torch.tensor([0.25, 0.0, -0.3, 0.0], dtype=dtype, device=device)
    samples = buffer[::2]
    original = samples.clone()
    result = qec.gkp_decode(samples, spacing=2.0)
    buffer.fill_(0.75)
    assert isinstance(result, qec.DecodeResult)
    assert not result.feedback_applied
    torch.testing.assert_close(result.samples, original)
    torch.testing.assert_close(result.syndrome, result.samples)
    torch.testing.assert_close(result.displacement, -result.samples)


def test_decode_snapshot_preserves_gradients():
    samples = torch.tensor([0.25, -0.3], dtype=torch.double, requires_grad=True)
    result = qec.gkp_decode(samples, spacing=2.0, gain=0.8)
    result.displacement.sum().backward()
    torch.testing.assert_close(samples.grad, torch.full_like(samples, -0.8))


@pytest.mark.parametrize('device', DEVICES)
def test_gkp_decode_half_open_interval(device):
    values = torch.tensor([[-3.0, -1.0, -0.3], [0.25, 1.0, 3.0]], dtype=torch.double, device=device)
    values[1, 0] = torch.nextafter(values[1, 1], values[1, 0])
    record = qec.gkp_decode(values, spacing=2.0, gain=0.4)
    expected = values.new_tensor([[-1.0, -1.0, -0.3], [values[1, 0].item(), -1.0, -1.0]])
    torch.testing.assert_close(record.syndrome, expected)
    torch.testing.assert_close(record.displacement, -0.4 * expected)
    assert record.spacing == 2.0 and record.gain == 0.4
    assert qec.gkp_decode(1.25, spacing=1).displacement.item() == -0.25
    assert qec.gkp_decode([1, -1], spacing=2).syndrome.tolist() == [-1.0, -1.0]


@pytest.mark.parametrize('dtype', [torch.float, torch.double])
@pytest.mark.parametrize('spacing', [math.sqrt(math.pi), math.sqrt(2 * math.pi), 1.7])
def test_gkp_decode_ties_and_neighbours(dtype, spacing):
    ties = torch.arange(-600.5, 601, dtype=dtype) * spacing
    sides = torch.stack([ties.nextafter(ties - 1), ties, ties.nextafter(ties + 1)])
    record = qec.gkp_decode(sides, spacing)
    torch.testing.assert_close(record.samples, sides, rtol=0, atol=0)
    replay = qec.gkp_decode(record.samples, record.spacing)
    torch.testing.assert_close(replay.displacement, record.displacement, rtol=0, atol=0)
    left, exact, right = record.syndrome
    assert (left > 0).all() and (right < 0).all()
    assert (left < 0.5 * spacing).all() and (right >= -0.5 * spacing).all()
    torch.testing.assert_close(exact, torch.full_like(exact, -0.5 * spacing), rtol=0, atol=0)
    # A Python list loses the measurement dtype, which matters at a half-grid boundary.
    restored = torch.tensor(record.samples.tolist(), dtype=record.samples.dtype)
    replay = qec.gkp_decode(restored, record.spacing, record.gain)
    torch.testing.assert_close(replay.displacement, record.displacement, rtol=0, atol=0)
    if dtype == torch.double:
        replay = qec.gkp_decode(ties.tolist(), spacing)
        torch.testing.assert_close(replay.syndrome, exact, rtol=0, atol=0)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_gkp_decode_distant_lattice_sites(device, dtype):
    # At this index adding 0.5 rounds back to the integer itself.
    site = 1 / torch.finfo(dtype).eps
    samples = torch.tensor([-site, site, site + 1, site + 2], dtype=dtype, device=device)
    record = qec.gkp_decode(samples, spacing=1.0)
    torch.testing.assert_close(record.syndrome, torch.zeros_like(samples), rtol=0, atol=0)
    torch.testing.assert_close(record.displacement, torch.zeros_like(samples), rtol=0, atol=0)
    # A large reading need not land on a grid site for a different spacing.
    residual = qec.gkp_decode(samples, spacing=0.75).syndrome
    expected = samples.new_tensor([math.remainder(x, 0.75) for x in samples.tolist()])
    torch.testing.assert_close(residual, expected, rtol=0, atol=0)


def test_gkp_decode_extreme_readings():
    samples = torch.full((32,), torch.finfo(torch.double).max, dtype=torch.double)
    samples[::2].neg_()
    record = qec.gkp_decode(samples, spacing=0.125)
    torch.testing.assert_close(record.syndrome, torch.zeros_like(samples), rtol=0, atol=0)
    for spacing in (1e-46, 1e40):
        with pytest.raises(ValueError, match='spacing'):
            qec.gkp_decode(torch.tensor(0.0, dtype=torch.float), spacing)


@pytest.mark.parametrize(
    'field, value',
    [
        ('spacing', 0.0),
        ('spacing', -1.0),
        ('gain', math.inf),
        ('samples', math.nan),
        ('samples', True),
        ('samples', 1j),
        ('spacing', math.inf),
    ],
)
def test_gkp_decode_invalid(field, value):
    args = dict(samples=0.5, spacing=1.0, gain=0.8)
    args[field] = value
    with pytest.raises(ValueError, match=field):
        qec.gkp_decode(**args)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('hbar', [1.0, 2.0])
def test_steane_gkp_round_and_replay(device, hbar, monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', hbar)
    torch.manual_seed(27)
    cir = dq.QumodeCircuit(3, 'vac', backend='bosonic', cutoff=13)
    params = dict(phi=0.0, epsilon=0.32, amp_cutoff=0.005)
    cir.gkp(0, theta=0.0, **params)
    cir.gkp(1, theta=math.pi / 2, **params)
    cir.gkp(2, theta=0.0, **params)
    cir.loss_t(0, 0.8)
    joint = cir.to(device)()
    ec = qec.SteaneGKP(data_wire=0, q_ancilla_wire=1, p_ancilla_wire=2)
    state, record = ec(joint)
    assert type(state) is dqp.BosonicState and state.nmode == 1
    assert isinstance(record, qec.DecodeResult) and record.samples.shape == (2,)
    assert cir.cutoff == 13
    assert record.spacing == pytest.approx(math.sqrt(math.pi * hbar))
    assert (dqp.hbar, dqp.kappa) == (hbar, 2**-0.5)
    assert record.feedback_applied
    assert state.cov.device == record.samples.device == joint[0].device
    assert state.cov.shape == (1, 1, 2, 2)
    torch.testing.assert_close(state.weight.sum(), state.weight.new_tensor(1.0))
    replay = qec.gkp_decode(record.samples, spacing=record.spacing, gain=record.gain)
    assert not replay.feedback_applied
    torch.testing.assert_close(record.displacement, replay.displacement)
    # A later native optical circuit must accept the returned state directly.
    tail = dq.QumodeCircuit(1, state)
    tail.x(0, inputs=state.cov.new_tensor(0.25))
    cov, mean, weight = tail.to(device)()
    torch.testing.assert_close(cov, state.cov)
    torch.testing.assert_close(mean, state.mean + state.mean.new_tensor([[0.25], [0.0]]))
    torch.testing.assert_close(weight, state.weight)


@pytest.mark.parametrize('wires', [(0, 1, 2), (3, 0, 4), (2, 4, 1)])
@pytest.mark.parametrize('hbar,kappa', [(1.0, 2**-0.5), (2.0, 2**-0.5), (2.0, 0.5)])
def test_steane_conditional_mixture_and_reference_modes(wires, hbar, kappa, set_photonic_units):
    """Condition the two measured linear combinations analytically, without the circuit implementation."""
    set_photonic_units(hbar, kappa)
    torch.manual_seed(42)
    n = 5
    data, aq, ap = wires
    keep = [i for i in range(n) if i not in (aq, ap)]
    ref = next(w for w in keep if w != data)
    source = dq.QumodeCircuit(n, 'vac', backend='bosonic')
    source.s2([ref, data], r=0.43, theta=0.2)
    cov = source.double()()[0].reshape(2 * n, 2 * n)
    means = torch.linspace(-0.5, 0.8, 4 * n, dtype=torch.double).reshape(2, 2 * n)
    prior = cov.new_tensor([0.35, 0.65])
    joint = dqp.BosonicState([cov, means + 0j, prior + 0j], cutoff=7)
    ec = qec.SteaneGKP(*wires, spacing=1.7, gain=0.6)
    out, record = ec(joint)
    assert out.nmode == n - 2 and out.cutoff == 7
    assert record.spacing == 1.7
    # In input coordinates the two commuting readouts are q_a + q_d
    # and p_b + p_d - p_a. The uncorrected data are q_d - q_b and p_d - p_a.
    eye = torch.eye(2 * n, dtype=torch.double)
    obs = torch.stack([eye[aq] + eye[data], eye[n + ap] + eye[n + data] - eye[n + aq]])
    rest = eye[keep + [n + i for i in keep]]
    i, j = keep.index(data), len(keep) + keep.index(data)
    rest[i] -= eye[ap]
    rest[j] -= eye[n + aq]
    noise = obs @ cov @ obs.T
    cross = rest @ cov @ obs.T
    update = torch.linalg.solve(noise, cross.T)
    expected_cov = rest @ cov @ rest.T - cross @ update
    delta = record.samples - means @ obs.T
    expected_mean = means @ rest.T + delta @ update
    residual = (record.samples + 1.7 / 2) % 1.7 - 1.7 / 2
    torch.testing.assert_close(record.syndrome, residual)
    expected_mean[:, [i, j]] -= 0.6 * residual
    likelihood = (-0.5 * (delta * torch.linalg.solve(noise, delta.T).T).sum(-1)).exp()
    posterior = prior * likelihood
    posterior /= posterior.sum()
    torch.testing.assert_close(out.cov, expected_cov.expand_as(out.cov), atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(out.mean[0, :, :, 0], expected_mean + 0j, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(out.weight[0], posterior + 0j, atol=1e-11, rtol=1e-11)


def test_steane_circuit_matches_joint_state():
    cir = dq.QumodeCircuit(3, 'vac', backend='bosonic', cutoff=9)
    for wire, label in enumerate(('+i', '+', '0')):
        cir.gkp(wire, label=label, epsilon=0.7, amp_cutoff=1e-5)
    cir.loss_t(0, 0.9)
    ec = qec.SteaneGKP(0, 1, 2)
    with pytest.raises(MemoryError):
        qec.SteaneGKP(0, 1, 2, max_bytes=1)(cir)
    assert cir.state is None
    joint = dqp.BosonicState(cir(), cutoff=cir.cutoff)
    cir(state=dqp.BosonicState('vac', nmode=3))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(19)
        expected, ref = ec(joint)
        torch.default_generator.manual_seed(19)
        out, result = ec(cir)
    assert out.cutoff == 9 and len(cir.operators) == 1 and not cir.measurements
    torch.testing.assert_close(result.samples, ref.samples)
    torch.testing.assert_close(result.displacement, ref.displacement)
    torch.testing.assert_close((out.cov, out.mean, out.weight), (expected.cov, expected.mean, expected.weight))


@pytest.mark.parametrize('axis', [0, 3])
def test_steane_replay_rejects_negative_density(axis):
    # At zero the negative component dominates either the first or the second readout.
    mean = torch.zeros(2, 6)
    mean[1, axis] = 5
    joint = [torch.eye(6), mean, torch.tensor([-1.0, 2.0])]
    with pytest.raises(ValueError, match='density'):
        qec.SteaneGKP(0, 1, 2)(joint, samples=(0.0, 0.0))


def test_steane_signed_gkp_conditioning():
    """Condition signed GKP terms analytically at the sampled readouts."""
    torch.manual_seed(27)
    cir = dq.QumodeCircuit(3, 'vac', backend='bosonic')
    for wire, theta in enumerate((0.0, math.pi / 2, 0.0)):
        cir.gkp(wire, theta=theta, phi=0.0, epsilon=0.32, amp_cutoff=0.2)
    joint = cir.double()()
    cov, mean, weight = joint
    assert (weight.real < 0).any()
    out, record = qec.SteaneGKP(0, 1, 2)(joint)

    # Each term has covariance v I. The independent readouts have variances 2v and 3v.
    v = cov[0, 0, 0, 0]
    qd, qa, qb, pd, pa, pb = mean[0, :, :, 0].real.unbind(-1)
    dq_obs = record.samples[0] - (qd + qa)
    dp_obs = record.samples[1] - (pd - pa + pb)
    posterior = weight[0] * (-(dq_obs.square() / 2 + dp_obs.square() / 3) / (2 * v)).exp()
    expected_cov = v * cov.new_tensor([[1.5, 0], [0, 2 / 3]])
    expected_mean = torch.stack([qd - qb + dq_obs / 2, pd - pa + 2 * dp_obs / 3], dim=-1)
    spacing = math.sqrt(math.pi)
    expected_mean -= (record.samples + spacing / 2) % spacing - spacing / 2
    torch.testing.assert_close(out.cov, expected_cov.expand_as(out.cov), atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(out.mean[0, :, :, 0], expected_mean + 0j, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(out.weight[0], posterior / posterior.sum(), atol=1e-11, rtol=1e-11)


def test_steane_shared_covariance_with_fresh_ancillas():
    torch.manual_seed(124)
    params = dict(phi=0.0, epsilon=0.7, amp_cutoff=0.2)
    data = dqp.GKPStateBosonic(theta=0.0, **params).double()
    ec = qec.SteaneGKP(0, 1, 2)
    for _ in range(2):
        plus = dqp.GKPStateBosonic(theta=math.pi / 2, **params).double()
        zero = dqp.GKPStateBosonic(theta=0.0, **params).double()
        joint = dq.QumodeCircuit(3, [data, plus, zero], backend='bosonic').init_state
        ncomb = data.weight.shape[1] * plus.weight.shape[1] * zero.weight.shape[1]
        assert ncomb > 1 and joint.cov.shape[1] == 1
        data, _ = ec(joint)
        assert data.cov.shape == (1, 1, 2, 2)
        assert data.mean.shape == (1, ncomb, 2, 1)
        assert data.weight.shape == (1, ncomb)
        torch.testing.assert_close(data.weight.sum(), data.weight.new_tensor(1.0))


def test_steane_preserves_distinct_covariances():
    torch.manual_seed(124)
    variances = torch.tensor([0.5, 1.0], dtype=torch.double)
    cov = variances[:, None, None] * torch.eye(6, dtype=torch.double)
    mean = torch.zeros(2, 6, dtype=torch.cdouble)
    weight = torch.tensor([0.5, 0.5], dtype=torch.cdouble)
    joint = dqp.BosonicState([cov, mean, weight])
    out, _ = qec.SteaneGKP(0, 1, 2)(joint)
    # Independent equal-variance modes give Var(q|q_readout) = v/2 + v and Var(p|p_readout) = 2v/3.
    expected = torch.stack((1.5 * variances, 2 * variances / 3), dim=-1).diag_embed()
    torch.testing.assert_close(out.cov[0], expected)


@pytest.mark.parametrize('hbar,kappa,scale', [(2.0, 2**-0.5, math.sqrt(2)), (2.0, 0.5, 2.0)])
def test_steane_default_spacing_follows_circuit(hbar, kappa, scale, set_photonic_units):
    ec = qec.SteaneGKP(0, 1, 2)
    results = []
    for h, k in ((1.0, 2**-0.5), (hbar, kappa)):
        set_photonic_units(h, k)
        torch.manual_seed(27)
        cir = dq.QumodeCircuit(3, 'vac', backend='bosonic')
        torch.testing.assert_close(cir.init_state.cov[0, 0], torch.eye(6) * h / (4 * k**2))
        cir.s2([0, 2], r=0.43, theta=0.2)
        cir.loss_t(0, 0.8)
        results.append(ec(cir.double()()))
    (reference, a), (scaled, b) = results
    assert a.spacing == math.sqrt(math.pi)
    assert b.spacing == pytest.approx(scale * a.spacing)
    for key in ('samples', 'syndrome', 'displacement'):
        torch.testing.assert_close(getattr(b, key) / scale, getattr(a, key))
    torch.testing.assert_close(scaled.cov / scale**2, reference.cov)
    torch.testing.assert_close(scaled.mean / scale, reference.mean)
    torch.testing.assert_close(scaled.weight, reference.weight)
    # The original record must replay exactly after the global settings change.
    replay = qec.gkp_decode(a.samples, a.spacing, a.gain)
    torch.testing.assert_close(replay.displacement, a.displacement, rtol=0, atol=0)


@pytest.mark.parametrize('cov_dtype', [torch.float, torch.double])
@pytest.mark.parametrize('mean_dtype', [torch.float, torch.double])
@pytest.mark.parametrize('real_mean,real_weight', [(True, False), (False, True), (True, True)])
def test_steane_real_inputs_match_complex(cov_dtype, mean_dtype, real_mean, real_weight):
    cov = torch.eye(6, dtype=cov_dtype) / 2
    mean = torch.linspace(-0.5, 0.8, 12, dtype=mean_dtype).reshape(2, 6)
    weight = cov.new_tensor([0.35, 0.65])
    state = dqp.BosonicState([cov, mean if real_mean else mean + 0j, weight if real_weight else weight + 0j])
    original = [t.clone() for t in (state.cov, state.mean, state.weight)]
    ec = qec.SteaneGKP(0, 1, 2)
    torch.manual_seed(42)
    out, record = ec(state)
    torch.manual_seed(42)
    dtype = torch.double if torch.double in (cov_dtype, mean_dtype) else torch.float
    expected, reference = ec(dqp.BosonicState([cov.to(dtype), mean.to(dtype) + 0j, weight.to(dtype) + 0j]))
    torch.testing.assert_close([state.cov, state.mean, state.weight], original, atol=0, rtol=0)
    torch.testing.assert_close(record.samples, reference.samples)
    for key in ('cov', 'mean', 'weight'):
        torch.testing.assert_close(getattr(out, key), getattr(expected, key))


@pytest.mark.parametrize('dtype', [torch.float32, torch.long])
def test_steane_integer_inputs(dtype):
    dqp.set_hbar(2.0)
    ec = qec.SteaneGKP(0, 1, 2)
    terms = [torch.eye(6, dtype=dtype), torch.zeros(6, 1, dtype=torch.long), torch.tensor([1])]
    with torch.random.fork_rng(devices=[]):
        _, reference = ec(dqp.BosonicState('vac', nmode=3).float())
    for state in (terms, dqp.BosonicState(terms)):
        with torch.random.fork_rng(devices=[]):
            _, record = ec(state)
        torch.testing.assert_close(record.samples, reference.samples)


def test_steane_zero_gain_marks_feedback_applied():
    _, record = qec.SteaneGKP(0, 1, 2, gain=0.0)(dqp.BosonicState('vac', nmode=3))
    assert record.feedback_applied and not record.displacement.any()
    assert not qec.gkp_decode(record.samples, record.spacing, record.gain).feedback_applied


def test_steane_keeps_input_cutoff_local():
    cir = dq.QumodeCircuit(3, 'vac', backend='bosonic', cutoff=13)
    source = dqp.BosonicState('vac', nmode=3, cutoff=13)
    cir.ps(0, source.cov.new_tensor(0.0))
    joint = cir(state=source)
    original = [t.clone() for t in joint]
    ec = qec.SteaneGKP(0, 1, 2)
    out, _ = ec(joint)
    assert out.cutoff == dqp.BosonicState('vac').cutoff == 5
    assert source.cutoff == cir.cutoff == 13
    for cutoff in (13, 7, 13):
        state = dqp.BosonicState(joint, cutoff=cutoff)
        out, _ = ec(state)
        assert type(out) is dqp.BosonicState
        assert out.cutoff == state.cutoff == cutoff
        assert source.cutoff == cir.cutoff == 13
        torch.testing.assert_close(cir.state, original)


@pytest.mark.parametrize('name,value', [('hbar', 0), ('hbar', math.nan), ('kappa', -1), ('kappa', math.inf)])
def test_steane_invalid_units(name, value, monkeypatch):
    ec = qec.SteaneGKP(0, 1, 2)
    state = dqp.BosonicState('vac', nmode=3)
    monkeypatch.setattr(dqp, name, value)
    with pytest.raises(ValueError, match=name):
        ec(state)
    assert qec.gkp_decode(0.25, spacing=1.0).syndrome.item() == 0.25


@pytest.mark.parametrize('rank', [2, 3, 4])
def test_steane_checks_original_covariance_units(rank):
    cov = (torch.eye(6) / 2).reshape((1,) * (rank - 2) + (6, 6))
    joint = [cov, torch.zeros(6, 1), torch.ones(1)]
    ec = qec.SteaneGKP(0, 1, 2)
    torch.manual_seed(17)
    _, first = ec(joint)
    dqp.set_kappa(1 / math.sqrt(2))
    torch.manual_seed(17)
    _, repeated = ec(joint)
    torch.testing.assert_close(repeated.displacement, first.displacement)
    dqp.set_kappa(0.5)
    with pytest.raises(ValueError, match='units changed'):
        ec(joint)


@pytest.mark.parametrize('protocol', [qec.SteaneGKP, qec.KnillGKP])
def test_gkp_rejects_changed_units(monkeypatch, protocol):
    monkeypatch.setattr(dqp, 'hbar', 2.0)
    ec = protocol(0, 1, 2)
    cir = dq.QumodeCircuit(3, 'vac', backend='bosonic')
    cir.loss_t(0, inputs=0.8, encode=True)
    joint = cir(torch.tensor([0.8], requires_grad=True))
    state, _ = ec(joint)
    ec(cir)
    prepared = cir.state
    monkeypatch.setattr(dqp, 'hbar', 1.0)
    # Only covariances seen by this corrector are known. A fresh state in
    # the new units can reuse dimensionless weights from an earlier run.
    for obj in (joint, dqp.BosonicState(joint), state, cir, prepared, dqp.BosonicState(prepared)):
        with pytest.raises(ValueError, match='units changed'):
            ec(obj)
    assert cir.state is prepared
    fresh = dqp.BosonicState('vac', nmode=3)
    _, result = ec([fresh.cov, fresh.mean, joint[2]])
    assert result.spacing == math.sqrt(math.pi)


def test_steane_call_independence():
    ec = qec.SteaneGKP(0, 1, 2)
    joint = dqp.BosonicState('vac', nmode=3).double()
    tensors = [joint.cov, joint.mean, joint.weight]
    original = [t.clone() for t in tensors]
    torch.manual_seed(42)
    first, before = ec(joint)
    ec(dqp.BosonicState('vac', nmode=4))
    torch.manual_seed(42)
    repeated, after = ec(tensors)
    torch.testing.assert_close(tensors, original)
    torch.testing.assert_close(before.samples, after.samples)
    torch.testing.assert_close(first.mean, repeated.mean)
    torch.testing.assert_close(first.cov, repeated.cov)
    torch.testing.assert_close(first.weight, repeated.weight)


def test_steane_round_trip_without_live_tensor_references():
    joint = dqp.BosonicState('vac', nmode=3)
    ec = qec.SteaneGKP(0, 1, 2, gain=0.75)
    ec(joint)
    restored = pickle.loads(pickle.dumps(ec))
    _, result = restored(joint)
    assert result.gain == 0.75


def test_steane_invalid_inputs():
    state = dqp.BosonicState('vac', nmode=3)
    rng = torch.get_rng_state()
    for wires in [(0, 2, 2), (1, 1, 2), (0, 1, -1), (0, True, 2), (0, 1, 2.0)]:
        with pytest.raises(ValueError, match='wire'):
            qec.SteaneGKP(*wires)
        ec = qec.SteaneGKP(0, 1, 2)
        ec.data_wire, ec.q_ancilla_wire, ec.p_ancilla_wire = wires
        with pytest.raises(ValueError, match='wire'):
            ec(state)

    ec = qec.SteaneGKP(0, 1, 2)
    with pytest.raises(ValueError, match='wire'):
        ec(dqp.BosonicState('vac', nmode=2))
    assert torch.equal(torch.get_rng_state(), rng)
    with pytest.raises(TypeError, match='Bosonic'):
        ec(dqp.GaussianState('vac', nmode=3))
    with pytest.raises(ValueError, match='single'):
        ec([s.expand(2, *s.shape[1:]) for s in [state.cov, state.mean, state.weight]])
