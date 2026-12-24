"""Independent conditional-state and replay tests for square GKP correction."""

import math
import pickle

import pytest
import torch

import deepquantum as dq
import deepquantum.photonic as dqp
from deepquantum.photonic import qec

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


def test_qec_public_api():
    assert set(qec.__all__) == {'SteaneGKP', 'gkp_decode', 'DecodeResult'}


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('hbar', [1.0, 2.0])
def test_decode_snapshots_reused_measurement_buffer(device, hbar):
    buffer = torch.tensor([0.25, 0.0, -0.3, 0.0], dtype=torch.double, device=device)
    samples = buffer[::2]
    original = samples.clone()
    result = qec.gkp_decode(samples, spacing=2.0, source_hbar=hbar)
    buffer.fill_(0.75)
    assert isinstance(result, qec.DecodeResult)
    torch.testing.assert_close(result.raw_samples, original)
    torch.testing.assert_close(result.samples, original / math.sqrt(hbar))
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
    left, exact, right = qec.gkp_decode(sides, spacing).syndrome
    assert (left > 0).all() and (right < 0).all()
    assert (left < 0.5 * spacing).all() and (right >= -0.5 * spacing).all()
    torch.testing.assert_close(exact, torch.full_like(exact, -0.5 * spacing), rtol=0, atol=0)
    if dtype == torch.double:
        replay = qec.gkp_decode(ties.tolist(), spacing)
        torch.testing.assert_close(replay.syndrome, exact, rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.float, torch.double])
def test_gkp_native_ties_and_neighbours_replay(dtype):
    spacing = math.sqrt(math.pi)
    ties = torch.arange(-600.5, 601, dtype=dtype) * math.sqrt(2 * math.pi)
    raw = torch.stack([ties.nextafter(ties - 1), ties, ties.nextafter(ties + 1)])
    record = qec.gkp_decode(raw, spacing, source_hbar=2.0)
    left, exact, right = record.syndrome
    assert (left > 0).all() and (right < 0).all()
    torch.testing.assert_close(exact, torch.full_like(exact, -0.5 * spacing), rtol=0, atol=0)
    torch.testing.assert_close(record.raw_samples, raw, rtol=0, atol=0)
    replay = qec.gkp_decode(record.samples, record.spacing)
    torch.testing.assert_close(replay.displacement, record.displacement, rtol=0, atol=0)


@pytest.mark.parametrize(
    'field, value',
    [
        ('spacing', 0.0),
        ('spacing', -1.0),
        ('gain', math.inf),
        ('samples', math.nan),
        ('source_hbar', 0),
        ('source_hbar', math.nan),
        ('source_kappa', -1),
        ('source_kappa', math.inf),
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
    monkeypatch.setattr(dqp, 'kappa', 2**-0.5)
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
    assert record.spacing == pytest.approx(math.sqrt(math.pi))
    assert (record.hbar, record.kappa) == (1.0, 2**-0.5)
    assert (record.source_hbar, record.source_kappa) == (dqp.hbar, dqp.kappa) == (hbar, 2**-0.5)
    torch.testing.assert_close(record.raw_samples, record.samples * math.sqrt(hbar))
    torch.testing.assert_close(record.native_displacement, record.displacement * math.sqrt(hbar))
    assert state.cov.device == record.samples.device == joint[0].device
    assert state.cov.shape[-2:] == (2, 2)
    torch.testing.assert_close(state.weight.sum(), state.weight.new_tensor(1.0))
    replay = qec.gkp_decode(record.samples, spacing=record.spacing, gain=record.gain)
    torch.testing.assert_close(record.displacement, replay.displacement)
    # A later native optical circuit must accept the returned state directly.
    tail = dq.QumodeCircuit(1, state)
    tail.x(0, inputs=state.cov.new_tensor(0.25))
    cov, mean, weight = tail.to(device)()
    torch.testing.assert_close(cov, state.cov)
    torch.testing.assert_close(mean, state.mean + state.mean.new_tensor([[0.25], [0.0]]))
    torch.testing.assert_close(weight, state.weight)


@pytest.mark.parametrize('wires', [(0, 1, 2), (3, 0, 4), (2, 4, 1)])
@pytest.mark.parametrize('hbar,kappa,unit', [(1.0, 2**-0.5, 1.0), (2.0, 2**-0.5, math.sqrt(2)), (2.0, 0.5, 2.0)])
def test_steane_conditional_mixture_and_reference_modes(wires, hbar, kappa, unit, monkeypatch):
    """Condition the two measured linear combinations analytically, without the circuit implementation."""
    monkeypatch.setattr(dqp, 'hbar', hbar)
    monkeypatch.setattr(dqp, 'kappa', kappa)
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
    delta = record.raw_samples - means @ obs.T
    expected_mean = means @ rest.T + delta @ update
    native_spacing = 1.7 * unit
    native_residual = (record.raw_samples + native_spacing / 2) % native_spacing - native_spacing / 2
    torch.testing.assert_close(record.syndrome, native_residual / unit)
    expected_mean[:, [i, j]] -= 0.6 * native_residual
    likelihood = (-0.5 * (delta * torch.linalg.solve(noise, delta.T).T).sum(-1)).exp()
    posterior = prior * likelihood
    posterior /= posterior.sum()
    torch.testing.assert_close(out.cov, expected_cov.expand_as(out.cov), atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(out.mean[0, :, :, 0], expected_mean + 0j, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(out.weight[0], posterior + 0j, atol=1e-11, rtol=1e-11)


def test_steane_native_and_canonical_runs_match(monkeypatch):
    ec = qec.SteaneGKP(0, 1, 2)
    results = []
    monkeypatch.setattr(dqp, 'kappa', 2**-0.5)
    for hbar in (2.0, 1.0):
        monkeypatch.setattr(dqp, 'hbar', hbar)
        torch.manual_seed(27)
        cir = dq.QumodeCircuit(3, 'vac', backend='bosonic')
        torch.testing.assert_close(cir.init_state.cov[0, 0], torch.eye(6) * (hbar / 2))
        cir.s2([0, 2], r=0.43, theta=0.2)
        cir.loss_t(0, 0.8)
        state, record = ec(cir.double()())
        results.append((state, record))
    (native, a), (canonical, b) = results
    for key in ('samples', 'syndrome', 'displacement'):
        torch.testing.assert_close(getattr(a, key), getattr(b, key))
    torch.testing.assert_close(native.cov / 2, canonical.cov)
    torch.testing.assert_close(native.mean / math.sqrt(2), canonical.mean)
    torch.testing.assert_close(native.weight, canonical.weight)
    # Replaying raw readings after switching units only uses the frozen calibration.
    replay = qec.gkp_decode(a.raw_samples, a.spacing, a.gain, source_hbar=a.source_hbar, source_kappa=a.source_kappa)
    torch.testing.assert_close(replay.native_displacement, a.native_displacement)
    torch.testing.assert_close(replay.displacement, b.displacement)


def test_steane_keeps_input_cutoff_local():
    cir = dq.QumodeCircuit(3, 'vac', backend='bosonic', cutoff=13)
    source = dqp.BosonicState('vac', nmode=3, cutoff=13)
    cir.ps(0, source.cov.new_tensor(0.0))
    joint = cir(state=source)
    original = [t.clone() for t in joint]
    ec = qec.SteaneGKP(0, 1, 2)
    ec(joint)
    for cutoff in (13, 7, 13):
        state = dqp.BosonicState(joint, cutoff=cutoff)
        out, _ = ec(state)
        assert type(out) is dqp.BosonicState
        assert out.cutoff == state.cutoff == cutoff
        assert source.cutoff == cir.cutoff == 13
        torch.testing.assert_close(cir.state, original)


def test_steane_rejects_changed_units(monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', 2.0)
    ec = qec.SteaneGKP(0, 1, 2)
    cir = dq.QumodeCircuit(3, 'vac', backend='bosonic')
    cir.loss_t(0, inputs=0.8, encode=True)
    joint = cir(torch.tensor([0.8], requires_grad=True))
    state, _ = ec(joint)
    monkeypatch.setattr(dqp, 'hbar', 1.0)
    # Only covariances seen by this corrector are known. A fresh state in
    # the new units can reuse dimensionless weights from an earlier run.
    for obj in (joint, dqp.BosonicState(joint), state):
        with pytest.raises(ValueError, match='units changed'):
            ec(obj)
    fresh = dqp.BosonicState('vac', nmode=3)
    _, result = ec([fresh.cov, fresh.mean, joint[2]])
    assert result.source_hbar == 1.0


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
    for wires in [(0, 0, 1), (0, 1, -1), (0, 1, True), (1, 2, 2.5)]:
        with pytest.raises(ValueError, match='wire'):
            qec.SteaneGKP(*wires)
    ec = qec.SteaneGKP(0, 1, 2)
    with pytest.raises(ValueError, match='wire'):
        ec(dqp.BosonicState('vac', nmode=2))
    with pytest.raises(TypeError, match='Bosonic'):
        ec(dqp.GaussianState('vac', nmode=3))
    state = dqp.BosonicState('vac', nmode=3)
    with pytest.raises(ValueError, match='single'):
        ec([s.expand(2, *s.shape[1:]) for s in [state.cov, state.mean, state.weight]])
