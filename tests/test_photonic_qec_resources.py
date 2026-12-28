"""Finite-energy GKP preparations, Bell pairs, and independent Bosonic products."""

import math

import numpy as np
import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic import qec
from deepquantum.photonic.qec.resources import gkp_bell, join_modes, prepare_gkp


@pytest.fixture(autouse=True)
def canonical_units(monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', 1.0)
    monkeypatch.setattr(dqp, 'kappa', 2**-0.5)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.double)
        yield
    finally:
        torch.set_default_dtype(previous)


def _moments(state):
    circuit = dqp.QumodeCircuit(state.nmode, state)
    circuit()
    cov, mean = circuit.quadrature_moments()
    return cov[0], mean[0, :, 0]


def _characteristic(state, probes):
    phase = state.mean[0, :, :, 0] @ (1j * probes.T)
    variance = ((probes @ state.cov[0]) * probes).sum(-1)
    return state.weight[0] @ (phase - variance / 2).exp()


def test_bloch_input_matches_native_gkp():
    angles = (1.14, 0.7)
    state = prepare_gkp(angles, epsilon=0.32)
    native = dqp.GKPState(*angles, epsilon=0.32, amp_cutoff=1e-5)
    torch.testing.assert_close((state.cov, state.mean, state.weight), (native.cov, native.mean, native.weight))


@pytest.mark.parametrize('db', [8, 10, 12, 15])
@pytest.mark.parametrize('hbar,kappa', [(1.0, 2**-0.5), (2.0, 2**-0.5), (2.0, 0.5)])
def test_qunaught_symmetry_and_units(db, hbar, kappa, monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', hbar)
    monkeypatch.setattr(dqp, 'kappa', kappa)
    unit = math.sqrt(hbar / 2) / kappa
    t = 10 ** (-db / 10)
    epsilon = math.atanh(t)
    state = prepare_gkp('qunaught', squeezing_db=db, amp_cutoff=1e-13)
    torch.testing.assert_close(state.weight.sum(), state.weight.new_tensor(1.0))
    assert (state.weight.real < 0).any()
    centers = state.mean.real.abs()
    assert centers[centers > 0].min().item() == pytest.approx(unit * math.sqrt(math.pi / 2) / math.cosh(epsilon))
    torch.testing.assert_close(state.cov[0, 0], torch.eye(2) * unit**2 * t / 2, atol=1e-12, rtol=0)
    chi = _characteristic(state, torch.tensor([[0.31, 0.45], [-0.45, 0.31]]) / unit)
    torch.testing.assert_close(chi[0], chi[1], atol=1e-10, rtol=0)
    torch.testing.assert_close(
        _moments(prepare_gkp('qunaught', epsilon=epsilon, amp_cutoff=1e-11)), _moments(state), atol=1e-7, rtol=0
    )


def test_equivalent_damping_parameters():
    both = prepare_gkp('+i', epsilon=math.atanh(0.1), squeezing_db=10, amp_cutoff=1e-9)
    db_only = prepare_gkp('+i', squeezing_db=10, amp_cutoff=1e-9)
    torch.testing.assert_close(_moments(both), _moments(db_only))


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_bell_preparation_under_autocast(device):
    torch.set_default_dtype(torch.float32)
    eps = torch.tensor(0.32, device=device)
    for method in ('qunaught_bs', 'controlled'):
        reference = gkp_bell(method=method, epsilon=eps)
        with torch.autocast(device):
            bell = gkp_bell(method=method, epsilon=eps)
        assert bell.cov.dtype == torch.float32 and bell.cov.device == eps.device
        torch.testing.assert_close(
            (bell.cov, bell.mean, bell.weight), (reference.cov, reference.mean, reference.weight)
        )


def test_resource_validation():
    invalid = [
        ('foo', {'epsilon': 0.2}, 'label'),
        ((0.2,), {'epsilon': 0.2}, 'label|theta'),
        ((torch.ones(2), 0.0), {'epsilon': 0.2}, 'theta'),
        ((0.0, math.nan), {'epsilon': 0.2}, 'phi'),
        ('0', {}, 'epsilon'),
        ('+', {'epsilon': 0.2, 'squeezing_db': 10}, 'epsilon'),
        ('0', {'epsilon': -1.0}, 'epsilon'),
        ('0', {'squeezing_db': -5.0}, 'squeezing_db'),
        ('0', {'epsilon': 0.2, 'cutoff': 0}, 'cutoff'),
        ('qunaught', {'epsilon': 0.2, 'max_bytes': False}, 'max_bytes'),
        ('qunaught', {'squeezing_db': math.inf}, 'squeezing_db'),
        ('qunaught', {'epsilon': 0.2, 'amp_cutoff': 0.0}, 'amp_cutoff'),
        ('+', {'epsilon': 0.2, 'amp_cutoff': 1.0}, 'amp_cutoff'),
    ]
    for label, params, field in invalid:
        with pytest.raises(ValueError, match=field):
            prepare_gkp(label, **params)
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match='device'):
            prepare_gkp((torch.tensor(0.2, device='cuda'), torch.tensor(0.1)), epsilon=0.3)


def test_resource_truncation():
    dqp.set_hbar(2.0)
    for label in ('qunaught', '+i', (2.25, math.pi)):
        with pytest.raises(ValueError, match='amp_cutoff'):
            prepare_gkp(label, squeezing_db=10, amp_cutoff=0.1)
    for method in ('qunaught_bs', 'controlled'):
        with pytest.raises(ValueError, match='amp_cutoff'):
            gkp_bell(method=method, squeezing_db=10, amp_cutoff=1e-4)
    assert _moments(prepare_gkp((2.25, math.pi), epsilon=2.0, amp_cutoff=1e-10))[0].det() >= 1
    # At 10 dB a coarse qunaught grid gives negative density near 1.75.
    state = prepare_gkp('qunaught', squeezing_db=10)
    for phi in (0.0, math.pi / 2):
        density = state.marginal(0, phi=phi, xrange=[1.5, 2.0], npoints=3, plot=False)
        assert (density >= 0).all()


def test_gkp_normalization_under_cancellation():
    dqp.set_hbar(2.0)
    angles = (3 * math.pi / 4, math.pi)
    with pytest.raises(ValueError, match='normalization'):
        prepare_gkp(angles, epsilon=3.3)
    state = prepare_gkp(angles, epsilon=3.3, amp_cutoff=1e-12)
    assert (state.marginal(0, xrange=[0.7, 1.2], npoints=5, plot=False) >= 0).all()
    # Cancellation must not introduce spurious covariance skew during conditioning.
    joint = join_modes(state, gkp_bell(epsilon=0.32))
    qec.KnillGKP(0, 1, 2)._run(joint, samples=torch.tensor([4.1, 0.2]))
    torch.set_default_dtype(torch.float32)
    with pytest.raises(ValueError, match='normalization'):
        prepare_gkp(angles, epsilon=3.3, amp_cutoff=1e-12)


def test_resource_damping_and_unit_limits(monkeypatch):
    torch.set_default_dtype(torch.float)
    for label, damping in [('0', 1e-8), ('qunaught', torch.finfo(torch.float32).tiny)]:
        with pytest.raises(MemoryError, match='grid'):
            prepare_gkp(label, epsilon=damping, max_bytes=1024)
    for scalar in (float, np.float32, torch.tensor):
        monkeypatch.setattr(dqp, 'kappa', scalar(0.7))
        state = prepare_gkp('0', epsilon=0.32)
        torch.testing.assert_close(state.cov[0, 0], torch.eye(2) * (math.tanh(0.32) / (4 * 0.7**2)))
    monkeypatch.setattr(dqp, 'kappa', 1e25)
    with pytest.raises(ValueError, match='variance'):
        prepare_gkp('qunaught', epsilon=0.32)
    monkeypatch.setattr(dqp, 'hbar', 0.0)
    with pytest.raises(ValueError, match='hbar'):
        prepare_gkp('0', epsilon=0.32)


@pytest.mark.parametrize('method', ['qunaught_bs', 'controlled'])
@pytest.mark.parametrize('threshold', [1e-5, 1e-7])
def test_bell_preparation_and_logical_correlations(method, threshold):
    params = dict(epsilon=0.32, amp_cutoff=threshold, cutoff=7)
    if method == 'controlled':
        labels = ('+', '0')
        sym = torch.tensor([[1.0, 0, 0, 0], [1.0, 1, 0, 0], [0.0, 0, 1, -1], [0.0, 0, 0, 1]])
    else:
        labels = ('qunaught', 'qunaught')
        bs = torch.tensor([[1.0, -1.0], [1.0, 1.0]]) / math.sqrt(2)
        sym = torch.block_diag(bs, bs)
    first, second = (prepare_gkp(label, **params) for label in labels)
    bell = gkp_bell(method=method, **params)
    assert isinstance(bell, dqp.BosonicState) and bell.nmode == 2 and bell.cutoff == 7
    torch.testing.assert_close(bell.weight.sum(), bell.weight.new_tensor(1.0), atol=1e-10, rtol=0)
    order = [0, 2, 1, 3]
    cov = torch.block_diag(_moments(first)[0], _moments(second)[0])[order][:, order]
    torch.testing.assert_close(_moments(bell)[0], sym @ cov @ sym.T, atol=1e-10, rtol=0)
    probes = math.sqrt(math.pi) * torch.tensor(
        [[1.0, -1, 0, 0], [0.0, 0, 1, 1], [1.0, -1, 1, 1], [0.24, 0.5, -0.6, 0.8]]
    )
    source = probes @ sym
    expected = _characteristic(first, source[:, [0, 2]]) * _characteristic(second, source[:, [1, 3]])
    actual = _characteristic(bell, probes)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=0)
    assert (actual.real[:3] > 0).all()


def test_bell_input_order():
    with pytest.raises(ValueError, match='squeezing_db'):
        gkp_bell(squeezing_db=(8,))
    with pytest.raises(ValueError, match='method'):
        gkp_bell(method='invalid', epsilon=0.3)
    levels = torch.tensor([8.0, 12.0])
    for db in (levels, levels.flip(0)):
        bell = gkp_bell(squeezing_db=tuple(db))
        variances = [_moments(prepare_gkp('qunaught', squeezing_db=x))[0][0, 0] for x in db]
        torch.testing.assert_close(_moments(bell)[0][0, 1], (variances[0] - variances[1]) / 2, atol=1e-10, rtol=0)
        controlled = gkp_bell(method='controlled', squeezing_db=tuple(db))
        cov, _ = _moments(controlled)
        torch.testing.assert_close(
            cov[0, 1], _moments(prepare_gkp('+', squeezing_db=db[0]))[0][0, 0], atol=1e-10, rtol=0
        )
        torch.testing.assert_close(
            cov[2, 3], -_moments(prepare_gkp('0', squeezing_db=db[1]))[0][1, 1], atol=1e-10, rtol=0
        )


def test_join_mode_order_and_correlations():
    circuit = dqp.QumodeCircuit(2, 'vac', backend='bosonic', cutoff=9)
    circuit.s2([0, 1], r=0.4, theta=0.3)
    correlated = dqp.BosonicState(circuit(), cutoff=9)
    data = prepare_gkp('0', epsilon=0.32, cutoff=11).float()
    # A single shared grid covariance must also combine with component-specific noise.
    noisy = dqp.BosonicState(
        [torch.stack([torch.eye(2), 2 * torch.eye(2)]), torch.ones(2, 2), torch.tensor([0.4, 0.6])]
    )
    for left, right in ((correlated, data), (data, correlated), (noisy, data)):
        joint = join_modes(left, right)
        assert joint.cutoff == left.cutoff and joint.nmode == left.nmode + right.nmode
        n, m = left.nmode, right.nmode
        order = [*range(n), *range(2 * n, 2 * n + m), *range(n, 2 * n), *range(2 * n + m, 2 * n + 2 * m)]
        cov1, mean1 = _moments(left)
        cov2, mean2 = _moments(right)
        expected = torch.block_diag(cov1, cov2)[order][:, order], torch.cat([mean1, mean2])[order]
        torch.testing.assert_close(_moments(joint), expected, atol=2e-6, rtol=2e-6)


def test_join_input_validation():
    with pytest.raises(ValueError, match='at least one'):
        join_modes()
    with pytest.raises(TypeError, match='BosonicState'):
        join_modes(dqp.GaussianState('vac'))
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match='device'):
            join_modes(dqp.BosonicState('vac'), dqp.BosonicState('vac').to('cuda'))


def test_qec_memory_limits():
    one, three = dqp.BosonicState('vac', nmode=1), dqp.BosonicState('vac', nmode=3)
    assert join_modes(one, one, max_bytes=208).nmode == 2
    for label in ('0', 'qunaught'):
        with pytest.raises(MemoryError, match=r'grid.*\d+ bytes.*1 bytes'):
            prepare_gkp(label, epsilon=0.32, max_bytes=1)
    with pytest.raises(MemoryError, match='joint'):
        gkp_bell(method='controlled', epsilon=0.32, max_bytes=32 * 1024)
    with pytest.raises(MemoryError, match='joint.*208 bytes.*207 bytes'):
        join_modes(one, one, max_bytes=207)
    with pytest.raises(MemoryError, match='measurement.*400 bytes.*399 bytes'):
        qec.KnillGKP(0, 1, 2, max_bytes=399)(three)
