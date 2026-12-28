"""Finite-energy GKP preparations, Bell pairs, and independent Bosonic products."""

import math

import numpy as np
import pytest
import torch
from scipy.linalg import eigh_tridiagonal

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


def _oscillator_reference(logical, epsilon, probes, depth):
    """Damp an ideal position comb in the number basis independently of the Wigner grid."""
    pitch = math.sqrt(math.pi if logical is not None else 2 * math.pi)
    cutoff = math.ceil(depth / epsilon)
    radius = math.ceil(math.sqrt(2 * cutoff) / pitch) + 1
    sites = np.arange(-radius, radius + 1)
    x = pitch * sites
    waves = [np.exp(-(x**2) / 2), np.sqrt(2) * x * np.exp(-(x**2) / 2)]
    for n in range(1, cutoff - 1):
        waves.append((math.sqrt(2) * x * waves[-1] - math.sqrt(n) * waves[-2]) / math.sqrt(n + 1))
    amplitudes = np.ones_like(x) if logical is None else np.asarray(logical)[sites % 2]
    ket = (np.array(waves) @ amplitudes) * np.exp(-epsilon * np.arange(cutoff))
    ket /= np.linalg.norm(ket)

    ladder = np.sqrt(np.arange(1, cutoff) / 2)
    down, up = np.append(ladder * ket[1:], 0), np.insert(ladder * ket[:-1], 0, 0)
    axes = np.stack([down + up, 1j * (up - down)])
    first = (axes @ ket.conj()).real
    cov = (axes @ axes.conj().T).real - np.outer(first, first)
    values, basis = eigh_tridiagonal(np.zeros(cutoff), ladder)
    q, p = probes.numpy().T
    phases = np.exp(-1j * np.outer(np.arctan2(p, q), np.arange(cutoff)))
    probs = abs((phases * ket) @ basis) ** 2
    chi = (probs * np.exp(1j * np.outer(np.hypot(q, p), values))).sum(axis=1)
    return torch.from_numpy(cov), torch.from_numpy(first), torch.from_numpy(chi)


def _check_single_mode(state, logical, epsilon, unit=1.0):
    assert isinstance(state, dqp.BosonicState) and state.nmode == 1
    torch.testing.assert_close(state.weight.sum(), state.weight.new_tensor(1.0), atol=1e-10, rtol=0)
    probes = math.sqrt(math.pi) * torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0], [0.23, 0.74]])
    reference = _oscillator_reference(logical, epsilon, probes, 18)
    torch.testing.assert_close(_oscillator_reference(logical, epsilon, probes, 14), reference, atol=1e-8, rtol=0)
    cov, mean = _moments(state)
    chi = _characteristic(state, probes / unit)
    torch.testing.assert_close((cov / unit**2, mean / unit, chi), reference, atol=1e-7, rtol=0)
    return chi


@pytest.mark.parametrize('label', ['0', '1', '+', '-', '+i', '-i', (0.2, -1.0), (1.14, 0.7), (2.3, -0.49)])
def test_six_states_and_bloch_phase(label):
    if isinstance(label, tuple):
        theta, phi = label
        logical = [math.cos(theta / 2), np.exp(-1j * phi) * math.sin(theta / 2)]
    else:
        logical = {'0': [1, 0], '1': [0, 1], '+': [1, 1], '-': [1, -1], '+i': [1, 1j], '-i': [1, -1j]}[label]
    state = prepare_gkp(label, epsilon=0.32, amp_cutoff=1e-13)
    chi = _check_single_mode(state, logical, 0.32)
    if label in ('+i', '-i'):
        assert chi[2].real * (1 if label == '+i' else -1) > 0.5


@pytest.mark.parametrize('db', [8, 10, 12, 15])
@pytest.mark.parametrize('hbar,kappa', [(1.0, 2**-0.5), (2.0, 2**-0.5), (2.0, 0.5)])
def test_qunaught_symmetry_and_units(db, hbar, kappa, monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', hbar)
    monkeypatch.setattr(dqp, 'kappa', kappa)
    unit = math.sqrt(hbar / 2) / kappa
    t = 10 ** (-db / 10)
    epsilon = math.atanh(t)
    state = prepare_gkp('qunaught', squeezing_db=db, amp_cutoff=1e-13)
    _check_single_mode(state, None, epsilon, unit)
    assert (state.weight.real < 0).any()
    centers = state.mean.real.abs()
    assert centers[centers > 0].min().item() == pytest.approx(unit * math.sqrt(math.pi / 2) / math.cosh(epsilon))
    torch.testing.assert_close(state.cov[0, 0], torch.eye(2) * unit**2 * t / 2, atol=1e-12, rtol=0)
    chi = _characteristic(state, torch.tensor([[0.31, 0.45], [-0.45, 0.31]]) / unit)
    torch.testing.assert_close(chi[0], chi[1], atol=1e-10, rtol=0)
    torch.testing.assert_close(
        _moments(prepare_gkp('qunaught', epsilon=epsilon, amp_cutoff=1e-11)), _moments(state), atol=1e-7, rtol=0
    )


@pytest.mark.parametrize(
    'label,damping,threshold',
    [('+i', 0.32, 1e-5), ('qunaught', 0.32, 1e-5), ('0', 0.11781174591383958, 0.1)],
)
def test_resource_precision(label, damping, threshold):
    epsilon = torch.tensor(damping, dtype=torch.double)
    reference = prepare_gkp(label, epsilon=epsilon, amp_cutoff=threshold)
    torch.set_default_dtype(torch.float)
    promoted = prepare_gkp(label, epsilon=epsilon, amp_cutoff=threshold)
    single = prepare_gkp(label, epsilon=damping, amp_cutoff=threshold)
    torch.testing.assert_close(promoted.weight, reference.weight, atol=0, rtol=0)
    assert torch.get_default_dtype() == single.cov.dtype == torch.float
    assert promoted.cov.dtype == torch.double and promoted.weight.dtype == torch.cdouble
    torch.testing.assert_close(_moments(promoted), _moments(reference), atol=1e-10, rtol=0)
    torch.testing.assert_close(_moments(single), _moments(reference), atol=2e-5, rtol=2e-5, check_dtype=False)


def test_equivalent_damping_parameters():
    both = prepare_gkp('+i', epsilon=math.atanh(0.1), squeezing_db=10, amp_cutoff=1e-9)
    db_only = prepare_gkp('+i', squeezing_db=10, amp_cutoff=1e-9)
    torch.testing.assert_close(_moments(both), _moments(db_only))


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_trainable_damping_and_resource_gradients(device):
    torch.set_default_dtype(torch.float32)
    eps = torch.nn.Parameter(torch.tensor(0.41987502, dtype=torch.float32, device=device))
    for prepare in (
        lambda e: prepare_gkp('0', epsilon=e, amp_cutoff=0.005),
        lambda e: gkp_bell(method='controlled', epsilon=e, amp_cutoff=0.005),
        lambda e: gkp_bell(method='qunaught_bs', epsilon=e, amp_cutoff=0.005),
    ):
        with torch.autocast(device):
            state = prepare(eps)
        fixed = prepare(eps.detach())
        assert state.cov.dtype == torch.float32 and state.cov.device == eps.device
        torch.testing.assert_close(
            (state.cov, state.mean, state.weight), (fixed.cov, fixed.mean, fixed.weight), rtol=0, atol=0
        )
        grad = torch.autograd.grad(state.weight.real.square().sum(), eps)[0]
        assert torch.isfinite(grad) and grad != 0

    torch.set_default_dtype(torch.double)
    params = torch.tensor([1.4, 0.8, 0.31], device=device, requires_grad=True)
    probes = params.new_tensor([[1.7, 0.4], [0.2, 1.62], [1.5, -1.4]])
    assert torch.autograd.gradcheck(
        lambda x: _characteristic(prepare_gkp((x[0], x[1]), epsilon=x[2], amp_cutoff=0.01), probes).real,
        params,
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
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
    for diff in (False, True):
        with pytest.raises(ValueError, match='normalization'):
            prepare_gkp('1', epsilon=torch.tensor(0.32, requires_grad=diff), amp_cutoff=0.5)
    for label, epsilon, cutoff in [('qunaught', 0.32, 0.9), ((2.25, math.pi), 2.0, 0.005)]:
        with pytest.raises(ValueError, match='amp_cutoff'):
            prepare_gkp(label, epsilon=epsilon, amp_cutoff=cutoff)
        assert _moments(prepare_gkp(label, epsilon=epsilon, amp_cutoff=1e-10))[0].det() >= 0.25


def test_resource_damping_and_unit_limits(monkeypatch):
    torch.set_default_dtype(torch.float)
    for label, damping in [('0', 1e-8), ('qunaught', torch.finfo(torch.float32).tiny)]:
        with pytest.raises(MemoryError, match='grid'):
            prepare_gkp(label, epsilon=damping, max_bytes=1024)
    eps = torch.tensor(100.0, requires_grad=True)
    assert torch.isfinite(torch.autograd.grad(prepare_gkp('qunaught', epsilon=eps).mean.real.sum(), eps)[0])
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
@pytest.mark.parametrize('threshold', [0.1, 0.005])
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


def test_bell_input_order_and_independent_gradients():
    with pytest.raises(ValueError, match='squeezing_db'):
        gkp_bell(squeezing_db=(8,))
    with pytest.raises(ValueError, match='method'):
        gkp_bell(method='invalid', epsilon=0.3)
    levels = torch.tensor([8.0, 12.0])
    for db in (levels, levels.flip(0)):
        bell = gkp_bell(squeezing_db=tuple(db), amp_cutoff=0.1)
        variances = [_moments(prepare_gkp('qunaught', squeezing_db=x, amp_cutoff=0.1))[0][0, 0] for x in db]
        torch.testing.assert_close(_moments(bell)[0][0, 1], (variances[0] - variances[1]) / 2, atol=1e-10, rtol=0)
        controlled = gkp_bell(method='controlled', squeezing_db=tuple(db), amp_cutoff=0.005)
        cov, _ = _moments(controlled)
        torch.testing.assert_close(
            cov[0, 1], _moments(prepare_gkp('+', squeezing_db=db[0], amp_cutoff=0.005))[0][0, 0], atol=1e-10, rtol=0
        )
        torch.testing.assert_close(
            cov[2, 3], -_moments(prepare_gkp('0', squeezing_db=db[1], amp_cutoff=0.005))[0][1, 1], atol=1e-10, rtol=0
        )

    widths = torch.tensor([0.32, 0.32], requires_grad=True)
    cross = lambda x: _moments(gkp_bell(epsilon=tuple(x), amp_cutoff=0.1))[0][0, 1]  # noqa: E731
    assert torch.autograd.gradcheck(cross, widths)
    slopes = torch.autograd.grad(cross(widths), widths)[0]
    assert slopes[0] * slopes[1] < 0
    assert torch.autograd.gradcheck(lambda x: gkp_bell(epsilon=x, amp_cutoff=0.1).weight.real.square().sum(), widths[0])


def _check_product(left, right):
    snapshots = [v.clone() for s in (left, right) for v in (s.cov, s.mean, s.weight)]
    joint = join_modes(left, right)
    torch.testing.assert_close([v for s in (left, right) for v in (s.cov, s.mean, s.weight)], snapshots, atol=0, rtol=0)
    assert joint.cutoff == left.cutoff and joint.nmode == left.nmode + right.nmode
    weights = torch.outer(left.weight[0].cdouble(), right.weight[0].cdouble()).flatten()
    torch.testing.assert_close(joint.weight[0], weights, atol=1e-14, rtol=0)
    n, m = left.nmode, right.nmode
    order = [*range(n), *range(2 * n, 2 * n + m), *range(n, 2 * n), *range(2 * n + m, 2 * n + 2 * m)]
    count = 1 if left.cov.shape[1] == right.cov.shape[1] == 1 else len(weights)
    assert joint.cov.shape == (1, count, len(order), len(order))
    for k in range(len(weights)):
        i, j = divmod(k, right.weight.shape[1])
        cov = torch.block_diag(left.cov[0, i % left.cov.shape[1]], right.cov[0, j % right.cov.shape[1]])
        mean = torch.cat([left.mean[0, i], right.mean[0, j]])
        torch.testing.assert_close(joint.cov[0, k % count], cov[order][:, order].double(), atol=0, rtol=0)
        torch.testing.assert_close(joint.mean[0, k], mean[order].cdouble(), atol=0, rtol=0)


def test_join_mode_order_and_correlations():
    circuit = dqp.QumodeCircuit(2, 'vac', backend='bosonic', cutoff=9)
    circuit.s2([0, 1], r=0.4, theta=0.3)
    correlated = dqp.BosonicState(circuit(), cutoff=9)
    independent = prepare_gkp('qunaught', epsilon=0.32, amp_cutoff=0.1, cutoff=11)
    _check_product(correlated, independent)
    _check_product(independent, correlated)

    distinct = dqp.BosonicState(
        [
            torch.eye(2) * torch.tensor([1.0, 2.0])[:, None, None],
            torch.ones(2, 2) + 0.2j,
            torch.tensor([0.4 + 0.1j, 0.6 - 0.1j]),
        ]
    )
    _check_product(distinct, prepare_gkp('0', epsilon=0.32, amp_cutoff=0.1).float())


def test_join_signed_weight_normalization():
    def total(state):
        return math.fsum(state.weight[0].real.tolist())

    torch.set_default_dtype(torch.float32)
    cat = dqp.CatState(0.0025, math.pi / 4, p=1)
    bell = gkp_bell(epsilon=0.32, amp_cutoff=0.1)
    joint = join_modes(cat, bell)
    assert total(joint) == pytest.approx(total(cat) * total(bell), rel=1e-5, abs=0)
    # The expanded three-mode tensors fit in single precision only.
    with pytest.raises(MemoryError, match='joint'):
        join_modes(cat, bell, max_bytes=200 * joint.weight.numel())

    # Two nearly cancelling sources can exceed even double precision.
    odd = dqp.CatState(0.000243, math.pi / 4, p=1)
    with pytest.raises(ValueError, match='cancellation'):
        join_modes(odd, odd, prepare_gkp('0', epsilon=0.32, amp_cutoff=0.1))


def test_join_input_validation_and_independence():
    state = prepare_gkp('qunaught', epsilon=0.32, amp_cutoff=0.1)
    single = join_modes(state)
    original = single.weight.clone()
    state.weight *= 2
    torch.testing.assert_close(single.weight, original)
    torch.testing.assert_close(join_modes(state, state).weight.sum(), original.new_tensor(4.0))
    with pytest.raises(ValueError, match='unit-trace'):
        join_modes(state, use_prepared=True)
    state.weight *= 1 + 1j
    with pytest.raises(ValueError, match='positive real'):
        join_modes(state)
    with pytest.raises(ValueError, match='at least one'):
        join_modes()
    with pytest.raises(TypeError, match='BosonicState'):
        join_modes(dqp.GaussianState('vac'))
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match='device'):
            join_modes(dqp.BosonicState('vac'), dqp.BosonicState('vac').to('cuda'))
    huge = dqp.BosonicState('vac')
    huge.weight *= 1e200
    with pytest.raises(ValueError, match='after tensor product'):
        join_modes(huge, huge)


@pytest.mark.parametrize(
    'source,use_prepared', [('low_precision', None), ('scalar', None), ('grid', None), ('grid', False)]
)
def test_product_weight_scale_preserves_normalized_photon_moments(source, use_prepared):
    resource = prepare_gkp('qunaught', epsilon=0.32, amp_cutoff=0.1, cutoff=13)
    vacuum = dqp.BosonicState('vac')
    reference = dqp.QumodeCircuit(1, resource)
    reference()
    expected = reference.photon_number_moments()
    scale = torch.tensor(1.0, requires_grad=True)
    if source == 'low_precision':
        vacuum.weight = torch.tensor([[1.1]], dtype=torch.bfloat16)
    else:
        state = resource if source == 'grid' else vacuum
        state.weight = state.weight * scale
    product = join_modes(resource, vacuum, use_prepared=use_prepared)
    assert product.cutoff == resource.cutoff
    circuit = dqp.QumodeCircuit(2, product)
    circuit()
    moments = circuit.photon_number_moments(wires=0)
    torch.testing.assert_close(moments, expected)
    if source != 'low_precision':
        torch.testing.assert_close(torch.autograd.grad(moments[1].sum(), scale)[0], torch.zeros_like(scale))


def test_independent_source_preserves_weak_cat_gradient():
    torch.set_default_dtype(torch.float32)
    r = torch.tensor(0.0005, requires_grad=True)

    def gradient(trainable, use_prepared=None):
        cat = dqp.CatState(r, math.pi / 4, p=1)
        aux = prepare_gkp('qunaught', epsilon=torch.tensor(10.0, requires_grad=trainable), amp_cutoff=0.5)
        circuit = dqp.QumodeCircuit(2, join_modes(cat, aux, use_prepared=use_prepared))
        circuit()
        return torch.autograd.grad(circuit.photon_number_moments(wires=0)[1].sum(), r)[0]

    baseline = gradient(False, use_prepared=True)
    assert baseline.abs() < 1e-3
    torch.testing.assert_close(gradient(True), baseline)
    with pytest.raises(ValueError, match='cancellation'):
        gradient(True, use_prepared=False)


def test_qec_memory_limits():
    one, three = dqp.BosonicState('vac', nmode=1), dqp.BosonicState('vac', nmode=3)
    assert join_modes(one, one, max_bytes=208).nmode == 2
    for label in ('0', 'qunaught'):
        with pytest.raises(MemoryError, match=r'grid.*\d+ bytes.*1 bytes'):
            prepare_gkp(label, epsilon=0.32, max_bytes=1)
    with pytest.raises(MemoryError, match='joint'):
        gkp_bell(method='controlled', epsilon=0.32, amp_cutoff=0.005, max_bytes=10 * 1024)
    with pytest.raises(MemoryError, match='joint.*208 bytes.*207 bytes'):
        join_modes(one, one, max_bytes=207)
    with pytest.raises(MemoryError, match='measurement.*400 bytes.*399 bytes'):
        qec.KnillGKP(0, 1, 2, max_bytes=399)(three)
