"""Finite-energy GKP and qunaught states in the Bosonic and Bargmann representations."""

import copy
import io
import math
import pickle

import pytest
import torch

import deepquantum as dq
import deepquantum.photonic as dqp

EPSILON = math.atanh(0.1)  # 10 dB
SQRT_PI = math.sqrt(math.pi)
# Bloch angles and amplitudes of |0> and |1>
LOGICAL = {
    '0': (0.0, 0.0, 1, 0),
    '1': (math.pi, 0.0, 0, 1),
    '+': (math.pi / 2, 0.0, 1, 1),
    '-': (math.pi / 2, math.pi, 1, -1),
    '+i': (math.pi / 2, -math.pi / 2, 1, 1j),
    '-i': (math.pi / 2, math.pi / 2, 1, -1j),
}


@pytest.fixture(autouse=True, params=[(1.0, 2**-0.5), (2.0, 2**-0.5)], ids=['hbar1', 'hbar2'])
def photonic_units(request, monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', request.param[0])
    monkeypatch.setattr(dqp, 'kappa', request.param[1])


def grid_state(name, **kwargs):
    if name == 'qunaught':
        return dqp.QunaughtState(**kwargs)
    return dqp.GKPState(*LOGICAL[name][:2], **kwargs)


def fock_reference(name, cutoff):
    """Project the damped position-space comb onto Hermite functions."""
    q = torch.linspace(-16, 16, 2401, dtype=torch.double)
    s = torch.arange(-8, 9)
    spacing, values = (math.sqrt(2) * SQRT_PI, (1, 1)) if name == 'qunaught' else (SQRT_PI, LOGICAL[name][2:])
    x = s.double() * spacing
    amplitudes = torch.tensor(values, dtype=torch.cdouble)[s % 2]
    # Mehler kernel of exp(-epsilon * n) applied to each position eigenstate
    exponent = -((q[:, None] ** 2 + x**2) * math.cosh(EPSILON) - 2 * q[:, None] * x) / (2 * math.sinh(EPSILON))
    psi = (torch.exp(exponent) + 0j) @ amplitudes
    psi = psi / torch.linalg.vector_norm(psi)
    hermite = [math.pi**-0.25 * torch.exp(-(q**2) / 2)]
    hermite.append(math.sqrt(2) * q * hermite[0])
    for n in range(2, cutoff):
        hermite.append(math.sqrt(2 / n) * q * hermite[-1] - math.sqrt((n - 1) / n) * hermite[-2])
    return (torch.stack(hermite) + 0j) @ psi * math.sqrt(q[1] - q[0])


def displacement_mean(state, g):
    """Evaluate <exp(i g.(q, p))> for quadratures in hbar=1 units."""
    g = torch.as_tensor(g, dtype=torch.double)
    nmode = state.nmode
    if isinstance(state, dqp.BargmannState):
        cir = dq.QumodeCircuit(nmode, state, backend='bargmann')
        for i in range(nmode):
            beta = complex(-g[nmode + i], g[i]) / math.sqrt(2)
            cir.d(i, torch.tensor(abs(beta)).double(), torch.tensor(math.atan2(beta.imag, beta.real)).double())
        pairs = [(i, nmode + i) for i in range(nmode)]
        return cir().polyexp.tensor_product(state.polyexp.conj()).contract(pairs).evaluate()[0]
    g = g * math.sqrt(2 / dqp.hbar) * dqp.kappa
    cov, mean = state.cov[0, 0].double(), state.mean[0, ..., 0].to(torch.cdouble)
    return (state.weight[0] * torch.exp(1j * mean @ (g + 0j) - g @ cov @ g / 2)).sum()


@pytest.mark.parametrize('name', [*LOGICAL, 'qunaught'])
def test_ket_matches_damped_wavefunction(name):
    state = grid_state(name, epsilon=EPSILON, amp_cutoff=1e-9, backend='bargmann')
    assert type(state) is dqp.BargmannState and not state.den_mat
    torch.testing.assert_close(state.norm(), torch.ones(1, dtype=torch.double))
    torch.testing.assert_close(state.to_fock(40)[0], fock_reference(name, 40), atol=1e-9, rtol=0)


@pytest.mark.parametrize('name', [*LOGICAL, 'qunaught'])
def test_representations_agree(name):
    epsilon = torch.tensor(EPSILON, dtype=torch.double)
    bosonic = grid_state(name, epsilon=epsilon, amp_cutoff=1e-7)
    bargmann = grid_state(name, epsilon=epsilon, amp_cutoff=1e-7, backend='bargmann')
    assert isinstance(bosonic, dqp.BosonicState)
    step = math.sqrt(2) * SQRT_PI if name == 'qunaught' else SQRT_PI
    for g in ([step, 0], [0, step], [2 * SQRT_PI, 0], [0, 2 * SQRT_PI], [SQRT_PI, SQRT_PI], [0.7, -0.4]):
        actual, expected = displacement_mean(bosonic, g), displacement_mean(bargmann, g)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)


@pytest.mark.parametrize('name', ['0', 'qunaught'])
def test_default_truncation(name):
    ket = grid_state(name, epsilon=EPSILON, backend='bargmann')
    exact = grid_state(name, epsilon=EPSILON, amp_cutoff=1e-9, backend='bargmann')
    overlap = ket.polyexp.tensor_product(exact.polyexp.conj()).contract([(0, 1)]).evaluate()
    assert 1 - overlap.abs().item() ** 2 < 1e-8
    assert ket.coeff_c.shape[1] < 12


def test_default_gkp_state_is_unchanged():
    state = dqp.GKPState(0.7, 0.3)
    explicit = dqp.GKPState(0.7, 0.3, 0.1, 0.05, 5, backend='bosonic')
    assert type(state) is dqp.GKPState
    # Reference values from the construction before the backend option was added
    assert state.cutoff == 5 and state.weight.shape[-1] == 135
    assert state.weight.abs().sum().item() == pytest.approx(2.418187, abs=1e-5)
    for name in ('cov', 'mean', 'weight'):
        assert torch.equal(getattr(state, name), getattr(explicit, name))
    torch.manual_seed(3)
    theta, phi = torch.rand(1)[0] * 2 * torch.pi, torch.rand(1)[0] * 2 * torch.pi
    expected = dqp.GKPState(theta, phi)
    torch.manual_seed(3)
    assert torch.equal(dqp.GKPState().weight, expected.weight)


@pytest.mark.parametrize('backend', ['bosonic', 'bargmann'])
def test_two_qunaughts_form_a_bell_pair(backend):
    state = dqp.QunaughtState(epsilon=EPSILON, backend=backend)
    if backend == 'bosonic':
        cir = dq.QumodeCircuit(2, [state, dqp.QunaughtState(epsilon=EPSILON)], backend=backend)
        cir.bs([0, 1], [math.pi / 4, 0.0])
        bell = dqp.BosonicState(cir())
    else:
        cir = dq.QumodeCircuit(2, state.tensor_product(state), backend=backend)
        cir.bs([0, 1], [math.pi / 4, 0.0])
        bell = cir()
    # The beam splitter maps the qunaught stabilizers onto the logical XX and ZZ correlations.
    stabilizer = displacement_mean(state, [math.sqrt(2) * SQRT_PI, 0]).real
    assert stabilizer > 0.85
    for g in ([1, 1, 0, 0], [1, -1, 0, 0], [0, 0, 1, 1], [0, 0, 1, -1]):
        correlation = displacement_mean(bell, [SQRT_PI * x for x in g])
        torch.testing.assert_close(correlation.real, stabilizer, atol=1e-3, rtol=0)
    # Each mode alone carries no logical information.
    assert displacement_mean(bell, [SQRT_PI, 0, 0, 0]).abs() < 5e-3


def test_ket_bell_pair_matches_logical_states():
    qunaught = dqp.QunaughtState(epsilon=EPSILON, amp_cutoff=1e-7, backend='bargmann')
    cir = dq.QumodeCircuit(2, qunaught.tensor_product(qunaught), backend='bargmann')
    cir.bs([0, 1], torch.tensor([math.pi / 4, 0.0], dtype=torch.double))
    bell = cir().to_fock(16)[0]
    # Local truncation keeps the state in the span of the truncated |00> and |11>.
    basis = torch.stack([torch.outer(state, state).reshape(-1) for state in (fock_reference(n, 16) for n in '01')], 1)
    coeff = torch.linalg.lstsq(basis, bell.reshape(-1, 1)).solution
    torch.testing.assert_close(basis @ coeff, bell.reshape(-1, 1), atol=1e-6, rtol=0)
    # Damping makes the two logical amplitudes slightly unequal.
    assert (coeff[0] / coeff[1] - 1).abs() < 0.01


@pytest.mark.parametrize('backend', ['bosonic', 'bargmann'])
@pytest.mark.parametrize('name', ['+i', 'qunaught'])
def test_copy_and_restore(name, backend):
    state = grid_state(name, epsilon=EPSILON, amp_cutoff=0.01, cutoff=7, backend=backend)
    assert state.cutoff == 7
    buffer = io.BytesIO()
    torch.save(state.state_dict(), buffer)
    buffer.seek(0)
    restored = copy.deepcopy(state)
    for value in restored.buffers():
        value.zero_()
    restored.load_state_dict(torch.load(buffer))
    for other in (restored, pickle.loads(pickle.dumps(state)), copy.deepcopy(state).to(torch.double)):
        assert type(other) is type(state)
        for actual, expected in zip(other.buffers(), state.buffers(), strict=True):
            torch.testing.assert_close(actual, expected, check_dtype=False)


def test_precision():
    ket = dqp.GKPState(0.7, 0.3, epsilon=0.05, backend='bargmann')
    reference = dqp.GKPState(
        *torch.tensor([0.7, 0.3], dtype=torch.double),
        epsilon=torch.tensor(0.05, dtype=torch.double),
        backend='bargmann',
    )
    for actual, expected in zip(ket.buffers(), reference.buffers(), strict=True):
        assert actual.dtype == torch.cdouble
        assert torch.equal(actual, expected)
    state = dqp.QunaughtState(epsilon=torch.tensor(0.05, dtype=torch.double))
    assert state.cov.dtype == torch.double and state.mean.dtype == state.weight.dtype == torch.cdouble


def test_ket_gradients():
    def moments(theta, phi, epsilon):
        state = dqp.GKPState(theta, phi, 1e-6, epsilon, backend='bargmann')
        return torch.stack([displacement_mean(state, g).real for g in ([SQRT_PI, 0], [0, SQRT_PI], [0.7, -0.4])])

    def qunaught_moment(epsilon):
        return displacement_mean(dqp.QunaughtState(1e-6, epsilon, backend='bargmann'), [0.7, -0.4]).real

    for angles in ((0.7, 0.3), (0.0, 0.0)):
        inputs = [torch.tensor(x, dtype=torch.double, requires_grad=True) for x in (*angles, EPSILON)]
        assert torch.autograd.gradcheck(moments, inputs)
    assert torch.autograd.gradcheck(qunaught_moment, inputs[-1:])


@pytest.mark.parametrize('state', [dqp.GKPState, dqp.QunaughtState])
def test_invalid_backend(state):
    with pytest.raises(ValueError, match='backend'):
        state(backend='fock')


@pytest.mark.parametrize('backend', ['bosonic', 'bargmann'])
@pytest.mark.parametrize(
    'kwargs', [{'epsilon': 0.0}, {'epsilon': math.nan}, {'epsilon': math.inf}, {'amp_cutoff': 0.0}, {'amp_cutoff': 1.0}]
)
def test_invalid_grid_parameters(backend, kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        dqp.QunaughtState(backend=backend, **kwargs)


def test_ket_rejects_squeezing_beyond_double_precision():
    state = dqp.GKPState(0.0, 0.0, epsilon=math.atanh(10**-1.6), backend='bargmann')
    torch.testing.assert_close(state.norm(), torch.ones(1, dtype=torch.double))
    with pytest.raises(ValueError, match='squeezing'):
        dqp.GKPState(0.0, 0.0, epsilon=0.01, backend='bargmann')
