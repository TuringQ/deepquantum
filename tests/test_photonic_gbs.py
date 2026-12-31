"""GBS circuits from presets and the GKP states heralded by photon counting."""

import math

import pytest
import torch
from scipy.stats import unitary_group

import deepquantum as dq
import deepquantum.photonic as dqp

# Photon numbers, success probability and fidelity with the damped lattice, from the numerical search.
PRESETS = {
    '4m_333': ([3, 3, 3], 1.03773e-3, 0.958280),
    '4m_333_lowsq': ([3, 3, 3], 3.2514e-4, 0.956123),
    '5m_2222': ([2, 2, 2, 2], 3.94154e-4, 0.959912),
    '5m_2222_lowsq': ([2, 2, 2, 2], 2.67366e-5, 0.960764),
    '6m_22222': ([2, 2, 2, 2, 2], 2.96449e-5, 0.967617),
    '8m_1111111': ([1, 1, 1, 1, 1, 1, 1], 1.49616e-5, 0.955417),
}

pytestmark = pytest.mark.usefixtures('double_precision')


def lattice_amplitudes(odd, epsilon=0.1303329953186497, cutoff=100):
    """Normalized Fock amplitudes of a square lattice with damping exp(-epsilon n), from Hermite functions."""
    s = torch.arange(-15, 16)
    x = math.sqrt(math.pi) * (2 * s + odd)
    # The odd lattice is displaced by half a spacing along p, so its peaks alternate in sign.
    weight = (-1.0) ** s if odd else torch.ones(len(s))
    phi = [torch.exp(-(x**2) / 2), math.sqrt(2) * x * torch.exp(-(x**2) / 2)]
    for n in range(1, cutoff - 1):
        phi.append(math.sqrt(2 / (n + 1)) * x * phi[n] - math.sqrt(n / (n + 1)) * phi[n - 1])
    amplitudes = torch.stack(phi) @ weight.double() * torch.exp(-epsilon * torch.arange(cutoff))
    return amplitudes / amplitudes.norm()


def controls(cir):
    """Collect the parameters of the squeezers, MZIs and phase shifters built with the circuit."""
    return [getattr(gate, name) for gate, names in cir._gbs_gates() for name in names]


def projector(ket, cutoff=None):
    """Get the Fock matrix of a pure state, which does not depend on its global phase."""
    amplitudes = ket.to_fock(cutoff)[0]
    return torch.outer(amplitudes, amplitudes.conj())


def random_circuit(nmode=3):
    r = torch.tensor([0.3, 0.25, 0.2, 0.35, 0.15][:nmode])
    return r, torch.tensor(unitary_group.rvs(nmode, random_state=5), dtype=torch.cdouble)


@pytest.mark.parametrize('name', PRESETS)
def test_preset_heralds_reference_state(name):
    photons, probability, fidelity = PRESETS[name]
    state, prob = dqp.gkp_from_gbs(preset=name)
    assert (state.nmode, state.den_mat, prob.shape) == (1, False, (1,))
    torch.testing.assert_close(prob, torch.tensor([probability]), rtol=1e-5, atol=0)
    torch.testing.assert_close(state.norm(), torch.ones(1))
    assert state.to_fock().abs().square().sum().item() == pytest.approx(1, abs=2e-6)
    target = lattice_amplitudes(sum(photons) % 2)
    overlap = (target * state.to_fock(len(target))[0]).sum().abs() ** 2
    assert overlap.item() == pytest.approx(fidelity, abs=2e-6)

    cir = dq.GaussianBosonSampling(preset=name)
    assert cir.backend == 'gaussian' and not list(cir.parameters())
    cir()
    other, weight = cir.post_select(list(range(cir.nmode - 1)), photons)
    torch.testing.assert_close(weight, prob, rtol=1e-8, atol=0)
    torch.testing.assert_close(projector(other, 40), projector(state, 40), rtol=0, atol=1e-8)


def test_preset_keeps_device_parameters():
    values = torch.stack(controls(dq.GaussianBosonSampling(preset='5m_2222')))
    assert len(values) == 35
    # The magnitude and phase of the first squeezer, the first MZI and all output phases, including detected modes.
    expected = [1.400821, 6.231447, 5.136045, 2.841804, 3.864448, 4.756645, 5.283086, 5.790098, 5.842344]
    assert values[[0, 1, 10, 11, *range(30, 35)]].tolist() == expected


@pytest.mark.parametrize('keep', [0, 1, 2, None, torch.tensor(1)])
def test_kept_mode_and_photon_order_match_fock_simulation(keep):
    r, unitary = random_circuit()
    state, prob = dqp.gkp_from_gbs(squeezing=r, unitary=unitary, photons=[2, 1], keep=keep)
    cutoff = 8
    fock = dq.QumodeCircuit(3, 'vac', cutoff=cutoff, basis=False)
    for wire in range(3):
        fock.s(wire, r[wire])
    fock.any(unitary)
    # The interferometer conserves the total photon number, so amplitudes with a total below the cutoff are exact.
    index = [2, 1]
    index.insert(2 if keep is None else keep, slice(cutoff - 3))
    expected = fock()[0][tuple(index)]
    torch.testing.assert_close(projector(state, cutoff - 3) * prob, torch.outer(expected, expected.conj()))


def test_other_photon_numbers_with_a_preset():
    state, prob = dqp.gkp_from_gbs(preset='5m_2222', photons=[2, 2, 2, 0], cutoff=20)
    cir = dq.GaussianBosonSampling(preset='5m_2222')
    cir()
    expected, weight = cir.post_select([3, 2, 1, 0], [0, 2, 2, 2], cutoff=20)
    torch.testing.assert_close(prob, weight, rtol=1e-8, atol=0)
    assert state.cutoff == 20
    torch.testing.assert_close(projector(state), projector(expected), rtol=0, atol=1e-8)


def test_double_precision_input_with_float_default(set_default_dtype):
    r, unitary = random_circuit()
    options = {'squeezing': r, 'unitary': unitary, 'photons': [2, 1]}
    expected = dqp.gkp_from_gbs(**options)[1]
    set_default_dtype(torch.float32)
    torch.testing.assert_close(dqp.gkp_from_gbs(**options)[1], expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize('requires_grad', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_manual_circuit_reloads_fractional_controls(set_default_dtype, dtype, requires_grad):
    set_default_dtype(torch.float32)
    # Integer zeros must accept fractional magnitudes, and double magnitudes need double phases.
    r = [0] * 4 if dtype == torch.float32 else torch.zeros(4, dtype=dtype)
    cir = dq.GaussianBosonSampling(4, r, torch.eye(4, dtype=torch.cdouble), requires_grad=requires_grad)
    cir.load_preset('4m_333')
    assert all(t.dtype == dtype and t.requires_grad == requires_grad for t in controls(cir))
    cir()
    _, prob = cir.post_select([0, 1, 2], [3, 3, 3])
    assert prob.item() == pytest.approx(PRESETS['4m_333'][1], rel=1e-5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='MPS unavailable')
@pytest.mark.parametrize('on_mps', ['both', 'squeezing', 'unitary'])
def test_manual_gkp_on_mps(on_mps):
    # Keep the default dtype and any CPU input in double precision.
    r, u = random_circuit()
    expected = dqp.gkp_from_gbs(squeezing=r, unitary=u, photons=[2, 1])[1]
    if on_mps != 'unitary':
        r = r.float().to('mps')
    if on_mps != 'squeezing':
        u = u.to(torch.cfloat).to('mps')
    r.requires_grad_()
    u.requires_grad_()
    state, prob = dqp.gkp_from_gbs(squeezing=r, unitary=u, photons=[2, 1])
    assert state.device == prob.device and prob.device.type == 'mps'
    assert state.mat_a.dtype == torch.cfloat and prob.dtype == torch.float32
    torch.testing.assert_close(prob.cpu().double(), expected, rtol=1e-4, atol=0)
    grads = torch.autograd.grad(prob.sum(), (r, u))
    for grad, value in zip(grads, (r, u), strict=True):
        assert grad.device == value.device and grad.dtype == value.dtype
        assert torch.isfinite(grad).all() and grad.abs().max() > 0


@pytest.mark.parametrize('requires_grad', [False, True])
@pytest.mark.parametrize('start', ['preset', 'unitary'])
def test_load_preset_resets_only_the_original_gates(start, requires_grad):
    options = {'backend': 'bargmann', 'den_mat': True, 'requires_grad': requires_grad}
    if start == 'preset':
        cir = dq.GaussianBosonSampling(preset='5m_2222', **options)
    else:
        cir = dq.GaussianBosonSampling(5, *random_circuit(5), **options)
    cir.ps(4, 0.3)
    cir.loss_t(4, 0.9)
    cir.float()
    gates, parameters = list(cir.operators), list(cir.parameters())
    assert len(parameters) == (35 if requires_grad else 0)
    cir()
    cir.load_preset('5m_2222_lowsq')
    assert all(a is b for a, b in zip(cir.operators, gates, strict=True))
    assert all(a is b for a, b in zip(cir.parameters(), parameters, strict=True))
    with pytest.raises(RuntimeError, match='forward'):
        cir.post_select([0, 1, 2, 3], [2, 2, 2, 2])

    reference = dq.GaussianBosonSampling(preset='5m_2222_lowsq', backend='bargmann', den_mat=True)
    for actual, expected in zip(controls(cir), controls(reference), strict=True):
        assert actual.dtype == torch.float32
        assert torch.equal(actual, expected.float())
    reference.ps(4, 0.3)
    reference.loss_t(4, 0.9)
    results = []
    for circuit in (cir, reference):
        circuit()
        state, prob = circuit.post_select([0, 1, 2, 3], [2, 2, 2, 2])
        wigner = state.wigner(0, 3, 3, 7, plot=False, normalize=False)
        results.append([prob.double(), wigner.double()])
    torch.testing.assert_close(results[0], results[1], rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize(('name', 'message'), [('unknown', 'Available presets: 4m_333'), ('4m_333', '4 modes')])
def test_failed_load_preset_keeps_the_circuit(name, message):
    cir = dq.GaussianBosonSampling(preset='5m_2222', backend='bargmann')
    state, before = cir(), torch.stack(controls(cir))
    with pytest.raises(ValueError, match=message):
        cir.load_preset(name)
    assert cir.state is state
    assert torch.equal(torch.stack(controls(cir)), before)


def test_graph_circuit_rejects_presets():
    cir = dqp.GraphGBS(torch.ones(4, 4) - torch.eye(4))
    before = torch.stack(controls(cir))
    with pytest.raises(NotImplementedError, match='GraphGBS'):
        cir.load_preset('4m_333')
    assert torch.equal(torch.stack(controls(cir)), before)


def test_gradients_and_optimization_of_a_preset():
    cir = dq.GaussianBosonSampling(preset='5m_2222', backend='bargmann', requires_grad=True)
    parameters = list(cir.parameters())

    def log_probability():
        cir()
        return cir.post_select([0, 1, 2, 3], [2, 2, 2, 2])[1].log().sum()

    initial = log_probability()
    direction = torch.randn(len(parameters), generator=torch.Generator().manual_seed(0))
    slope = torch.stack(torch.autograd.grad(initial, parameters)) @ direction
    values = []
    for step in (1e-5, -2e-5):
        with torch.no_grad():
            for parameter, delta in zip(parameters, direction, strict=True):
                parameter += step * delta
            values.append(log_probability())
    torch.testing.assert_close((values[0] - values[1]) / 2e-5, slope.detach(), rtol=1e-6, atol=1e-8)

    cir.load_preset('5m_2222')
    optimizer = torch.optim.Adam(cir.parameters(), lr=1e-3)
    for _ in range(3):
        optimizer.zero_grad()
        (-log_probability()).backward()
        optimizer.step()
    assert log_probability() > initial + 0.01


def test_given_squeezing_is_not_modified():
    r, unitary = random_circuit()
    original = r.clone()
    trainable = dq.GaussianBosonSampling(3, r, unitary, requires_grad=True)
    with torch.no_grad():
        for parameter in trainable.parameters():
            parameter.add_(0.1)
    r = torch.cat([r, r[:1]]).requires_grad_()
    fixed = dq.GaussianBosonSampling(4, r, torch.eye(4, dtype=torch.cdouble))
    fixed.load_preset('4m_333')
    assert not any(value.requires_grad for value in controls(fixed))
    assert torch.equal(r.detach()[:3], original)


def test_gradient_with_respect_to_given_squeezing():
    r, unitary = random_circuit()

    def evaluate(squeezing):
        state, prob = dqp.gkp_from_gbs(squeezing=squeezing, unitary=unitary, photons=[2, 1])
        return prob, projector(state, 4).real

    assert torch.autograd.gradcheck(evaluate, r.requires_grad_())


@pytest.mark.parametrize(
    ('options', 'message'),
    [
        ({}, 'or a preset'),
        ({'nmode': 2, 'squeezing': [0.1, 0.2]}, 'or a preset'),
        ({'nmode': 5, 'preset': '5m_2222'}, 'not both'),
        ({'squeezing': [0.1] * 5, 'preset': '5m_2222'}, 'not both'),
        ({'preset': 'unknown'}, 'Available presets: 4m_333'),
    ],
)
def test_invalid_circuit_specification(options, message):
    with pytest.raises(ValueError, match=message):
        dq.GaussianBosonSampling(**options)


@pytest.mark.parametrize(
    ('options', 'message'),
    [
        ({'squeezing': [0.1, 0.2], 'unitary': torch.eye(2) + 0j}, 'photons is required'),
        ({'preset': '5m_2222', 'unitary': torch.eye(5) + 0j}, 'not both'),
        ({'preset': '5m_2222', 'photons': [2, 2, 2]}, 'One photon number'),
        ({'preset': '5m_2222', 'keep': 0}, 'Specify photons'),
        ({'preset': '5m_2222', 'keep': 5}, 'keep must be a mode index from 0 to 4'),
        ({'preset': '5m_2222', 'keep': -1}, 'keep must be a mode index from 0 to 4'),
        ({'preset': '5m_2222', 'keep': True}, 'keep must be a mode index'),
        ({'preset': '5m_2222', 'keep': 1.0}, 'keep must be a mode index'),
        ({'preset': '5m_2222', 'keep': torch.tensor(True)}, 'keep must be a mode index'),
        ({'preset': '5m_2222', 'keep': torch.tensor([1])}, 'keep must be a mode index'),
        ({'preset': '5m_2222', 'keep': torch.tensor([1, 2])}, 'keep must be a mode index'),
    ],
)
def test_invalid_heralding(options, message):
    with pytest.raises(ValueError, match=message):
        dqp.gkp_from_gbs(**options)
