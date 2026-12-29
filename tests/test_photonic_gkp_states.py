"""Finite-energy GKP and qunaught states in the Bosonic and Bargmann representations."""

import copy
import io
import math
import pickle

import pytest
import torch
from photonic_grid import ANGLES, LOGICAL, bell_pair, damping, grid_state

import deepquantum as dq
import deepquantum.photonic as dqp

EPSILON = math.atanh(0.1)  # 10 dB
SQRT_PI = math.sqrt(math.pi)


@pytest.fixture(autouse=True, params=[(1.0, 2**-0.5), (2.0, 2**-0.5)], ids=['hbar1', 'hbar2'])
def photonic_units(request, monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', request.param[0])
    monkeypatch.setattr(dqp, 'kappa', request.param[1])


# The ket does not depend on hbar and kappa.
ket_units = pytest.mark.parametrize('photonic_units', [(1.0, 2**-0.5)], indirect=True, ids=['hbar1'])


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
        # Keep the exponents separate, since the plain kernel product underflows at high squeezing.
        overlap, log_scale = cir().polyexp._projector(state.polyexp)
        return overlap._contract([(i, nmode + i) for i in range(nmode)], log_scale).evaluate()[0]
    g = g * math.sqrt(2 / dqp.hbar) * dqp.kappa
    cov, mean = state.cov[0, 0].double(), state.mean[0, ..., 0].to(torch.cdouble)
    return (state.weight[0] * torch.exp(1j * mean @ (g + 0j) - g @ cov @ g / 2)).sum()


@pytest.mark.parametrize('name', [*LOGICAL, 'qunaught'])
def test_ket_matches_damped_wavefunction(name):
    state = grid_state(name, EPSILON, 1e-9)
    assert type(state) is (dqp.QunaughtStateBargmann if name == 'qunaught' else dqp.GKPStateBargmann)
    assert not state.den_mat
    torch.testing.assert_close(state.norm(), torch.ones(1, dtype=torch.double))
    torch.testing.assert_close(state.to_fock(40)[0], fock_reference(name, 40), atol=1e-9, rtol=0)


@pytest.mark.parametrize('name', [*LOGICAL, 'qunaught'])
def test_representations_agree(name):
    epsilon = torch.tensor(EPSILON, dtype=torch.double)
    bosonic = grid_state(name, epsilon, 1e-7, 'bosonic')
    bargmann = grid_state(name, epsilon, 1e-7)
    assert isinstance(bosonic, dqp.BosonicState)
    step = math.sqrt(2) * SQRT_PI if name == 'qunaught' else SQRT_PI
    for g in ([step, 0], [0, step], [2 * SQRT_PI, 0], [0, 2 * SQRT_PI], [SQRT_PI, SQRT_PI], [0.7, -0.4]):
        actual, expected = displacement_mean(bosonic, g), displacement_mean(bargmann, g)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)


@pytest.mark.parametrize('name', ['0', 'qunaught'])
def test_default_truncation(name):
    ket = grid_state(name, epsilon=EPSILON)
    exact = grid_state(name, EPSILON, 1e-9)
    overlap = ket.polyexp.tensor_product(exact.polyexp.conj()).contract([(0, 1)]).evaluate()
    assert 1 - overlap.abs().item() ** 2 < 1e-8
    assert ket.coeff_c.shape[1] < 16


@pytest.mark.parametrize('dtype,threshold', [(torch.float, 1e-9), (torch.double, 1e-12)])
def test_default_gkp_cutoff_follows_damping_precision(dtype, threshold):
    epsilon = torch.tensor(0.05, dtype=dtype)
    state = dqp.GKPStateBosonic(0.7, 0.3, epsilon)
    explicit = dqp.GKPStateBosonic(0.7, 0.3, epsilon, threshold, 5)
    assert type(state) is dqp.GKPStateBosonic and state.cutoff == 5
    for name in ('cov', 'mean', 'weight'):
        assert torch.equal(getattr(state, name), getattr(explicit, name))


@ket_units
@pytest.mark.parametrize('tensor_angles', [False, True])
def test_double_gkp_weights_independent_of_default_dtype(tensor_angles):
    eps = torch.tensor(0.05, dtype=torch.double)
    angles = torch.tensor(ANGLES['T'], dtype=torch.double) if tensor_angles else ANGLES['T']
    state = dqp.GKPStateBosonic(*angles, eps, amp_cutoff=1e-5)
    reference = grid_state('T', eps, 1e-5, 'bosonic')
    torch.testing.assert_close(state.weight, reference.weight, rtol=1e-12, atol=0)


@pytest.mark.parametrize('eps', [3.0, 5.0])
def test_double_gkp_photon_number_near_vacuum(eps):
    epsilon = torch.tensor(eps, dtype=torch.double)
    state = dqp.GKPStateBosonic(*ANGLES['T'], epsilon)
    cir = dq.QumodeCircuit(1, state, backend='bosonic')
    cir()
    reference = dqp.GKPStateBargmann(*ANGLES['T'], epsilon, env_cutoff=1e-13)
    torch.testing.assert_close(
        cir.photon_number_mean_var()[0], reference.photon_number_mean_var()[0], rtol=1e-4, atol=0
    )


@ket_units
@pytest.mark.parametrize('dtype', [torch.float, torch.double])
def test_bosonic_label_component_counts(dtype):
    epsilon = torch.tensor(0.32, dtype=dtype, requires_grad=True)
    cir = dq.QumodeCircuit(1, 'vac', backend='bosonic')
    # Training only epsilon must still discard the zero logical coefficients.
    axial, diagonal = (139, 137) if dtype == torch.float else (179, 177)
    for label in LOGICAL:
        cir.gkp(0, label=label, epsilon=epsilon)
        weight = cir.sources['0'].weight
        assert weight.real.dtype == dtype
        assert weight.numel() == (diagonal if label in ('+i', '-i') else axial)


@pytest.mark.parametrize('name', ANGLES)
@pytest.mark.parametrize('dtype', [torch.float, torch.double])
def test_bosonic_angle_gradients_and_forward(name, dtype):
    def readout(state):
        density = state.marginal(0, phi=0.7, xrange=5, npoints=81, plot=False)
        observable = torch.linspace(-1, 2, 81, dtype=density.dtype).square()
        wigner = state.wigner(0, xrange=4, prange=4, npoints=21, normalize=False, plot=False)
        # Sample away from both axes to probe the imaginary logical amplitude.
        return (density * observable).sum(), wigner[0, 10, 10] + 0.37 * wigner[0, 13, 12]

    def gradients(values, angles):
        return torch.stack([torch.autograd.grad(x, angles, retain_graph=True)[0] for x in values]).double()

    angles = torch.tensor(ANGLES[name], dtype=dtype, requires_grad=True)
    eps = torch.tensor(0.3, dtype=dtype)
    actual = readout(dqp.GKPStateBosonic(*angles, eps))
    fixed = readout(dqp.GKPStateBosonic(*angles.detach(), eps))
    torch.testing.assert_close(actual, fixed, atol=5e-6 if dtype == torch.float else 1e-9, rtol=0)

    ref_angles = torch.tensor(ANGLES[name], dtype=torch.double, requires_grad=True)
    expected = readout(dqp.GKPStateBargmann(*ref_angles, epsilon=0.3, env_cutoff=1e-9))
    torch.testing.assert_close(gradients(actual, angles), gradients(expected, ref_angles), atol=3e-6, rtol=1e-5)


def test_explicit_gkp_cutoff_and_random_angles():
    # The previous approximation remains available with an explicit weight threshold.
    state = dqp.GKPStateBosonic(0.7, 0.3, amp_cutoff=0.1)
    assert state.weight.shape[-1] == 135
    assert state.weight.abs().sum().item() == pytest.approx(2.418187, abs=1e-5)
    torch.manual_seed(3)
    theta, phi = torch.rand(1)[0] * 2 * torch.pi, torch.rand(1)[0] * 2 * torch.pi
    expected = dqp.GKPStateBosonic(theta, phi)
    torch.manual_seed(3)
    assert torch.equal(dqp.GKPStateBosonic().weight, expected.weight)


@pytest.mark.parametrize('backend', ['bosonic', 'bargmann'])
def test_two_qunaughts_form_a_bell_pair(backend):
    state = grid_state('qunaught', EPSILON, backend=backend)
    bell = bell_pair(state)
    # The beam splitter maps the qunaught stabilizers onto the logical XX and ZZ correlations.
    stabilizer = displacement_mean(state, [math.sqrt(2) * SQRT_PI, 0]).real
    assert stabilizer > 0.85
    for g in ([1, 1, 0, 0], [1, -1, 0, 0], [0, 0, 1, 1], [0, 0, 1, -1]):
        correlation = displacement_mean(bell, [SQRT_PI * x for x in g])
        torch.testing.assert_close(correlation.real, stabilizer, atol=1e-3, rtol=0)
    # Each mode alone carries no logical information.
    assert displacement_mean(bell, [SQRT_PI, 0, 0, 0]).abs() < 5e-3


def test_ket_bell_pair_matches_logical_states():
    qunaught = dqp.QunaughtStateBargmann(epsilon=EPSILON, env_cutoff=1e-7)
    bell = bell_pair(qunaught).to_fock(16)[0]
    # Local truncation keeps the state in the span of the truncated |00> and |11>.
    basis = torch.stack([torch.outer(state, state).reshape(-1) for state in (fock_reference(n, 16) for n in '01')], 1)
    coeff = torch.linalg.lstsq(basis, bell.reshape(-1, 1)).solution
    torch.testing.assert_close(basis @ coeff, bell.reshape(-1, 1), atol=1e-6, rtol=0)
    # Damping makes the two logical amplitudes slightly unequal.
    assert (coeff[0] / coeff[1] - 1).abs() < 0.01


@pytest.mark.parametrize('backend', ['bosonic', 'bargmann'])
@pytest.mark.parametrize('name', ['+i', 'qunaught'])
def test_copy_and_restore(name, backend):
    state = grid_state(name, EPSILON, 0.01, backend, cutoff=7)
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
    ket = dqp.GKPStateBargmann(0.7, 0.3, epsilon=0.05)
    reference = dqp.GKPStateBargmann(
        *torch.tensor([0.7, 0.3], dtype=torch.double),
        epsilon=torch.tensor(0.05, dtype=torch.double),
    )
    for actual, expected in zip(ket.buffers(), reference.buffers(), strict=True):
        assert actual.dtype == torch.cdouble
        assert torch.equal(actual, expected)
    state = dqp.QunaughtStateBosonic(epsilon=torch.tensor(0.05, dtype=torch.double))
    assert state.cov.dtype == torch.double and state.mean.dtype == state.weight.dtype == torch.cdouble


def test_ket_gradients():
    def moments(theta, phi, epsilon):
        state = dqp.GKPStateBargmann(theta, phi, epsilon, 1e-6)
        return torch.stack([displacement_mean(state, g).real for g in ([SQRT_PI, 0], [0, SQRT_PI], [0.7, -0.4])])

    def qunaught_moment(epsilon):
        return displacement_mean(dqp.QunaughtStateBargmann(epsilon, 1e-6), [0.7, -0.4]).real

    for angles in ((0.7, 0.3), (0.0, 0.0)):
        inputs = [torch.tensor(x, dtype=torch.double, requires_grad=True) for x in (*angles, EPSILON)]
        assert torch.autograd.gradcheck(moments, inputs)
    assert torch.autograd.gradcheck(qunaught_moment, inputs[-1:])


@ket_units
@pytest.mark.parametrize(
    'cls,threshold',
    [
        (dq.GKPStateBosonic, 'amp_cutoff'),
        (dq.GKPStateBargmann, 'env_cutoff'),
        (dq.QunaughtStateBosonic, 'amp_cutoff'),
        (dq.QunaughtStateBargmann, 'env_cutoff'),
    ],
)
def test_grid_parameters(cls, threshold):
    with pytest.raises(TypeError, match='backend'):
        cls(backend='fock')
    for value in (0.0, math.nan, math.inf):
        with pytest.raises(ValueError, match='epsilon'):
            cls(epsilon=value)
    for value in (0.0, 1.0):
        with pytest.raises(ValueError, match=threshold):
            cls(**{threshold: value})


def test_ket_rejects_squeezing_beyond_double_precision():
    state = dqp.GKPStateBargmann(0.0, 0.0, epsilon=damping(18))
    torch.testing.assert_close(state.norm(), torch.ones(1, dtype=torch.double))
    with pytest.raises(ValueError, match='squeezing'):
        dqp.GKPStateBargmann(0.0, 0.0, epsilon=0.01)


@ket_units
@pytest.mark.parametrize('squeezing_db', [10, 13, 14, 15, 16])
@pytest.mark.parametrize('name', ['0', '1', '+', 'qunaught'])
def test_ket_moments_across_squeezing(name, squeezing_db):
    epsilon = damping(squeezing_db)
    state = grid_state(name, epsilon=epsilon)
    torch.testing.assert_close(state.norm(), torch.ones(1, dtype=torch.double), atol=1e-12, rtol=0)
    # Overlaps of damped position eigenstates follow from the Mehler kernel at twice the damping.
    x = (state.vec_b[0, :, 0].real * math.exp(epsilon) / math.sqrt(2)).detach()
    weight = state.coeff_c[0] * torch.exp(x**2 / 2)

    def log_kernel(eps):
        return -((x[:, None] ** 2 + x**2) * torch.cosh(2 * eps) - 2 * x[:, None] * x) / (2 * torch.sinh(2 * eps))

    def generating(eps):
        overlap = torch.exp(log_kernel(eps)) / torch.sqrt(2 * torch.sinh(2 * eps))
        # exp(-2 eps (n + 1 / 2)) includes the zero-point term.
        return torch.log((weight.conj() @ (overlap + 0j) @ weight).real)

    slope, curvature = torch.func.grad(generating)(epsilon), torch.func.hessian(generating)(epsilon)
    mean, var = state.photon_number_mean_var()
    torch.testing.assert_close(mean[0, 0], -slope / 2 - 0.5, rtol=1e-9, atol=0)
    torch.testing.assert_close(var[0, 0], curvature / 4, rtol=1e-8, atol=0)


@ket_units
@pytest.mark.parametrize('squeezing_db', [13, 14, 15, 16])
def test_bell_pair_at_high_squeezing(squeezing_db):
    qunaught = dqp.QunaughtStateBargmann(epsilon=damping(squeezing_db))
    pair, bell = qunaught.tensor_product(qunaught), bell_pair(qunaught)
    mean, var = qunaught.photon_number_mean_var()
    for state in (pair, bell):
        torch.testing.assert_close(state.norm(), torch.ones(1, dtype=torch.double), atol=1e-12, rtol=0)
    # A balanced beam splitter preserves the total photon number and the marginal means.
    total = bell.photon_number_moments(powers=[[1, 0], [0, 1], [2, 0], [1, 1], [0, 2]])[0]
    torch.testing.assert_close(total[:2], mean[0].expand(2), rtol=1e-10, atol=0)
    second = total[2] + 2 * total[3] + total[4]
    torch.testing.assert_close(second, 2 * var[0, 0] + 4 * mean[0, 0] ** 2, rtol=1e-10, atol=0)
    # The logical XX and ZZ correlations of the Bell pair equal the stabilizer of one input mode.
    stabilizer = displacement_mean(qunaught, [math.sqrt(2) * SQRT_PI, 0]).real
    assert stabilizer > math.exp(-math.pi * 10 ** (-squeezing_db / 10) / 2) - 1e-3
    for g in ([1, 1, 0, 0], [1, -1, 0, 0], [0, 0, 1, 1], [0, 0, 1, -1]):
        correlation = displacement_mean(bell, [SQRT_PI * x for x in g])
        torch.testing.assert_close(correlation, stabilizer + 0j, atol=1e-4, rtol=0)


@ket_units
@pytest.mark.parametrize('squeezing_db', [14, 16])
def test_lossy_bell_pair_at_high_squeezing(squeezing_db):
    epsilon = damping(squeezing_db).requires_grad_()
    qunaught = dqp.QunaughtStateBargmann(epsilon=epsilon)
    mean, var = qunaught.photon_number_mean_var()
    cir = dq.QumodeCircuit(2, bell_pair(qunaught).to_dm(), backend='bargmann', den_mat=True)
    for wire in range(2):
        cir.loss_t(wire, torch.tensor(0.9, dtype=torch.double))
    lossy = cir()
    torch.testing.assert_close(lossy.norm(), torch.ones(1, dtype=torch.double), atol=1e-12, rtol=0)
    lossy_mean = lossy.photon_number_mean_var(0)[0]
    torch.testing.assert_close(lossy_mean, 0.9 * mean, rtol=1e-10, atol=0)
    (slope,) = torch.autograd.grad(lossy_mean.sum(), epsilon)
    torch.testing.assert_close(slope, -1.8 * var[0, 0].detach(), rtol=1e-9, atol=0)


@ket_units
@pytest.mark.parametrize('squeezing_db', [13, 14, 15, 16])
def test_partial_trace_of_bell_pair(squeezing_db):
    epsilon = damping(squeezing_db).requires_grad_()
    qunaught = dqp.QunaughtStateBargmann(epsilon=epsilon)
    bell = bell_pair(qunaught)
    input_var = qunaught.photon_number_mean_var()[1].detach()
    mean, var = (x.detach() for x in bell.photon_number_mean_var())
    density = bell.to_dm()
    for wire in range(2):
        reduced = bell.partial_trace(wire)
        reference = density.partial_trace(wire)
        torch.testing.assert_close(reduced.norm(), torch.ones(1, dtype=torch.double), atol=1e-12, rtol=0)
        torch.testing.assert_close(reduced.norm(), reference.norm(), atol=1e-12, rtol=0)
        reduced_mean, reduced_var = reduced.photon_number_mean_var()
        torch.testing.assert_close(reduced_mean[:, 0], mean[:, 1 - wire], rtol=1e-11, atol=0)
        torch.testing.assert_close(reduced_var[:, 0], var[:, 1 - wire], rtol=1e-11, atol=0)
        torch.testing.assert_close(reduced.to_fock(6), reference.to_fock(6), atol=1e-12, rtol=0)
        (slope,) = torch.autograd.grad(reduced_mean.sum(), epsilon, retain_graph=True)
        torch.testing.assert_close(slope, -2 * input_var[0, 0], rtol=1e-9, atol=0)


@ket_units
def test_heralded_bell_mode_at_high_squeezing():
    qunaught = dqp.QunaughtStateBargmann(epsilon=damping(14))
    cir = dq.QumodeCircuit(2, bell_pair(qunaught), backend='bargmann')
    bell = cir()
    state, probability = cir.post_select([0], [2])
    # The event probability is a diagonal element of the reduced density operator.
    torch.testing.assert_close(probability, bell.partial_trace(1).to_fock(3)[:, 2, 2].real)
    for conditional in (state, state.to_dm(), state.partial_trace([0])):
        torch.testing.assert_close(conditional.norm(), torch.ones(1, dtype=torch.double), atol=1e-11, rtol=0)


@ket_units
@pytest.mark.parametrize('env_cutoff', [0.1, 0.01, 1e-4])
@pytest.mark.parametrize('name', ['0', '1', '+', 'T'])
def test_forward_is_independent_of_autograd(name, env_cutoff):
    angles = ANGLES[name]
    theta, phi = (torch.tensor(x, dtype=torch.double, requires_grad=True) for x in angles)

    def forward(*args):
        state = dqp.GKPStateBargmann(*args, env_cutoff=env_cutoff, epsilon=0.1)
        return [*state.buffers(), *state.photon_number_mean_var()]

    expected = forward(theta, phi)
    results = [forward(*angles), forward(theta.detach(), phi.detach())]
    for context in (torch.no_grad, torch.inference_mode):
        with context():
            results.append(forward(theta, phi))
    for result in results:
        assert all(torch.equal(x, y) for x, y in zip(result, expected, strict=True))


@ket_units
@pytest.mark.parametrize('env_cutoff', [0.1, 1e-4])
def test_bloch_angles_combine_fixed_codewords(env_cutoff):
    zero, one, state = (
        dqp.GKPStateBargmann(*angles, env_cutoff=env_cutoff, epsilon=0.1)
        for angles in ((0.0, 0.0), (math.pi, 0.0), (0.7, 0.3))
    )
    assert torch.equal(zero.vec_b, one.vec_b) and torch.equal(zero.vec_b, state.vec_b)
    even = torch.arange(state.coeff_c.shape[1]) % 2 == state.coeff_c.shape[1] // 2 % 2
    for codeword, keep in ((zero, even), (one, ~even)):
        ratio = state.coeff_c[0, keep] / codeword.coeff_c[0, keep]
        torch.testing.assert_close(ratio, ratio[:1].expand_as(ratio))
        assert codeword.coeff_c[0, ~keep].abs().max() < 1e-15


@ket_units
@pytest.mark.parametrize('theta', [0.0, math.pi / 2, math.pi, 0.7])
@pytest.mark.parametrize('env_cutoff', [0.1, 1e-4])
def test_angle_gradients_at_logical_states(theta, env_cutoff):
    def readout(theta, phi):
        state = dqp.GKPStateBargmann(theta, phi, 0.1, env_cutoff)
        # The logical Z and X displacements depend on theta to first order at the poles and the equator.
        return torch.stack([displacement_mean(state, g).real for g in ([SQRT_PI, 0], [0, SQRT_PI], [SQRT_PI, SQRT_PI])])

    inputs = tuple(torch.tensor(x, dtype=torch.double, requires_grad=True) for x in (theta, 0.3))
    assert torch.autograd.gradcheck(readout, inputs)
    jacobian = torch.autograd.functional.jacobian(readout, inputs)[0]
    assert jacobian.abs().max() > 0.1


@ket_units
@pytest.mark.parametrize('squeezing_db', [10, 14, 16])
@pytest.mark.parametrize('name', ['0', 'T', 'qunaught', 'bell'])
def test_damping_gradient_matches_number_variance(name, squeezing_db):
    epsilon = damping(squeezing_db).requires_grad_()
    if name in ('0', 'T'):
        state = dqp.GKPStateBargmann(*ANGLES[name], epsilon=epsilon)
    else:
        state = dqp.QunaughtStateBargmann(epsilon=epsilon)
        if name == 'bell':
            state = bell_pair(state)
    # For exp(-epsilon * n) with fixed peaks, the derivative of the total number is -2 Var(n).
    second, mean = state.photon_number_moments()
    (slope,) = torch.autograd.grad(mean.sum(), epsilon, retain_graph=True)
    torch.testing.assert_close(slope, -2 * second.sum().detach(), rtol=1e-9, atol=0)
    (norm_slope,) = torch.autograd.grad(state.norm().sum(), epsilon)
    assert norm_slope.abs() < 1e-9


@ket_units
def test_logical_zero_downcast():
    def gradient(convert):
        theta = torch.tensor(0.0, dtype=torch.double, requires_grad=True)
        state = convert(dqp.GKPStateBargmann(theta, 0.0, epsilon=0.1))
        p = state.marginal(0, math.pi / 2, npoints=41, plot=False)
        return torch.autograd.grad(p.square().sum(), theta)[0]

    reference = gradient(lambda g: g.to_dm())
    for convert in (lambda g: g.to_dm().float(), lambda g: g.float().to_dm()):
        torch.testing.assert_close(gradient(convert), reference, atol=1e-5, rtol=0)
        state = convert(grid_state('0'))
        torch.testing.assert_close(state.norm(), torch.ones(1), atol=1e-5, rtol=0)


@ket_units
def test_grid_product_with_auxiliary_downcast():
    ket = dqp.QunaughtStateBargmann()
    photon = dqp.BargmannState([1]).double()
    joint = ket.tensor_product(photon).float()
    reference = ket.float().tensor_product(photon.float())
    torch.testing.assert_close(joint.norm(), reference.norm(), atol=1e-5, rtol=0)


@ket_units
def test_high_squeezing_projectors():
    q = dqp.QunaughtStateBargmann(epsilon=0.02)
    torch.testing.assert_close(q.to_dm().norm(), q.norm())
    torch.testing.assert_close(q.to_dm().marginal(0, plot=False), q.marginal(0, plot=False))
    q = dqp.QunaughtStateBargmann(epsilon=0.04)
    torch.testing.assert_close(q.to_dm().tensor_product(q).norm(), q.tensor_product(q).to_dm().norm())


@ket_units
@pytest.mark.parametrize('epsilon', [9.0, 10.0])
def test_ill_conditioned_normalization(epsilon):
    with pytest.raises(ValueError, match='normalization'):
        dqp.GKPStateBargmann(3 * math.pi / 4, math.pi, epsilon=epsilon, env_cutoff=1e-9)


@pytest.mark.parametrize('eps', [0.05, 0.32, 0.5, 2.0])
def test_default_gkp_photon_statistics(eps):
    epsilon = torch.tensor(eps, dtype=torch.double)
    state = dqp.GKPStateBosonic(0.0, 0.0, epsilon)
    cir = dq.QumodeCircuit(1, state, backend='bosonic')
    cir()
    actual = cir.photon_number_mean_var()
    expected = dqp.GKPStateBargmann(0.0, 0.0, epsilon).photon_number_mean_var()
    assert all(x.item() > 0 for x in actual)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=0)


@pytest.mark.parametrize('name', ['0', 'qunaught'])
def test_bosonic_default_marginal(name):
    for eps in (0.05, EPSILON):
        q = dqp.QunaughtStateBosonic(eps) if name == 'qunaught' else dqp.GKPStateBosonic(0.0, 0.0, eps)
        density = q.marginal(0, npoints=1001, plot=False)
        assert density.min() >= -torch.finfo(density.dtype).eps


@pytest.mark.parametrize('eps', [2.0, 3.0, 4.0])
def test_qunaught_near_vacuum(eps):
    q = dqp.QunaughtStateBosonic(epsilon=torch.tensor(eps, dtype=torch.double))
    cir = dq.QumodeCircuit(1, q, backend='bosonic')
    cir()
    actual = cir.photon_number_mean_var()
    ref = dqp.QunaughtStateBargmann(epsilon=eps, env_cutoff=1e-12)
    torch.testing.assert_close(actual, ref.photon_number_mean_var(), atol=1e-12, rtol=0)
    assert all(x.item() >= 0 for x in actual)


def test_qunaught_strong_damping_gradient():
    eps = torch.tensor(10.0, dtype=torch.float, requires_grad=True)
    value = dqp.QunaughtStateBosonic(epsilon=eps).mean.real.square().sum()
    slope = torch.autograd.grad(value, eps)[0]
    assert value > 0
    torch.testing.assert_close(slope, -2 * eps.tanh() * value, atol=0, rtol=1e-5)
