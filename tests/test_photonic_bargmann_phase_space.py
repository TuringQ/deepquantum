"""Analytic Wigner functions and quadrature densities of Bargmann states."""

import math

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from scipy.special import eval_genlaguerre, eval_hermite, gammaln

import deepquantum as dq
import deepquantum.photonic as dqp
from deepquantum.photonic import bargmann

PI = math.pi
DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
UNITS = [(1.0, 2**-0.5), (2.0, 2**-0.5), (1.0, 1.0), (2.0, 0.3)]
ANGLES = {
    '0': (0.0, 0.0),
    '1': (PI, 0.0),
    '+': (PI / 2, 0.0),
    '-': (PI / 2, PI),
    '+i': (PI / 2, -PI / 2),
    '-i': (PI / 2, PI / 2),
    'T': (0.7, 0.3),
}


def double(value, requires_grad=False):
    return torch.tensor(value, dtype=torch.double, requires_grad=requires_grad)


@pytest.fixture(autouse=True, params=[UNITS[0]], ids=['hbar1'])
def photonic_units(request, monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', request.param[0])
    monkeypatch.setattr(dqp, 'kappa', request.param[1])


all_units = pytest.mark.parametrize('photonic_units', UNITS, indirect=True, ids=str)


def vacuum_std():
    return math.sqrt(dqp.hbar) / (2 * dqp.kappa)


def readout(state, scale=1.0, wire=0):
    """Return an asymmetric rectangular grid with the unnormalized Wigner function."""
    xrange, prange = [-6 * scale, 5 * scale], [-4.5 * scale, 6.5 * scale]
    x = torch.linspace(*xrange, 23, dtype=torch.double)[:, None]
    p = torch.linspace(*prange, 27, dtype=torch.double)
    return x, p, state.wigner(wire, xrange, prange, [23, 27], plot=False, normalize=False)[0]


def density(state, phi, width=6.0, npoints=61, wire=0):
    grid = torch.linspace(-width, width, npoints, dtype=torch.double)
    return grid, state.marginal(wire, phi, width, npoints, plot=False)[0]


def gaussian(x, mean, var):
    return torch.exp(-((x - mean) ** 2) / (2 * var)) / math.sqrt(2 * PI * var)


def grid_state(name, epsilon, amp_cutoff=None, backend='bargmann'):
    if name == 'qunaught':
        return dqp.QunaughtState(amp_cutoff, epsilon, backend=backend)
    # The Bosonic construction uses the default precision for its means and covariance.
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.double)
    try:
        return dqp.GKPState(*ANGLES[name], amp_cutoff, epsilon, backend=backend)
    finally:
        torch.set_default_dtype(default)


def damping(squeezing_db):
    return double(math.atanh(10 ** (-squeezing_db / 10)))


def bell_pair(state):
    cir = dq.QumodeCircuit(2, state.tensor_product(state), backend='bargmann')
    cir.bs([0, 1], double([PI / 4, 0.0]))
    return cir()


def conditional_circuit(lossy):
    cir = dq.QumodeCircuit(3, 'vac', backend='gaussian', cutoff=6)
    for wire, r in enumerate((0.7, -0.5, 0.6)):
        cir.s(wire, r)
    cir.bs([0, 1], [0.7, 0.2])
    cir.bs([1, 2], [0.5, 0.9])
    cir.ps(0, 0.4)
    if lossy:
        for wire in range(3):
            cir.loss_t(wire, 0.8)
    cir.to(torch.double)
    cir()
    return cir


# Closed forms


@all_units
@pytest.mark.parametrize('den_mat', [False, True])
def test_vacuum_and_coherent_state(den_mat):
    s = vacuum_std()
    alpha = 1.3 * np.exp(0.7j)
    cir = dq.QumodeCircuit(1, 'vac', backend='bargmann')
    cir.d(0, double(1.3), double(0.7))
    for state, mean in ((dqp.BargmannState('vac').to(torch.double), 0j), (cir(), 2 * s * alpha)):
        state = state.to_dm() if den_mat else state
        x, p, wigner = readout(state, s)
        expected = gaussian(x, mean.real, s**2) * gaussian(p, mean.imag, s**2)
        torch.testing.assert_close(wigner, expected, atol=1e-14 / s**2, rtol=0)
        for phi in (0.0, 0.9, PI / 2):
            grid, values = density(state, phi, 6 * s)
            center = mean.real * math.cos(phi) + mean.imag * math.sin(phi)
            torch.testing.assert_close(values, gaussian(grid, center, s**2), atol=1e-14 / s, rtol=0)


def test_vacuum_in_default_units(monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', 2)
    x, p, wigner = readout(dqp.BargmannState('vac'))
    torch.testing.assert_close(wigner.double(), torch.exp(-(x**2 + p**2) / 2) / (2 * PI), atol=1e-7, rtol=0)
    grid, values = density(dqp.BargmannState('vac'), 0.0)
    torch.testing.assert_close(values.double(), torch.exp(-(grid**2) / 2) / math.sqrt(2 * PI), atol=1e-7, rtol=0)


@all_units
@pytest.mark.parametrize('den_mat', [False, True])
def test_gaussian_states_match_moments(den_mat):
    s = vacuum_std()
    # A double-precision vacuum keeps the state pure for every kappa.
    vacuum = [torch.eye(2, dtype=torch.double) * s**2, torch.zeros(2, 1, dtype=torch.double)]
    cir = dq.QumodeCircuit(1, vacuum, backend='gaussian')
    cir.s(0, double(0.8), double(0.6))
    cir.d(0, double(0.7), double(1.9))
    if den_mat:
        cir.loss_t(0, double(0.6))
    cir.to(torch.double)
    cov, mean = cir()
    gaussian_state = dq.GaussianState([cov, mean])
    state = dqp.BargmannState(gaussian_state, den_mat=den_mat)
    _, _, wigner = readout(state, s)
    expected = gaussian_state.wigner(0, [-6 * s, 5 * s], [-4.5 * s, 6.5 * s], [23, 27], plot=False, normalize=False)
    torch.testing.assert_close(wigner, expected[0], atol=1e-13 / s**2, rtol=0)
    for phi in (0.0, 0.4, PI / 2):
        axis = double([math.cos(phi), math.sin(phi)])
        var = (axis @ cov.reshape(2, 2) @ axis).item()
        grid, values = density(state, phi, 6 * s)
        torch.testing.assert_close(values, gaussian(grid, (axis @ mean.reshape(2)).item(), var), atol=1e-13 / s, rtol=0)


def test_thermal_state():
    var = 3.4 * vacuum_std() ** 2
    state = dqp.BargmannState([torch.eye(2).double() * var, torch.zeros(2, 1).double()], den_mat=True)
    x, p, wigner = readout(state)
    torch.testing.assert_close(wigner, gaussian(x, 0, var) * gaussian(p, 0, var), atol=1e-14, rtol=0)


@all_units
@pytest.mark.parametrize(('n', 'atol'), [(1, 1e-14), (2, 1e-14), (3, 1e-14), (10, 1e-13), (20, 1e-13)])
def test_fock_states(n, atol):
    s = vacuum_std()
    state = dqp.BargmannState([n]).to(torch.double)
    x, p, wigner = readout(state, s)
    r2 = (x**2 + p**2) / s**2
    laguerre = torch.as_tensor(eval_genlaguerre(n, 0, r2.numpy()))
    expected = (-1) ** n * torch.exp(-r2 / 2) * laguerre / (2 * PI * s**2)
    torch.testing.assert_close(wigner, expected, atol=atol / s**2, rtol=0)
    for source in (state, state.to_dm()) if n < 5 else (state,):
        grid, values = density(source, 1.1, 6 * s)
        y = (grid / (math.sqrt(2) * s)).numpy()
        norm = math.exp(-n * math.log(2) - gammaln(n + 1)) / (math.sqrt(2 * PI) * s)
        expected = torch.as_tensor(eval_hermite(n, y) ** 2 * np.exp(-(y**2)) * norm)
        torch.testing.assert_close(values, expected, atol=1e-13 / s, rtol=0)


def hermite_wavefunction(n, grid):
    """Evaluate a number-state wavefunction by the stable recurrence of normalized Hermite functions."""
    s = vacuum_std()
    y = grid / (math.sqrt(2) * s)
    values = [torch.exp(-(y**2) / 2) * (2 * PI * s**2) ** -0.25]
    values.append(math.sqrt(2) * y * values[0])
    for k in range(1, n):
        values.append(math.sqrt(2 / (k + 1)) * y * values[k] - math.sqrt(k / (k + 1)) * values[k - 1])
    return values[n]


def number_wigner(m, n, x, p):
    """Evaluate the Wigner function of |m><n| for m <= n with normalized Laguerre functions."""
    s = vacuum_std()
    r2 = (x**2 + p**2) / s**2
    order = n - m
    # Include the power, the Gaussian and the factorials in the recurrence to keep every value of order one.
    values = [torch.exp(-r2 / 2 + order / 2 * torch.log(r2 + 1e-300) - math.lgamma(order + 1) / 2)]
    for k in range(m):
        previous = values[k - 1] * math.sqrt(k * (k + order)) if k else 0
        step = (2 * k + 1 + order - r2) * values[k] - previous
        values.append(step / math.sqrt((k + 1) * (k + 1 + order)))
    phase = torch.exp(1j * order * torch.atan2(p + 0 * x, x + 0 * p))
    return (-1) ** m * values[m] * phase / (2 * PI * s**2)


@pytest.mark.parametrize('photonic_units', [UNITS[1], UNITS[3]], indirect=True, ids=str)
@pytest.mark.parametrize('n', [40, 59, 60, 100])
def test_high_photon_numbers(n):
    s = vacuum_std()
    width = 24 * s
    x = torch.linspace(-width, width, 81, dtype=torch.double)
    expected = number_wigner(n, n, x[:, None], x).real
    # The reference reproduces the parity at the origin.
    assert expected[40, 40].item() == pytest.approx((-1) ** n / (2 * PI * s**2), rel=1e-12)
    probability = hermite_wavefunction(n, x) ** 2
    ket = dqp.BargmannState([n]).to(torch.double)
    for state in (ket, ket.to_dm()):
        wigner = state.wigner(0, width, width, 81, plot=False, normalize=False)[0]
        torch.testing.assert_close(wigner, expected, atol=1e-13 / s**2, rtol=0)
        for phi in (0.0, 1.1):
            values = state.marginal(0, phi, width, 81, plot=False)[0]
            torch.testing.assert_close(values, probability, atol=1e-13 / s, rtol=0)
            assert values.min() > -1e-15 / s


def test_superposition_of_even_and_odd_photon_numbers():
    amplitudes = {0: 0.3, 7: 0.4j, 20: 0.2 + 0.1j, 41: -0.5, 60: 0.6 - 0.2j}
    tensor = torch.zeros(1, 61, dtype=torch.cdouble)
    for n, amplitude in amplitudes.items():
        tensor[0, n] = amplitude
    ket = dqp.BargmannState(tensor, nmode=1)
    x = torch.linspace(-13, 13, 53, dtype=torch.double)
    expected = 0
    for m, left in amplitudes.items():
        for n, right in amplitudes.items():
            if m <= n:
                term = left * np.conj(right) * number_wigner(m, n, x[:, None], x)
                expected = expected + (1 if m == n else 2) * term.real
    for state in (ket, ket.to_dm()):
        wigner = state.wigner(0, 13, 13, 53, plot=False, normalize=False)[0]
        torch.testing.assert_close(wigner, expected, atol=1e-13, rtol=0)
        for phi in (0.0, 0.7, PI / 2):
            waves = [a * np.exp(-1j * n * phi) * hermite_wavefunction(n, x) for n, a in amplitudes.items()]
            values = state.marginal(0, phi, 13, 53, plot=False)[0]
            torch.testing.assert_close(values, sum(waves).abs() ** 2, atol=1e-13, rtol=0)


def test_high_photon_numbers_after_loss_and_squeezing():
    x = torch.linspace(-12, 12, 49, dtype=torch.double)
    cir = dq.QumodeCircuit(1, dqp.BargmannState([40]).to(torch.double).to_dm(), backend='bargmann', den_mat=True)
    cir.loss_t(0, double(0.7))
    lossy = cir()
    weights = [math.comb(40, k) * 0.7**k * 0.3 ** (40 - k) for k in range(41)]
    expected = sum(w * number_wigner(k, k, x[:, None], x).real for k, w in enumerate(weights))
    torch.testing.assert_close(lossy.wigner(0, 12, 12, 49, False, normalize=False)[0], expected, atol=1e-13, rtol=0)
    expected = sum(w * hermite_wavefunction(k, x) ** 2 for k, w in enumerate(weights))
    torch.testing.assert_close(lossy.marginal(0, 0.4, 12, 49, False)[0], expected, atol=1e-13, rtol=0)
    # A rotated squeezed state has correlated quadratures and uses the two-dimensional path.
    cir = dq.QumodeCircuit(1, dqp.BargmannState([50]).to(torch.double), backend='bargmann')
    cir.s(0, double(0.5), double(0.9))
    state = cir()
    gate = dq.QumodeCircuit(1, 'vac', backend='gaussian')
    gate.s(0, double(0.5), double(0.9))
    symplectic = gate.get_symplectic().double().reshape(2, 2)
    points = torch.linalg.solve(symplectic, torch.stack(torch.meshgrid(x, x, indexing='ij')).reshape(2, -1))
    expected = number_wigner(50, 50, points[0], points[1]).real.reshape(49, 49)
    torch.testing.assert_close(state.wigner(0, 12, 12, 49, False, normalize=False)[0], expected, atol=1e-13, rtol=0)
    scale = torch.linalg.vector_norm(symplectic[0])
    expected = hermite_wavefunction(50, x / scale) ** 2 / scale
    for source in (state, state.to_dm()):
        torch.testing.assert_close(source.marginal(0, 0.0, 12, 49, False)[0], expected, atol=1e-13, rtol=0)


@pytest.mark.parametrize('photons', [(8, 8), (12, 12), (20, 3)])
def test_interference_of_many_photons(photons):
    m, n = photons
    cir = dq.QumodeCircuit(2, dqp.BargmannState([m, n]).to(torch.double), backend='bargmann')
    cir.bs([0, 1], double([PI / 4, 0.3]))
    # The reduced state is diagonal with the squared elements of an orthogonal rotation.
    order = torch.arange(m + n, dtype=torch.double)
    step = torch.sqrt((order + 1) * (m + n - order)) * PI / 4
    weights = torch.linalg.matrix_exp(torch.diag(step, -1) - torch.diag(step, 1))[:, m] ** 2
    x = torch.linspace(-9, 9, 37, dtype=torch.double)
    state = cir()
    expected = sum(w * number_wigner(k, k, x[:, None], x).real for k, w in enumerate(weights))
    torch.testing.assert_close(state.wigner(0, 9, 9, 37, False, normalize=False)[0], expected, atol=1e-10, rtol=0)
    expected = sum(w * hermite_wavefunction(k, x) ** 2 for k, w in enumerate(weights))
    torch.testing.assert_close(state.marginal(0, 0.4, 9, 37, False)[0], expected, atol=1e-10, rtol=0)


def test_fock_superposition_matches_fock_backend():
    amplitudes = [(0.5, [0, 1]), (0.4 + 0.3j, [2, 0]), (-0.2j, [1, 3]), (0.6, [3, 1])]
    state = dqp.BargmannState(amplitudes)
    fock = dq.FockState(amplitudes, 2, 5, False)
    for wire in range(2):
        _, _, wigner = readout(state, wire=wire)
        expected = fock.wigner(wire, [-6.0, 5.0], [-4.5, 6.5], [23, 27], plot=False)
        torch.testing.assert_close(wigner, expected[0], atol=1e-6, rtol=0)


# Grid states


def bosonic_density(state, phi, grid):
    axis = torch.tensor([math.cos(phi), math.sin(phi)], dtype=torch.cdouble)
    mean = state.mean[0, ..., 0].to(torch.cdouble) @ axis
    var = (axis @ state.cov[0, 0].to(torch.cdouble) @ axis).real
    terms = state.weight[0] * torch.exp(-((grid[:, None] - mean) ** 2) / (2 * var)) / torch.sqrt(2 * PI * var)
    return terms.sum(-1).real


@pytest.mark.parametrize('squeezing_db', [6, 10, 13, 14, 15, 16])
@pytest.mark.parametrize('name', ['0', 'T', 'qunaught'])
def test_grid_states_match_bosonic_backend(name, squeezing_db):
    epsilon = damping(squeezing_db)
    # Both references are converged separately, since their truncations have different meanings.
    amp_cutoff = 1e-9 if squeezing_db < 15 else 1e-7
    ket = grid_state(name, epsilon, amp_cutoff)
    bosonic = grid_state(name, epsilon, 1e-12, 'bosonic')
    x, p, wigner = readout(ket)
    expected = bosonic.wigner(0, [-6.0, 5.0], [-4.5, 6.5], [23, 27], plot=False, normalize=False)[0]
    torch.testing.assert_close(wigner, expected, atol=1e-10, rtol=0)
    default = readout(grid_state(name, epsilon))[2]
    torch.testing.assert_close(default, expected, atol=2e-5, rtol=0)
    for phi in (0.0, PI / 4, PI / 2, 1.0):
        grid, values = density(ket, phi, 9.0, 301)
        torch.testing.assert_close(values, bosonic_density(bosonic, phi, grid), atol=2 * amp_cutoff, rtol=0)


@pytest.mark.parametrize('name', [*ANGLES, 'qunaught'])
def test_grid_state_structure(name):
    state = grid_state(name, damping(10))
    spacing = math.sqrt(2 * PI) if name == 'qunaught' else math.sqrt(PI)
    # Interference between peaks gives genuine negative values.
    wigner = state.wigner(0, 6, 6, 121, plot=False, normalize=False)[0]
    assert wigner.min() < -0.05
    grid, position = density(state, 0.0, 18.0, 7201)
    _, momentum = density(state, PI / 2, 18.0, 7201)
    step = grid[1] - grid[0]
    contraction = math.cosh(damping(10).item())
    even, odd = {'0': (1, 0), '1': (0, 1), 'qunaught': (1, 1)}.get(name, (1, 1))
    for values, parities in ((position, (even, odd)), (momentum, {'+': (1, 0), '-': (0, 1)}.get(name, (1, 1)))):
        torch.testing.assert_close(values.sum() * step, double(1.0), atol=1e-10, rtol=0)
        assert values.min() > -1e-14
        for k in range(3):
            center = k * spacing / contraction
            window = (grid - center).abs() < spacing / 2
            mass = values[window].sum() * step
            if not parities[k % 2]:
                assert mass < 1e-3
                continue
            assert mass > 0.01
            mean = (grid * values)[window].sum() * step / mass
            var = ((grid - mean) ** 2 * values)[window].sum() * step / mass
            assert mean.item() == pytest.approx(center, abs=2e-3)
            # Tails of the neighboring peaks reach into the window.
            assert var.item() == pytest.approx(0.05, rel=0.05)
    if name == 'qunaught':
        torch.testing.assert_close(position, momentum, atol=1e-4, rtol=0)


@pytest.mark.parametrize('squeezing_db', [10, 13, 14, 15, 16])
def test_bell_pair_marginals(squeezing_db):
    qunaught = dqp.QunaughtState(epsilon=damping(squeezing_db), backend='bargmann')
    bell = bell_pair(qunaught)
    lost = math.exp((math.log(torch.finfo(torch.double).tiny) + 20) * 10 ** (-squeezing_db / 10))
    reduced = bell.partial_trace(1)
    torch.testing.assert_close(readout(bell)[2], readout(reduced)[2], atol=1e-13 + lost, rtol=0)
    reduced = bell.partial_trace(0)
    grid, values = density(bell, 0.4, 40.0, 2667, wire=1)
    torch.testing.assert_close(values, density(reduced, 0.4, 40.0, 2667)[1], atol=1e-13 + lost, rtol=0)
    step = grid[1] - grid[0]
    assert values.min() > -1e-14
    torch.testing.assert_close(values.sum() * step, double(1.0), atol=1e-10, rtol=0)
    variance = bell.quadrature_moments(1, 0.4)[0].squeeze()
    torch.testing.assert_close((grid**2 * values).sum() * step, variance, rtol=1e-10, atol=0)


# Consistency between readouts


@pytest.mark.parametrize('lossy', [False, True])
@pytest.mark.parametrize(
    ('detector', 'photons'), [('pnrd', [2, 1]), ('pnrd', [3, 3]), ('pnrd', [0, 0]), ('threshold', [1, 1])]
)
def test_conditional_states(detector, photons, lossy):
    state, probability = conditional_circuit(lossy).post_select([1, 2], photons, detector=detector, normalize=False)
    rho = state.to_dm().to_fock(30)
    fock = dq.FockState(rho, 1, 30, False, True)
    _, _, wigner = readout(state)
    expected = fock.wigner(0, [-6.0, 5.0], [-4.5, 6.5], [23, 27], plot=False)[0]
    torch.testing.assert_close(wigner, expected, atol=1e-7, rtol=0)
    # The density keeps the event probability, and a grid-normalized Wigner function removes it.
    grid, values = density(state, 0.6, 14.0, 1401)
    step = grid[1] - grid[0]
    torch.testing.assert_close(values.sum() * step, probability[0], rtol=1e-9, atol=0)
    torch.testing.assert_close(density(state.to_dm(), 0.6, 14.0, 1401)[1], values, atol=1e-14, rtol=0)
    span = {'xrange': 14, 'prange': 14, 'npoints': 141, 'plot': False}
    raw, normalized = (state.wigner(0, normalize=x, **span) for x in (False, True))
    torch.testing.assert_close(normalized * probability[0], raw, atol=1e-12, rtol=0)


@pytest.mark.parametrize('source', ['fock', 'two_mode', 'conditional', 'grid'])
def test_moments_parity_and_projections(source):
    if source == 'fock':
        state = dqp.BargmannState([(0.6, [0]), (0.3 + 0.2j, [1]), (-0.5j, [4])]).to(torch.double)
    elif source == 'two_mode':
        cir = dq.QumodeCircuit(2, dqp.BargmannState([1, 0]), backend='bargmann')
        cir.s2([0, 1], double(0.5), double(0.3))
        cir.d(0, double(0.4), double(1.0))
        state = cir()
    elif source == 'conditional':
        state = conditional_circuit(True).post_select([1, 2], [2, 1])[0]
    else:
        state = grid_state('T', damping(8))
    width, npoints = 14.0, 281
    grid = torch.linspace(-width, width, npoints, dtype=torch.double)
    step = grid[1] - grid[0]
    weight = state.norm()[0]
    wigner = state.wigner(0, width, width, npoints, plot=False, normalize=False)[0]
    torch.testing.assert_close(wigner.sum() * step**2, weight, atol=1e-9, rtol=0)
    for phi, axis in ((0.0, 1), (PI / 2, 0)):
        torch.testing.assert_close(wigner.sum(axis) * step, density(state, phi, width, npoints)[1], atol=1e-9, rtol=0)
    for phi in (0.0, 0.7, 2.0):
        values = density(state, phi, width, npoints)[1]
        cov, mean = state.quadrature_moments(0, phi)
        first = (grid * values).sum() * step / weight
        torch.testing.assert_close(first, mean.squeeze(), atol=1e-8, rtol=0)
        second = (grid**2 * values).sum() * step / weight
        torch.testing.assert_close(second - first**2, cov.squeeze(), atol=1e-7, rtol=0)
        opposite = density(state, phi + PI, width, npoints)[1]
        torch.testing.assert_close(opposite.flip(0), values, atol=1e-13, rtol=0)
    # The origin of the Wigner function measures the photon-number parity.
    reduced = state.partial_trace(1) if state.nmode == 2 else state.to_dm()
    diagonal = reduced.to_fock(60)[0].diagonal().real
    parity = (diagonal * (-1) ** torch.arange(60)).sum() / (2 * PI * vacuum_std() ** 2)
    torch.testing.assert_close(
        state.wigner(0, 1, 1, 3, plot=False, normalize=False)[0, 1, 1], parity, atol=1e-7, rtol=0
    )


def test_two_mode_squeezed_state_is_locally_thermal():
    cir = dq.QumodeCircuit(2, 'vac', backend='bargmann')
    cir.s2([0, 1], double(0.7))
    var = vacuum_std() ** 2 * math.cosh(1.4)
    for wire in range(2):
        x, p, wigner = readout(cir(), wire=wire)
        torch.testing.assert_close(wigner, gaussian(x, 0, var) * gaussian(p, 0, var), atol=1e-14, rtol=0)


@pytest.mark.parametrize('wire', [0, 1])
def test_lossy_non_gaussian_modes(wire):
    cir = dq.QumodeCircuit(2, dqp.BargmannState([2, 1], den_mat=True), backend='bargmann', den_mat=True, cutoff=5)
    cir.s(0, double(0.3))
    cir.bs([0, 1], double([0.6, 0.4]))
    cir.loss_t(0, double(0.7))
    cir.loss_t(1, double(0.9))
    state = cir()
    rho = state.partial_trace(1 - wire).to_fock(24)
    expected = dq.FockState(rho, 1, 24, False, True).wigner(0, [-6.0, 5.0], [-4.5, 6.5], [23, 27], plot=False)[0]
    torch.testing.assert_close(readout(state, wire=wire)[2], expected, atol=1e-6, rtol=0)


def test_total_count_conditioning():
    # A detector that sums over two orthogonal basis modes selects a block of ket and bra variables.
    cir = dq.QumodeCircuit(3, 'vac', backend='bargmann', cutoff=8)
    for wire, r in enumerate((0.6, 0.4, 0.3)):
        cir.s(wire, double(r))
    cir.bs([0, 1], double([0.6, 0.3]))
    cir.bs([0, 2], double([0.4, 0.1]))
    ket = cir()
    state = ket._condition_on_counts([[1, 2]], (2,), 'pnrd')
    assert max(state.polyexp.aux_sizes) == 4
    patterns = [ket._condition_on_counts([[1], [2]], n, 'pnrd') for n in ((2, 0), (1, 1), (0, 2))]
    torch.testing.assert_close(readout(state)[2], sum(readout(x)[2] for x in patterns), atol=1e-13, rtol=0)
    expected = sum(density(x, 0.8)[1] for x in patterns)
    torch.testing.assert_close(density(state, 0.8)[1], expected, atol=1e-13, rtol=0)


def test_correlated_gaussians_match_bosonic_backend():
    epsilon = damping(8)
    states = []
    for backend, amp_cutoff in (('bargmann', 1e-9), ('bosonic', 1e-12)):
        cir = dq.QumodeCircuit(1, grid_state('T', epsilon, amp_cutoff, backend), backend=backend)
        cir.s(0, double(0.5), double(1.1))
        cir.ps(0, double(0.3))
        states.append(cir() if backend == 'bargmann' else dqp.BosonicState(cir()))
    expected = states[1].wigner(0, [-6.0, 5.0], [-4.5, 6.5], [23, 27], plot=False, normalize=False)[0]
    # Squeezing amplifies the relative weight of the outer peaks removed by the truncation of 1e-9.
    torch.testing.assert_close(readout(states[0])[2], expected, atol=1e-8, rtol=0)


# Numerical safety


def test_screening_keeps_every_relevant_term(monkeypatch):
    bell = bell_pair(dqp.QunaughtState(epsilon=damping(8), amp_cutoff=1e-3, backend='bargmann'))
    values = [(readout(state)[2], density(state, 0.3)[1]) for state in (bell, bell.partial_trace(1))]
    monkeypatch.setattr(bargmann, '_MIN_SCREENED_TERMS', math.inf)
    for state, (wigner, marginal) in zip((bell, bell.partial_trace(1)), values, strict=True):
        torch.testing.assert_close(readout(state)[2], wigner, atol=1e-15, rtol=0)
        torch.testing.assert_close(density(state, 0.3)[1], marginal, atol=1e-15, rtol=0)


def test_blocks_do_not_change_values(monkeypatch):
    state = conditional_circuit(True).post_select([1, 2], [1, 1], detector='threshold')[0]
    grid = grid_state('T', damping(10))
    expected = [(readout(x)[2], density(x, 0.3)[1]) for x in (state, grid, grid.to_dm())]
    monkeypatch.setattr(bargmann, '_block_size', lambda *_: 3)
    for x, (wigner, marginal) in zip((state, grid, grid.to_dm()), expected, strict=True):
        torch.testing.assert_close(readout(x)[2], wigner, atol=1e-14, rtol=0)
        torch.testing.assert_close(density(x, 0.3)[1], marginal, atol=1e-14, rtol=0)


def test_lost_branch_raises():
    alphas = torch.tensor([0.0, 30.0], dtype=torch.cdouble)
    kernel = dqp.BargmannPolyExp(
        torch.zeros(1, 2, 1, 1, dtype=torch.cdouble),
        alphas.reshape(1, 2, 1),
        torch.exp(-(alphas.abs() ** 2) / 2).reshape(1, 2) + 0j,
    )
    state = dqp.BargmannState(kernel)
    center = 60 * vacuum_std()
    grid = torch.linspace(center - 3, center + 3, 31, dtype=torch.double)
    values = state.marginal(0, 0.0, [center - 3, center + 3], 31, plot=False)[0]
    torch.testing.assert_close(values, gaussian(grid, center, vacuum_std() ** 2), atol=1e-12, rtol=0)
    # The density kernel cannot store exp(-900).
    for method in ('wigner', 'marginal'):
        with pytest.raises(ValueError, match='finite'):
            getattr(state.to_dm(), method)(0, plot=False)


def test_unreliable_polynomials_raise(monkeypatch):
    # The two derivative variables act on the same mode. This antisymmetric combination cancels completely.
    n = 10
    coeff = torch.zeros(1, 1, n + 1, n + 1, dtype=torch.cdouble)
    for k in range(n + 1):
        coeff[0, 0, k, n - k] = (-1) ** k * math.sqrt(math.comb(n, k) / 2**n)
    mat_a = torch.tensor([[0, 1, 1 + 1e-9], [1, 0, 0], [1 + 1e-9, 0, 0]], dtype=torch.cdouble).reshape(1, 1, 3, 3)
    state = dqp.BargmannState(dqp.BargmannPolyExp(mat_a, torch.zeros(1, 1, 3, dtype=torch.cdouble), coeff))
    for method in ('wigner', 'marginal'):
        with pytest.raises(ValueError, match='six digits'):
            getattr(state, method)(0, npoints=3, plot=False)
    monkeypatch.setitem(bargmann._memory_limits, torch.device('cpu'), 10**6)
    with pytest.raises(MemoryError, match='set_bargmann_memory_limit'):
        dqp.BargmannState([30]).wigner(0, npoints=3, plot=False)


def test_small_event_probability_keeps_relative_precision():
    cir = dq.QumodeCircuit(2, 'vac', backend='gaussian', cutoff=4)
    cir.s2([0, 1], 1e-3)
    cir.to(torch.double)
    cir()
    state, probability = cir.post_select([1], [3], normalize=False)
    assert probability < 1e-17
    x, p, wigner = readout(state)
    expected = readout(dqp.BargmannState([3]).to(torch.double))[2]
    torch.testing.assert_close(wigner / probability, expected, atol=1e-10, rtol=0)
    # Grid normalization has no absolute threshold for the event probability.
    normalized = state.wigner(0, 9, 9, 121, plot=False)
    torch.testing.assert_close(normalized[0, 60, 60], double(-1 / (2 * PI * vacuum_std() ** 2)), rtol=1e-9, atol=0)


# Derivatives

small = {'xrange': [-3, 2.6], 'prange': [-2.4, 3], 'npoints': [4, 5], 'plot': False, 'normalize': False}


def marginal_values(state, phi=0.4, wire=0):
    return state.marginal(wire, phi, [-3, 2.5], 6, plot=False)


@pytest.mark.parametrize('theta', [0.0, PI / 2, PI, 0.7])
def test_gkp_gradients(theta):
    def values(theta, phi, epsilon):
        state = dqp.GKPState(theta, phi, 1e-3, epsilon, backend='bargmann')
        return state.wigner(0, **small), marginal_values(state), marginal_values(state.to_dm())

    assert torch.autograd.gradcheck(values, tuple(double(x, True) for x in (theta, 0.3, 0.1)))


def test_qunaught_and_angle_gradients():
    def values(epsilon, phi):
        state = dqp.QunaughtState(1e-3, epsilon, backend='bargmann')
        return state.wigner(0, **small), marginal_values(state, phi), marginal_values(state.to_dm(), phi)

    assert torch.autograd.gradcheck(values, (double(0.1, True), double(0.3, True)))


@pytest.mark.parametrize('photons', ['vac', [1, 1]])
def test_gate_gradients(photons):
    def values(r, theta, d, phase, *angles):
        cir = dq.QumodeCircuit(2, dqp.BargmannState(photons, nmode=2), backend='bargmann')
        cir.s(0, r, theta)
        cir.d(0, d, double(0.3))
        cir.ps(1, phase)
        cir.bs([0, 1], torch.stack(angles))
        state = cir()
        return state.wigner(1, **small), marginal_values(state)

    assert torch.autograd.gradcheck(values, tuple(double(x, True) for x in (0.5, 0.7, 0.6, 0.3, 0.8, 0.2)))


def test_high_photon_number_gradients():
    def values(r, theta, d):
        cir = dq.QumodeCircuit(1, dqp.BargmannState([12]), backend='bargmann')
        cir.s(0, r, theta)
        cir.d(0, d, double(0.3))
        state = cir()
        return state.wigner(0, **small), marginal_values(state), marginal_values(state.to_dm())

    # Zero squeezing also has zero couplings between some variables.
    for r in (0.0, 0.3):
        assert torch.autograd.gradcheck(values, tuple(double(x, True) for x in (r, 0.4, 0.5)))


def test_gradients_where_correlations_vanish():
    # The covariances of both terms are diagonal at zero angle, but their derivatives differ.
    def values(angle):
        mat_a = torch.stack([0.3 * torch.exp(2j * angle), -0.4 * torch.exp(1j * angle)]).reshape(1, 2, 1, 1)
        vec_b = torch.tensor([[[0.3], [-0.2 + 0.1j]]], dtype=torch.cdouble)
        coeff_c = torch.tensor([[0.7, 1 - 0.2j]], dtype=torch.cdouble)
        return dqp.BargmannState(dqp.BargmannPolyExp(mat_a, vec_b, coeff_c)).wigner(0, **small)

    for angle in (0.0, 0.4):
        assert torch.autograd.gradcheck(values, double(angle, True))
        assert torch.autograd.gradgradcheck(values, double(angle, True))


def test_bell_pair_gradient():
    # The mean photon number of the reduced state follows from the second moments of two marginals.
    epsilon = damping(14).requires_grad_()
    qunaught = dqp.QunaughtState(epsilon=epsilon, backend='bargmann')
    bell = bell_pair(qunaught)
    grid = torch.linspace(-30, 30, 1501, dtype=torch.double)
    second = sum((grid**2 * bell.marginal(0, phi, 30, 1501, plot=False)[0]).sum() for phi in (0.0, PI / 2))
    (slope,) = torch.autograd.grad(second * (grid[1] - grid[0]) / 2, epsilon)
    variance = qunaught.photon_number_mean_var()[1].detach()[0, 0]
    torch.testing.assert_close(slope, -2 * variance, rtol=1e-8, atol=0)


def test_zero_density_coefficients_keep_derivatives(monkeypatch):
    def slope(threshold):
        monkeypatch.setattr(bargmann, '_MIN_SCREENED_TERMS', threshold)
        theta = double(0.0, True)
        density = dqp.GKPState(theta, 0.3, 1e-3, 0.1, backend='bargmann').to_dm()
        value = density.wigner(0, **small)
        return value.detach(), torch.autograd.grad(value.square().sum() + value.sum(), theta)[0]

    for actual, expected in zip(slope(0), slope(math.inf), strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-13, rtol=0)
    assert slope(0)[1].abs() > 1e-3


def test_forward_is_independent_of_gradient_mode():
    epsilon = double(0.1, True)

    def values():
        state = dqp.GKPState(0.7, 0.3, epsilon=epsilon, backend='bargmann')
        bell = bell_pair(dqp.QunaughtState(0.01, epsilon, backend='bargmann'))
        return [f(x) for x in (state, state.to_dm(), bell) for f in (lambda s: s.wigner(0, **small), marginal_values)]

    expected = values()
    for context in (torch.no_grad, torch.inference_mode):
        with context():
            results = values()
        assert all(torch.equal(x, y) for x, y in zip(results, expected, strict=True))
    assert all(x.requires_grad for x in expected)


# Interface


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.float, torch.double])
def test_batch_dtype_and_device(device, dtype):
    cir = dq.QumodeCircuit(1, 'vac', backend='bargmann')
    cir.s(0, encode=True)
    cir.d(0, encode=True)
    cir.to(device).to(dtype)
    data = torch.tensor([[0.3, 0.2, 0.5, 0.1], [0.6, 0.0, 0.2, 1.0], [0.1, 0.4, 0.9, 2.0]], dtype=dtype, device=device)
    state = cir(data=data)
    for source in (state, state.to_dm()):
        wigner = source.wigner(0, 4, 5, [11, 13], plot=False, normalize=False)
        marginal = source.marginal(0, 0.3, 4, 17, plot=False)
        assert wigner.shape == (3, 11, 13) and marginal.shape == (3, 17)
        assert wigner.dtype == marginal.dtype == dtype
        assert wigner.device.type == marginal.device.type == device
        for i in range(3):
            single = cir(data=data[i])
            torch.testing.assert_close(single.wigner(0, 4, 5, [11, 13], plot=False, normalize=False)[0], wigner[i])
            torch.testing.assert_close(single.marginal(0, 0.3, 4, 17, plot=False)[0], marginal[i])


def test_grid_normalization_requires_a_positive_sum():
    vacuum, one = dqp.BargmannState('vac'), dqp.BargmannState([1])
    zero = dqp.BargmannState(dqp.BargmannPolyExp(vacuum.mat_a, vacuum.vec_b, 0 * vacuum.coeff_c))
    far = {'xrange': [40, 42], 'prange': [40, 42], 'npoints': 11, 'plot': False}
    window = {'xrange': 0.4, 'prange': 0.4, 'npoints': 11, 'plot': False}
    for state, grid in ((vacuum, far), (zero, window), (one, window)):
        with pytest.raises(ValueError, match='normalize=False'):
            state.wigner(0, **grid)
        assert torch.isfinite(state.wigner(0, normalize=False, **grid)).all()
    origin = -1 / (2 * PI * vacuum_std() ** 2)
    assert one.wigner(0, normalize=False, **window)[0, 5, 5].item() == pytest.approx(origin, rel=1e-6)
    assert one.wigner(0, 8, 8, 81, plot=False)[0, 40, 40].item() == pytest.approx(origin, rel=1e-6)
    # One invalid entry is enough to reject a batch.
    tensor = torch.zeros(2, 2, dtype=torch.cdouble)
    tensor[0, 0] = tensor[1, 1] = 1
    batch = dqp.BargmannState(tensor, nmode=1)
    with pytest.raises(ValueError, match='every batch entry'):
        batch.wigner(0, **window)
    torch.testing.assert_close(batch.wigner(0, 8, 8, 81, plot=False).sum((1, 2)) * 0.04, double([1.0, 1.0]))


def test_ranges_and_cutoff_do_not_affect_the_state():
    xrange, prange, npoints = [-3, 4], [-2, 5], [12, 9]
    state = dqp.GKPState(0.7, 0.3, epsilon=0.1, backend='bargmann')
    wigner = state.wigner(0, xrange, prange, npoints, plot=False)
    marginal = state.marginal(0, 0.2, xrange, 12, plot=False)
    assert (xrange, prange, npoints) == ([-3, 4], [-2, 5], [12, 9])
    assert wigner.shape == (1, 12, 9) and marginal.shape == (1, 12)
    cell = (7 / 11) * (7 / 8)
    torch.testing.assert_close(wigner.sum() * cell, double(1.0))
    other = dqp.BargmannState(state.polyexp, cutoff=2)
    assert torch.equal(other.wigner(0, xrange, prange, npoints, plot=False), wigner)
    assert torch.equal(other.marginal(0, 0.2, xrange, 12, plot=False), marginal)


@pytest.mark.parametrize(
    ('method', 'kwargs'),
    [
        ('wigner', {'wire': 1}),
        ('wigner', {'wire': -1}),
        ('marginal', {'wire': 1}),
        ('wigner', {'npoints': 0}),
        ('wigner', {'npoints': [10, 10, 10]}),
        ('wigner', {'npoints': [10, 2.5]}),
        ('wigner', {'npoints': [1, 5]}),
        ('marginal', {'npoints': 0}),
        ('marginal', {'npoints': True}),
        ('wigner', {'xrange': [1, 2, 3]}),
        ('wigner', {'prange': [2, 1]}),
        ('marginal', {'xrange': math.inf}),
        ('marginal', {'xrange': 0}),
    ],
)
def test_invalid_arguments(method, kwargs):
    with pytest.raises(ValueError):
        getattr(dqp.BargmannState('vac'), method)(**{'wire': 0, 'plot': False, **kwargs})


def test_plotting(monkeypatch):
    shown = []
    monkeypatch.setattr(plt, 'show', lambda: shown.append(plt.gcf()))
    epsilon = double(0.1, True)
    state = dqp.QunaughtState(epsilon=epsilon, backend='bargmann')
    state.wigner(0, npoints=11, plot=False)
    state.marginal(0, npoints=11, plot=False)
    assert not shown and not plt.get_fignums()
    wigner = state.wigner(0, npoints=11, plot=True)
    marginal = state.marginal(0, npoints=11, plot=True)
    assert len(shown) == 2
    plt.close('all')
    (wigner.square().sum() + marginal.sum()).backward()
    assert torch.isfinite(epsilon.grad)


mps = pytest.param('mps', marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason='MPS unavailable'))


@pytest.mark.parametrize('device', ['cpu', mps])
@pytest.mark.parametrize('name', ['T', 'qunaught'])
@pytest.mark.parametrize('db', [10, 16])
@pytest.mark.parametrize('photonic_units', [UNITS[1]], indirect=True, ids=['hbar2'])
def test_single_precision_grid_readout(device, name, db):
    """Moving the ket to single precision must preserve interference from distant peaks."""
    ref = grid_state(name, damping(db))
    state = dq.BargmannState(ref).float().to(device)
    expected_w = ref.wigner(0, npoints=41, plot=False, normalize=False)
    expected_p = ref.marginal(0, phi=0.41, npoints=41, plot=False)
    for sample in (state, state.to_dm()):
        torch.testing.assert_close(sample.norm().cpu(), torch.ones(1), rtol=2e-5, atol=2e-5)
        w = sample.wigner(0, npoints=41, plot=False, normalize=False)
        p = sample.marginal(0, phi=0.41, npoints=41, plot=False)
        for actual, expected in [(w, expected_w), (p, expected_p)]:
            assert actual.device.type == device and actual.dtype == torch.float32
            torch.testing.assert_close(actual.cpu().double(), expected, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize('device', [mps])
@pytest.mark.parametrize('n', [0, 1, 10, 60])
def test_mps_fock_readout(device, n):
    """Cover complex pair contractions and the triangular solve for auxiliary variables."""
    ref = dq.BargmannState([n]).double()
    state = dq.BargmannState(ref).to(device)
    for sample in (state, state.to_dm()):
        actual = sample.wigner(0, xrange=30, prange=30, npoints=121, plot=False, normalize=False)
        expected = ref.wigner(0, xrange=30, prange=30, npoints=121, plot=False, normalize=False)
        torch.testing.assert_close(actual.cpu().double(), expected, rtol=2e-4, atol=2e-5)
        actual = sample.marginal(0, phi=0.41, npoints=41, plot=False)
        expected = ref.marginal(0, phi=0.41, npoints=41, plot=False)
        torch.testing.assert_close(actual.cpu().double(), expected, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize('device', ['cpu', mps])
def test_scaled_grid_gradient(device):
    """The scale is detached, but the original amplitude and damping must remain differentiable."""

    def evaluate(target):
        theta, eps = double(0.7, True), damping(16).requires_grad_()
        state = dqp.GKPState(theta, 0.3, epsilon=eps, backend='bargmann')
        if target is not None:
            state = state.to(device=target, dtype=torch.float)
        w = state.wigner(0, npoints=17, normalize=False, plot=False)
        p = state.marginal(0, phi=0.41, npoints=17, plot=False)
        return torch.autograd.grad(w.square().mean() + p.square().mean(), (theta, eps))

    torch.testing.assert_close(evaluate(device), evaluate(None), rtol=2e-3, atol=2e-5)


def test_scaled_grid_algebra():
    """The scale must follow terms through batch operations, tensor products and readout."""
    ref = grid_state('T', damping(16))
    state = dq.BargmannState(ref).float()
    vac = dq.BargmannState([0]).float()
    batch = dq.BargmannState._cat_batch([vac, state])
    torch.testing.assert_close(batch.norm(), torch.ones(2), rtol=2e-5, atol=2e-5)
    reduced = batch._select_batch(1).tensor_product(vac).partial_trace(1)
    for dm in [reduced, ref.to_dm().float(), state.to_dm()]:
        torch.testing.assert_close(dm.norm(), torch.ones(1), rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(
            dm.polyexp.to_fock((10, 10)).cdouble(), ref.to_dm().polyexp.to_fock((10, 10)), rtol=2e-5, atol=2e-6
        )


@pytest.mark.parametrize('device', ['cpu', mps])
def test_scaled_grid_checkpoint(device):
    """Load checkpoints in both directions across the complex64/complex128 boundary."""
    ref = grid_state('T', damping(16))
    single = grid_state('0', damping(16)).float().to(device)
    single.load_state_dict(ref.state_dict())
    restored = grid_state('0', damping(16))
    restored.load_state_dict(single.state_dict())
    expected = ref.wigner(0, npoints=17, normalize=False, plot=False)
    for state in (single, restored):
        actual = state.wigner(0, npoints=17, normalize=False, plot=False)
        torch.testing.assert_close(actual.cpu().double(), expected, rtol=2e-4, atol=2e-5)


# Characteristic function


def characteristic(state, points):
    log_scale, factor = bargmann._characteristic_function(state.polyexp.to(dtype=torch.cdouble), state.den_mat, points)
    assert not log_scale.requires_grad
    return torch.exp(log_scale) * factor


@pytest.mark.parametrize('source', ['ket', 'lossy', 'threshold', 'fock', 'grid'])
def test_characteristic_function_matches_fock_matrices(source):
    if source == 'fock':
        state = dqp.BargmannState([(0.6, [0]), (0.3 + 0.2j, [3]), (-0.5j, [8])]).to(torch.double)
    elif source == 'grid':
        state = grid_state('T', damping(6))
    else:
        detector, photons = ('threshold', [1, 1]) if source == 'threshold' else ('pnrd', [2, 3])
        state = conditional_circuit(source != 'ket').post_select([1, 2], photons, detector=detector)[0]
    cutoff = 50
    fock = state.to_dm().to_fock(cutoff)[0]
    a = torch.diag(torch.arange(1, cutoff + 100, dtype=torch.double).sqrt(), 1) + 0j
    q, p = (a + a.mH) / math.sqrt(2), (a - a.mH) / (1j * math.sqrt(2))
    points = double([[0, 0], [1.3, 0], [0, -2.1], [0.7, 1.9], [3.5, 0.2]])
    operators = [torch.matrix_exp(1j * (u * q + v * p))[:cutoff, :cutoff] for u, v in points]
    expected = torch.stack([torch.trace(fock @ operator) for operator in operators])
    # The density kernel does not use the factored coefficients of a single ket term.
    for value in (state, state.to_dm()):
        torch.testing.assert_close(characteristic(value, points)[0], expected, atol=1e-9, rtol=0)


@pytest.mark.parametrize('n', [40, 100])
def test_characteristic_function_at_high_photon_numbers(n):
    points = double([[0.05, 0], [0, 2.0], [2.5, -2.5], [9.0, 4.0]])
    square = points.square().sum(-1) / 2
    laguerre = [torch.ones_like(square), 1 - square]
    for k in range(1, n):
        laguerre.append(((2 * k + 1 - square) * laguerre[k] - k * laguerre[k - 1]) / (k + 1))
    expected = torch.exp(-square / 2) * laguerre[n]
    ket = dqp.BargmannState([n]).to(torch.double)
    for state in (ket, ket.to_dm()):
        torch.testing.assert_close(characteristic(state, points)[0], expected + 0j, atol=1e-12, rtol=0)


@pytest.mark.parametrize('lossy', [False, True])
def test_characteristic_function_derivatives(lossy):
    points = double([[1.3, 0.4], [0, -2.1]])

    def evaluate(r, theta):
        cir = dq.QumodeCircuit(2, 'vac', backend='bargmann', den_mat=lossy)
        cir.s(0, r, theta)
        cir.s(1, 0.4 * r, 0.3)
        cir.d(1, double(0.5), theta)
        cir.bs([0, 1], [theta, r])
        if lossy:
            cir.loss_t(1, double(0.8))
        cir()
        return torch.view_as_real(characteristic(cir.post_select([0], [3])[0], points))

    inputs = tuple(double(x).requires_grad_() for x in (0.8, 0.6))
    assert torch.autograd.gradcheck(evaluate, inputs, fast_mode=True)
