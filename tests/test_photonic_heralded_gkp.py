"""GKP states heralded by photon counting on a Gaussian Boson Sampling circuit."""

import copy
import math

import numpy as np
import pytest
import torch
from scipy.stats import unitary_group

import deepquantum as dq
import deepquantum.photonic as dqp

SQRT_PI = math.sqrt(math.pi)
PRESETS = ['4m_333', '4m_333_lowsq', '5m_2222', '5m_2222_lowsq', '6m_22222', '8m_1111111']


@pytest.fixture(autouse=True, params=[(1.0, 2**-0.5), (2.0, 2**-0.5)], ids=['hbar1', 'hbar2'])
def photonic_units(request, monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', request.param[0])
    monkeypatch.setattr(dqp, 'kappa', request.param[1])


# These quantities do not involve quadrature units.
one_unit = pytest.mark.parametrize('photonic_units', [(2.0, 2**-0.5)], indirect=True, ids=['hbar2'])
requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason='MPS unavailable')


def double(x):
    return torch.as_tensor(x, dtype=torch.double)


def damping(squeezing_db):
    return math.atanh(10 ** (-squeezing_db / 10))


def pack(r, theta, unitary):
    """Encode squeezers and an interferometer matrix as circuit data."""
    unitary = torch.as_tensor(unitary, dtype=torch.cdouble)
    mesh = dq.Clements(len(unitary), [0] * len(unitary), cutoff=2)
    angles = mesh.dict2data(dq.UnitaryDecomposer(unitary, 'cssr').decomp()[2], dtype=torch.double)
    return torch.cat([torch.stack([double(r), double(theta)], dim=-1).flatten(), angles])


def random_data(nmode, seed, scale=0.8):
    generator = torch.Generator().manual_seed(seed)
    data = 2 * math.pi * torch.rand(nmode**2 + 2 * nmode, generator=generator, dtype=torch.double)
    data[: 2 * nmode : 2] = scale * torch.rand(nmode, generator=generator, dtype=torch.double)
    return data


def two_mode_squeezed(r):
    """Data of the two-mode squeezed vacuum from two orthogonal squeezers and a 50:50 beam splitter."""
    return pack([r, r], [0, math.pi], [[2**-0.5, 2**-0.5], [2**-0.5, -(2**-0.5)]])


def laguerre(n, x):
    values = [1.0, 1.0 - x]
    for k in range(1, n):
        values.append(((2 * k + 1 - x) * values[k] - k * values[k - 1]) / (k + 1))
    return values[n]


def to_db(stabilizer):
    return -10 * math.log10(-math.log(abs(stabilizer)) / math.pi)


def fock_stabilizers(rho):
    """Evaluate the two stabilizers with matrices in a larger Fock space."""
    cutoff = len(rho)
    a = torch.diag(torch.arange(1, cutoff + 150, dtype=torch.double).sqrt(), 1) + 0j
    q, p = (a + a.mH) / math.sqrt(2), (a - a.mH) / (1j * math.sqrt(2))
    operators = (torch.matrix_exp(sign * 2j * SQRT_PI * x)[:cutoff, :cutoff] for sign, x in ((1, q), (-1, p)))
    return [torch.trace(rho @ operator).item() for operator in operators]


def damped_comb(epsilon, odd):
    """Position wave function of the damped lattice from the Mehler kernel, with peaks at x_s."""
    x = torch.linspace(-40, 40, 40001, dtype=torch.double)
    s = torch.arange(-12, 13)
    peaks = (2 * s + odd).double() * SQRT_PI
    signs = double((-1.0) ** s) if odd else torch.ones(len(s), dtype=torch.double)
    exponent = -(peaks**2) * math.tanh(epsilon) / 2
    exponent = exponent - (x[:, None] - peaks / math.cosh(epsilon)) ** 2 / (2 * math.tanh(epsilon))
    psi = torch.exp(exponent) @ signs
    dx = x[1] - x[0]
    psi = psi / (psi.square().sum() * dx).sqrt()
    k = 2 * math.pi * torch.fft.fftfreq(len(x), dx.item(), dtype=torch.double)
    shifted = torch.fft.ifft(torch.fft.fft(psi) * torch.exp(-2j * SQRT_PI * k)).real
    stabilizers = [(psi**2 * torch.cos(2 * SQRT_PI * x)).sum() * dx, (psi * shifted).sum() * dx]
    return x, psi, [value.item() for value in stabilizers]


# Circuit


@pytest.mark.parametrize('n', [0, 1])
def test_set_init_state_coherent_counts(n):
    # With zero controls the MZI swaps the modes, so the detector sees a unit coherent amplitude.
    source = dq.QumodeCircuit(2, 'vac', backend='gaussian').double()
    source.d(1, double(1), double(0))
    cir = dq.HeraldedGKP(2, [n]).double()
    data = torch.zeros(cir.ndata, dtype=torch.double)
    cir(data=data)
    cir.set_init_state(source())
    with pytest.raises(RuntimeError, match='forward'):
        cir.herald()
    cir(data=data)
    state, prob = cir.herald()
    assert not state.den_mat
    torch.testing.assert_close(prob, double([math.exp(-1)]), rtol=0, atol=1e-12)
    torch.testing.assert_close(prob, cir.post_select(0, n)[1])
    torch.testing.assert_close(state.to_fock(2).abs(), double([[1, 0]]))


@one_unit
@pytest.mark.parametrize('lossy', [False, True])
def test_set_init_state_batch_and_override(lossy):
    source = dq.QumodeCircuit(2, 'vac', backend='gaussian').double()
    source.d(1, encode=True)
    controls = double([[0.7, 0.0], [1.2, 0.3]]).requires_grad_()
    initial = dq.GaussianState(source(data=controls))
    cir = dq.HeraldedGKP(2, [1]).double()
    if lossy:
        cir.loss_t(1, double(0.9))
    data = torch.stack([random_data(2, seed) for seed in (1, 2)])
    cir.set_init_state(initial)
    cir(data=data, state='vac')
    vacuum_prob = cir.herald()[1]
    cir(data=data)
    state, prob = cir.herald()
    assert state.den_mat == lossy
    assert not torch.allclose(prob, vacuum_prob)
    expected, weight = cir.post_select(0, 1)
    torch.testing.assert_close(prob, weight)
    torch.testing.assert_close(state.to_dm().to_fock(8), expected.to_dm().to_fock(8))
    (grad,) = torch.autograd.grad(prob.sum(), controls, retain_graph=True)
    (reference,) = torch.autograd.grad(weight.sum(), controls)
    torch.testing.assert_close(grad, reference)
    cir.set_init_state('vac')
    cir(data=data)
    torch.testing.assert_close(cir.herald()[1], vacuum_prob)


@one_unit
@pytest.mark.parametrize('nbar', [0.2, 1e-10])
def test_set_init_state_thermal_counts(nbar):
    # A mixed input requires a density kernel even without a channel in the heralding circuit.
    source = dq.QumodeCircuit(2, 'vac', backend='gaussian').double()
    source.thermal(1, double(nbar))
    cir = dq.HeraldedGKP(2, [1]).double()
    cir.set_init_state(source())
    cir(data=torch.zeros(cir.ndata, dtype=torch.double))
    state, prob = cir.herald()
    assert state.den_mat
    torch.testing.assert_close(prob, double([nbar / (1 + nbar) ** 2]), rtol=1e-5, atol=0)
    torch.testing.assert_close(state.norm(), torch.ones_like(prob))


@one_unit
@pytest.mark.parametrize(('dtype', 'kappa'), [(torch.float32, 1.3), (torch.float64, 0.75)])
def test_nonstandard_vacuum_units(monkeypatch, dtype, kappa):
    monkeypatch.setattr(dqp, 'hbar', 1.0)
    monkeypatch.setattr(dqp, 'kappa', kappa)
    cir = dq.HeraldedGKP(2, [1]).to(dtype)
    for initial in (None, 'vac'):
        cir(data=torch.zeros(cir.ndata, dtype=dtype), state=initial)
        with pytest.raises(ValueError, match='zero probability'):
            cir.herald()


@one_unit
@pytest.mark.parametrize('lossy', [False, True])
def test_input_squeezing_preserves_parity_in_mixed_batch(lossy):
    # Only the thermal row can have an odd count. Loss is confined to the unmeasured port.
    source = dq.QumodeCircuit(2, 'vac', backend='gaussian').float()
    source.s(1, encode=True)
    cov, mean = source(data=torch.tensor([[0.8, 0.5], [0, 0], [2.0, 0.5], [2.2, 0]], dtype=torch.float32))
    cov[1, 1, 1] = cov[1, 3, 3] = 1 + 2 * torch.finfo(torch.float32).eps
    cir = dq.HeraldedGKP(2, [1]).float()
    if lossy:
        cir.loss_t(1, torch.tensor(0.98, dtype=torch.float32))
    cir.set_init_state([cov, mean])
    cir(data=torch.zeros(cir.ndata, dtype=torch.float32))
    with pytest.raises(ValueError, match=r'zero probability .* batch entries \[0, 2, 3\]'):
        cir.herald()


@one_unit
@pytest.mark.parametrize(('dtype', 'alpha'), [(torch.float32, 10.0), (torch.float32, 12.0), (torch.float64, 28.0)])
@pytest.mark.parametrize('lossy', [False, True])
def test_large_displacement_on_remaining_mode(dtype, alpha, lossy):
    # Zero controls swap the modes. Displacing the retained mode cannot affect the count.
    source = dq.QumodeCircuit(2, 'vac', backend='gaussian').to(dtype)
    source.d(0, encode=True)
    source.d(1, encode=True)
    controls = torch.tensor([[alpha, 0.2, 0, 0], [alpha, 0.2, 0.5, 0.1]], dtype=dtype, requires_grad=True)
    cir = dq.HeraldedGKP(2, [0]).to(dtype)
    if lossy:
        cir.loss_t(1, torch.tensor(0.98, dtype=dtype))
    cir.set_init_state(source(data=controls))
    cir(data=torch.zeros(2, cir.ndata, dtype=dtype))
    state, prob = cir.herald()
    expected = (-controls[:, 2].square()).exp()
    # The kernel stores exponents of the size of alpha**2, whose rounding errors depend on the platform.
    tolerance = {'rtol': max(4 * torch.finfo(dtype).eps * alpha**2, 1e-7), 'atol': 0}
    torch.testing.assert_close(prob, expected, **tolerance)
    torch.testing.assert_close(state.norm(), torch.ones_like(prob), **tolerance)
    torch.testing.assert_close(state.to_dm().norm(), torch.ones_like(prob), **tolerance)
    (grad,) = torch.autograd.grad(prob.sum(), controls)
    (reference,) = torch.autograd.grad(expected.sum(), controls)
    torch.testing.assert_close(grad, reference, rtol=tolerance['rtol'], atol=tolerance['rtol'] * alpha)


def add_output_loss(cir, wire, transmittance, hardware):
    """Attach the same output loss as a gate or as a hardware model."""
    if hardware:
        model = dqp.HardwareModel()
        model.output(wire).loss(t=transmittance)
        cir.set_hardware_model(model)
    else:
        cir.loss_t(wire, transmittance)


def vacuum_moments(nmode, dtype):
    return torch.eye(2 * nmode, dtype=dtype) * dqp.hbar / (4 * dqp.kappa**2)


@pytest.mark.parametrize('hardware', [False, True])
@pytest.mark.parametrize(('dtype', 'r', 'alpha', 'n'), [(torch.float32, 2.5, 0.1, 1), (torch.float64, 2.5, 1e-8, 2)])
def test_rare_coherent_counts_next_to_a_squeezed_mode(dtype, r, alpha, n, hardware):
    # The modes are independent, so neither the squeezing nor the loss of the retained one affects the count.
    cir = dq.HeraldedGKP(2, [n]).to(dtype)
    add_output_loss(cir, 1, torch.tensor(0.98, dtype=dtype), hardware)
    cov = vacuum_moments(2, dtype)
    mean = cov.new_tensor([0, 2 * alpha, 0, 0]) * cov[0, 0].sqrt()
    cir(data=cov.new_tensor([r, 0, 0, 0, 0, 0, 0, 0]), state=[cov, mean])
    expected = cov.new_tensor([alpha ** (2 * n) * math.exp(-(alpha**2)) / math.factorial(n)])
    prob = cir.herald()[1]
    torch.testing.assert_close(prob, expected, rtol=1e-5, atol=0)
    torch.testing.assert_close(prob, cir.post_select(0, n)[1], rtol=1e-5, atol=0)


@one_unit
def test_weak_coherent_counts_without_loss():
    cir = dq.HeraldedGKP(2, [2]).double()
    mean = vacuum_moments(2, torch.double).new_tensor([0, 2e-8, 0, 0])
    cir(data=torch.zeros(8, dtype=torch.double), state=[vacuum_moments(2, torch.double), mean])
    torch.testing.assert_close(cir.herald()[1], double([5e-33]), rtol=1e-9, atol=0)


@one_unit
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('loss', ['none', 'gate', 'hardware'])
def test_coherent_cancellation_and_weak_signal(dtype, loss):
    # The first row cancels two amplitudes. The last has a dark port at theta=pi.
    # The middle row is a weak signal next to a bright spectator.
    cov = vacuum_moments(2, dtype)
    cir = dq.HeraldedGKP(2, [2]).to(dtype)
    if loss != 'none':
        add_output_loss(cir, 1, cov.new_tensor(0.98), loss == 'hardware')
    data = cov.new_zeros(3, 8)
    data[0, 4] = math.pi / 2
    data[2, 4] = math.pi
    mean = cov.new_tensor([[-2, 2, 0, 0], [-2, 2e-8, 0, 0], [0, 2, 0, 0]])
    cir(data=data, state=[cov, mean])
    with pytest.raises(ValueError, match=r'zero probability .* batch entries \[0, 2\]'):
        cir.herald()
    cir(data=data[1], state=[cov, mean[1]])
    torch.testing.assert_close(cir.herald()[1], cov.new_tensor([5e-33]), rtol=1e-5, atol=0)


@one_unit
def test_rotated_squeezed_thermal_state_keeps_physical_populations():
    # Rounded FP32 entries of a rotated squeezed state, held fixed for the FP64 reference.
    # The spectator is vacuum and the zero-angle MZI swaps the modes.
    a, b, d = 5361.36328125, -3833.974365234375, 2741.720703125
    assert a * d - b**2 > 1
    cov = torch.tensor([[a, 0, b, 0], [0, 1, 0, 0], [b, 0, d, 0], [0, 0, 0, 1]], dtype=torch.float32)
    data = cov.new_tensor([-4.5, 1.9, 0, 0, 0, 0, 0, 0])

    def readout(dtype):
        cir = dq.HeraldedGKP(2, [0]).to(dtype)
        x = data.to(dtype).requires_grad_()
        cir(data=x, state=[cov.to(dtype), x.new_zeros(4)])
        state, prob = cir.herald()
        assert prob.dtype == state.mat_a.real.dtype == dtype
        torch.testing.assert_close(prob, torch.ones_like(prob))
        populations = state.to_fock(4).diagonal(dim1=-2, dim2=-1).real
        assert (populations >= 0).all()
        (grad,) = torch.autograd.grad(populations[0, 1], x)
        assert torch.isfinite(grad).all()
        return populations.double(), grad.double()

    torch.testing.assert_close(readout(torch.float32), readout(torch.float64), atol=1e-6, rtol=1e-5)


@one_unit
@pytest.mark.parametrize('device', ['cpu', pytest.param('mps', marks=requires_mps)])
def test_squeezed_thermal_population_is_independent_of_batch(device):
    def population(a, correlations, variance):
        b = a - 2**-12
        cov = torch.tensor(
            [[[a, z, -b, 0], [z, variance, 0, 0], [-b, 0, a, 0], [0, 0, 0, variance]] for z in correlations],
            dtype=torch.float32,
            device=device,
        )
        r = -0.25 * math.log((a + b) / (a - b))
        data = cov.new_tensor([r, math.pi / 2, 0, 0, 0, 0, 0, 0], requires_grad=True)
        cir = dq.HeraldedGKP(2, [0]).to(device=device, dtype=torch.float32)
        cir(data=data, state=[cov, cov.new_zeros(len(correlations), 4, 1)])
        state, prob = cir.herald()
        assert prob.device == state.mat_a.device == data.device == cir.operators[0].r.device
        assert prob.dtype == state.mat_a.real.dtype == cir.operators[0].r.dtype == torch.float32
        p1 = state.to_fock(2)[:, 1, 1].real
        (grad,) = torch.autograd.grad(p1.sum(), data)
        assert grad.device == data.device and torch.isfinite(grad).all()
        return p1.detach().cpu()

    # In FP32 the separately rounded products give a**2 - b**2 == 1, falsely indicating a pure input.
    nu = math.sqrt((2 * 3313.5 - 2**-12) * 2**-12)
    assert population(3313.5, [0.0], 1.0).item() == pytest.approx(2 * (nu - 1) / (nu + 1) ** 2, rel=1e-5)

    # Only the row with z=0 has an unresolved independent component. Its presence must not change
    # the calculation for the correlated row. Reference from the same rounded input in FP64.
    z = 1e-4
    for rows, index in (([z], 0), ([z, z], 0), ([z, 0.0], 0), ([0.0, z], 1)):
        assert population(3800.0, rows, 1.2)[index].item() == pytest.approx(0.129808511, rel=1e-5)


@one_unit
def test_unphysical_squeezed_input_cannot_give_negative_populations():
    # Precision promotion cannot repair a covariance already below the uncertainty bound.
    v = 1 - 5e-4
    diag = torch.tensor([v * math.exp(-10), 1, v * math.exp(10), 1], dtype=torch.float32)
    cir = dq.HeraldedGKP(2, [0]).float()
    cir(data=diag.new_tensor([-5, 0, 0, 0, 0, 0, 0, 0]), state=[diag.diag(), diag.new_zeros(4)])
    with pytest.raises(ValueError, match='precision'):
        cir.herald()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('n', [0, 1])
@pytest.mark.parametrize('spectator', [1.0, 1.2])
def test_thermal_population_of_a_squeezed_input(dtype, n, spectator):
    # The circuit undoes the squeezing and sends the thermal state to the detector.
    def herald(nbar, r=5.0):
        v = 1 + 2 * nbar
        cov = (
            torch.diag(double([spectator, v * math.exp(-2 * r), spectator, v * math.exp(2 * r)]))
            * vacuum_moments(1, torch.double)[0, 0]
        )
        cir = dq.HeraldedGKP(2, [n]).to(dtype)
        data = torch.tensor([0, 0, -r, 0, 0, 0, 0, 0], dtype=dtype)
        cir(data=data, state=[cov.to(dtype), torch.zeros(4, 1, dtype=dtype)])
        state, prob = cir.herald()
        assert state.den_mat
        torch.testing.assert_close(prob, cir.post_select(0, n)[1], rtol=5e-2 if n else 5e-4, atol=0)
        return prob.double(), double([nbar**n / (1 + nbar) ** (n + 1)])

    # Single precision keeps the squeezed variance to about eps * exp(2r) = 0.3%.
    single = dtype == torch.float32
    actual, expected = herald(3e-3)
    torch.testing.assert_close(actual, expected, rtol=(5e-2 if n else 5e-4) if single else 1e-9, atol=0)
    if single and n:
        # A smaller population cannot be told from the rounding errors of a pure state.
        with pytest.raises(ValueError, match='zero probability'):
            herald(5e-4)
    else:
        actual, expected = herald(5e-4)
        torch.testing.assert_close(actual, expected, rtol=3e-4 if single else 1e-8, atol=0)


@one_unit
@pytest.mark.parametrize('hardware', [False, True])
def test_shared_moments_in_a_batch(hardware):
    # Data can be batched together with only one of the two moments.
    cov, mean = vacuum_moments(2, torch.double), torch.zeros(2, 4, 1, dtype=torch.double)
    mean[1, 1] = 2
    thermal = torch.stack([cov, cov])
    thermal[1, 1, 1] = thermal[1, 3, 3] = 3
    cases = [([cov, mean], [1, math.exp(-1)]), ([thermal, mean[1:]], [math.exp(-1), math.exp(-0.5) / 2])]
    for moments, expected in cases:
        full = [x.expand(2, *x.shape[-2:]) for x in moments]
        for state in (moments, full):
            cir = dq.HeraldedGKP(2, [0]).double()
            add_output_loss(cir, 1, double(0.9), hardware)
            cir.set_init_state(state)
            for override in (None, state):
                result = cir(data=torch.zeros(2, 8, dtype=torch.double), state=override)
                assert [x.shape for x in result] == [(2, 4, 4), (2, 4, 1)]
                torch.testing.assert_close(cir.herald()[1], double(expected), rtol=1e-12, atol=0)
                torch.testing.assert_close(cir.post_select(0, 0)[1], double(expected), rtol=1e-12, atol=0)


@one_unit
@pytest.mark.parametrize(('dtype', 'phase'), [(torch.float32, 1e-4), (torch.float64, 1e-7)])
def test_explicit_vacuum_matches_default_rare_event(dtype, phase):
    cir = dq.HeraldedGKP(2, [1]).to(dtype)
    data = torch.tensor([1.0, 0, 1.0, phase, math.pi / 2, 0, 0, 0], dtype=dtype)
    cir(data=data)
    expected, weight = cir.herald()
    assert weight.item() > 0
    for initial in ('vac', dq.GaussianState('vac', nmode=2).to(dtype)):
        cir(data=data, state=initial)
        state, prob = cir.herald()
        torch.testing.assert_close(prob, weight, rtol=1e-5, atol=0)
        torch.testing.assert_close(state.to_fock(8), expected.to_fock(8))


def test_output_shapes_and_order_of_parameters():
    cir = dq.HeraldedGKP(4, [3, 3, 3], epsilon=0.1, cutoff=30)
    assert [tuple(op.wires) for op in cir.operators] == [
        *((w,) for w in range(4)),
        *((0, 1), (2, 3), (1, 2), (0, 1), (2, 3), (1, 2)),
        *((w,) for w in range(4)),
    ]
    assert cir.ndata == 24
    batch = torch.stack([random_data(4, seed) for seed in range(3)])
    for data, size in ((batch[0], 1), (batch, 3)):
        cov, mean = cir(data=data)
        assert cov.shape == (size, 8, 8)
        assert mean.shape == (size, 8, 1)
        state, prob = cir.herald()
        info = cir.evaluate(state)
        assert (state.nmode, state.den_mat, state.cutoff) == (1, False, 30)
        assert list(info) == ['fidelity', 'squeezing_db', 'offset']
        assert [x.shape for x in (prob, *info.values())] == [(size,), (size,), (size, 2), (size, 2)]
        assert {x.dtype for x in (cov, prob, *info.values())} == {torch.double}
        torch.testing.assert_close(state.norm(), torch.ones(size, dtype=torch.double))


def test_batch_matches_individual_runs():
    cir = dq.HeraldedGKP(3, [2, 3], epsilon=0.1)
    batch = torch.stack([random_data(3, seed) for seed in range(3)])
    results = []
    for data in (batch, *batch):
        cir(data=data)
        state, prob = cir.herald()
        results.append([prob, *cir.evaluate(state).values()])
    for i, row in enumerate(results[1:]):
        for actual, expected in zip(row, results[0], strict=True):
            torch.testing.assert_close(actual[0], expected[i], rtol=1e-9, atol=1e-9)


@one_unit
def test_circuit_matches_fock_simulation():
    r, theta = [0.3, 0.25, 0.2], [0.4, 2.0, -1.0]
    unitary = torch.tensor(unitary_group.rvs(3, random_state=5), dtype=torch.cdouble)
    cir = dq.HeraldedGKP(3, [2, 1], epsilon=0.2)
    cir(data=pack(r, theta, unitary))
    state, prob = cir.herald()
    cutoff = 8
    fock = dq.QumodeCircuit(3, 'vac', cutoff=cutoff, basis=False).double()
    for wire in range(3):
        fock.s(wire, double(r[wire]), double(theta[wire]))
    fock.any(unitary)
    fock.to(torch.double)
    # The interferometer conserves the total photon number, so amplitudes with a total below the cutoff are exact.
    expected = fock()[0, 2, 1, : cutoff - 3]
    actual = state.to_fock(cutoff - 3)[0] * prob.sqrt()
    phase = torch.exp(1j * (expected[1] / actual[1]).angle())
    torch.testing.assert_close(actual * phase, expected, rtol=1e-9, atol=1e-13)


@pytest.mark.parametrize('n', [0, 1, 2, 5, 9])
def test_two_mode_squeezed_vacuum_heralds_fock_states(n):
    r = 0.9
    cir = dq.HeraldedGKP(2, [n], epsilon=0.13)
    cir(data=two_mode_squeezed(r))
    state, prob = cir.herald()
    info = cir.evaluate(state)
    ratio = math.tanh(r) ** 2
    torch.testing.assert_close(prob, double([(1 - ratio) * ratio**n]), rtol=1e-11, atol=0)
    stabilizer = math.exp(-math.pi) * laguerre(n, 2 * math.pi)
    torch.testing.assert_close(info['squeezing_db'], double([[to_db(stabilizer)] * 2]), rtol=0, atol=1e-8)
    torch.testing.assert_close(info['offset'], double([[0.5 if stabilizer < 0 else 0.0] * 2]), rtol=0, atol=1e-9)
    # The fidelity is the photon-number probability of the target.
    x, psi, _ = damped_comb(0.13, n % 2)
    hermite = [math.pi**-0.25 * torch.exp(-(x**2) / 2)]
    hermite.append(math.sqrt(2) * x * hermite[0])
    for k in range(2, n + 1):
        hermite.append(math.sqrt(2 / k) * x * hermite[-1] - math.sqrt((k - 1) / k) * hermite[-2])
    expected = ((hermite[n] * psi).sum() * (x[1] - x[0])) ** 2
    torch.testing.assert_close(info['fidelity'][0], expected, rtol=0, atol=1e-6)


@one_unit
@pytest.mark.parametrize('transmittance', [None, 0.7])
@pytest.mark.parametrize('n', [10, 60, 80, 100])
def test_high_photon_numbers(n, transmittance):
    r = 2.0
    cir = dq.HeraldedGKP(2, [n], epsilon=0.05)
    if transmittance is not None:
        cir.loss_t(1, double(transmittance))
    cir(data=two_mode_squeezed(r))
    state, prob = cir.herald()
    ratio = math.tanh(r) ** 2
    torch.testing.assert_close(prob, double([(1 - ratio) * ratio**n]), rtol=1e-9, atol=0)
    # Loss turns |n> into a binomial mixture of Fock states.
    t = 1.0 if transmittance is None else transmittance
    levels = range(n, n + 1) if transmittance is None else range(n + 1)
    weights = [math.comb(n, k) * t**k * (1 - t) ** (n - k) for k in levels]
    stabilizer = sum(w * math.exp(-math.pi) * laguerre(k, 2 * math.pi) for w, k in zip(weights, levels, strict=True))
    info = cir.evaluate(state)
    torch.testing.assert_close(info['squeezing_db'], double([[to_db(stabilizer)] * 2]), rtol=0, atol=1e-7)
    target = cir.target.to_fock(n + 1)[0].abs().square()
    expected = sum(w * target[k] for w, k in zip(weights, levels, strict=True))
    torch.testing.assert_close(info['fidelity'][0], expected, rtol=0, atol=1e-10)
    if transmittance is None:
        torch.testing.assert_close(cir.evaluate(state.to_dm())['squeezing_db'], info['squeezing_db'], rtol=0, atol=1e-9)


@one_unit
def test_pure_output_at_strong_squeezing():
    data = double([3.2, 0.4, 3.2, 1.5, 1.7, 0.5, 1.0, 0.7])
    reference = dq.QumodeCircuit(2, 'vac', backend='bargmann').double()
    for wire in range(2):
        reference.s(wire, data[2 * wire], data[2 * wire + 1])
    reference.mzi([0, 1], data[4:6])
    for wire in range(2):
        reference.ps(wire, data[6 + wire])
    reference()
    expected = reference.post_select([0], [1])[1]
    cir = dq.HeraldedGKP(2, [1])
    cir(data=data)
    # The second route converts the covariance matrix.
    for state, prob in (cir.herald(), cir.post_select([0], [1])):
        assert not state.den_mat
        torch.testing.assert_close(prob, expected, rtol=1e-8, atol=0)


@one_unit
@pytest.mark.parametrize('gate', ['d', 'any', 'opa', 'qp', 'cx', 'cz'])
def test_additional_gates(gate):
    cir = dq.HeraldedGKP(3, [2, 1], epsilon=0.2).double()
    args = {'d': (2, 0.5, 0.3), 'any': (torch.eye(3) + 0j,), 'opa': (1, 0.3, 0.2, 0.1), 'qp': (0, 0.3)}
    getattr(cir, gate)(*args.get(gate, ([0, 1], 0.3)))
    cir.to(torch.double)
    cir(data=random_data(3, 5))
    state, prob = cir.herald()
    # Conditioning the converted moments also supports gates without a Bargmann kernel.
    expected_state, expected = cir.post_select([0, 1], [2, 1])
    assert state.den_mat == expected_state.den_mat
    torch.testing.assert_close(prob, expected, rtol=1e-10, atol=0)
    torch.testing.assert_close(state.to_dm().to_fock(8), expected_state.to_dm().to_fock(8), rtol=0, atol=1e-10)


@one_unit
def test_hardware_model_matches_loss_gates():
    data = random_data(3, 5)
    results = []
    for hardware in (False, True):
        cir = dq.HeraldedGKP(3, [2, 1], epsilon=0.2)
        if hardware:
            model = dqp.HardwareModel()
            model.output([0, 1, 2]).loss(t=double(0.95))
            cir.set_hardware_model(model)
        else:
            for wire in range(3):
                cir.loss_t(wire, double(0.95))
        cir(data=data)
        state, prob = cir.herald()
        results.append([prob, *cir.evaluate(state).values()])
    for actual, expected in zip(*results, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)


@one_unit
@pytest.mark.parametrize('n', [1, 2])
@pytest.mark.parametrize(
    ('dtype', 'device'),
    [(torch.float32, 'cpu'), (torch.float64, 'cpu'), pytest.param(torch.float32, 'mps', marks=requires_mps)],
)
def test_hardware_loss_preserves_rare_counts(n, dtype, device):
    # A weakly coupled squeezer and a weak displacement both give valid rare events.
    data = torch.zeros(2 if n == 1 else 1, 8, dtype=dtype, device=device)
    if n == 1:
        data[:, 0], data[:, 4] = 2.5, data.new_tensor([0.01, 1e-5])
        # Exactly one photon reaches the measured port after splitting a squeezed vacuum.
        eta = (data[:, 4].cpu().double() / 2).sin().square()
        ratio = math.tanh(2.5) ** 2
        expected = eta * (1 - eta) * ratio / (math.cosh(2.5) * (1 - ratio * (1 - eta) ** 2) ** 1.5)
    else:
        expected = double([5e-33])
    data.requires_grad_()
    for hardware in (False, True):
        cir = dq.HeraldedGKP(2, [n]).to(dtype=dtype, device=device)
        if n == 2:
            cir.d(0, data.new_tensor(1e-8), data.new_tensor(0.0))
        t = data.new_tensor(0.98, requires_grad=True)
        add_output_loss(cir, 1, 1 * t, hardware)
        cir(data=data)
        state, prob = cir.herald()
        assert state.mat_a.device == prob.device == data.device == cir.operators[0].r.device
        assert state.mat_a.real.dtype == prob.dtype == data.dtype == cir.operators[0].r.dtype
        torch.testing.assert_close(prob.cpu().double(), expected, rtol=1e-5, atol=0)
        grads = torch.autograd.grad(cir.evaluate(state)['fidelity'].sum(), (data, t))
        assert all(g.device == data.device and torch.isfinite(g).all() for g in grads)


@one_unit
def test_single_precision_rejects_overflow_in_conditional_state():
    # The event weight is about 5e-41. Its reciprocal overflows even with subnormal numbers enabled.
    cir = dq.HeraldedGKP(2, [2]).float()
    data = torch.zeros(8, dtype=torch.float32)
    cir.d(0, data.new_tensor(1e-10), data.new_tensor(0.0))
    cir.loss_t(1, data.new_tensor(0.98))
    cir(data=data)
    with pytest.raises(ValueError, match='precision'):
        cir.herald()


@one_unit
def test_herald_reuses_hardware_noise():
    cir = dq.HeraldedGKP(2, [1]).double()
    model = dqp.HardwareModel(seed=7)
    model.mzi().theta.gaussian(sigma=0.1)
    model.output(1).loss(t=0.98)
    cir.set_hardware_model(model)
    cir(data=random_data(2, 5))
    state, prob = cir.herald()
    expected_state, expected = cir.post_select(0, 1)
    torch.testing.assert_close(prob, expected)
    torch.testing.assert_close(state.to_fock(5), expected_state.to_fock(5))


# Metrics


@pytest.mark.parametrize('r', [0.0, 0.3, 1.2])
def test_squeezed_vacuum_metrics(r):
    cir = dq.QumodeCircuit(1, 'vac', backend='bargmann')
    cir.s(0, double(r), double(0.0))
    info = dq.HeraldedGKP(2, [0]).evaluate(cir())
    expected = 20 * r / math.log(10)
    torch.testing.assert_close(info['squeezing_db'], double([[expected, -expected]]), rtol=0, atol=1e-10)
    torch.testing.assert_close(info['offset'], torch.zeros(1, 2, dtype=torch.double), rtol=0, atol=1e-12)


@one_unit
@pytest.mark.parametrize('r', [2.0, 2.75, 4.0])
def test_strong_squeezing_metrics_and_derivatives(r):
    # A zero-angle MZI swaps the modes and turns the squeezed vacuum by a quarter period.
    cir = dq.HeraldedGKP(2, [0], epsilon=0.2)
    data = double([r, 0, 0, 0, 0, 0, 0, 0]).requires_grad_()
    cir(data=data)
    state, prob = cir.herald()
    info = cir.evaluate(state)
    slope = double([-20, 20]) / math.log(10)
    torch.testing.assert_close(prob, torch.ones(1, dtype=torch.double), rtol=0, atol=1e-10)
    torch.testing.assert_close(info['squeezing_db'][0], slope * r, rtol=0, atol=1e-8)
    # Each component has its own finite derivative.
    for value, expected in zip(info['squeezing_db'][0], slope, strict=True):
        (grad,) = torch.autograd.grad(value, data, retain_graph=True)
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad[0], expected, rtol=0, atol=1e-8)
    for value in (prob, info['fidelity']):
        (grad,) = torch.autograd.grad(value.sum(), data, retain_graph=True)
        assert torch.isfinite(grad).all()


@pytest.mark.parametrize('shift', [(0.2, 0.0), (0.0, -0.3), (0.5, 0.1), (1.4, -0.8)])
def test_offset_of_displaced_target(shift):
    circuit = dq.HeraldedGKP(2, [2], epsilon=damping(10))
    alpha = complex(*shift) * SQRT_PI / math.sqrt(2)
    cir = dq.QumodeCircuit(1, circuit.target, backend='bargmann')
    cir.d(0, double(abs(alpha)), double(math.atan2(alpha.imag, alpha.real)))
    info = circuit.evaluate(cir())
    expected = double([[-((0.5 - x) % 1 - 0.5) for x in shift]])
    torch.testing.assert_close(info['offset'], expected, rtol=0, atol=1e-9)
    squeezing = circuit.evaluate(circuit.target)['squeezing_db']
    torch.testing.assert_close(info['squeezing_db'], squeezing, rtol=0, atol=1e-8)


@one_unit
@pytest.mark.parametrize(('alpha', 'lossy'), [(9.0, False), (27.0, False), (36.0, False), (9.0, True), (26.0, True)])
def test_displacement_changes_only_the_offset(alpha, lossy):
    # The coefficients are as small as exp(-alpha**2 / 2) for a ket and exp(-alpha**2) for a density kernel.
    def evaluate(alpha):
        cir = dq.HeraldedGKP(2, [1]).double()
        if lossy:
            cir.loss_t(1, double(0.9))
        cir.d(1, alpha, double(0))
        cir(data=double([0.4, 0, 0.4, math.pi, math.pi / 2, 0, 0, 0]))
        state, prob = cir.herald()
        return prob, cir.evaluate(state)

    alpha = double(alpha).requires_grad_()
    prob, info = evaluate(alpha)
    expected_prob, expected = evaluate(double(0))
    torch.testing.assert_close(prob, expected_prob, rtol=1e-9, atol=0)
    torch.testing.assert_close(info['squeezing_db'], expected['squeezing_db'], rtol=0, atol=1e-8)
    shift = double([math.sqrt(2) * alpha.item() / SQRT_PI, 0])
    difference = info['offset'] - expected['offset'] - shift
    torch.testing.assert_close(difference, difference.round(), rtol=0, atol=1e-8)
    (grad,) = torch.autograd.grad(info['squeezing_db'].sum(), alpha, retain_graph=True)
    torch.testing.assert_close(grad, double(0), rtol=0, atol=1e-8)
    (grad,) = torch.autograd.grad(info['offset'][0, 0], alpha)
    torch.testing.assert_close(grad, double(math.sqrt(2) / SQRT_PI), rtol=1e-8, atol=0)


@one_unit
@pytest.mark.parametrize('den_mat', [False, True])
def test_zero_terms_do_not_change_the_metrics(den_mat):
    # Batches of superpositions are padded with zeros. An unused term must not dominate the stabilizers.
    r = double(3).requires_grad_()
    cir = dq.QumodeCircuit(1, 'vac', backend='bargmann', den_mat=den_mat)
    cir.s(0, r, double(0))
    state = cir()
    tensors = [torch.cat([x, torch.zeros_like(x)], dim=1) for x in (state.mat_a, state.vec_b, state.coeff_c)]
    tensors[2].retain_grad()
    padded = dq.BargmannState(dqp.BargmannPolyExp(*tensors), den_mat=den_mat)
    circuit = dq.HeraldedGKP(2, [0])
    actual, expected = circuit.evaluate(padded), circuit.evaluate(state)
    for key, value in expected.items():
        torch.testing.assert_close(actual[key], value, rtol=0, atol=1e-9)
    slopes = [torch.autograd.grad(x['squeezing_db'][0, 1], r, retain_graph=True)[0] for x in (actual, expected)]
    torch.testing.assert_close(*slopes, rtol=1e-9, atol=0)


@one_unit
@pytest.mark.parametrize('squeezing_db', [8, 10, 12, 14, 16])
@pytest.mark.parametrize('photons', [2, 3])
def test_target_matches_damped_lattice(photons, squeezing_db):
    epsilon = damping(squeezing_db)
    cir = dq.HeraldedGKP(2, [photons], epsilon=epsilon)
    odd = photons % 2
    _, _, stabilizers = damped_comb(epsilon, odd)
    for state in (cir.target, cir.target.to_dm()):
        info = cir.evaluate(state)
        torch.testing.assert_close(info['fidelity'], torch.ones(1, dtype=torch.double), rtol=0, atol=1e-6)
        expected = double([[to_db(value) for value in stabilizers]])
        torch.testing.assert_close(info['squeezing_db'], expected, rtol=0, atol=2e-5)
        torch.testing.assert_close(info['offset'], double([[0.0, 0.5 * odd]]), rtol=0, atol=1e-9)


@one_unit
@pytest.mark.parametrize('squeezing_db', [6, 9, 12])
def test_target_has_definite_parity(squeezing_db):
    # Every comb keeps the same peaks on both sides of the origin.
    for photons in (2, 3):
        target = dq.HeraldedGKP(2, [photons], epsilon=damping(squeezing_db)).target
        wrong = target.to_fock(40)[0, 1 - photons % 2 :: 2]
        assert wrong.abs().max() < 1e-13


@one_unit
def test_even_target_is_logical_zero():
    cir = dq.HeraldedGKP(2, [4], epsilon=0.1, cutoff=9)
    expected = dqp.GKPStateBargmann(0, 0, epsilon=0.1, cutoff=9)
    assert cir.target.cutoff == 9
    for actual, reference in zip(cir.target.buffers(), expected.buffers(), strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@one_unit
def test_loss_gives_a_density_operator():
    data = random_data(3, 4)
    cir = dq.HeraldedGKP(3, [2, 1], epsilon=0.2)
    for wire in range(3):
        cir.loss_t(wire, double(0.9))
    cir(data=data)
    state, prob = cir.herald()
    assert state.den_mat
    info = cir.evaluate(state)
    rho = state.to_fock(50)[0]
    torch.testing.assert_close(torch.trace(rho).real, double(1.0), rtol=0, atol=1e-8)
    stabilizers = fock_stabilizers(rho)
    torch.testing.assert_close(info['squeezing_db'][0], double([to_db(x) for x in stabilizers]), rtol=0, atol=1e-5)
    target = cir.target.to_fock(50)[0]
    torch.testing.assert_close(info['fidelity'][0], (target.conj() @ rho @ target).real, rtol=0, atol=1e-7)
    # A weight that is not one does not change the metrics.
    weighted, weight = cir.post_select([0, 1], [2, 1], normalize=False)
    torch.testing.assert_close(weight, prob)
    for actual, expected in zip(cir.evaluate(weighted).values(), info.values(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)


# Derivatives


@one_unit
@pytest.mark.parametrize('lossy', [False, True])
def test_gradients(lossy):
    cir = dq.HeraldedGKP(3, [2, 1], epsilon=0.2)
    if lossy:
        cir.loss_t(0, double(0.9))

    def readout(data):
        cir(data=data)
        state, prob = cir.herald()
        info = cir.evaluate(state)
        return prob, info['fidelity'], info['squeezing_db']

    data = random_data(3, 7).requires_grad_()
    assert torch.autograd.gradcheck(readout, (data,), atol=1e-6, rtol=1e-4, fast_mode=True)


@one_unit
def test_loss_gradient_at_unit_transmission():
    def fidelity(transmittance):
        cir = dq.HeraldedGKP(2, [2], epsilon=0.2)
        cir.loss_t(1, 1 * transmittance)
        cir(data=two_mode_squeezed(0.7))
        return cir.evaluate(cir.herald()[0])['fidelity'].sum()

    one = torch.ones((), dtype=torch.double, requires_grad=True)
    (slope,) = torch.autograd.grad(fidelity(one), one)
    step = 1e-5
    values = [fidelity(double(1 - i * step)).detach() for i in range(3)]
    expected = (3 * values[0] - 4 * values[1] + values[2]) / (2 * step)
    torch.testing.assert_close(slope, expected, rtol=1e-4, atol=1e-7)


@one_unit
@pytest.mark.parametrize('hardware', [False, True])
def test_loss_gradient_at_zero_transmission(hardware):
    # The derivative is taken with respect to the transmittance of the retained mode.
    def readouts(value):
        t = double(value).requires_grad_()
        cir = dq.HeraldedGKP(2, [0], epsilon=0.2)
        add_output_loss(cir, 1, 1 * t, hardware)
        cir(data=double([1, 0, 0, 0, 0, 0, 0, 0]))
        for state, prob in (cir.herald(), cir.post_select(0, 0)):
            info = cir.evaluate(state)
            values = [prob, state.norm(), state.to_fock(2)[0, 0, 0].real, info['fidelity'], info['squeezing_db'][0, 0]]
            grads = [torch.autograd.grad(y.sum(), t, retain_graph=True, allow_unused=True)[0] for y in values]
            yield torch.stack([torch.zeros_like(t) if grad is None else grad for grad in grads])

    for actual, expected in zip(readouts(0.0), readouts(1e-7), strict=True):
        torch.testing.assert_close(actual[:3], double([0, 0, -(math.sinh(1) ** 2)]), rtol=1e-9, atol=1e-12)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@one_unit
@pytest.mark.parametrize('hardware', [False, True])
@pytest.mark.parametrize(('r', 'mean'), [(0.0, [0, 0, 2, 0]), (1.0, [2, 0, 0, 0])])
def test_complete_loss_of_a_displaced_mode(hardware, r, mean):
    def readout(t):
        cir = dq.HeraldedGKP(2, [0], epsilon=0.2).double()
        add_output_loss(cir, 1, 1 * t, hardware)
        cir(data=double([r, 0, 0, 0, 0, 0, 0, 0]), state=[vacuum_moments(2, torch.double), double(mean)])
        info = cir.evaluate(cir.herald()[0])
        return torch.cat([info['fidelity'], info['squeezing_db'][0]])

    zero = double(0).requires_grad_()
    values = readout(zero)
    slopes = torch.stack([torch.autograd.grad(y, zero, retain_graph=True)[0] for y in values])
    step = 1e-6
    expected = (-3 * values.detach() + 4 * readout(double(step)) - readout(double(2 * step))) / (2 * step)
    torch.testing.assert_close(slopes, expected, rtol=1e-6, atol=1e-7)


@one_unit
def test_optimizer_improves_random_parameters():
    cir = dq.HeraldedGKP(3, [2, 2], epsilon=0.2)
    data = random_data(3, 1).requires_grad_()
    optimizer = torch.optim.Adam([data], lr=0.03)
    history = []
    for _ in range(30):
        optimizer.zero_grad()
        cir(data=data)
        state, prob = cir.herald()
        loss = -(cir.evaluate(state)['fidelity'] + 0.02 * prob.log10()).sum()
        loss.backward()
        optimizer.step()
        history.append(loss.item())
    assert history[-1] < history[0] - 0.05


# Validation


@pytest.mark.parametrize(
    ('nmode', 'photons'),
    [
        *((1, []), (3, [1]), (3, [1, 2, 3]), (3, [1, -1]), (3, [1, 0.5]), (3, 2), (2, ['1'])),
        *((2, [True]), (2, [np.True_]), (2, torch.tensor([True])), (2, torch.tensor([1.0]))),
        *((2, torch.tensor([[0]])), (2, np.array([[0]])), (2, torch.tensor(1))),
    ],
)
def test_invalid_patterns(nmode, photons):
    with pytest.raises(ValueError, match='modes|photons'):
        dq.HeraldedGKP(nmode, photons)


@pytest.mark.parametrize('photons', [[1, 2], torch.tensor([1, 2]), np.array([1, 2])])
def test_integer_sequences_of_photons(photons):
    assert dq.HeraldedGKP(3, photons).photons == (1, 2)


@pytest.mark.parametrize('epsilon', [0.0, -0.1, math.nan, math.inf])
def test_invalid_epsilon(epsilon):
    with pytest.raises(ValueError, match='epsilon'):
        dq.HeraldedGKP(3, [1, 1], epsilon=epsilon)


@pytest.mark.parametrize('shape', [(14,), (16,), (2, 14), (1, 1, 15), ()])
def test_invalid_data_shape(shape):
    cir = dq.HeraldedGKP(3, [1, 1])
    with pytest.raises(ValueError, match='data must have shape'):
        cir(data=torch.zeros(shape))


def test_invalid_states():
    cir = dq.HeraldedGKP(3, [1, 1])
    with pytest.raises(TypeError, match='BargmannState'):
        cir.evaluate(dqp.GKPStateBosonic(0, 0))
    with pytest.raises(ValueError, match='single mode'):
        cir.evaluate(dqp.BargmannState('vac', nmode=2))
    state = dqp.BargmannState('vac')
    with pytest.raises(ValueError, match='positive state weight'):
        cir.evaluate(state._with_tensors(state.mat_a, state.vec_b, 0 * state.coeff_c))
    with pytest.raises(RuntimeError, match='forward'):
        cir.herald()


@one_unit
@pytest.mark.parametrize('unit', ['hbar', 'kappa'])
@pytest.mark.parametrize('hardware', [False, True])
def test_herald_requires_forward_units(monkeypatch, unit, hardware):
    cir = dq.HeraldedGKP(2, [1])
    if hardware:
        cir.set_hardware_model(dqp.HardwareModel())
    cir(data=two_mode_squeezed(0.7))
    expected = cir.herald()[1]
    with monkeypatch.context() as changed:
        changed.setattr(dqp, unit, getattr(dqp, unit) / 2)
        with pytest.raises(RuntimeError, match='Quadrature units changed after forward'):
            cir.herald()
        with pytest.raises(RuntimeError, match='Quadrature units changed after forward'):
            cir.post_select(0, 1)
    torch.testing.assert_close(cir.herald()[1], expected)


@one_unit
@pytest.mark.parametrize('lossy', [False, True])
def test_forbidden_pattern_is_rejected(lossy):
    # Mode 0 does not couple to the others, so its squeezed vacuum has no odd photon number.
    cir = dq.HeraldedGKP(3, [3, 1], epsilon=0.2)
    unitary = torch.eye(3, dtype=torch.cdouble)
    unitary[1:, 1:] = torch.tensor([[1, 1], [1, -1]]) / math.sqrt(2)
    if lossy:
        cir.loss_t(1, double(0.9))
    data = pack([0.6, 0.5, 0.4], [0, 0, 1], unitary)
    cir(data=data)
    with pytest.raises(ValueError, match='zero.probability'):
        cir.herald()
    cir(data=torch.stack([random_data(3, 0), data]))
    with pytest.raises(ValueError, match='zero.probability'):
        cir.herald()


@one_unit
def test_canceled_pattern_is_rejected():
    # Equal squeezed vacua leave a real beam splitter as independent squeezed vacua. The two paths to
    # one photon in each port cancel.
    split = torch.tensor([[1, 1, 0], [1, -1, 0], [0, 0, math.sqrt(2)]], dtype=torch.cdouble) / math.sqrt(2)
    cir = dq.HeraldedGKP(3, [1, 1], epsilon=0.2)
    cir(data=pack([0.5, 0.5, 0.4], [0, 0, 0], split))
    with pytest.raises(ValueError, match='zero.probability'):
        cir.herald()


def interfering_squeezers(r, angle, dtype):
    """Data of two equal squeezed vacua on a real mixer, which stay separable with even photon numbers."""
    return torch.tensor([r, 0, r, 0, angle, 0, 0, 0], dtype=dtype)


def undo_mixing(cir, dtype):
    """Mix the modes after the loss and back again, which cancels only up to rounding errors."""
    theta, phi = torch.tensor([0.7, 0.4], dtype=dtype)
    cir.bs([0, 1], torch.stack([theta, phi]))
    cir.bs([0, 1], torch.stack([-theta, phi]))


@one_unit
@pytest.mark.parametrize('noise', ['none', 'loss', 'double_loss', 'mixed_loss', 'hardware'])
@pytest.mark.parametrize('dtype', [torch.float64, torch.float32], ids=['float64', 'float32'])
def test_equal_squeezers_forbid_odd_counts(dtype, noise):
    cir = dq.HeraldedGKP(2, [1], epsilon=0.2)
    transmittance = torch.tensor(0.98, dtype=torch.float64 if noise == 'double_loss' else dtype)
    if noise == 'hardware':
        model = dqp.HardwareModel()
        model.output(1).loss(t=double(0.98))
        cir.set_hardware_model(model)
    elif noise != 'none':
        # Loss on the remaining mode does not change the counts of the measured one.
        cir.loss_t(1, transmittance)
        if noise == 'mixed_loss':
            undo_mixing(cir, dtype)
    for r in (0.3, 1.5, 3.25):
        for angle in (0.4, 1.51, 1.95, 2.8):
            cir(data=interfering_squeezers(r, angle, dtype))
            with pytest.raises(ValueError, match='zero.probability'):
                cir.herald()


@one_unit
def test_forbidden_batch_entries_are_reported():
    cir = dq.HeraldedGKP(2, [1], epsilon=0.2)
    cir.loss_t(1, double(0.98))
    allowed = two_mode_squeezed(1.0)
    cir(data=torch.stack([allowed, interfering_squeezers(3.25, 1.51, torch.double), allowed]))
    with pytest.raises(ValueError, match=r'zero probability .* batch entries \[1\]'):
        cir.herald()


@one_unit
@pytest.mark.parametrize('hardware', [False, True])
def test_batch_reports_exact_zeros_and_unresolved_counts(hardware):
    cir = dq.HeraldedGKP(2, [1])
    if hardware:
        model = dqp.HardwareModel()
        model.output(1).loss(t=double(0.98))
        cir.set_hardware_model(model)
    else:
        cir.loss_t(1, double(0.98))
    allowed = two_mode_squeezed(1.0)
    vacuum = torch.zeros_like(allowed)
    forbidden = interfering_squeezers(1.5, 1.95, torch.double)
    cir(data=torch.stack([vacuum, allowed, forbidden, allowed]))
    with pytest.raises(ValueError, match=r'zero probability .* batch entries \[0, 2\]'):
        cir.herald()


@one_unit
@pytest.mark.parametrize('lossy', [False, True])
def test_single_precision_nearly_equal_squeezers(lossy):
    # A small phase mismatch leaves a real one-photon event. Neither output phases
    # nor loss on the unmeasured port can change its probability.
    cir = dq.HeraldedGKP(2, [1])
    if lossy:
        cir.loss_t(1, torch.tensor(0.98, dtype=torch.float32))
    data = interfering_squeezers(1.0, math.pi / 2, torch.float32).repeat(3, 1)
    data[:, 3] = 1e-4
    data[:, 6] = torch.tensor([0.0, math.pi / 2, math.pi])
    data.requires_grad_()
    cir(data=data)
    state, prob = cir.herald()
    # The projected ket is proportional to A01 * z * exp(A11 * z**2 / 2).
    coupling = (math.tanh(1.0) * math.sin(1e-4 / 2)) ** 2
    expected = coupling / math.cosh(1.0) ** 2 / (1 / math.cosh(1.0) ** 2 + coupling) ** 1.5
    torch.testing.assert_close(prob, torch.full_like(prob, expected), rtol=1e-2, atol=0)
    torch.testing.assert_close(state.norm(), torch.ones_like(prob), rtol=1e-5, atol=0)
    (grad,) = torch.autograd.grad(prob.sum(), data)
    assert torch.isfinite(grad).all()
    assert (grad[:, 3] > 0).all()

    mixed = data.detach().clone()
    mixed[1, 3] = 0
    cir(data=mixed)
    with pytest.raises(ValueError, match=r'zero probability .* batch entries \[1\]'):
        cir.herald()


@one_unit
@pytest.mark.parametrize(('r', 'n'), [(1e-4, 4), (1e-2, 9), (0.3, 20)])
def test_rare_events_with_loss(r, n):
    # Loss on the remaining mode does not change the event probability.
    cir = dq.HeraldedGKP(2, [n], epsilon=0.2)
    cir.loss_t(1, double(0.9))
    cir(data=two_mode_squeezed(r))
    _, prob = cir.herald()
    ratio = math.tanh(r) ** 2
    torch.testing.assert_close(prob, double([(1 - ratio) * ratio**n]), rtol=1e-9, atol=0)


@one_unit
def test_rare_events_are_kept():
    # All photons come from weak squeezing or from a weak coupling.
    r = 1e-4
    cir = dq.HeraldedGKP(2, [4], epsilon=0.2)
    cir(data=two_mode_squeezed(r))
    _, prob = cir.herald()
    ratio = math.tanh(r) ** 2
    torch.testing.assert_close(prob, double([(1 - ratio) * ratio**4]), rtol=1e-7, atol=0)
    angle = 1e-6
    unitary = [[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]]
    cir = dq.HeraldedGKP(2, [3], epsilon=0.2)
    cir(data=pack([0, 0.8], [0, 0], unitary))
    state, prob = cir.herald()
    assert 0 < prob.item() < 1e-30
    # Three weakly coupled photons leave an odd number behind.
    assert state.to_fock(8)[0, ::2].abs().max() < 1e-6


@one_unit
def test_single_precision_and_copies():
    data = random_data(3, 2)
    cir = dq.HeraldedGKP(3, [2, 1], epsilon=0.2)
    results = []
    for value in (data, data.float()):
        cir(data=value)
        state, prob = cir.herald()
        dtype = state.mat_a.dtype
        results.append([prob.double(), *cir.evaluate(state).values()])
        assert state.mat_a.dtype == dtype
    assert dtype == torch.complex64
    for actual, expected in zip(*results, strict=True):
        assert actual.dtype == torch.double
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
    cir(data=data)
    copied = copy.deepcopy(cir)
    assert isinstance(copied, dq.HeraldedGKP)
    torch.testing.assert_close(copied.herald()[1], cir.herald()[1])


@one_unit
def test_promoted_readout_rejects_a_nonreal_trace():
    cir = dq.HeraldedGKP(2, [0])
    rho = dq.BargmannState('vac', den_mat=True).float()
    invalid = rho._with_tensors(rho.mat_a, rho.vec_b, rho.coeff_c * (1 + 1e-3j))
    with pytest.raises(ValueError, match='significant imaginary component'):
        cir.evaluate(invalid)


# Stored parameters


@one_unit
@pytest.mark.parametrize('name', PRESETS)
def test_lossy_single_precision_preset(name):
    def read(dtype):
        cir, data = dq.HeraldedGKP.from_preset(name)
        cir.loss_t(cir.nmode - 1, torch.tensor(0.98, dtype=dtype))
        cir(data=data.to(dtype))
        state, prob = cir.herald()
        assert state.den_mat
        info = cir.evaluate(state)
        return prob.double(), info['fidelity'], info['squeezing_db'], info['offset']

    actual, expected = read(torch.float32), read(torch.float64)
    torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=1e-3)
    torch.testing.assert_close(actual[1:], expected[1:], atol=1e-3, rtol=0)


@one_unit
def test_preset_names():
    presets = dq.HeraldedGKP.presets()
    assert list(presets) == PRESETS
    assert all('data' not in entry for entry in presets.values())
    presets['4m_333']['photons'].append(1)
    assert dq.HeraldedGKP.presets()['4m_333']['photons'] == [3, 3, 3]
    with pytest.raises(ValueError, match='Available presets: 4m_333'):
        dq.HeraldedGKP.from_preset('unknown')


@pytest.mark.parametrize('name', PRESETS)
def test_presets_reproduce_stored_metrics(name):
    entry = dq.HeraldedGKP.presets()[name]
    cir, data = dq.HeraldedGKP.from_preset(name)
    assert (cir.nmode, list(cir.photons), cir.epsilon) == (entry['nmode'], entry['photons'], entry['epsilon'])
    assert data.dtype == torch.double
    cir(data=data)
    state, prob = cir.herald()
    info = cir.evaluate(state)
    assert not state.den_mat
    torch.testing.assert_close(prob, double([entry['probability']]), rtol=1e-5, atol=0)
    torch.testing.assert_close(info['fidelity'], double([entry['fidelity']]), rtol=0, atol=1e-6)
    torch.testing.assert_close(info['squeezing_db'], double([entry['squeezing_db']]), rtol=0, atol=1e-4)
    odd = sum(entry['photons']) % 2
    torch.testing.assert_close(info['offset'], double([[0.0, 0.5 * odd]]), rtol=0, atol=1e-6)
    largest = 20 / math.log(10) * data[: 2 * cir.nmode : 2].max().item()
    assert largest == pytest.approx(entry['input_squeezing_db'], abs=1e-4)


@one_unit
def test_preset_matches_independent_search_result():
    # Probability and effective squeezing of seed 13 from the engine that found these parameters.
    cir, data = dq.HeraldedGKP.from_preset('4m_333')
    cir(data=data)
    state, prob = cir.herald()
    info = cir.evaluate(state)
    torch.testing.assert_close(prob, double([0.0010377267228207]), rtol=1e-5, atol=0)
    torch.testing.assert_close(info['squeezing_db'], double([[9.0061793, 6.5237147]]), rtol=0, atol=1e-4)
