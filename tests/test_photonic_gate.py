import pytest
import torch

import deepquantum as dq
import deepquantum.photonic as dqp


@pytest.fixture
def double_precision():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.double)
    yield
    torch.set_default_dtype(previous)


def test_scalar_controls_preserve_default_double_precision(double_precision):
    cir = dq.QumodeCircuit(2, 'vac', backend='gaussian')
    cir.s(0, 0.35)
    cir.d(0, 0.27)
    cir.bs([0, 1], [0.41, 0])
    cir.loss_t(0, 0.63)
    cov, mean = cir()
    # The unused input and the loss port are in vacuum.
    t = 0.63 * torch.tensor(0.41).cos().square()
    torch.testing.assert_close(mean[0, 0, 0], 2 * 0.27 * t.sqrt(), atol=1e-12, rtol=0)
    torch.testing.assert_close(cov[0, 0, 0], 1 + t * torch.tensor(-0.7).expm1(), atol=1e-12, rtol=0)


@pytest.mark.parametrize('backend, stepwise', [('gaussian', False), ('bosonic', True), ('fock', False)])
def test_scalar_gates_with_single_precision_input(backend, stepwise, double_precision):
    cir = dq.QumodeCircuit(1, 'vac', backend=backend, basis=False, cutoff=12)
    cir.init_state.to(torch.float32)
    cir.d(0, 0.35, 0.27)
    cir.ps(0, encode=True)
    # At zero the encoded phase is exact in either dtype, while its derivative is nonzero.
    x = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    cir(data=x, stepwise=stepwise)
    mean = cir.quadrature_mean(0).real.reshape_as(x)
    phase = 0.27 + x.double()
    torch.testing.assert_close(mean, 0.7 * phase.cos(), atol=1e-12, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(mean.sum(), x)[0], -0.7 * phase.sin().float())


def test_fock_mps_product_state_precision(double_precision):
    cir = dq.QumodeCircuit(2, [1, 0], cutoff=2, basis=False, mps=True)
    assert all(site.dtype == torch.cdouble for site in cir.init_state.tensors)
    # Exercise mixed precision separately from the initial product state.
    cir.init_state.float()
    cir.bs([0, 1], [0.35, 0])
    state = dq.MatrixProductState(2, cir()).full_tensor().reshape(2, 2)
    torch.testing.assert_close(state[0, 1].real, torch.tensor(0.35).sin(), atol=1e-12, rtol=0)


def test_double_precision_controls_act_on_single_precision_means(double_precision):
    cir = dq.QumodeCircuit(1, 'vac', backend='gaussian')
    cir.d(0, 1.0)
    cir.float()
    cir.loss_t(0, 0.63)
    cir.ps(0, 0.35)
    cir()
    expected = 2 * torch.tensor(0.63).sqrt() * torch.tensor(0.35).cos()
    torch.testing.assert_close(cir.quadrature_mean(0).squeeze(), expected, atol=1e-12, rtol=0)
    # The ideal displacement uses the channel matrix directly, separately from state evolution.
    torch.testing.assert_close(cir.get_displacement(cir.init_state.mean)[0, 0, 0], expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_fixed_beam_splitter_phase_follows_input(dtype):
    angle = torch.tensor(0.35, dtype=dtype, requires_grad=True)
    with torch.device('meta'):
        gate = dqp.BeamSplitterTheta(angle)
        balanced = dqp.BeamSplitterPhi(angle.reshape(1))
    amplitude = gate.get_unitary()[1, 0]
    torch.testing.assert_close(amplitude, 1j * angle.sin(), atol=torch.finfo(dtype).eps, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(amplitude.imag, angle)[0], angle.cos())
    torch.testing.assert_close(
        balanced.get_unitary()[1, 0], torch.exp(1j * angle) / 2**0.5, atol=torch.finfo(dtype).eps, rtol=0
    )


def test_local_gaussian_gate_preserves_correlations_and_complex_means():
    rng = torch.Generator().manual_seed(37)
    params = torch.tensor([0.4, -0.3], dtype=torch.double, requires_grad=True)
    gate = dqp.BeamSplitter(params, nmode=4, wires=[3, 1])
    # Bosonic terms can have different complex means and share a single covariance.
    factor = torch.randn(2, 1, 8, 8, dtype=torch.double, generator=rng)
    cov = (factor @ factor.mT).requires_grad_()
    mean = torch.randn(2, 3, 8, 1, dtype=torch.cfloat, generator=rng, requires_grad=True)
    weight = torch.ones(2, 3, dtype=torch.cdouble) / 3
    actual_cov, actual_mean, actual_weight = gate([cov, mean, weight])
    matrix = gate.get_symplectic()
    expected_cov = matrix @ cov @ matrix.mT
    expected_mean = matrix.to(torch.cdouble) @ mean.to(torch.cdouble) + gate.get_displacement()
    torch.testing.assert_close(actual_cov, expected_cov)
    torch.testing.assert_close(actual_mean, expected_mean, atol=1e-12, rtol=0)
    assert actual_weight is weight
    inputs = (params, cov, mean)
    # Include a correlation between an addressed quadrature and a spectator.
    actual_grad = torch.autograd.grad(actual_cov[..., 7, 4].sum() + actual_mean[..., 1, 0].imag.sum(), inputs)
    expected_grad = torch.autograd.grad(expected_cov[..., 7, 4].sum() + expected_mean[..., 1, 0].imag.sum(), inputs)
    torch.testing.assert_close(actual_grad, expected_grad)


def test_gaussian_gate_uses_custom_global_transform():
    class GlobalShift(dqp.PhaseShift):
        def get_displacement(self):
            return self.theta.expand(2 * self.nmode, 1)

    gate = GlobalShift(0.3, nmode=3, wires=1)
    cov, mean = gate([torch.eye(6), torch.zeros(6, 1)])
    torch.testing.assert_close(cov, torch.eye(6))
    torch.testing.assert_close(mean, torch.full((6, 1), 0.3))


def test_local_gaussian_gate_preserves_autocast_dtypes():
    gate = dqp.BeamSplitter([0.35, 0.27], nmode=3, wires=[2, 0])
    cov = torch.eye(6) + torch.ones(6, 6) / 117
    mean = torch.arange(6, dtype=torch.float32).reshape(6, 1) / 7
    with torch.autocast('cpu', dtype=torch.bfloat16):
        matrix = gate.get_symplectic()
        expected = [matrix @ cov @ matrix.mT, matrix @ mean + gate.get_displacement()]
        actual = gate([cov, mean])
    torch.testing.assert_close(actual, expected)


def test_2_mode_squeezing_gate():
    r = torch.rand(1)[0]
    theta = torch.rand(1)[0] * 2 * torch.pi
    cutoff = 5
    cir1 = dq.QumodeCircuit(nmode=2, init_state='vac', cutoff=cutoff, backend='gaussian')
    cir1.s2([0, 1], r, theta)
    cov1, mean1 = cir1()
    sym1 = cir1.get_symplectic()

    cir2 = dq.QumodeCircuit(nmode=2, init_state='vac', cutoff=cutoff, backend='gaussian')
    cir2.bs([0, 1], [torch.pi / 4, 0])
    cir2.s(0, r, theta)
    cir2.s(1, -r, theta)
    cir2.bs([0, 1], [-torch.pi / 4, 0])
    cov2, mean2 = cir2()
    sym2 = cir2.get_symplectic()
    assert torch.allclose(cov1, cov2, atol=1e-6)
    assert torch.allclose(mean1, mean2, atol=1e-6)
    assert torch.allclose(sym1, sym2, atol=1e-6)


@pytest.mark.parametrize('gate,wires,cutoff', [('s', 0, 128), ('s2', [0, 1], 64)])
def test_squeezing_gate_numerical_stability(gate, wires, cutoff):
    circuit = dq.QumodeCircuit(2, 'vac', cutoff=cutoff, backend='fock', basis=False)
    getattr(circuit, gate)(wires, r=1)
    getattr(circuit, gate)(wires, r=1)
    reference = dq.QumodeCircuit(2, 'vac', cutoff=cutoff, backend='fock', basis=False)
    getattr(reference, gate)(wires, r=2)
    assert torch.allclose(circuit.double()(), reference.double()())
