"""QEC readouts at large Gaussian exponents and near number states."""

import math

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.bargmann import BargmannPolyExp
from deepquantum.photonic.qec import GKPProduct, gkp_quality
from deepquantum.photonic.qec._kernel import scaled_contract

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


@pytest.mark.parametrize('device', DEVICES)
def test_compensating_gaussian_contractions(device):
    matrix = torch.zeros(1, 1, 4, 4, dtype=torch.cdouble, device=device)
    linear = matrix.new_tensor([[[30, 30, 30, -30]]], requires_grad=True)
    kernel = BargmannPolyExp(matrix, linear, matrix.new_ones(1, 1))
    # Individual exp(+900) and exp(-900) exceed the range of double precision.
    for pairs in ([(0, 1), (2, 3)], [(2, 3), (0, 1)]):
        value = scaled_contract(kernel, pairs).evaluate()
        torch.testing.assert_close(value, matrix.new_ones(1))
        slope = torch.autograd.grad(value.real.sum(), linear)[0]
        torch.testing.assert_close(slope, linear[..., [1, 0, 3, 2]])

    # The determinant can also compensate for an otherwise overflowing exp(710).
    block = -0.8 * torch.eye(2, device=device, dtype=matrix.dtype).flip(0)
    matrix = torch.block_diag(block, block)[None, None]
    linear = matrix.new_full((1, 1, 4), math.sqrt(355 * 1.8))
    kernel = BargmannPolyExp(matrix, linear, matrix.new_ones(1, 1))
    value = scaled_contract(kernel, [(0, 1), (2, 3)]).evaluate()
    expected = math.exp(710 - 2 * math.log(1.8))
    torch.testing.assert_close(value / expected, matrix.new_ones(1), rtol=1e-11, atol=0)


@pytest.mark.parametrize('device', DEVICES)
def test_scaled_contraction_batched_forward_derivatives(device):
    probes = torch.tensor([0.0, 0.3, -0.4, 0.5], dtype=torch.double, device=device)
    linear = torch.tensor([[[0.4, 0.7]]], dtype=torch.cdouble, device=device)

    def integral(t):
        matrix = torch.stack((t, t.new_tensor(0.3))).cdouble().diag()[None, None]
        poly = BargmannPolyExp._from_tensors(matrix, linear, linear.new_ones(1, 1))
        return scaled_contract(poly, [(0, 1)]).coeff_c[0, 0].real

    def reference(t):
        det = 1 - 0.3 * t
        exponent = (0.3 * 0.4**2 + 2 * 0.4 * 0.7 + t * 0.7**2) / (2 * det)
        return exponent.exp() / det.sqrt()

    torch.testing.assert_close(
        torch.vmap(torch.func.jacfwd(integral))(probes), torch.vmap(torch.func.jacfwd(reference))(probes)
    )
    torch.testing.assert_close(torch.func.hessian(integral)(probes[1]), torch.func.hessian(reference)(probes[1]))


@pytest.mark.parametrize('device', DEVICES)
def test_squeezed_characteristic_uses_the_stored_kernel(device):
    # Compare to the actual rounded matrix at 60 dB, isolating readout errors
    # from the initial loss of precision when representing the squeezed state.
    r = math.log(1000)
    matrix = torch.full((1, 1, 1, 1), -math.tanh(r), dtype=torch.cfloat, device=device)
    coeff = matrix.new_full((1, 1), math.cosh(r) ** -0.5)
    state = dqp.BargmannState(BargmannPolyExp(matrix, matrix.new_zeros(1, 1, 1), coeff))
    k = torch.tensor(1000.0, device=device, dtype=torch.double, requires_grad=True)
    value = GKPProduct(state).characteristic([k, 0.0])[0].real
    a = matrix.real.double().squeeze()
    expected = (-k.square() * (1 + a) / (4 * (1 - a))).exp()
    torch.testing.assert_close(value, expected, atol=1e-7, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(value, k)[0], torch.autograd.grad(expected, k)[0])
    assert state.mat_a is matrix and state.mat_a.dtype == torch.cfloat


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype,amplitude', [(torch.cfloat, 9.5), (torch.cdouble, 27.0), (torch.cdouble, 32.0)])
def test_bright_coherent_state_preserves_ket_amplitude(device, dtype, amplitude):
    matrix = torch.zeros(1, 1, 1, 1, dtype=dtype, device=device)
    linear = matrix.new_full((1, 1, 1), amplitude)
    coeff = matrix.new_full((1, 1), math.exp(-(amplitude**2) / 2))
    state = dqp.BargmannState(BargmannPolyExp(matrix, linear, coeff))
    product = GKPProduct(state)
    value = product.characteristic([0.0, 0.25])
    torch.testing.assert_close(value, value.new_full((1,), math.exp(-(0.25**2) / 4)))
    torch.testing.assert_close(product.norm(), matrix.real.new_ones(1))
    quality = gkp_quality(state, frequencies=(0.25, 0.25))
    for field in ('photon_mean', 'photon_var'):
        torch.testing.assert_close(quality[field], matrix.real.new_full((1, 1), amplitude**2))
    torch.testing.assert_close(quality['stabilizers'][:, 1], value.to(dtype))
    assert state.coeff_c is coeff


@pytest.mark.parametrize('device', DEVICES)
def test_phase_shifted_number_state_has_nonnegative_variance(device):
    source = dqp.BargmannState([100], cutoff=101)
    circuit = dqp.QumodeCircuit(1, source)
    circuit.ps(0, 0.25)
    state = circuit.to(device=device)()
    quality = gkp_quality(state)
    mean, var = GKPProduct(state).photon_number_mean_var()
    for observed in (var, quality['photon_var']):
        assert 0 <= observed.item() < 1e-8
    torch.testing.assert_close(mean, mean.new_full((1, 1), 100))
    torch.testing.assert_close(quality['photon_mean'], mean)


@pytest.mark.parametrize('device', DEVICES)
def test_narrow_high_fock_distribution_after_phase(device):
    from deepquantum.photonic.qec import circuit_output

    psi = torch.zeros(97, dtype=torch.cfloat, device=device)
    psi[-2], psi[-1] = 0.01, 1j * math.sqrt(1 - 1e-4)
    circuit = dqp.QumodeCircuit(1, dqp.BargmannState(psi, nmode=1))
    circuit.ps(0, 0.31)
    raw = circuit.to(device=device)()
    state = circuit_output(circuit)
    for var in (
        state.photon_number_mean_var()[1],
        state.photon_number_moments()[0].squeeze(-1),
        GKPProduct(raw).photon_number_mean_var()[1],
        gkp_quality(raw)['photon_var'],
    ):
        torch.testing.assert_close(var, var.new_full((1, 1), 0.00009999), rtol=0, atol=1e-8)
    assert raw.mat_a.dtype == torch.cfloat
