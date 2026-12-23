from math import pi, sqrt

import pytest
import torch

from deepquantum.photonic.qec import GKPResource, IdealGKPState


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_ideal_grid_transform_and_frame(device):
    ket = torch.tensor([1, 2j], dtype=torch.cdouble, device=device) / sqrt(5)
    state = IdealGKPState(ket)
    shift = torch.tensor([sqrt(pi) + 0.1, -0.2], device=device, dtype=torch.float64, requires_grad=True)
    state.displace(*shift)
    state.update_frame(1, 0)
    torch.testing.assert_close(state.logical_dm, torch.outer(ket, ket.conj()))
    torch.testing.assert_close(state.displacement, shift)

    shear = torch.tensor([[1, 0], [1, 1]])
    fourier = torch.tensor([[0, -1], [1, 0]])
    state.transform(shear)
    state.transform(fourier)
    # The shear is the logical phase gate and the Fourier transform acts as H.
    gate = ket.new_tensor([[1, 1j], [1, -1j]]) / sqrt(2)
    expected = gate @ ket
    torch.testing.assert_close(state.logical_dm, torch.outer(expected, expected.conj()))
    torch.testing.assert_close(state.lattice, (fourier @ shear).to(device))
    torch.testing.assert_close(state.displacement, (fourier @ shear).to(shift) @ shift)
    assert state.pauli_frame.tolist() == [1, 1]
    state.update_frame(1, 1)
    assert state.pauli_frame.tolist() == [0, 0]
    state.displacement.sum().backward()
    torch.testing.assert_close(shift.grad, shift.new_tensor([0, -1]))


def test_ideal_grid_phase_sign_and_precision():
    state = IdealGKPState(torch.tensor([1, 1j]) / sqrt(2)).to(torch.float64)
    assert state.logical_dm.dtype == torch.cdouble
    assert state.displacement.dtype == torch.double
    # A shear by two leaves lattice parity unchanged, but applies a logical Z.
    state.transform(torch.tensor([[1, 0], [2, 1]]))
    expected = torch.tensor([[1, 1j], [-1j, 1]], dtype=torch.cdouble) / 2
    torch.testing.assert_close(state.logical_dm, expected)


def test_ideal_qunaught_has_no_logical_qubit():
    state = IdealGKPState(None).to(torch.float64)
    assert state.logical_dm is None and state.pauli_frame is None
    samples = state.sample_modular('p')
    assert samples['parity'] is None and samples['peak_index'] is None
    assert state.photon_number_mean_var() == (None, None)
    with pytest.raises(ValueError, match='qunaught'):
        state.update_frame(1, 1)
    state.transform(torch.tensor([[1, 0], [1, 1]]))
    torch.testing.assert_close(state.displacement, torch.tensor([0, sqrt(pi / 2)], dtype=torch.double))
    state.transform(torch.tensor([[1, 0], [-1, 1]]))
    torch.testing.assert_close(state.displacement, torch.zeros(2, dtype=torch.double))


@pytest.mark.parametrize(('axis', 'ket', 'frame'), [('q', [0, 1], (1, 0)), ('p', [1, -1], (0, 1))])
def test_ideal_modular_homodyne(axis, ket, frame):
    ket = torch.tensor(ket, dtype=torch.double)
    state = IdealGKPState(ket / ket.norm())
    state.update_frame(*frame)
    state.displace(-sqrt(pi) + 0.2, sqrt(pi) + 0.2)
    samples = state.sample_modular(axis, shots=12, generator=torch.Generator().manual_seed(53))
    assert samples['peak_index'] is None
    assert (samples['parity'] == 0).all() and (samples['corrected_parity'] == 1).all()
    torch.testing.assert_close(samples['remainder'], torch.full((12,), 0.2, dtype=torch.double))
    with pytest.raises(ValueError, match='shots'):
        state.sample_modular('x', shots=0)


def test_ideal_grid_rejects_unsupported_operations():
    with pytest.raises(ValueError, match='normalized'):
        IdealGKPState(torch.tensor([1.0, 1.0]))
    state = IdealGKPState(torch.tensor([1.0, 0.0]))
    with pytest.raises(ValueError, match='integer'):
        state.transform(torch.diag(torch.tensor([0.5, 2.0])))
    with pytest.raises(ValueError, match='symplectic'):
        state.transform(torch.diag(torch.tensor([1, -1])))
    with pytest.raises(ValueError, match='finite'):
        state.displace(float('nan'), 0)
    with pytest.raises(ValueError, match='scalar'):
        state.displace(torch.tensor([1, 2]), 0)
    with pytest.raises(ValueError, match='real'):
        state.displace(1j, 0)
    with pytest.raises(ValueError, match='bits'):
        state.update_frame(0, 2)
    torch.testing.assert_close(state.lattice, torch.eye(2, dtype=torch.long))


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize(('label', 'axis'), [('0', 'q'), ('+', 'p'), ('qunaught', 'q')])
def test_ideal_half_cell_neighbors(device, dtype, label, axis):
    """Only the immediate left neighbor belongs to the preceding cell."""
    qunaught = label == 'qunaught'
    half = torch.tensor(sqrt(2 * pi if qunaught else pi) / 2, dtype=dtype, device=device)
    generator = torch.Generator(device=device).manual_seed(17)
    for left in (-2, -1, 0, 1):
        boundary = (2 * left + 1) * half
        for side in (-1, 0, 1):
            y = torch.nextafter(boundary, half.new_tensor(side * torch.inf)) if side else boundary
            state = GKPResource(label).state.to(device=device, dtype=dtype)
            state.displace(y if axis == 'q' else 0, y if axis == 'p' else 0)
            if not qunaught:
                state.update_frame(int(axis == 'q'), int(axis == 'p'))
            result = state.sample_modular(axis, shots=2, generator=generator)
            assert result['peak_index'] is None
            expected = (y - boundary) + (half if side < 0 else -half)
            torch.testing.assert_close(result['remainder'], expected.expand(2), atol=0, rtol=0)
            if qunaught:
                assert result['parity'] is None and result['corrected_parity'] is None
            else:
                bit = (left + int(side >= 0)) % 2
                assert (result['parity'] == bit).all() and (result['corrected_parity'] == 1 - bit).all()


@pytest.mark.parametrize('fraction', [1e-20, -0.49, 1.51])
def test_ideal_modular_remainder_gradient(fraction):
    """Preserve small offsets and unit derivative away from a half-cell jump."""
    state = GKPResource('0').state
    shift = torch.tensor(fraction * sqrt(pi), dtype=torch.float64, requires_grad=True)
    state.displace(shift, 0)
    remainder = state.sample_modular('q')['remainder'][0]
    torch.testing.assert_close(remainder, shift - round(fraction) * sqrt(pi), atol=0, rtol=1e-14)
    assert torch.autograd.grad(remainder, shift)[0] == 1
