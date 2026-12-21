"""Modular readout at ideal-grid half cells and their floating-point neighbors."""

from math import pi, sqrt

import pytest
import torch

from deepquantum.photonic.qec import GKPResource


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
