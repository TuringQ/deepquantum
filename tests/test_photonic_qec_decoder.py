"""Nearest-grid decisions and conditional Gaussian parity error probabilities."""

import math

import pytest
import torch

from deepquantum.photonic import qec


def test_gaussian_shift_scores_do_not_change_the_decision():
    hard = qec.gkp_decode([0.10, 0.49], 1.0, 0.7)
    assert hard.p_error is None and hard.llr is None
    assert hard.peak_index.tolist() == [0, 0]
    soft = qec.gkp_decode(hard.samples, 1.0, 0.7, decoder=qec.GaussianShiftDecoder(sigma=0.35))
    for field in ('peak_index', 'syndrome', 'displacement'):
        torch.testing.assert_close(getattr(soft, field), getattr(hard, field))
    assert soft.p_error.tolist() == pytest.approx([0.04365433, 0.47962648], abs=1e-8)
    torch.testing.assert_close(soft.llr, torch.log((1 - soft.p_error) / soft.p_error))


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_gaussian_shift_matches_lattice_sum(device, dtype):
    samples = torch.tensor([[-1.6, 3.1], [0.3, -0.1]], device=device, dtype=dtype, requires_grad=True)
    spacing = 1.75
    sigma = (0.35, 0.4)
    result = qec.gkp_decode(samples, spacing, decoder=qec.GaussianShiftDecoder(sigma))
    assert result.peak_index.tolist() == [[-1, 2], [0, 0]]
    # Sum probabilities in the original coordinates, including odd nearest peaks.
    sites = torch.arange(-20, 21, device=device)
    shifts = samples.unsqueeze(-1) - spacing * sites
    weights = torch.exp(-0.5 * (shifts / samples.new_tensor(sigma)[:, None]).square())
    wrong = (sites - result.peak_index.unsqueeze(-1)).remainder(2)
    expected = (weights * wrong).sum(-1) / weights.sum(-1)
    torch.testing.assert_close(result.p_error, expected)
    torch.testing.assert_close(
        torch.autograd.grad(result.p_error.sum(), samples)[0], torch.autograd.grad(expected.sum(), samples)[0]
    )


def test_gaussian_shift_ties_and_limiting_widths():
    tie = qec.gkp_decode([-0.5, 0.5], 1, decoder=qec.GaussianShiftDecoder(0.01))
    assert tie.peak_index.tolist() == [0, 1]
    assert tie.p_error.tolist() == [0.5, 0.5] and tie.llr.tolist() == [0.0, 0.0]
    tail = qec.gkp_decode(0.0, 1, decoder=qec.GaussianShiftDecoder(0.01))
    assert tail.p_error == 0 and tail.llr.item() == pytest.approx(5000 - math.log(2))
    extremes = qec.GaussianShiftDecoder((0, 8))
    result = qec.gkp_decode([1.0, 0.3], 1, decoder=extremes)
    assert result.p_error.tolist() == [0.0, 0.5] and result.llr.tolist() == [math.inf, 0.0]
    with pytest.raises(ValueError, match='zero noise'):
        qec.gkp_decode([0.1, 0.0], 1, decoder=extremes)


def test_gaussian_shift_underflow_keeps_zero_probability_gradient():
    x = torch.tensor(0.1, dtype=torch.float32, requires_grad=True)
    result = qec.gkp_decode(x, 1.0, decoder=qec.GaussianShiftDecoder(1e-20))
    assert result.p_error == 0
    assert torch.autograd.grad(result.p_error, x)[0] == 0


@pytest.mark.parametrize('sigma', [True, -0.3, math.nan, math.inf, (0.2,), (0.2, -0.1), (0.1, 0.2, 0.3)])
def test_invalid_gaussian_shift_widths(sigma):
    with pytest.raises(ValueError, match='sigma'):
        qec.GaussianShiftDecoder(sigma)


def test_decoder_argument_and_unresolved_peak():
    with pytest.raises(ValueError, match='decoder'):
        qec.gkp_decode(0.1, 1, decoder='hard')
    with pytest.raises(ValueError, match='sigma'):
        qec.gkp_decode(0.1, 1, decoder=qec.GaussianShiftDecoder((0.2, 0.3)))
    assert qec.gkp_decode(1e30, 1).peak_index is None
