"""Square GKP syndrome extraction for measured or simulated quadratures."""

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch.utils._pytree import tree_iter

from ..measurement import _quadrature_records


@dataclass(frozen=True)
class GaussianShiftDecoder:
    """Score nearest-grid decisions under independent Gaussian shifts.

    The conditional probability of a parity error is the sum of Gaussian
    weights at odd offsets divided by the sum at all offsets, as in
    `Noh and Chamberland, Eq. (11) <https://arxiv.org/pdf/1908.03579#page=4>`_.
    This leaves the nearest peak and the proposed displacement unchanged.

    Args:
        sigma: Standard deviation before reduction modulo the grid spacing,
            in lattice coordinates. Supply one value for all readings or
            a pair for the final (x, p) axis. Zero requires a zero residual.
    """

    sigma: float | tuple[float, float]

    def __post_init__(self) -> None:
        widths = self.sigma if isinstance(self.sigma, tuple) else (self.sigma,)
        if isinstance(self.sigma, tuple) and len(widths) != 2:
            raise ValueError('sigma must be a scalar or a pair of standard deviations')
        for width in widths:
            if isinstance(width, bool) or not isinstance(width, (int, float)) or not math.isfinite(width) or width < 0:
                raise ValueError('sigma must be finite and nonnegative')

    def _score(self, residual: torch.Tensor, step: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if residual.dtype in (torch.float16, torch.bfloat16):
            residual, step = residual.float(), step.float()
        sigma = residual.new_tensor(self.sigma)
        if sigma.ndim and residual.shape[-1:] != (2,):
            raise ValueError('A pair of sigma values requires a final sample dimension of two')
        if ((sigma == 0) & (residual != 0)).any():
            raise ValueError('Noncentral reading is incompatible with zero noise')
        # Above four spacings the first nonuniform Fourier term is below exp(-8*pi**2).
        # Otherwise 40 cells cover both Gaussian tails beyond nine standard deviations.
        wide = sigma >= 4 * step
        width = torch.where(wide | (sigma == 0), 1.0, sigma / step)
        width = width.clamp_min(torch.finfo(width.dtype).tiny).unsqueeze(-1)
        j = torch.arange(-40, 41, device=residual.device, dtype=residual.dtype)
        r = (residual / step).unsqueeze(-1)
        # Center each parity on its closest site before scaling. Even for very
        # narrow noise neither logsumexp then sees an all-negative-infinity row.
        weights = -0.5 * j * (j - 2 * r)
        gap = 0.5 - r.abs()
        even = torch.logsumexp(weights[..., ::2] / width / width, -1)
        odd = torch.logsumexp((weights[..., 1::2] + gap) / width / width, -1)
        llr = even - odd + (gap / width / width).squeeze(-1)
        llr = torch.where(wide | (residual.abs() == step / 2), 0.0, llr.clamp_min(0))
        llr = torch.where(sigma == 0, torch.inf, llr)
        odds = torch.exp(-llr)
        return odds / (1 + odds), llr


_Decoder = Literal['nearest'] | GaussianShiftDecoder
_Samples = torch.Tensor | list[float] | tuple[float, float]


def _check_decoder(decoder: _Decoder) -> None:
    if not isinstance(decoder, GaussianShiftDecoder) and not (isinstance(decoder, str) and decoder == 'nearest'):
        raise ValueError("decoder must be 'nearest' or a GaussianShiftDecoder")


@dataclass(frozen=True)
class DecodeResult:
    """Readings and ideal feedback in the same quadrature units as the grid.

    Attributes:
        samples: Snapshot of the input readings, safe to reuse the measurement buffer.
        syndrome: Centered residuals in ``[-spacing / 2, spacing / 2)``.
        displacement: Quadrature shifts, equal to ``-gain * syndrome``.
        spacing: Positive logical lattice spacing in the units of ``samples``.
        gain: Dimensionless feedback gain.
        feedback_applied: True for a corrected Steane output, false for offline decoding.
        peak_index: Nearest lattice indices, or ``None`` if any peak is numerically unresolved.
        p_error: Conditional probability of a parity error, or ``None`` for nearest-only decoding.
        llr: Log odds ``log((1 - p_error) / p_error)``, or ``None`` for nearest-only decoding.

    Readings, residuals and shifts share the input shape. A Steane round
    returns a pair in ``(q, p)`` order.
    """

    samples: torch.Tensor
    syndrome: torch.Tensor
    displacement: torch.Tensor
    spacing: float
    gain: float
    feedback_applied: bool = False
    peak_index: torch.Tensor | None = None
    p_error: torch.Tensor | None = None
    llr: torch.Tensor | None = None


def _check_calibration(spacing: float, gain: float) -> None:
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError('spacing must be finite and positive')
    if not math.isfinite(gain):
        raise ValueError('gain must be finite')


def _readings(samples: torch.Tensor | float | list[float] | tuple[float, ...], *, pair: bool = False) -> torch.Tensor:
    """Snapshot finite real quadratures, preserving precision at half-grid ties."""
    dtype = torch.float64 if isinstance(samples, float) else torch.get_default_dtype()
    if isinstance(samples, (list, tuple)):
        for value in tree_iter(samples):
            if isinstance(value, bool) or isinstance(value, torch.Tensor) and value.dtype == torch.bool:
                raise ValueError('samples must contain real quadrature readings')
            if isinstance(value, float):
                dtype = torch.float64
    values = _quadrature_records(samples, dtype)
    if values.is_complex() or values.dtype == torch.bool or not torch.isfinite(values).all():
        raise ValueError('samples must contain finite real quadrature readings')
    if pair and values.shape != (2,):
        raise ValueError('Expected two samples in (x, p) order')
    if not values.is_floating_point():
        values = values.to(torch.get_default_dtype())
    # The caller may overwrite a measurement buffer as soon as this call returns.
    return values.clone()


def gkp_decode(
    samples: torch.Tensor | float | list[float] | tuple[float, ...],
    spacing: float,
    gain: float = 1.0,
    *,
    decoder: _Decoder = 'nearest',
) -> DecodeResult:
    """Fold calibrated readings onto a square GKP grid without running a circuit.

    Args:
        samples: Real scalar or array of readings in quadrature units. Each
            element is decoded independently, preserving shape and axis order.
            Python floats retain double precision, as do float64 tensors.
            Restore the original tensor dtype when replaying serialized readings.
        spacing: Logical lattice spacing in the same units as the readings.
            The spacing and its half must remain positive and finite in the sample dtype.
        gain: Dimensionless feedback multiplier. Defaults to one.
        decoder: Use ``'nearest'`` for hard decisions or a :class:`GaussianShiftDecoder`
            to also compute soft information. Protocol scaling must already be applied.

    Returns:
        A record of the readings, syndromes and proposed displacements. Ties
        at a half spacing are assigned to the lattice site on the right.
    """
    _check_calibration(spacing, gain)
    _check_decoder(decoder)
    values = _readings(samples)
    step = values.new_tensor(spacing)
    half = step / 2
    if not (torch.isfinite(step) & (half > 0)):
        raise ValueError('spacing and half-spacing must be positive and finite in the sample dtype')
    peak, syndrome = _decode_grid(values, step)
    p_error = llr = None
    if isinstance(decoder, GaussianShiftDecoder):
        p_error, llr = decoder._score(syndrome, step)
    return DecodeResult(values, syndrome, -gain * syndrome, spacing, gain, peak_index=peak, p_error=p_error, llr=llr)


def _decode_grid(values: torch.Tensor, step: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Fold readings and return lattice indices only when their parity is resolvable."""
    # Compare in physical units to keep half-grid ties stable under division.
    left = (values / step).floor()
    midpoint = (left + 0.5) * step
    lower = left * step
    upper = (left + 1) * step
    peak = torch.where(values >= midpoint, left + 1, left)
    half = step / 2
    syndrome = torch.where(values == midpoint, -half, values - peak * step)
    # A distant midpoint can round onto a grid site. Use the remainder only
    # where the three locations are no longer distinct and finite.
    resolved = (lower < midpoint) & (midpoint < upper) & torch.isfinite(lower) & torch.isfinite(upper)
    if resolved.all():
        peak = peak.long()
    else:
        peak = None
        remainder = torch.remainder(values, step)
        # Some CPU vector kernels overflow the quotient even for finite inputs.
        # Scalar remainder still handles those exceptional values correctly.
        if values.is_cpu and (overflow := remainder.isnan()).any():
            remainder[overflow] = torch.stack([x.remainder(step) for x in values[overflow]])
        folded = torch.where(remainder >= half, remainder - step, remainder)
        syndrome = torch.where(resolved, syndrome, folded)
    # Rounding the product at distant grid sites can move the residual just
    # beyond a boundary. Keep its sign and the half-open interval.
    return peak, syndrome.clamp(min=-half, max=half.nextafter(-half))
