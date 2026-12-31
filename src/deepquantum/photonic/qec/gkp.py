"""Square GKP syndrome extraction for measured or simulated quadratures."""

import math
from dataclasses import dataclass

import torch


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

    Readings, residuals and shifts share the input shape. A Steane round
    returns a pair in ``(q, p)`` order.
    """

    samples: torch.Tensor
    syndrome: torch.Tensor
    displacement: torch.Tensor
    spacing: float
    gain: float
    feedback_applied: bool = False


def _check_calibration(spacing: float, gain: float) -> None:
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError('spacing must be finite and positive')
    if not math.isfinite(gain):
        raise ValueError('gain must be finite')


def gkp_decode(
    samples: torch.Tensor | float | list[float] | tuple[float, ...],
    spacing: float,
    gain: float = 1.0,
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

    Returns:
        A record of the readings, syndromes and proposed displacements. Ties
        at a half spacing are assigned to the lattice site on the right.
    """
    _check_calibration(spacing, gain)
    values = torch.as_tensor(samples)
    # Preserve Python float precision at half-grid boundaries during replay.
    if not isinstance(samples, torch.Tensor) and values.is_floating_point():
        values = torch.as_tensor(samples, dtype=torch.float64)
    if values.is_complex() or values.dtype == torch.bool or not torch.isfinite(values).all():
        raise ValueError('samples must contain finite real quadrature readings')
    if not values.is_floating_point():
        values = values.to(torch.get_default_dtype())
    step = values.new_tensor(spacing)
    half = step / 2
    if not (torch.isfinite(step) & (half > 0)):
        raise ValueError('spacing and half-spacing must be positive and finite in the sample dtype')
    # The caller may overwrite a measurement buffer as soon as this call returns.
    values = values.clone()
    _, syndrome = _decode_grid(values, step)
    return DecodeResult(values, syndrome, -gain * syndrome, spacing, gain)


def _decode_grid(
    values: torch.Tensor, step: torch.Tensor, *, require_peak: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold readings and optionally require a resolvable nearest peak for parity."""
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
    if not resolved.all():
        if require_peak:
            raise ValueError('Grid peak parity cannot be resolved at this precision')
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
