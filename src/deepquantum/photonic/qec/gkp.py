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
        spacing: Logical lattice spacing in the same units as the readings.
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
    # The caller may overwrite a measurement buffer as soon as this call returns.
    values = values.clone()
    # Compare in quadrature units. Dividing a half-grid reading by an
    # irrational spacing can put it one ulp on the wrong side of a tie.
    left = (values / spacing).floor()
    midpoint = (left + 0.5) * spacing
    nearest = left + (values >= midpoint)
    half = values.new_tensor(0.5 * spacing)
    syndrome = torch.where(values == midpoint, -half, values - nearest * spacing)
    # Rounding the product at distant grid sites can move the residual just
    # beyond a boundary. Keep its sign and the half-open interval.
    syndrome = syndrome.clamp(min=-half, max=half.nextafter(-half))
    return DecodeResult(values, syndrome, -gain * syndrome, spacing, gain)
