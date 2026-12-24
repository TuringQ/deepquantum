"""Square GKP syndrome extraction for measured or simulated quadratures."""

import math
from dataclasses import dataclass, field

import torch

_QEC_KAPPA = 2**-0.5


def _quadrature_unit(hbar: float, kappa: float) -> float:
    """Return the native quadrature displacement corresponding to one QEC unit."""
    if not math.isfinite(hbar) or hbar <= 0:
        raise ValueError('source_hbar must be finite and positive')
    if not math.isfinite(kappa) or kappa <= 0:
        raise ValueError('source_kappa must be finite and positive')
    return math.sqrt(hbar / 2) / kappa


@dataclass(frozen=True)
class DecodeResult:
    """Calibrated measurements and ideal feedback in QEC units (vacuum variance 1/2).

    Attributes:
        samples: Real quadrature readings in QEC units.
        syndrome: Centered residuals in ``[-spacing / 2, spacing / 2)``.
        displacement: Suggested quadrature shifts, equal to ``-gain * syndrome``.
        spacing: Positive logical lattice spacing in quadrature units.
        gain: Dimensionless feedback gain, independent of detector calibration.
        hbar: QEC convention, always one.
        kappa: QEC quadrature normalization, always 1/sqrt(2).
        raw_samples: Readings before unit conversion, if available.
        source_hbar: Reduced Planck constant of the original readings.
        source_kappa: Quadrature normalization of the original readings.

    The readings are snapshots, so the caller can reuse the input buffer.
    All readings and shifts have the same shape. A Steane round returns a pair in
    ``(q, p)`` order. A record alone does not apply the suggested displacement.
    """

    samples: torch.Tensor
    syndrome: torch.Tensor
    displacement: torch.Tensor
    spacing: float
    gain: float
    hbar: float = field(default=1.0, init=False)
    kappa: float = field(default=_QEC_KAPPA, init=False)
    raw_samples: torch.Tensor | None = None
    source_hbar: float = 1.0
    source_kappa: float = _QEC_KAPPA

    @property
    def native_displacement(self) -> torch.Tensor:
        """Return the displacement in the source units, independent of the current global settings."""
        return self.displacement * _quadrature_unit(self.source_hbar, self.source_kappa)


def _check_calibration(spacing: float, gain: float) -> None:
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError('spacing must be finite and positive')
    if not math.isfinite(gain):
        raise ValueError('gain must be finite')


def gkp_decode(
    samples: torch.Tensor | float | list[float] | tuple[float, ...],
    spacing: float,
    gain: float = 1.0,
    *,
    source_hbar: float = 1.0,
    source_kappa: float = _QEC_KAPPA,
) -> DecodeResult:
    """Fold calibrated readings onto a square GKP grid without running a circuit.

    Args:
        samples: Real scalar or array of readings in quadrature units. Each
            element is decoded independently, preserving shape and axis order.
            Python floats retain double precision, as do float64 tensors.
        spacing: Logical lattice spacing in QEC units, independent of the source.
        gain: Dimensionless feedback multiplier. Defaults to one.
        source_hbar: Reduced Planck constant of ``samples``. Defaults to QEC units.
        source_kappa: Source quadrature normalization. Defaults to 1/sqrt(2).

    Returns:
        A record of the readings, syndromes and proposed displacements. Ties
        at a half spacing are assigned to the lattice site on the right.
    """
    _check_calibration(spacing, gain)
    unit = _quadrature_unit(source_hbar, source_kappa)
    values = torch.as_tensor(samples)
    # Preserve Python float precision at half-grid boundaries during replay.
    if not isinstance(samples, torch.Tensor) and values.is_floating_point():
        values = torch.as_tensor(samples, dtype=torch.float64)
    if values.is_complex() or values.dtype == torch.bool or not torch.isfinite(values).all():
        raise ValueError('samples must contain finite real quadrature readings')
    if not values.is_floating_point():
        values = values.to(torch.get_default_dtype())
    # The caller may overwrite a measurement buffer as soon as this call returns.
    raw_samples = values.clone()
    values = raw_samples
    if unit != 1.0:
        values = raw_samples / unit
    # Compare in quadrature units. Dividing a half-grid reading by an
    # irrational spacing can put it one ulp on the wrong side of a tie.
    left = (values / spacing).floor()
    midpoint = (left + 0.5) * spacing
    if unit != 1.0:
        # Conversion can round a neighbour onto a tie (or vice versa). Preserve
        # its side of the boundary, including equality, for canonical replay.
        raw_midpoint = (left + 0.5) * (spacing * unit)
        side = (raw_samples - raw_midpoint).sign()
        boundary = midpoint.detach()
        adjacent = boundary.nextafter(boundary + side.detach() * spacing)
        values = torch.where(side != (values - midpoint).sign(), adjacent, values)
    nearest = left + (values >= midpoint)
    half = values.new_tensor(0.5 * spacing)
    syndrome = torch.where(values == midpoint, -half, values - nearest * spacing)
    # Rounding the product at distant grid sites can move the residual just
    # beyond a boundary. Keep its sign and the half-open interval.
    syndrome = syndrome.clamp(min=-half, max=half.nextafter(-half))
    return DecodeResult(values, syndrome, -gain * syndrome, spacing, gain, raw_samples, source_hbar, source_kappa)
