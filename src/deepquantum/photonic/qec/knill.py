"""Single-round square GKP teleportation with a supplied Bell pair."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.weak import WeakTensorKeyDictionary

import deepquantum.photonic as dqp

from ..circuit import QumodeCircuit
from ..measurement import Generaldyne
from ..moments import gaussian_marginal
from ..state import BosonicState
from .gkp import _check_calibration, _decode_grid
from .resources.product import (
    _check_size,
    _covariance_dtypes,
    _prepare_terms,
    _set_covariance_dtypes,
    _state_dtype,
    _uses_tf32,
    _validate_budget,
)
from .resources.resource import _BLOCK_SIZE, _MAX_AMP_CUTOFF, _check_moments, _weight_roundoff


class KnillMeasurementError(ValueError):
    """A failed Knill round with the Bell readings obtained before the failure.

    Attributes:
        raw_samples: Detached snapshot of the unscaled readings, either ``[q]`` or ``[q, p]``.
    """

    raw_samples: torch.Tensor

    @classmethod
    def _from_readings(cls, cause: Exception, readings: list[torch.Tensor]) -> 'KnillMeasurementError':
        error = cls(str(cause) or 'Invalid Bell measurement')
        error.raw_samples = torch.stack(readings).detach()
        return error


@dataclass(frozen=True)
class KnillRecord:
    """Snapshot of a Bell measurement and the single recovery decision.

    Two-axis tensors have shape ``(2,)`` in ``(q, p)`` order. Readings and
    displacements use the circuit's quadrature units.

    Attributes:
        raw_samples: Measured ``(q_D - q_A1, p_D + p_A1) / sqrt(2)`` outcomes.
        samples: Lattice-scaled readings ``sqrt(2) * raw_samples``. If either reading
            is large relative to the spacing, both axes use double precision for decoding.
        spacing: Logical grid spacing used for this decision.
        syndrome: Centered residuals in ``[-spacing / 2, spacing / 2)``.
        peak_index: Signed nearest lattice indices, with half ties to the right.
        parity: ``X`` and ``Z`` byproduct bits ``peak_index % 2``.
        recovery: ``'frame'`` or ``'active'``.
        feedback_applied: True when ``recovery == 'active'``.
        displacement: Applied physical shift on the output arm, zero in frame mode.
        frame_delta: Pending ``(X, Z)`` bits, zero in active mode.
        output_wire: Index of the second Bell arm in the returned state.
    """

    raw_samples: torch.Tensor
    samples: torch.Tensor
    spacing: float
    syndrome: torch.Tensor
    peak_index: torch.Tensor
    parity: torch.Tensor
    recovery: str
    feedback_applied: bool
    displacement: torch.Tensor
    frame_delta: torch.Tensor
    output_wire: int


def _default_spacing() -> float:
    return math.sqrt(math.pi) * (math.sqrt(dqp.hbar / 2) / dqp.kappa)


@torch.no_grad()
def _check_bell_density(state: list[torch.Tensor], axis: int, sample: torch.Tensor) -> torch.Tensor:
    """Check the signed density and return it relative to the highest Gaussian peak."""
    cov, mean, weight = state
    variance = cov[..., axis, axis]
    delta = sample - mean[..., axis, 0]
    weight = weight * torch.exp(-0.5 * (delta.square() / variance + variance.log()))
    total = weight.sum()
    tol = _weight_roundoff(weight.abs().sum())
    if not (torch.isfinite(total) & (total.real > tol) & (total.imag.abs() <= tol)):
        raise ValueError('Invalid or unresolved conditional Bell density. Reduce amp_cutoff or increase precision')
    return total.real * variance.amin().sqrt()


def _index_centers(mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Group identical centers without sorting a whole repeated product grid on CPU."""
    if mean.device.type == 'cpu' and len(mean) > _BLOCK_SIZE:
        centers = torch.unique(mean[:_BLOCK_SIZE])
        index = torch.searchsorted(centers, mean.contiguous()).clamp_max_(len(centers) - 1)
        if torch.equal(centers[index], mean):
            return centers, index
    return torch.unique(mean, return_inverse=True)


def _merge_grid(q: torch.Tensor, p: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Sum repeated (q, p) pairs once for all projections of a shared covariance."""
    x, i = _index_centers(q)
    y, j = _index_centers(p)
    size = len(x) * len(y)
    if size > min(len(weight), 2**20):
        return q, p, weight
    grid = weight.new_zeros(size).scatter_add_(0, i.mul_(len(y)).add_(j), weight)
    grid = grid.view(len(x), len(y))
    rows, cols = grid.nonzero(as_tuple=True)
    return x[rows], y[cols], grid[rows, cols]


def _interval_mass(edges: torch.Tensor, mean: torch.Tensor, sigma: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Integrate each Gaussian before summing, with a bounded CDF workspace."""
    mass = edges.new_zeros(len(edges) - 1)
    scale = torch.zeros_like(mass)
    block_size = 2**20 // len(edges)
    sigma = sigma * math.sqrt(2)
    for start in range(0, len(weight), block_size):
        block = slice(start, start + block_size)
        std = sigma if len(sigma) == 1 else sigma[block]
        z = (edges[:, None] - mean[block]).div_(std)
        # The constant term in the normal CDF cancels between endpoints.
        terms = z.erf_().diff(dim=0).mul_(weight[block] * 0.5)
        mass += terms.sum(1)
        scale += terms.abs_().sum(1)
    # The largest decrease of the cumulative mass covers every contiguous interval.
    cdf = nn.functional.pad((mass - _weight_roundoff(scale)).cumsum(0), (1, 0))
    if not (cdf.cummax(0).values - cdf).amax() <= _MAX_AMP_CUTOFF:
        raise ValueError('Negative or unresolved quadrature probability. Reduce amp_cutoff or increase precision')
    return mass


def _check_marginal(mean: torch.Tensor, variance: torch.Tensor, weight: torch.Tensor, center: torch.Tensor) -> None:
    """Check the negative components' support and refine local probability minima."""
    dtype = weight.dtype
    if len(variance) == 1:
        mean, index = torch.unique(mean, return_inverse=True)
        weight = weight.new_zeros(mean.shape).scatter_add_(0, index, weight)
        del index
    # Negligible outliers must not set the range. All terms still enter the integral.
    negative = weight < -_MAX_AMP_CUTOFF / len(weight)
    if not negative.any():
        return
    sigma = variance.to(dtype).sqrt()
    mean = mean.to(dtype) - center
    centers = mean[negative]
    widths = sigma if len(sigma) == 1 else sigma[negative]
    # Each one-sided Gaussian tail beyond eight standard deviations is below 1e-15.
    lo, hi = (centers - 8 * widths).amin(), (centers + 8 * widths).amax()
    # Start with the Gaussian widths and refine the troughs separately.
    quarter = math.sqrt(dqp.hbar / (4 * dqp.kappa**2)) / 4
    step = (widths.amin() / 2).clamp_max(quarter)
    bins = int(((hi - lo) / step).ceil().clamp(2, 256))
    edges = torch.linspace(0, 1, bins + 1, dtype=dtype, device=mean.device) * (hi - lo) + lo
    if bins == 256:
        # Keep central resolution even for widely separated peaks.
        inner = torch.arange(-40, 41, device=mean.device, dtype=dtype) * (quarter / 2)
        edges = torch.cat([edges, inner]).sort().values
    mass = _interval_mass(edges, mean, sigma, weight)
    # Adjacent positive bins can hide a narrow negative lobe across their common edge.
    widths = edges.diff().clamp_min(torch.finfo(dtype).tiny)
    density = mass / widths
    minima = (density[1:-1] <= density[:-2]) & (density[1:-1] < density[2:])
    # Use the local curvature to skip flat tails and well-resolved positive valleys.
    curvature = density[:-2] + density[2:] - 2 * density[1:-1]
    minima &= (curvature > 4 * density[1:-1]) & (curvature * widths[1:-1] > _MAX_AMP_CUTOFF)
    idx = minima.nonzero().flatten()
    if len(idx):
        mid = (edges[1:] + edges[:-1]) / 2
        grid = torch.linspace(0, 1, 65, dtype=dtype, device=mean.device)
        fine = torch.lerp(mid[idx, None], mid[idx + 2, None], grid)
        _interval_mass(fine.flatten().sort().values, mean, sigma, weight)


@torch.no_grad()
def _check_logical_output(
    state: BosonicState, wire: int, spacing: float, moments: tuple[torch.Tensor, torch.Tensor], high_risk: bool
) -> None:
    """Check logical characteristics and, when needed, real quadrature probabilities."""
    axes = slice(wire, None, state.nmode)
    cov = state.cov[0, :, axes, axes]
    mean = state.mean[0, :, axes, 0]
    weight = state.weight[0]
    grid = _default_spacing()
    # Allow only roundoff in an explicitly supplied physical grid spacing.
    physical_grid = math.isclose(spacing, grid, rel_tol=4 * math.ulp(1.0))
    k = math.pi / (grid if physical_grid else spacing)
    # Bound temporary storage and leave a shared covariance unexpanded.
    partials = []
    for start in range(0, len(weight), _BLOCK_SIZE):
        block = slice(start, start + _BLOCK_SIZE)
        q, p = mean[block].unbind(-1)
        v = cov if len(cov) == 1 else cov[block]
        qq, pp = v[:, 0, 0], v[:, 1, 1]
        cross = v[:, 0, 1] + v[:, 1, 0]
        mu = torch.stack([q, -p, q - p, q + p])
        var = torch.stack([qq, pp, qq + pp - cross, qq + pp + cross])
        w = weight[block]
        exponent = 1j * k * mu - 0.5 * k**2 * var
        exponent.masked_fill_(w == 0, 0)  # Avoid 0 * inf for discarded components.
        partials.append((w * exponent.exp()).sum(-1))
    chi2 = torch.stack(partials).sum(0).abs().square()
    # At the physical spacing, Z, X and either diagonal form a pairwise anticommuting triple.
    bound = chi2[:2].sum() + chi2[2:].amax() if physical_grid else chi2.amax()
    if not bound <= (1 + 64 * torch.finfo(weight.dtype).eps) ** 2:
        raise ValueError('Unphysical logical characteristic function. Reduce amp_cutoff')
    # Real Gaussian CDFs apply only when all contributing centers are real.
    if not (weight.real < 0).any() or ((weight != 0) & mean.imag.any(-1)).any():
        return
    dtype = torch.float64 if mean.device.type != 'mps' else cov.dtype
    center, moment = moments
    q, p = mean.real.unbind(-1)
    w = weight.real.to(dtype)
    if len(cov) > 1 and torch.equal(cov, cov[:1].expand_as(cov)):
        cov = cov[:1]
    if len(cov) == 1:
        q, p, w = _merge_grid(q, p, w)
    else:
        keep = w != 0
        q, p, cov, w = q[keep], p[keep], cov[keep], w[keep]
    _check_marginal(q, cov[:, 0, 0], w, center[0])
    _check_marginal(p, cov[:, 1, 1], w, center[1])
    cov, center = cov.to(dtype), center.to(dtype)
    diagonal = math.sqrt(0.5)
    directions = [(diagonal, diagonal), (diagonal, -diagonal)]
    if high_risk:
        # Probe both principal axes of the full mixture and subdivide each 45-degree sector.
        (a, b), (c, d) = moment.tolist()
        principal = 0.5 * math.atan2(b + c, a - d)
        angles = [principal, principal + math.pi / 2]
        angles.extend((i + f) * math.pi / 4 for i in range(4) for f in (1 / 3, 1 / 2, 2 / 3))
        directions.extend((math.cos(t), math.sin(t)) for t in angles)
    q, p = q.to(dtype), p.to(dtype)
    cross = cov[:, 0, 1] + cov[:, 1, 0]
    for x, y in directions:
        var = x * x * cov[:, 0, 0] + y * y * cov[:, 1, 1] + x * y * cross
        _check_marginal(x * q + y * p, var, w, x * center[0] + y * center[1])


def _condition_bell(
    joint: list[torch.Tensor], data: int, a1: int, readings: list[torch.Tensor], *, samples: torch.Tensor | None = None
) -> tuple[list[torch.Tensor], torch.Tensor]:
    n = joint[0].shape[-1] // 2
    cir = QumodeCircuit(n, joint, backend='bosonic')
    # The exact -i phase keeps anti-squeezed q out of the p readout.
    splitter = joint[1].new_tensor([[1, -1], [-1j, -1j]]) * math.sqrt(0.5)
    cir.any(splitter, wires=[data, a1])
    if samples is not None and (samples.shape != (2,) or samples.is_complex() or not torch.isfinite(samples).all()):
        raise ValueError('Expected two finite real Bell samples')
    cir()
    # Only the measured marginal needs one covariance per component for sampling.
    cir.state[1] = cir.state[1].expand(-1, joint[2].shape[1], -1, -1)
    likelihood = joint[0].new_ones(())
    for i, wire in enumerate((data, a1)):
        sample = cir.measure_homodyne(shots=1, wires=wire, phi=0.0) if samples is None else samples[i].to(joint[0])
        readings.append(sample)
        homodyne = Generaldyne(nmode=n, wires=wire)
        conditioned = homodyne(cir.state, samples=sample)
        likelihood *= _check_bell_density(cir.state, wire, homodyne.samples)
        cir.state = conditioned
    return cir.state, likelihood


def _decode_pair(raw: torch.Tensor, spacing: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # A broad distribution can produce a distant reading even at zero input mean.
    scale = raw.detach().abs().amax().item() * math.sqrt(2)
    eps = torch.finfo(raw.dtype).eps
    if scale * math.sqrt(eps) > spacing:
        if raw.dtype == torch.double or raw.device.type == 'mps' or scale * eps >= spacing / 2:
            raise ValueError('Bell peak parity cannot be resolved at this precision')
        raw = raw.double()
    values = raw * math.sqrt(2)
    peak, syndrome = _decode_grid(values, values.new_tensor(spacing), require_peak=True)
    idx = peak.long()
    return values, syndrome, idx, idx.remainder(2)


class KnillGKP(nn.Module):
    r"""Teleport a square GKP mode through a supplied Bell pair in one round.

    Prepare the joint Bosonic state and any input loss in the caller's circuit.
    The data mode and first Bell arm interfere on a balanced beam splitter and
    are measured in ``q`` and ``p`` to determine one joint Pauli correction for
    the second Bell arm. Unmeasured modes retain their relative wire order and
    correlations. Random readout supports up to ``2**24`` Gaussian terms.
    Large input displacements can require double precision. CUDA inputs also
    use double precision when TF32 matrix multiplication is enabled.

    Coarse truncation can yield unphysical conditional states. At the default
    physical spacing, the squared characteristic magnitudes along both axes
    and either diagonal must sum to at most one. Other spacings use individual
    bounds only. Signed grids with real centers are checked along q, p and
    both diagonals. When conditioning can amplify truncation, the check also
    probes the output covariance's principal axes and intermediate angles.
    It refines local minima and tests cumulative probability drops against
    1e-5 on the sampled intervals. These finite checks cannot certify positivity.
    Discarding failures and resampling biases the distribution of outcomes.

    Args:
        data_wire: Input data mode measured in ``q`` after interference.
        bell_wire: First Bell arm measured in ``p`` after interference.
        output_wire: Second Bell arm in the input joint state.
        spacing: Logical grid spacing. Defaults to :math:`\sqrt{\pi\hbar/2}/\kappa`.
        recovery: ``'frame'`` returns pending Pauli bits; ``'active'`` shifts the output arm.
        max_bytes: Optional bound on one expanded measurement input triple,
            excluding temporaries and autograd storage.
    """

    def __init__(
        self,
        data_wire: int,
        bell_wire: int,
        output_wire: int,
        *,
        spacing: float | None = None,
        recovery: str = 'frame',
        max_bytes: int | None = None,
    ) -> None:
        super().__init__()
        self.data_wire, self.bell_wire, self.output_wire = data_wire, bell_wire, output_wire
        self.recovery = recovery
        self._configuration()
        if spacing is not None and (isinstance(spacing, bool) or not isinstance(spacing, (int, float))):
            raise ValueError('spacing must be a real number')
        _validate_budget(max_bytes)
        self.max_bytes = max_bytes
        self._spacing = float(spacing) if spacing is not None else None
        _check_calibration(self.spacing, 1.0)
        self._covariance_units = WeakTensorKeyDictionary()

    def _configuration(self) -> tuple[int, int, int, str]:
        # Public settings can change between calls. Validate before consuming a sample.
        wires = self.data_wire, self.bell_wire, self.output_wire
        if any(type(w) is not int or w < 0 for w in wires) or len(set(wires)) != 3:
            raise ValueError('Knill wires must be three distinct nonnegative integers')
        recovery = self.recovery
        if not isinstance(recovery, str) or recovery not in ('frame', 'active'):
            raise ValueError("recovery must be 'frame' or 'active'")
        return (*wires, recovery)

    @property
    def spacing(self) -> float:
        """Return the explicit spacing or the current photonic default."""
        if any(not math.isfinite(x) or x <= 0 for x in (dqp.hbar, dqp.kappa)):
            raise ValueError('Photonic hbar and kappa must be finite and positive')
        if self._spacing is not None:
            return self._spacing
        return _default_spacing()

    def __getstate__(self) -> dict:
        state = super().__getstate__()
        state.pop('_covariance_units', None)
        return state

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        self._covariance_units = WeakTensorKeyDictionary()

    def forward(
        self, state: BosonicState | list[torch.Tensor], *, covariance_dtypes: tuple[torch.dtype, ...] | None = None
    ) -> tuple[BosonicState, KnillRecord]:
        """Sample and condition one joint state.

        Args:
            state: A ``BosonicState`` or ``[cov, mean, weight]`` in ``xxpp`` order
                with batch size one.
            covariance_dtypes: Source precision per input wire for covariance checks only.
                Unmodified QEC states retain this through products and conditioning.
                Tensor lists and covariances loaded via ``load_state_dict`` default to the
                current covariance dtype. Checks use at least float32 precision.
                After promotion, mode mixing or manual edits, pass the least precise
                contributing dtype (``torch.float32`` or ``torch.float64``) for each
                wire in the resulting order.

        Returns:
            The surviving ``BosonicState`` and ``KnillRecord`` (importable from
            ``deepquantum.photonic.qec.knill``).

        Raises:
            KnillMeasurementError: A numerical check failed after sampling began.
                ``raw_samples`` contains the unscaled Bell readings obtained so far.
        """
        return self._run(state, covariance_dtypes=covariance_dtypes)

    def _run(
        self,
        state: BosonicState | list[torch.Tensor],
        *,
        samples: torch.Tensor | None = None,
        covariance_dtypes: tuple[torch.dtype, ...] | None = None,
    ) -> tuple[BosonicState, KnillRecord]:
        data, a1, a2, recovery = self._configuration()
        units = (dqp.hbar, dqp.kappa)
        spacing = self.spacing
        if isinstance(state, BosonicState):
            input_cov = state.cov
        elif isinstance(state, list) and len(state) == 3 and all(isinstance(x, torch.Tensor) for x in state):
            input_cov, mean, weight = state
            if input_cov.ndim not in (2, 3, 4) or weight.ndim not in (1, 2):
                raise ValueError('Invalid Bosonic covariance or weight rank')
            dim = input_cov.shape[-1]
            valid_cov = input_cov.shape[-2] == dim and dim > 0 and dim % 2 == 0
            valid_m = (mean.ndim in (2, 3, 4) and mean.shape[-2:] == (dim, 1)) or (
                mean.ndim in (2, 3) and mean.shape[-2:] == (weight.shape[-1], dim)
            )
            if not (valid_cov and weight.shape[-1] > 0 and valid_m):
                raise ValueError('Invalid Bosonic [cov, mean, weight] shape')
            try:
                state = BosonicState(state)
            except (AssertionError, RuntimeError) as exc:
                raise ValueError('Invalid Bosonic input shape') from exc
        else:
            raise TypeError('Expected a BosonicState or [cov, mean, weight]')
        previous = self._covariance_units.get(input_cov, units)
        if not all(math.isclose(a, b, rel_tol=1e-14) for a, b in zip(previous, units, strict=True)):
            raise ValueError('Photonic units changed. Restore hbar and kappa before reusing this state')
        n = state.nmode
        if max(data, a1, a2) >= n:
            raise ValueError('Knill wire outside the input state')
        dtype = _state_dtype(state)
        source_dtypes = _covariance_dtypes(state, covariance_dtypes)
        nterms = state.weight.shape[1]
        if samples is None and nterms > 2**24:
            raise ValueError(f'Knill sampling received {nterms} terms, exceeding the native limit of {2**24}')
        _check_size(n, nterms, dtype, self.max_bytes, stage='measurement')
        # Bound both sums and differences before the beam splitter can lose low bits.
        mean = state.mean.detach().real[..., 0].unflatten(-1, (2, n))
        scale = 2 * torch.maximum(mean[..., data].abs().amax(), mean[..., a1].abs().amax()).item()
        if scale * math.sqrt(torch.finfo(torch.float64).eps) > spacing:
            raise ValueError('Common q displacement or other input shift exceeds the precision of the Bell readout')
        if dtype == torch.cfloat and (
            _uses_tf32(state.cov.device) or scale * math.sqrt(torch.finfo(torch.float32).eps) > spacing
        ):
            if state.cov.device.type == 'mps':
                raise ValueError('This Knill measurement requires a device with float64 support')
            dtype = torch.cdouble
            _check_size(n, nterms, dtype, self.max_bytes, stage='measurement')
        joint = _prepare_terms(state, dtype)
        # Signed GKP components must give a resolvable positive trace before sampling.
        total = joint[2].detach().sum()
        abs_sum = joint[2].detach().abs().sum()
        tol = _weight_roundoff(abs_sum)
        if not (torch.isfinite(total) & (total.real > tol) & (total.imag.abs() <= tol)):
            raise ValueError('Invalid Bell input trace or unresolved weight cancellation')
        step = joint[0].new_tensor(spacing)
        if not (torch.isfinite(step) & (step / 2 > 0)):
            raise ValueError('spacing and half-spacing must be representable in the state dtype')
        readings = []
        try:
            # Keep the covariance and the real part of the complex mean at matching precision.
            with torch.autocast(state.cov.device.type, enabled=False):
                (cov, mean, weight), likelihood = _condition_bell(joint, data, a1, readings, samples=samples)
            raw = torch.stack(readings)
            y, residual, peak, parity = _decode_pair(raw, spacing)

            keep = [w for w in range(n) if w not in (data, a1)]
            cov, mean = gaussian_marginal([cov, mean], keep)
            out = BosonicState([cov, mean, weight], cutoff=state.cutoff)
            variances = joint[0].detach().diagonal(dim1=-2, dim2=-1).unflatten(-1, (2, n)).amax(2)
            if variances.shape[1] > 1:
                # Scale the symmetry check by the components that survive conditioning.
                mass = weight.detach().abs()
                variances *= (mass / mass.sum())[..., None]
            input_scales = variances.sum((0, 1)).tolist()
            moments = [
                _check_moments(out, wire, source_dtypes[original], input_scales[original])
                for wire, original in enumerate(keep)
            ]
            new_wire = keep.index(a2)
            # Use absolute input mass to account for cancellation as well as rare readings.
            high_risk = likelihood < math.sqrt(_MAX_AMP_CUTOFF) * abs_sum
            _check_logical_output(out, new_wire, spacing, moments[new_wire], bool(high_risk))
            active = recovery == 'active'
            if active:
                displacement = parity.to(out.cov) * spacing
                shift = out.mean.new_zeros(2 * out.nmode, 1)
                axes = slice(new_wire, None, out.nmode)
                shift[axes, 0] = displacement
                mean = out.mean + shift
                # Only components with nonzero posterior weight contribute to recovery.
                applied = mean[..., axes, 0].real - out.mean[..., axes, 0].real
                accurate = torch.isclose(applied, displacement, rtol=math.sqrt(torch.finfo(out.cov.dtype).eps), atol=0)
                if not (accurate | (out.weight[..., None] == 0)).all():
                    raise ValueError('Active displacement cannot be represented at this precision')
                out.mean = mean
                delta = torch.zeros_like(parity)
            else:
                displacement = out.cov.new_zeros(2)
                delta = parity.clone()
        except (ValueError, RuntimeError, ArithmeticError, AssertionError) as exc:
            if not readings or isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
            # The native sampler can assert on a non-real probability after the first reading.
            raise KnillMeasurementError._from_readings(exc, readings) from exc

        _set_covariance_dtypes(out, tuple(source_dtypes[i] for i in keep))
        self._covariance_units[input_cov] = self._covariance_units[out.cov] = units
        return out, KnillRecord(
            raw_samples=raw,
            samples=y,
            spacing=spacing,
            syndrome=residual,
            peak_index=peak,
            parity=parity,
            recovery=recovery,
            feedback_applied=active,
            displacement=displacement,
            frame_delta=delta,
            output_wire=new_wire,
        )
