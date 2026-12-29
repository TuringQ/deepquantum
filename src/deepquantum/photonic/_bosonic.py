"""Opt-in checks for single-batch Bosonic products and conditional states."""

import math
import sys
from fractions import Fraction

import torch
from torch.nn import functional

import deepquantum.photonic as dqp

from .moments import gaussian_marginal
from .state import BosonicState, GKPStateBosonic, QunaughtStateBosonic, _bosonic_dtype

_BLOCK_SIZE = 65_536
_PROBABILITY_TOL = 1e-5


def _uses_tf32(device: torch.device) -> bool:
    """Autocast and CUDA's float32 matmul precision are independent."""
    if device.type != 'cuda':
        return False
    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, 'fp32_precision'):
        return matmul.fp32_precision == 'tf32'
    return matmul.allow_tf32


def _validate_budget(max_bytes: int | None) -> None:
    if max_bytes is not None and (type(max_bytes) is not int or max_bytes <= 0):
        raise ValueError('max_bytes must be a positive integer or None')


def _check_size(nmode: int, nterms: int, dtype: torch.dtype, max_bytes: int | None, *, sampling: bool = True) -> None:
    """Bound one expanded [real cov, complex mean, complex weight] triple before allocation."""
    if sampling and nterms > 2**24:
        raise ValueError(f'Bosonic sampling received {nterms} terms, exceeding the native limit of {2**24}')
    _validate_budget(max_bytes)
    dim = 2 * nmode
    size = nterms * (dim**2 + 2 * dim + 2) * (torch.finfo(dtype).bits // 8)
    limit = sys.maxsize if max_bytes is None else min(max_bytes, sys.maxsize)
    if size > limit:
        raise MemoryError(f'Bosonic measurement requires {size} bytes for expanded tensors, limit is {limit} bytes')


def _check_product(states: list[BosonicState], max_bytes: int | None, *, sampling: bool, promote: bool) -> torch.dtype:
    """Count the initial joint state and each registered local replacement before expansion."""
    for state in states:
        cov, mean, weight = state.cov, state.mean, state.weight
        if cov.ndim != 4 or mean.ndim != 4 or weight.ndim != 2 or not weight.shape[1]:
            raise ValueError('Expected nonempty Bosonic cov, mean and weight tensors')
        if any(x.shape[0] != 1 for x in (cov, mean, weight)):
            raise ValueError('Expected a single Bosonic state (batch size one)')
        dim = 2 * state.nmode
        if not dim or cov.shape[-2:] != (dim, dim) or mean.shape[-2:] != (dim, 1):
            raise ValueError('Invalid xxpp shape for Bosonic covariance or mean')
        if any(x.shape[1] not in (1, weight.shape[1]) for x in (cov, mean)):
            raise ValueError('Bosonic component counts must match the weights or be shared')
        if any(x.device != states[0].cov.device for x in (cov, mean, weight)):
            raise ValueError('All Bosonic inputs must be on the same device')
        if cov.is_complex() or any(x.dtype == torch.bool or x.is_quantized for x in (cov, mean, weight)):
            raise ValueError('Expected a real covariance and numeric mean and weight')
    dtype = torch.promote_types(_bosonic_dtype(states), torch.cdouble if promote else torch.cfloat)
    nterms = math.prod(s.weight.shape[1] for s in states)
    _check_size(states[0].nmode, nterms, dtype, max_bytes, sampling=sampling)
    return dtype


def _prepare_terms(state: BosonicState, dtype: torch.dtype) -> list[torch.Tensor]:
    mean = state.mean.to(dtype)
    cov = state.cov.to(mean.real.dtype)
    weight = state.weight.to(dtype)
    if not (torch.isfinite(cov).all() & torch.isfinite(mean).all() & torch.isfinite(weight).all()):
        raise ValueError('Bosonic inputs must be finite')
    return [cov, mean, weight]


def _weight_roundoff(abs_sum: torch.Tensor) -> torch.Tensor:
    return 32 * torch.finfo(abs_sum.dtype).eps * abs_sum


@torch.no_grad()
def _check_grid_source(state: GKPStateBosonic | QunaughtStateBosonic, max_cutoff: float) -> None:
    """Check the declared truncation and loss of significance in signed grid normalization."""
    threshold = state.amp_cutoff
    if (threshold == 0) | (state.epsilon == 0):
        raise ValueError('Unknown grid epsilon or amp_cutoff. Prepare the grid sources again before correction')
    if not 0 < threshold <= max_cutoff:
        raise ValueError(f'Expected 0 < amp_cutoff <= {max_cutoff:g} for grid inputs')
    if not (state.cov[..., 0, 0] > 0).all():
        raise ValueError('Grid peak variance must be positive')
    if isinstance(state, GKPStateBosonic):
        epsilon = state.epsilon
        weights = state.weight[0]
        # The central coefficient is one before normalization and filtering preserves inversion symmetry.
        norm = weights[len(weights) // 2].real.reciprocal()
        limit = math.sqrt(max_cutoff)
        if not (torch.isfinite(norm) & (norm > 0)):
            raise ValueError('Invalid GKP grid normalization. Reduce amp_cutoff')
        if not _weight_roundoff(weights.abs().sum()) <= limit:
            raise ValueError('Unresolved GKP grid normalization. Increase precision before preparation')
        # Integrate the number of sites with Gaussian envelope >= u from 0 to threshold.
        # Unit cells fit in a disk of radius sqrt(-log(u)/a) + sqrt(1/2). Jensen bounds
        # its mean area. Each retained site contributes the full threshold to this bound.
        a = math.pi / 4 * epsilon.tanh()
        area = math.pi * (((1 - threshold.log()) / a).sqrt() + math.sqrt(0.5)).square()
        if not ((area - len(weights)) * threshold).to(norm) <= limit * norm:
            raise ValueError('Unresolved GKP grid normalization. Reduce amp_cutoff')
    _check_moments(state, 0)


def _centered_covariance(weights: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    # Weight first so a distant zero-weight component cannot overflow on squaring.
    weighted = weights[:, None] * delta
    qq = (weighted[:, 0] * delta[:, 0]).sum()
    pp = (weighted[:, 1] * delta[:, 1]).sum()
    qp = (weighted[:, 0] * delta[:, 1]).sum()
    return torch.stack([qq, qp, qp, pp]).reshape(2, 2)


def _mixture_moments(
    cov: torch.Tensor, mean: torch.Tensor, weights: torch.Tensor, shear: tuple[int, float] | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce signed components in bounded blocks, anchored near a dominant component."""
    dtype = torch.cdouble if cov.device.type != 'mps' else torch.cfloat
    ref = weights.abs().argmax()
    mean = mean.expand(len(weights), -1)
    origin = mean[ref].real
    blocks = [slice(i, i + _BLOCK_SIZE) for i in range(0, len(weights), _BLOCK_SIZE)]
    total = weights.sum(dtype=dtype)

    def shifted(b: slice) -> torch.Tensor:
        delta = mean[b].to(dtype) - origin
        if shear is not None:
            axis, slope = shear
            # A split product preserves transverse noise for large, collinear displacements.
            high = round(slope * 2**24) / 2**24
            delta[:, 1 - axis] -= high * delta[:, axis]
            delta[:, 1 - axis] -= (slope - high) * delta[:, axis]
        return delta

    center = sum((weights[b, None] * shifted(b)).sum(0) for b in blocks) / total
    spread = sum(_centered_covariance(weights[b], shifted(b).sub_(center)) for b in blocks) / total
    # Never include a shared covariance in a cancelling signed sum.
    base = cov[0 if len(cov) == 1 else ref].to(center.real.dtype)
    if len(cov) > 1:
        base = base + sum((weights[b, None, None] * (cov[b] - base)).sum(0) for b in blocks) / total
    return origin + center, base, spread


def _sheared_determinant(base: torch.Tensor, spread: torch.Tensor, axis: int, slope: float) -> Fraction:
    """Apply the same unit-determinant shear to the component covariance exactly."""
    xx, xy, yx, yy = map(Fraction, base.real.flatten().tolist())
    u, v, _, w = map(Fraction, spread.real.flatten().tolist())
    if axis:
        xx, yy, u, w = yy, xx, w, u
    s = Fraction(slope)
    cross = (xy + yx) / 2
    transverse = yy - s * (2 * cross - s * xx)
    return (xx + u) * (transverse + w) - (cross - s * xx + v) ** 2


@torch.no_grad()
def _check_moments(
    state: BosonicState,
    wire: int,
    input_scale: float = 0.0,
    *,
    promoted: bool = False,
    roundoff: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and return the real mean and covariance of a single mode."""
    cov, mean = gaussian_marginal([state.cov[0], state.mean[0]], [wire])
    if len(cov) > 1 and torch.equal(cov, cov[:1].expand_as(cov)):
        cov = cov[:1]
    mean = mean[..., 0]
    weights = state.weight[0]
    center, base, spread = _mixture_moments(cov, mean, weights)
    moment = base + spread
    (qq, qp), (pq, pp) = moment.real.tolist()
    vacuum = float(dqp.hbar / (4 * dqp.kappa**2))
    eps = torch.finfo(cov.dtype).eps
    if promoted or roundoff:
        # Preserve FP32 allowances only for a single Gaussian, never a signed mixture.
        if len(cov) != 1 or spread.any():
            roundoff = 0.0
        elif promoted:
            eps = torch.finfo(torch.float32).eps
    weight_tol = 64 * torch.finfo(weights.dtype).eps * weights.abs().sum() / weights.sum().abs()
    real_mean = center.imag.abs().amax() <= weight_tol * math.sqrt(vacuum)
    real_cov = moment.imag.abs().amax() <= weight_tol * vacuum
    if not (real_mean & real_cov):
        raise ValueError('Expected real single-mode moments')
    # Conditional updates can cancel large off-diagonal terms.
    cross_scale = max(vacuum, math.sqrt(abs(qq)) * math.sqrt(abs(pp)))
    symmetry_tol = min(math.sqrt(eps) * cross_scale, 64 * eps * max(input_scale, cross_scale))
    symmetry_tol = max(symmetry_tol, roundoff * vacuum)
    if not all(map(math.isfinite, (qq, pp, qp, pq))) or abs(qp - pq) > symmetry_tol:
        raise ValueError('Expected a finite symmetric single-mode covariance')
    # Symmetrize and compare exactly, since even float64 products can round to the same value.
    cross = (Fraction(qp) + Fraction(pq)) / 2
    det = Fraction(qq) * Fraction(pp) - cross**2
    if (
        len(weights) > 1
        and cov.device.type != 'mps'
        and min(qq, pp) > 0
        and math.isclose(qq * pp, qp * pq, rel_tol=64 * torch.finfo(torch.double).eps)
    ):
        # Resolve the transverse variance before large, nearly parallel products cancel.
        shear = (int(pp > qq), float(cross) / max(qq, pp))
        _, base, spread = _mixture_moments(cov, mean, weights, shear=shear)
        det = _sheared_determinant(base, spread, *shear)
    normalized_cross = float(cross) / vacuum
    scale = (qq / vacuum) * (pp / vacuum) + normalized_cross * normalized_cross
    tol = min(math.sqrt(eps), 64 * eps * (1 + scale))
    tol = max(tol, roundoff)
    if qq <= 0 or pp <= 0 or det / Fraction(vacuum) ** 2 < 1 - tol:
        raise ValueError('Unphysical single-mode covariance. Reduce amp_cutoff or increase precision')
    return center.real, moment.real


def _input_roundoff(source: torch.Tensor, prepared: torch.Tensor, gates: torch.nn.Sequential | None) -> list[float]:
    """Estimate promotion error independently for each prepared mode."""
    dim = prepared.shape[-1]
    cov = prepared[0]
    if len(cov) > 1 and not torch.equal(cov, cov[:1].expand_as(cov)):
        return [0.0] * (dim // 2)
    vacuum = dqp.hbar / (4 * dqp.kappa**2)
    u = torch.finfo(torch.float32).eps

    def local(matrix: torch.Tensor):
        matrix = matrix.double()
        q, p = matrix.diagonal().chunk(2)
        cross = matrix.diagonal(dim // 2)
        exact = (matrix == matrix.float()).reshape(2, -1, dim).all((0, 2))
        limit = u * torch.minimum((q + p).square(), 64 * (vacuum**2 + q * p + cross.square())) / vacuum**2
        return q + p, (q * p - cross.square()) / vacuum**2, exact, limit

    raw = cov[0]
    trace, _, exact, limit = local(raw)
    # Phase shifts preserve the sum of two FP32 variances. Near the uncertainty
    # limit both variances are at least vacuum**2 / trace, up to rounding.
    lower = (0.5 * vacuum**2 / trace).float()
    step = lower.nextafter(torch.full_like(lower, math.inf)) - lower
    eps = torch.finfo(trace.dtype).eps
    tol = 64 * eps * trace
    compatible = (step > 2 * tol) & ((trace - (trace / step).round() * step).abs() <= tol)
    # A rotation cannot explain a new asymmetry. For inferred FP32 rounding,
    # use the unit roundoff (half an ulp) and keep the determinant bound capped.
    skew = raw.diagonal(dim // 2) - raw.diagonal(-dim // 2)
    bound = (0.5 * u * (trace / vacuum).square()).clamp_max(math.sqrt(0.5 * u))
    rotated = torch.where(compatible & (trace > 2 * vacuum) & (skew.abs() <= tol), bound, 0.0)
    errors = torch.where(exact, limit, rotated)
    if gates and source.numel() == dim**2:
        # A squeeze can change the trace but preserve an existing determinant
        # deficit. Only multi-mode gates can carry that deficit to another wire.
        trace, det, exact, limit = local(source.reshape(dim, dim))
        deficit = 1 - det + 64 * eps * (trace / vacuum).square()
        inherited = torch.where(exact & (det < 1) & (deficit <= limit), deficit, 0.0)
        for gate in gates:
            if len(gate.wires) > 1:
                inherited[gate.wires] = inherited[gate.wires].amax()
        errors = torch.maximum(errors, inherited)
    return errors.clamp(0, math.sqrt(u)).tolist()


@torch.no_grad()
def _check_conditional_moments(
    state: BosonicState,
    input_cov: torch.Tensor,
    keep: list[int],
    source: torch.Tensor,
    gates: torch.nn.Sequential | None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Scale each surviving mode's symmetry check by its input variances and posterior mass."""
    variances = input_cov.diagonal(dim1=-2, dim2=-1).unflatten(-1, (2, -1)).amax(2)
    if variances.shape[1] > 1:
        mass = state.weight.abs()
        variances *= (mass / mass.sum())[..., None]
    scales = variances.sum((0, 1)).tolist()
    promoted = state.cov.dtype == torch.double and source.dtype == torch.float32
    errors = _input_roundoff(source, input_cov, gates) if state.cov.dtype == torch.double else [0.0] * len(scales)
    return [
        _check_moments(state, wire, scales[original], promoted=promoted, roundoff=errors[original])
        for wire, original in enumerate(keep)
    ]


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
    cdf = functional.pad((mass - _weight_roundoff(scale)).cumsum(0), (1, 0))
    if not (cdf.cummax(0).values - cdf).amax() <= _PROBABILITY_TOL:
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
    negative = weight < -_PROBABILITY_TOL / len(weight)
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
    bins = 2 * int(((hi - lo) / step).ceil().clamp(2, 256))
    edges = torch.linspace(0, 1, bins + 1, dtype=dtype, device=mean.device) * (hi - lo) + lo
    if bins == 512:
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
    minima &= (curvature > 4 * density[1:-1]) & (curvature * widths[1:-1] > _PROBABILITY_TOL)
    idx = minima.nonzero().flatten()
    if len(idx):
        mid = (edges[1:] + edges[:-1]) / 2
        grid = torch.linspace(0, 1, 65, dtype=dtype, device=mean.device)
        fine = torch.lerp(mid[idx, None], mid[idx + 2, None], grid)
        _interval_mass(fine.flatten().sort().values, mean, sigma, weight)


@torch.no_grad()
def _check_marginals(
    cov: torch.Tensor,
    mean: torch.Tensor,
    weight: torch.Tensor,
    moments: tuple[torch.Tensor, torch.Tensor],
    high_risk: bool,
) -> None:
    """Probe a signed single-mode mixture for negative quadrature probabilities."""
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
