"""Bosonic input preparation and numerical checks for single-round GKP correction."""

import math
from fractions import Fraction
from itertools import chain

import torch
from torch.nn import functional
from torch.utils.weak import WeakTensorKeyDictionary

import deepquantum.photonic as dqp

from ..circuit import QumodeCircuit
from ..moments import gaussian_marginal
from ..state import BosonicState, GKPStateBosonic, QunaughtStateBosonic, _bosonic_dtype
from ..utils import _check_bosonic_size, _uses_tf32

_BLOCK_SIZE = 65_536
_PROBABILITY_TOL = 1e-5
_MAX_AMP_CUTOFF = 1e-5
_JointInput = QumodeCircuit | BosonicState | list[torch.Tensor]


def _check_wires(data: int, first: int, second: int) -> tuple[int, int, int]:
    """Validate mutable wire settings before preparing the input or sampling."""
    wires = data, first, second
    if any(not isinstance(w, int) or isinstance(w, bool) or w < 0 for w in wires) or len(set(wires)) != 3:
        raise ValueError('GKP wires must be three distinct nonnegative integers')
    return wires


def _joint_input(
    state: _JointInput,
    last_wire: int,
    max_bytes: int | None,
    units_seen: WeakTensorKeyDictionary,
    *,
    sampling: bool = True,
    protect_tf32: bool = False,
) -> tuple[BosonicState, torch.Tensor, torch.dtype, torch.dtype]:
    """Return the prepared state, original covariance, working dtype and supplied covariance precision."""
    if isinstance(state, QumodeCircuit):
        if state.backend != 'bosonic' or state._with_delay or state._uses_submodes:
            raise NotImplementedError('Single-round GKP correction requires a spatial Bosonic circuit without delays')
        if last_wire >= state.nmode:
            raise ValueError('GKP wire outside the input circuit')
        input_cov = state.init_state.cov
    elif isinstance(state, BosonicState):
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
        raise TypeError('Expected a Bosonic circuit, BosonicState or [cov, mean, weight]')
    units = (dqp.hbar, dqp.kappa)
    previous = units_seen.get(input_cov, units)
    if not all(math.isclose(a, b, rel_tol=1e-14) for a, b in zip(previous, units, strict=True)):
        raise ValueError('Photonic units changed. Restore hbar and kappa before reusing this state')
    promoted_fp32 = False
    if isinstance(state, QumodeCircuit):
        sources = [s for s in state.sources.values() if isinstance(s, BosonicState)]
        for source in sources:
            if isinstance(source, (GKPStateBosonic, QunaughtStateBosonic)):
                _check_grid_source(source, _MAX_AMP_CUTOFF)
        device = input_cov.device
        tf32 = protect_tf32 and _uses_tf32(device)
        controls = chain(state.operators.parameters(), state.operators.buffers())
        double_gate = (tf32 or max_bytes is not None) and any(
            x.dtype in (torch.double, torch.cdouble) for x in controls
        )
        inputs = [state.init_state, *sources]
        _check_product(inputs, max_bytes, sampling=sampling, promote=tf32 or double_gate)
        # Preserve known FP32 precision only when QEC itself promotes the entire preparation.
        promoted_fp32 = tf32 and not double_gate and all(s.cov.dtype == torch.float32 for s in inputs)
        # Always run the declared preparation. Correction gates only ever run on separate circuits.
        with torch.autocast(device.type, enabled=False):
            prepared = state._prepare_double() if tf32 else state()
            state = BosonicState(prepared, cutoff=state.cutoff)
    if last_wire >= state.nmode:
        raise ValueError('GKP wire outside the input state')
    dtype = _check_product([state], max_bytes, sampling=sampling, promote=protect_tf32 and _uses_tf32(state.cov.device))
    return state, input_cov, dtype, torch.float32 if promoted_fp32 else state.cov.dtype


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
    _check_bosonic_size(states[0].nmode, nterms, dtype, max_bytes, sampling=sampling)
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
def _check_density(state: list[torch.Tensor], axis: int, sample: torch.Tensor) -> torch.Tensor:
    """Check the signed density before normalization can hide a negative or unresolved sum."""
    cov, mean, weight = state
    variance = cov[..., axis, axis]
    delta = sample - mean[..., axis, 0]
    weight = weight * torch.exp(-0.5 * (delta.square() / variance + variance.log()))
    total = weight.sum()
    tol = _weight_roundoff(weight.abs().sum())
    if not (torch.isfinite(total) & (total.real > tol) & (total.imag.abs() <= tol)):
        raise ValueError('Invalid or unresolved conditional density. Reduce amp_cutoff or increase precision')
    return total.real * variance.amin().sqrt()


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


def _shared_component(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Collapse identical local rows, ignoring components excluded by the reading."""
    if len(values) == 1 or torch.equal(values, values[:1].expand_as(values)):
        return values[:1]
    if (weights == 0).any():
        ref = values[weights.abs().argmax()]
        if ((values == ref).flatten(1).all(1) | (weights == 0)).all():
            return ref.unsqueeze(0)
    return values


def _bell_determinant(
    cov: torch.Tensor, axes: list[int], weights: torch.Tensor, spread: torch.Tensor
) -> Fraction | None:
    """Check the two homodyne updates jointly, without rounding the second denominator."""
    idx = torch.tensor(axes, device=cov.device)
    ref = cov[0] if len(cov) == 1 else cov[weights.abs().argmax()]
    block = ref[idx[:, None], idx]
    if len(cov) > 1:
        # Only the measured pair and this output must share their covariance.
        for v, w in zip(cov.split(_BLOCK_SIZE), weights.split(_BLOCK_SIZE), strict=True):
            different = (v[:, idx[:, None], idx] != block).any((-2, -1))
            if (different & (w != 0)).any():
                return None
    # Rows are q_D, q_A, p_D, p_A, q_out, p_out. The two factors of
    # 1/sqrt(2) cancel in the Schur complement of the Bell observations.
    x, y, z, t, q, p = [list(map(Fraction, row)) for row in block.tolist()]
    a = x[0] - x[1] - y[0] + y[1]
    b = x[2] + x[3] - y[2] - y[3]
    d = z[2] + z[3] + t[2] + t[3]
    det = a * d - b * b
    if a <= 0 or det <= 0:
        raise ValueError('Expected a positive definite Bell measurement covariance')

    def correction(u: list[Fraction], v: list[Fraction]) -> Fraction:
        uq, up = u[0] - u[1], u[2] + u[3]
        vq, vp = v[0] - v[1], v[2] + v[3]
        return ((d * uq - b * up) * vq + (a * up - b * uq) * vp) / det

    qq, qp, _, pp = map(Fraction, spread.real.flatten().tolist())
    qq += q[4] - correction(q, q)
    pp += p[5] - correction(p, p)
    qp += (q[5] + p[4]) / 2 - correction(q, p)
    return qq * pp - qp * qp


@torch.no_grad()
def _check_moments(
    state: BosonicState,
    wire: int,
    input_cov: torch.Tensor | None = None,
    axes: list[int] | None = None,
    input_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and return the real mean and covariance of a single mode."""
    cov, mean = gaussian_marginal([state.cov[0], state.mean[0]], [wire])
    weights = state.weight[0]
    cov = _shared_component(cov, weights)
    mean = mean[..., 0]
    center, base, spread = _mixture_moments(cov, mean, weights)
    moment = base + spread
    (qq, qp), (pq, pp) = moment.real.tolist()
    vacuum = float(dqp.hbar / (4 * dqp.kappa**2))
    eps = work_eps = torch.finfo(cov.dtype).eps
    reference = None
    input_scale = eq = ep = 0.0
    if input_cov is not None and axes is not None:
        input_variances = _shared_component(input_cov.diagonal(dim1=-2, dim2=-1)[:, axes[-2:]], weights)
        if len(input_variances) > 1:
            mass = weights.abs()
            input_scale = float((input_variances.amax(-1).to(cov.dtype) * (mass / mass.sum())).sum())
        else:
            q0, p0 = input_variances[0].tolist()
            input_scale = max(q0, p0)
            # A positive mixture of real displacements shares the same
            # conditional Gaussian base, independently of the mean spread.
            if len(cov) == 1 and (
                (not spread.any() and len(_shared_component(mean, weights)) == 1)
                or (not weights.imag.any() and (weights.real >= 0).all() and not mean.imag.any())
            ):
                gamma = 2 * eps / (1 - 2 * eps)  # gamma_4 for the two scalar updates
                eq = gamma * (max(0.0, q0 - float(base[0, 0].real)) / vacuum)
                ep = gamma * (max(0.0, p0 - float(base[1, 1].real)) / vacuum)
                if input_dtype == torch.float32:
                    eps = torch.finfo(torch.float32).eps
                if eq or ep:
                    reference = _bell_determinant(input_cov, axes, weights, spread)
    weight_tol = 64 * torch.finfo(weights.dtype).eps * weights.abs().sum() / weights.sum().abs()
    real_mean = center.imag.abs().amax() <= weight_tol * math.sqrt(vacuum)
    real_cov = moment.imag.abs().amax() <= weight_tol * vacuum
    if not (real_mean & real_cov):
        raise ValueError('Expected real single-mode moments')
    # Conditional updates can cancel large off-diagonal terms.
    cross_scale = max(vacuum, math.sqrt(abs(qq)) * math.sqrt(abs(pp)))
    symmetry_tol = min(math.sqrt(eps) * cross_scale, 64 * eps * max(input_scale, cross_scale))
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
    q, p, c = qq / vacuum, pp / vacuum, float(cross) / vacuum
    scale = q * p + c * c
    # Each homodyne subtracts a rank-one covariance. Cauchy-Schwarz bounds
    # the sum of absolute cross terms by the geometric mean of the variance drops.
    ec = math.sqrt(eq) * math.sqrt(ep)
    extra = abs(p) * eq + abs(q) * ep + 2 * abs(c) * ec + eq * ep + ec * ec
    tol = min(math.sqrt(eps), 64 * eps * (1 + scale) + extra)
    limit = Fraction(vacuum) ** 2
    if reference is not None:
        disagreement = abs(det - reference) / max(limit, abs(reference))
        if disagreement > math.sqrt(work_eps) or det / limit < 1 - math.sqrt(eps):
            raise ValueError('Cannot reliably resolve the conditional covariance at the current precision')
        det = reference
    if qq <= 0 or pp <= 0 or det / limit < 1 - tol:
        raise ValueError(
            'Invalid or numerically unresolved single-mode covariance. Reduce amp_cutoff or prepare at higher precision'
        )
    return center.real, moment.real


@torch.no_grad()
def _check_conditional_moments(
    state: BosonicState, input_cov: torch.Tensor, keep: list[int], data: int, arm: int, input_dtype: torch.dtype
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Match each surviving mode to its q and p variances before the Bell measurement."""
    n = input_cov.shape[-1] // 2
    moments = []
    for wire, original in enumerate(keep):
        axes = [data, arm, data + n, arm + n, original, original + n]
        moments.append(_check_moments(state, wire, input_cov[0], axes, input_dtype))
    return moments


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
