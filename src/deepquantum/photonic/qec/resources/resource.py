"""Prepare finite-energy square GKP sources."""

import math
from fractions import Fraction

import torch

import deepquantum.photonic as dqp

from ...moments import gaussian_marginal
from ...state import BosonicState, GKPState
from ..states._grid import _Scalar, _label_angles, _options, _qunaught, _resolve_epsilon, _scalar
from .product import _check_size

_MAX_AMP_CUTOFF = 1e-5
_DEFAULT_AMP_CUTOFF = _MAX_AMP_CUTOFF
_BLOCK_SIZE = 65_536


def _weight_roundoff(abs_sum: torch.Tensor) -> torch.Tensor:
    return 32 * torch.finfo(abs_sum.dtype).eps * abs_sum


@torch.no_grad()
def _check_grid_normalization(state: BosonicState, epsilon: torch.Tensor, threshold: torch.Tensor) -> None:
    """Estimate the truncation and roundoff amplified by a signed logical grid's normalization."""
    weights = state.weight[0]
    # The central coefficient is one before normalization and filtering preserves inversion symmetry.
    norm = weights[len(weights) // 2].real.reciprocal()
    limit = math.sqrt(_MAX_AMP_CUTOFF)
    if not (torch.isfinite(norm) & (norm > 0)):
        raise ValueError('Invalid GKP grid normalization. Reduce amp_cutoff')
    if not _weight_roundoff(weights.abs().sum()) <= limit:
        raise ValueError('Unresolved GKP grid normalization. Increase precision before preparation')
    # Integrate the number of sites with Gaussian envelope >= u from 0 to threshold.
    # Unit cells fit in a disk of radius sqrt(-log(u)/a) + sqrt(1/2). Jensen bounds
    # its mean area. Each retained site contributes the full threshold to this bound.
    a = math.pi / 4 * epsilon.tanh()
    area = math.pi * (((1 - threshold.log()) / a).sqrt() + math.sqrt(0.5)).square()
    if not (area - len(weights)) * threshold <= limit * norm:
        raise ValueError('Unresolved GKP grid normalization. Reduce amp_cutoff')


def _centered_covariance(weights: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    # Weight first so a distant zero-weight component cannot overflow on squaring.
    weighted = weights[:, None] * delta
    qq = (weighted[:, 0] * delta[:, 0]).sum()
    pp = (weighted[:, 1] * delta[:, 1]).sum()
    qp = (weighted[:, 0] * delta[:, 1]).sum()
    return torch.stack([qq, qp, qp, pp]).reshape(2, 2)


def _mixture_moments(
    cov: torch.Tensor,
    mean: torch.Tensor,
    weights: torch.Tensor,
    reference: int | torch.Tensor,
    *,
    precise: bool = False,
    shear: tuple[int, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Separate the weighted component covariance from the spread of their means."""
    origin = mean[reference].real
    if precise:
        mean = mean.expand(len(weights), -1)
        blocks = [slice(i, i + _BLOCK_SIZE) for i in range(0, len(weights), _BLOCK_SIZE)]
        total = sum(weights[b].sum(dtype=torch.cdouble) for b in blocks)
    else:
        # The ordinary path receives normalized weights and reuses a single buffer.
        blocks = [slice(None)]
        total = 1
        offsets = mean - origin

    def shifted(b: slice) -> torch.Tensor:
        if not precise:
            return offsets
        delta = mean[b].cdouble() - origin
        if shear is not None:
            axis, slope = shear
            # Split the slope so a rounded product cannot mimic transverse noise
            # when subtracting large, collinear FP32 displacements in FP64.
            high = round(slope * 2**24) / 2**24
            delta[:, 1 - axis] -= high * delta[:, axis]
            delta[:, 1 - axis] -= (slope - high) * delta[:, axis]
        return delta

    center = sum((weights[b, None] * shifted(b)).sum(0) for b in blocks) / total
    spread = sum(_centered_covariance(weights[b], shifted(b).sub_(center)) for b in blocks) / total
    # Keep a shared covariance out of any cancelling signed sum. Anchor the
    # precise reduction so repeating that covariance gives the same result.
    if len(cov) == 1:
        base = cov[0]
    elif precise:
        ref = cov[reference].double()
        base = ref + sum((weights[b, None, None] * (cov[b] - ref)).sum(0) for b in blocks) / total
    else:
        base = (weights[:, None, None] * cov).sum(0)
    if base.device.type != 'mps':
        base = base.to(torch.cdouble)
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
    state: BosonicState, wire: int, source_dtype: torch.dtype | None = None, input_scale: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and return the real mean and covariance of a single mode."""
    cov, mean = gaussian_marginal([state.cov[0], state.mean[0]], [wire])
    if len(cov) > 1 and torch.equal(cov, cov[:1].expand_as(cov)):
        cov = cov[:1]
    mean = mean[..., 0]
    weights = state.weight[0] / state.weight[0].sum()
    magnitudes = weights.abs()
    # Center near a dominant component so a distant zero-weight term cannot set the scale.
    reference = 0 if len(mean) == 1 else magnitudes.argmax()
    center, base, spread = _mixture_moments(cov, mean, weights, reference)
    moment = base + spread
    (qq, qp), (pq, pp) = moment.real.tolist()
    # Correlated entries can lose the determinant near zero or the uncertainty bound.
    vacuum = float(dqp.hbar / (4 * dqp.kappa**2))
    product = abs(qp * pq)
    can_refine = len(weights) > 1 and base.device.type != 'mps'
    if (
        can_refine
        and mean.dtype == torch.cfloat
        and product > vacuum**2
        and abs(qq * pp - qp * pq) <= vacuum**2 + 64 * torch.finfo(mean.dtype).eps * product
    ):
        center, base, spread = _mixture_moments(cov, mean, state.weight[0], reference, precise=True)
        moment = base + spread
        (qq, qp), (pq, pp) = moment.real.tolist()
    # Promoting the measurement cannot undo rounding in the input covariance.
    eps = max(torch.finfo(source_dtype or cov.dtype).eps, torch.finfo(cov.dtype).eps)
    roundoff = 64 * torch.finfo(weights.dtype).eps * magnitudes.sum()
    real_mean = center.imag.abs().amax() <= roundoff * math.sqrt(vacuum)
    real_cov = moment.imag.abs().amax() <= roundoff * vacuum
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
    if can_refine and min(qq, pp) > 0 and math.isclose(qq * pp, qp * pq, rel_tol=64 * torch.finfo(torch.double).eps):
        # Resolve the transverse variance before large, nearly parallel products cancel.
        shear = (int(pp > qq), float(cross) / max(qq, pp))
        _, base, spread = _mixture_moments(cov, mean, state.weight[0], reference, precise=True, shear=shear)
        det = _sheared_determinant(base, spread, *shear)
    normalized_cross = float(cross) / vacuum
    scale = (qq / vacuum) * (pp / vacuum) + normalized_cross * normalized_cross
    tol = min(math.sqrt(eps), 64 * eps * (1 + scale))
    if qq <= 0 or pp <= 0 or det / Fraction(vacuum) ** 2 < 1 - tol:
        raise ValueError('Unphysical single-mode covariance. Reduce amp_cutoff or increase precision')
    return center.real, moment.real


def _check_grid_size(epsilon: torch.Tensor, threshold: torch.Tensor, qunaught: bool, max_bytes: int | None) -> int:
    if qunaught:
        extent = (-threshold.log() / (math.pi / 2 * epsilon.detach().tanh())).sqrt().ceil()
    else:
        decay = (-2 * epsilon.detach()).exp()
        extent = (-4 / math.pi * threshold.log() * (1 + decay) / (1 - decay)).sqrt().ceil()
    if not torch.isfinite(extent):
        raise MemoryError('GKP grid exceeds the addressable range for this epsilon and amp_cutoff')
    radius = int(extent.item())
    _check_size(1, (2 * radius + 1) ** 2, epsilon.dtype, max_bytes, stage='GKP grid')
    return radius


def prepare_gkp(
    label: str | tuple[_Scalar, _Scalar],
    *,
    epsilon: _Scalar | None = None,
    squeezing_db: _Scalar | None = None,
    amp_cutoff: _Scalar = _DEFAULT_AMP_CUTOFF,
    cutoff: int | None = None,
    max_bytes: int | None = None,
) -> BosonicState:
    r"""Prepare a finite-energy square GKP state in the current photonic units.

    Logical states use the native ``GKPState`` with fixed damping. Grid parameters
    use the current PyTorch default floating-point dtype. Coarser truncation
    can disrupt cancellation between signed Wigner terms and produce negative
    quadrature probabilities, which conditioning can amplify. Logical grids
    are rejected if either estimated truncation or roundoff after normalization
    exceeds the square root of the maximum cutoff. The truncation estimate
    conservatively bounds omitted weights using the requested cutoff.

    Args:
        label: ``'0'``, ``'1'``, ``'+'``, ``'-'``, ``'+i'``, ``'-i'``, ``'qunaught'`` or
            Bloch angles :math:`(\theta, \phi)` with logical-one phase :math:`e^{-i\phi}`.
        epsilon: Positive damping parameter.
        squeezing_db: Peak squeezing in dB, where :math:`\tanh\epsilon=10^{-S_{\rm dB}/10}`.
        amp_cutoff: Unnormalized Wigner weight cutoff in ``(0, 1e-5]``. Defaults to
            ``1e-5``. Use smaller values to check convergence.
        cutoff: Optional Fock readout truncation.
        max_bytes: Optional bound for the expanded Bosonic tensors on the candidate grid.

    Returns:
        A single-mode ``BosonicState``.
    """
    if cutoff is not None and (type(cutoff) is not int or cutoff <= 0):
        raise ValueError('cutoff must be a positive integer or None')
    if any(not math.isfinite(x) or x <= 0 for x in (dqp.hbar, dqp.kappa)):
        raise ValueError('Photonic hbar and kappa must be finite and positive')
    angles = _label_angles(label)
    options = _options(epsilon, squeezing_db, amp_cutoff, *(angles or ()))
    if angles is not None:
        angles = _scalar(angles[0], 'theta angle', options), _scalar(angles[1], 'phi angle', options)
    eps = _resolve_epsilon(epsilon, squeezing_db, options)
    threshold = _scalar(amp_cutoff, 'amp_cutoff', options).detach()
    if not 0 < threshold <= _MAX_AMP_CUTOFF:
        raise ValueError(f'QEC requires 0 < amp_cutoff <= {_MAX_AMP_CUTOFF:g} to limit grid truncation errors')

    radius = _check_grid_size(eps, threshold, angles is None, max_bytes)
    if angles is not None:
        with torch.device(eps.device):
            state = GKPState(*angles, epsilon=eps, amp_cutoff=threshold, cutoff=cutoff)
        _check_grid_normalization(state, eps, threshold)
    else:
        state = _qunaught(eps, threshold, cutoff, radius)
    if not (state.cov[..., 0, 0] > 0).all():
        raise ValueError('GKP peak variance must be positive in the chosen photonic units and dtype')
    _check_moments(state, 0)
    return state
