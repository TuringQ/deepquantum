"""Prepare finite-energy square GKP sources."""

import math

import torch

import deepquantum.photonic as dqp

from ...moments import gaussian_marginal
from ...state import BosonicState, GKPState
from ..states._grid import _Scalar, _bosonic_grid, _label_angles, _options, _resolve_epsilon, _scalar
from .product import _check_size

_DEFAULT_AMP_CUTOFF = 1e-5


@torch.no_grad()
def _check_moments(state: BosonicState, wire: int) -> None:
    cov, mean = gaussian_marginal([state.cov[0], state.mean[0]], [wire])
    mean = mean.squeeze(-1)
    weights = state.weight[0] / state.weight[0].sum()
    delta = mean - (weights[:, None] * mean).sum(0)
    moment = (weights[:, None, None] * (cov + delta[:, :, None] * delta[:, None, :])).sum(0).real
    eps = torch.finfo(moment.dtype).eps
    # Only the 2x2 moment needs higher precision for the determinant.
    if moment.device.type != 'mps':
        moment = moment.double()
    vacuum = dqp.hbar / (4 * dqp.kappa**2)
    qq, pp = moment.diagonal() / vacuum
    qp = moment[0, 1] / vacuum
    det = qq * pp - qp.square()
    # Strong correlations must not make the uncertainty bound vacuous.
    tol = (64 * eps * (1 + (qq * pp).abs() + qp.square())).clamp_max(math.sqrt(eps))
    if not (torch.isfinite(det) & (qq > 0) & (pp > 0) & (det > 0) & (det >= 1 - tol)):
        raise ValueError('Unphysical single-mode covariance. Reduce amp_cutoff or increase precision')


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

    Args:
        label: ``'0'``, ``'1'``, ``'+'``, ``'-'``, ``'+i'``, ``'-i'``, ``'qunaught'`` or
            Bloch angles :math:`(\theta, \phi)` with logical-one phase :math:`e^{-i\phi}`.
        epsilon: Positive damping parameter.
        squeezing_db: Peak squeezing in dB, where :math:`\tanh\epsilon=10^{-S_{\rm dB}/10}`.
        amp_cutoff: Unnormalized Wigner weight cutoff in ``(0, 1)``. Defaults to ``1e-5``.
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
    if not 0 < threshold < 1:
        raise ValueError('amp_cutoff must be strictly between zero and one')

    radius = _check_grid_size(eps, threshold, angles is None, max_bytes)
    if angles is not None and not eps.requires_grad and eps.dtype == torch.get_default_dtype():
        with torch.device(eps.device):
            state = GKPState(*angles, epsilon=eps.detach(), amp_cutoff=threshold, cutoff=cutoff)
        norm = state.weight[0, state.weight.shape[1] // 2].real.reciprocal()
        if not torch.isfinite(norm) or norm <= torch.finfo(eps.dtype).eps:
            raise ValueError('Invalid GKP grid normalization. Reduce amp_cutoff')
    else:
        state = _bosonic_grid(angles, eps, threshold, cutoff, radius)
    if not (state.cov[..., 0, 0] > 0).all():
        raise ValueError('GKP peak variance must be positive in the chosen photonic units and dtype')
    _check_moments(state, 0)
    return state
