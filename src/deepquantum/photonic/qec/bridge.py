"""Analytic conversions between Gaussian sums and Bargmann density kernels."""

import math

import torch

import deepquantum.photonic as dqp

from ..bargmann import BargmannPolyExp
from ..state import BargmannState, BosonicState
from ._state import QECBargmannState, QECBosonicState, _memory_bytes, _min_memory, as_qec
from .capacity import check_memory, dense_kernel_bytes


def _copy_calibration(source, result):
    """A change of representation leaves the calibrated grid unchanged."""
    if fields := getattr(source, '_loss_fields', None):
        result._loss_fields = fields
    if hasattr(source, '_gkp_frequencies'):
        result._gkp_frequencies = source._gkp_frequencies
    if getattr(source, '_gkp_finite', False):
        result._gkp_finite = True
    if getattr(source, '_max_memory', None) is not None:
        result._max_memory = source._max_memory
    if isinstance(result, BosonicState):
        result._gkp_scale = 2 * dqp.kappa**2 / dqp.hbar
    return result


def _check_units(state: BosonicState, expected: float | None = None) -> None:
    """A Bosonic mean and covariance are expressed in the units active at preparation."""
    scale = 2 * dqp.kappa**2 / dqp.hbar
    prepared = getattr(state, '_gkp_scale', getattr(state, '_quadrature_scale', scale))
    if not math.isclose(prepared, scale) or (expected is not None and not math.isclose(expected, scale)):
        raise ValueError('Photonic units changed. Restore hbar and kappa before using this Bosonic grid')


def _basis(nmode: int, ref: torch.Tensor) -> torch.Tensor:
    """Unitary change of basis from xxpp to ket/bra order, without the quadrature scale."""
    eye = torch.eye(nmode, dtype=ref.dtype, device=ref.device)
    top = torch.cat([eye, 1j * eye], dim=-1)
    return torch.cat([top, top.conj()]) / math.sqrt(2)


def _gaussian_inverse(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the inverse and log square root of the determinant of a real positive matrix."""
    chol, info = torch.linalg.cholesky_ex(matrix)
    if bool(info.any()):
        raise ValueError('A singular or nonpositive Gaussian cannot be converted')
    return torch.cholesky_inverse(chol), chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)


def _weight(coeff: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    """Split the exponential to avoid overflow when compensated by a tiny coefficient."""
    factor = (exponent / 2).exp()
    result = coeff * factor * factor
    if not bool(torch.isfinite(result).all()) or bool(((coeff != 0) & (result == 0)).any()):
        raise ValueError('Gaussian coefficient out of range; use higher precision or keep the original representation')
    return result


def _bosonic_kernel_dtype(state: BosonicState) -> torch.dtype:
    """Include integer inputs using the same promotion as the analytic bridge."""
    dtype = torch.promote_types(torch.promote_types(state.cov.dtype, state.mean.dtype), state.weight.dtype)
    return torch.promote_types(dtype, torch.complex64)


def _bosonic_dm_bytes(state: BosonicState) -> int:
    """Size of the broadcast Bargmann density, without building its buffers."""
    cov, mean, weight = state.cov, state.mean, state.weight
    batch, terms = torch.broadcast_shapes(cov.shape[:2], mean.shape[:2], weight.shape)
    width = _bosonic_kernel_dtype(state).itemsize
    n = 2 * state.nmode
    return dense_kernel_bytes(batch, terms, n, 1, width)


def bosonic_to_bargmann(state: BosonicState, *, max_memory: int | str | None = None) -> BargmannState:
    r"""Convert a BosonicState (including GKPState) to a Bargmann density kernel.

    Each term retains its complex weight and mean. With the unitary basis change
    :math:`W` of :func:`deepquantum.photonic.bargmann.gaussian_to_bargmann`,
    :math:`s=2\kappa^2/\hbar, G=sV+I/2` and :math:`x=\sqrt{s}\,d`, the parameters are

    .. math::

        A=W(I-G^{-1})W^T,\quad b=WG^{-1}x,\quad
        c=w\,\exp(-x^T G^{-1} x/2)/\sqrt{\det G}.

    The transpose in the exponent is essential for complex interference terms.
    No Fock cutoff, renormalization or assumption of purity enters the conversion.
    Trainable inputs require extra numerical range for gradients of photon variance.
    If the trace factor is too large, evaluate the original Bosonic state directly.

    Args:
        state: Gaussian sum in xxpp order, using the current photonic units.
        max_memory: Limit on the dense output, combined with the input budget.

    Raises:
        ValueError: Covariances are not real symmetric positive definite, or
            the kernel coefficients or trace factors exceed the working precision.
    """
    _check_units(state)
    cov, mean, weight = state.cov, state.mean, state.weight
    dtype = _bosonic_kernel_dtype(state)
    budget = _min_memory(getattr(state, '_max_memory', None), _memory_bytes(max_memory))
    if budget is not None:
        check_memory('bosonic.to_bargmann', _bosonic_dm_bytes(state), budget, 'Bargmann density')
    scale = 2 * dqp.kappa**2 / dqp.hbar
    x = mean.to(dtype) * math.sqrt(scale)
    tol = 100 * torch.finfo(x.real.dtype).eps
    if cov.is_complex() or not torch.allclose(cov, cov.mT, atol=tol, rtol=tol):
        raise ValueError('Bosonic components require real symmetric covariance matrices')
    cov = cov.to(x.real.dtype)
    if bool(torch.linalg.cholesky_ex(cov).info.any()):
        raise ValueError('Bosonic components require positive definite covariance matrices')
    eye = torch.eye(2 * state.nmode, dtype=cov.dtype, device=cov.device)
    basis = _basis(state.nmode, x)
    inv, log_det = _gaussian_inverse(scale * cov + eye / 2)
    linear = inv.to(x.dtype) @ x
    mat_a = basis @ (eye - inv).to(x.dtype) @ basis.mT
    vec_b = (basis @ linear).squeeze(-1)
    exponent = -log_det - (x * linear).sum((-2, -1)) / 2
    # The inverse trace factor grows exponentially with site energy. A reverse
    # derivative of photon variance can also carry two powers of that energy.
    limit = math.log(torch.finfo(x.real.dtype).max)
    trainable = torch.is_grad_enabled() and (exponent.requires_grad or weight.requires_grad)
    margin = (2 if trainable else 1) * math.log1p(limit)
    if (-exponent.real > limit - margin).any():
        raise ValueError('Gaussian trace or moment gradient out of range. Keep the Bosonic representation')
    coeff_c = _weight(weight, exponent)
    # BosonicState permits one shared covariance for all terms, e.g. for GKP states.
    shape = coeff_c.shape
    poly = BargmannPolyExp(mat_a.expand(*shape, -1, -1), vec_b.expand(*shape, -1), coeff_c)
    result = _copy_calibration(state, QECBargmannState(poly, den_mat=True, cutoff=state.cutoff))
    result._max_memory = budget
    return result


def bargmann_to_bosonic(state: BargmannState, *, max_memory: int | str | None = None) -> BosonicState:
    """Convert an exponential Bargmann state to a sum of Gaussians without a Fock cutoff.

    Kets are promoted to density operators, including all coherent cross terms.
    The input is unchanged if conversion is not possible.

    Args:
        state: Bargmann ket or density operator in the current photonic units.
        max_memory: Optional dense buffer limit in bytes or with units, combined
            with the input budget. Excludes temporary storage and autograd.

    Raises:
        MemoryError: A new density or Bosonic output would exceed the limit.
        ValueError: The kernel needs auxiliary derivatives, a complex or nonpositive
            covariance, or coefficients outside the working precision.
    """
    if state.polyexp.naux:
        raise ValueError('Auxiliary derivatives cannot be represented by a plain BosonicState')
    state = as_qec(state)
    budget = _min_memory(state._max_memory, _memory_bytes(max_memory))
    dm = state.to_dm(max_memory=budget)
    if budget is not None:
        # Each term has a real covariance, a complex mean and a complex weight.
        n = 2 * dm.nmode
        size = dm.coeff_c.numel() * (n * n + 2 * n + 2) * dm.mat_a.real.element_size()
        check_memory('bargmann.to_bosonic', size, budget, 'Bosonic state')
    if not state.den_mat and bool((dm.coeff_c.count_nonzero(1) != state.coeff_c.count_nonzero(1).square()).any()):
        raise ValueError('Ket outer product underflow; use higher precision or keep the original ket')
    scale = 2 * dqp.kappa**2 / dqp.hbar
    basis = _basis(dm.nmode, dm.mat_a)
    eye = torch.eye(2 * dm.nmode, dtype=dm.mat_a.real.dtype, device=dm.mat_a.device)
    precision = eye - basis.mH @ dm.mat_a @ basis.conj()
    tol = 100 * torch.finfo(precision.real.dtype).eps
    if bool((precision.imag.abs() > tol * (1 + precision.real.abs())).any()):
        raise ValueError('A complex covariance cannot be represented by BosonicState')
    gamma, log_det = _gaussian_inverse(precision.real)
    cov = (gamma - eye / 2) / scale
    if bool(torch.linalg.cholesky_ex(cov).info.any()):
        raise ValueError('Bosonic components require positive definite covariance matrices')
    linear = basis.mH @ dm.vec_b.unsqueeze(-1)
    x = gamma.to(linear.dtype) @ linear
    weight = _weight(dm.coeff_c, (x * linear).sum((-2, -1)) / 2 - log_det)
    result = _copy_calibration(state, QECBosonicState([cov, x / math.sqrt(scale), weight], cutoff=state.cutoff))
    result._max_memory = budget
    return result
