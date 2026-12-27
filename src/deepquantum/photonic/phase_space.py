r"""Analytic phase-space readout of Bargmann kernels.

Quadratures follow :math:`\hat x=s_0(\hat a+\hat a^\dagger)` and :math:`\hat p=-is_0(\hat a-\hat a^\dagger)` with
:math:`s_0=\sqrt\hbar/(2\kappa)`, so :math:`s_0^2` is the vacuum variance.

**Generating function.** For the selected quadratures :math:`r`, sources :math:`h` give for each kernel term

.. math::

    \operatorname{Tr}(\rho\,e^{h^T\hat r}) = c\,e^{E}
        \exp\!\left(\tfrac12h^TVh+(\mu+Cy)^Th+\tfrac12y^TA_{yy}y+b_y^Ty\right),

where :math:`y` are the auxiliary derivative variables. The exponential of the operator sum is Weyl ordered.
Setting :math:`h=iw` and inverting the Fourier transform gives the Wigner function for :math:`r=(x,p)`,
and the probability density for one quadrature :math:`r=x\cos\phi+p\sin\phi`. Each term is
:math:`c\,e^{E}\mathcal N(r;\mu+Cy,V)` with a complex mean and covariance.

**Auxiliary derivatives.** With :math:`\delta=r-\mu`, :math:`P=V^{-1}` and :math:`D=PC`, the dependence on :math:`y` is
:math:`\exp(\delta^TDy+\tfrac12y^T(A_{yy}-C^TPC)y+b_y^Ty)`. For any scales :math:`\nu_j`,

.. math::

    e^{\delta_jd_j} = e^{\nu_j^2d_j^2/2}\sum_a\frac{\mathrm{He}_a(\delta_j/\nu_j)}{\sqrt{a!}}
        \frac{(\nu_jd_j)^a}{\sqrt{a!}},

so the :math:`y` derivatives reduce to one set of coefficients per term, independent of the grid.
The scale :math:`\nu_j^2=1/(2\operatorname{Re}P_{jj})` turns the polynomials times the Gaussian into orthonormal
Hermite functions, whose coefficients are bounded by the norm of the Wigner function.

**Stable coefficients.** Applying the derivatives along :math:`x` and :math:`p` in turn passes through values of order
:math:`2^n` for a Fock state :math:`\ket n`, because each direction mixes the ket and bra variables. The combinations
:math:`x\pm ip` separate them, as for the Laguerre functions of the matrix elements :math:`\ket m\bra n`. Coefficients
are therefore formed for :math:`x\pm ip` and mapped to :math:`(x,p)` by one orthogonal matrix for each total order.
The density of one quadrature uses the same coefficients and integrates the conjugate quadrature analytically.

**Exponents.** The coefficient, the overlap of ket and bra and the interference of distant peaks contribute large
exponents of both signs. Their sum is bounded, so it is formed before taking the exponential.
"""

import math
from collections.abc import Callable
from functools import lru_cache
from operator import index
from typing import Any

import torch
from torch.autograd import forward_ad
from torch.utils.checkpoint import checkpoint

import deepquantum.photonic as dqp

from ..utils import _validation_values
from .bargmann import BargmannPolyExp, _fock_coefficients, _kernel_capacity, _moment_kernel
from .utils import _chunk_capacity

# A block of pairs below this size is evaluated without looking for negligible terms.
_MIN_SCREENED_TERMS = 1024
# Orders contracted together. A block balances the working memory and the size of the matrix products.
_ORDER_BLOCK = 32


def phase_grid(span: Any, npoints: Any, name: str, like: torch.Tensor) -> torch.Tensor:
    """Build a quadrature grid from a symmetric half-width or a pair of limits without changing the input."""
    if isinstance(npoints, bool) or not hasattr(npoints, '__index__') or index(npoints) < 1:
        raise ValueError(f'npoints must contain positive integers, got {npoints!r}')
    limits = list(span) if isinstance(span, (list, tuple)) else [-span, span]
    if len(limits) != 2:
        raise ValueError(f'{name} must be a number or a pair of limits')
    start, stop = (float(x) for x in limits)
    if not (math.isfinite(start) and math.isfinite(stop) and start < stop):
        raise ValueError(f'{name} must describe a finite increasing interval')
    return torch.linspace(start, stop, index(npoints), dtype=like.real.dtype, device=like.device)


def quadrature_density(kernel: BargmannPolyExp, den_mat: bool, wire: int, phi: Any, grid: torch.Tensor) -> torch.Tensor:
    r"""Evaluate the density of :math:`x\cos\phi+p\sin\phi` in one mode, with shape ``(batch, len(grid))``."""
    phi = torch.as_tensor(phi, dtype=grid.dtype, device=grid.device).reshape(())
    # Older Metal kernels give incorrect complex gradients even when the density is accurate.
    if kernel.device.type == 'mps' and _needs_complex_grad(kernel, phi):
        cpu = kernel.to(device='cpu').to(dtype=torch.cdouble)
        return quadrature_density(cpu, den_mat, wire, phi.cpu().double(), grid.cpu().double()).float().to(grid.device)
    phase = torch.exp(1j * phi)
    if not den_mat and kernel.nfree == 1:
        return _pure_density(kernel, phase, grid)
    sources = torch.stack([phase, phase.conj()]).unsqueeze(-1)
    if kernel.naux:
        # Stable polynomial coefficients also need the conjugate quadrature, which is integrated out.
        sources = torch.cat([sources, sources * torch.tensor([[1j], [-1j]], device=grid.device)], dim=-1)
    return _phase_space_sum(kernel, den_mat, wire, sources, (grid,))


def wigner_function(
    kernel: BargmannPolyExp, den_mat: bool, wire: int, xvec: torch.Tensor, pvec: torch.Tensor
) -> torch.Tensor:
    """Evaluate the Wigner function of one mode, with shape ``(batch, len(xvec), len(pvec))``."""
    # Interference exponents can cancel by hundreds of units. Prepare the Gaussian
    # factors in double precision, retaining the separable grid product on Metal.
    if kernel.device.type == 'mps' and (kernel.log_scale is not None or _needs_complex_grad(kernel)):
        kernel = kernel.to(device='cpu').to(dtype=torch.cdouble)
    sources = torch.tensor([[1, 1j], [1, -1j]], dtype=kernel.dtype, device=kernel.device)
    return _phase_space_sum(kernel, den_mat, wire, sources, (xvec, pvec))


def _pure_density(kernel: BargmannPolyExp, phase: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    r"""Square the wavefunction of a one-mode ket, using one term per peak instead of ket-bra pairs.

    The Laplace transform :math:`\int dq\,e^{hq}\langle q_\phi|\bar w\rangle` of an unnormalized coherent state is

    .. math::

        (2\pi s_0^2)^{-1/4}\sqrt{4\pi s_0^2}\,
        \exp\!\left(s_0^2h^2+2s_0h\,e^{-i\phi}w+\tfrac12e^{-2i\phi}w^2\right).

    Contracting :math:`w` with the ket gives the same form of generating function as for a density.
    """
    s0, rounding = _vacuum_std(), []
    ket, scale = kernel._unit_terms()
    turn = phase.conj()
    rows = torch.stack([turn**2, 2 * s0 * turn, 2 * s0 * turn, 2 * s0**2 + 0 * turn])
    projection = BargmannPolyExp._from_tensors(
        rows.reshape(1, 1, 2, 2),
        rows.new_zeros(1, 1, 2),
        rows.new_full((1, 1), (2 * math.pi * s0**2) ** -0.25 * math.sqrt(4 * math.pi) * s0),
    )

    def amplitude(index: torch.Tensor) -> torch.Tensor:
        # Free variables are the ket variable, w and the source, followed by the auxiliaries.
        joint = _select_terms(ket, index).tensor_product(projection)
        terms = _GaussianTerms(*joint._integrate([(0, 1)]), scale[:, index], rounding)
        return torch.view_as_real(terms.evaluate((grid,), real=False))

    index, inputs = torch.arange(ket.nlin, device=grid.device), (ket.mat_a, ket.vec_b, ket.coeff_c, phase)
    values = _sum_blocks(amplitude, index, _block_size(ket, True, (grid,)), inputs)
    _check_rounding(rounding)
    return values.square().sum(-1)


def _phase_space_sum(
    kernel: BargmannPolyExp, den_mat: bool, wire: int, sources: torch.Tensor, grids: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    """Sum the phase-space Gaussians of a density kernel, or of all ket-bra pairs of a ket."""
    if den_mat:
        nmode, terms = kernel.nfree // 2, kernel.nlin
        # Separate the size of each stored coefficient. Do not rescale an exact zero, so that a lost coefficient
        # with a large exponent gives a nonfinite value.
        size = kernel.coeff_c.detach().abs().reshape(kernel.batch_size, terms, -1).amax(-1)
        zero = size == 0
        size = size.clamp_min(torch.finfo(size.dtype).tiny).masked_fill(zero, 1)
        unit, scale = kernel._scale_terms(1 / size), size.log()
        if kernel.log_scale is not None:
            scale = scale + kernel.log_scale
        index = torch.arange(terms, device=kernel.device)

        def take(index: torch.Tensor, source: BargmannPolyExp) -> tuple[BargmannPolyExp, torch.Tensor]:
            return _select_terms(source, index), scale[:, index]
    else:
        nmode, terms, zero = kernel.nfree, kernel.nlin, None
        unit, scale = kernel._unit_terms()
        # Conjugate pairs have equal real parts.
        rows, columns = torch.triu_indices(terms, terms, device=kernel.device)
        index = rows * terms + columns

        def take(index: torch.Tensor, source: BargmannPolyExp) -> tuple[BargmannPolyExp, torch.Tensor]:
            left, right = index // terms, index % terms
            ket, bra = _select_terms(source, left), _select_terms(source, right)
            shape = (ket.batch_size, len(index))
            # Pair the terms along the batch axis instead of forming their outer product.
            pairs = _regroup_terms(ket, (-1, 1)).tensor_product(_regroup_terms(bra, (-1, 1)).conj())
            pairs = _regroup_terms(pairs, shape)._scale_terms(torch.where(left == right, 1, 2).expand(shape))
            return pairs, scale[:, left] + scale[:, right]

    s0, rounding = _vacuum_std(), []

    def gaussians(index: torch.Tensor, source: BargmannPolyExp) -> '_GaussianTerms':
        density, log_scale = take(index, source)
        moment = _moment_kernel(density, [wire])
        generating, exponent, prefactor = moment._integrate([(2 + j, 2 + j + nmode) for j in range(nmode)])
        return _GaussianTerms(_quadrature_sources(generating, sources, s0), exponent, prefactor, log_scale, rounding)

    def density(index: torch.Tensor) -> torch.Tensor:
        return gaussians(index, unit).evaluate(grids)

    block, silent = _block_size(kernel, den_mat, grids), None
    if len(index) > _MIN_SCREENED_TERMS and not kernel.naux:
        index, silent = _screen_terms(gaussians, unit, index, zero, _block_size(kernel, den_mat, ()))
    inputs = (kernel.mat_a, kernel.vec_b, kernel.coeff_c, sources)
    values = _sum_blocks(density, index, block, inputs)
    if silent is not None and len(silent) and _tracks_derivatives(kernel.coeff_c):
        # Terms with zero coefficients add exact zeros to the values, but not to the derivatives.
        values = values + _sum_blocks(density, silent, block, inputs)
    _check_rounding(rounding)
    return values


def _check_rounding(rounding: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    """Reject polynomial coefficients whose cancellation leaves fewer than about six digits."""
    if not rounding:
        return
    error, size = (torch.stack(x) for x in zip(*rounding, strict=True))
    with _validation_values(error.sum(0) - 1e-6 * size.amax(0)) as (excess, _):
        if bool((excess > 0).any()):
            raise ValueError(
                'The interference of many photons in several modes cancels to less than about six digits in '
                'double precision, so the phase-space values would be unreliable'
            )


def _needs_complex_grad(kernel: BargmannPolyExp, *extra: torch.Tensor) -> bool:
    return any(_tracks_derivatives(t) for t in (kernel.mat_a, kernel.vec_b, kernel.coeff_c, *extra))


def _tracks_derivatives(tensor: torch.Tensor) -> bool:
    """Whether reverse-mode, forward-mode or functorch derivatives may pass through a tensor."""
    return (
        (torch.is_grad_enabled() and tensor.requires_grad)
        or forward_ad._current_level >= 0
        or torch._C._functorch.maybe_current_level() is not None
    )


def _screen_terms(
    gaussians: Callable, unit: BargmannPolyExp, index: torch.Tensor, zero: torch.Tensor | None, block: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the terms that can change the sum in floating-point arithmetic.

    Each term is bounded by its largest magnitude over all of phase space. The bounds of all removed terms add up
    to less than 1e-2 of the relative rounding error of the largest term. A ket term with a zero coefficient uses
    the largest coefficient to protect its derivative. Such a scale is unknown for a density kernel, so its terms with
    zero coefficients are returned separately.
    """
    source = unit._detached(fill=True)
    with torch.no_grad():
        bounds = []
        for part in index.split(block):
            with _validation_values(gaussians(part, source).bound()) as (values, _):
                bounds.append(values.reshape(-1, len(part)))
        bounds = torch.cat(bounds, dim=-1)
        finite = torch.isfinite(bounds)
        if zero is None:
            silent = torch.zeros_like(finite)
        else:
            with _validation_values(zero) as (values, _):
                silent = values.reshape(-1, len(index)).expand_as(finite)
        largest = bounds.masked_fill(~finite | silent, 0).amax(-1, keepdim=True)
        threshold = 1e-2 * torch.finfo(bounds.dtype).eps / len(index) * largest
        # A nonfinite term must reach the final check.
        silent = (silent & finite).all(0)
        negligible = (bounds <= threshold).all(0)
    return index[~(negligible | silent)], index[silent]


def _sum_blocks(evaluate: Callable, index: torch.Tensor, block: int, inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Add blocks of terms. If the inputs carry gradients, recompute a block in the backward pass.

    Otherwise the graph would store the grid tensors of all blocks.
    """
    blocks = index.split(block)
    if len(blocks) == 1:
        return evaluate(index)
    recompute = (
        torch.is_grad_enabled()
        and any(x.requires_grad for x in inputs)
        and torch._C._functorch.maybe_current_level() is None
    )
    total = None
    for part in blocks:
        if recompute:
            value = checkpoint(evaluate, part, use_reentrant=False, preserve_rng_state=False)
        else:
            value = evaluate(part)
        total = value if total is None else total + value
    return total


def _block_size(kernel: BargmannPolyExp, den_mat: bool, grids: tuple[torch.Tensor, ...]) -> int:
    """Number of terms whose kernels, polynomials and one-dimensional grid factors fit the chunk target."""
    sides = 1 if den_mat else 2
    degree, orders = sides * _polynomial_degree(kernel), math.prod(kernel.aux_shape) ** sides
    elements = 4 * (sides * kernel.nvar + 2) ** 2 + 8 * (degree + 1) * sum(len(grid) for grid in grids)
    elements += 4 * orders * (degree + 1 if degree else 1)
    return _chunk_capacity(kernel.device, elements * kernel.batch_size * kernel.dtype.itemsize)


def _vacuum_std() -> float:
    """Standard deviation of a vacuum quadrature in the current units."""
    return dqp.hbar**0.5 / (2 * dqp.kappa)


def _polynomial_degree(kernel: BargmannPolyExp) -> int:
    """Total number of auxiliary derivatives. A total count differentiates a ket and a bra variable each time."""
    return sum((n - 1) * (1 if size == 1 else 2) for n, size in zip(kernel.aux_shape, kernel.aux_sizes, strict=True))


def _select_terms(kernel: BargmannPolyExp, index: torch.Tensor) -> BargmannPolyExp:
    """Gather terms of a superposition."""
    tensors = (x[:, index] for x in (kernel.mat_a, kernel.vec_b, kernel.coeff_c))
    return BargmannPolyExp._from_tensors(*tensors, kernel.aux_sizes)


def _regroup_terms(kernel: BargmannPolyExp, shape: tuple[int, int]) -> BargmannPolyExp:
    """Reshape the batch and superposition axes."""
    tensors = (x.reshape(*shape, *x.shape[2:]) for x in (kernel.mat_a, kernel.vec_b, kernel.coeff_c))
    return BargmannPolyExp._from_tensors(*tensors, kernel.aux_sizes)


def _hermite_functions(argument: torch.Tensor, exponent: torch.Tensor, size: int) -> torch.Tensor:
    r"""Multiply :math:`\mathrm{He}_a(z)/\sqrt{a!}` by a Gaussian factor and stack the orders after two leading axes."""
    if argument.device.type == 'mps' and size > _ORDER_BLOCK:
        # Metal flushes exp(-90) to zero even where higher Hermite orders contribute.
        # Apply a fraction of the Gaussian decay per block to balance polynomial growth.
        # Restore the rest on output, keeping both seeds at the same scale.
        decay = (-exponent.real.detach()).clamp_min(0) / size
        shift = decay * (size - _ORDER_BLOCK)
        prev, curr = torch.zeros_like(argument), torch.exp(exponent + shift)
        blocks = []
        for start in range(0, size, _ORDER_BLOCK):
            block = []
            for a in range(start, min(start + _ORDER_BLOCK, size)):
                block.append(curr)
                prev, curr = curr, (argument * curr - math.sqrt(a) * prev) / math.sqrt(a + 1)
            blocks.append(torch.stack(block, dim=2) * torch.exp(-shift).unsqueeze(2))
            next_shift = decay * max(size - start - 2 * _ORDER_BLOCK, 0)
            step = torch.exp(next_shift - shift)
            prev, curr, shift = prev * step, curr * step, next_shift
        return torch.cat(blocks, dim=2)
    factor = torch.exp(exponent)
    values = [factor]
    if size > 1:
        values.append(argument * factor)
    for a in range(1, size - 1):
        values.append((argument * values[a] - math.sqrt(a) * values[a - 1]) / math.sqrt(a + 1))
    return torch.stack(values, dim=2)


def _contract_orders(
    source: torch.Tensor, scaled: torch.Tensor, values: torch.Tensor, size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Contract the auxiliaries with a Gaussian times all orders of one or two linear forms.

    Multiplying the Gaussian by a linear form raises its coefficient tensor, which equals lowering the
    coefficients of the state. With two forms, raise one side and lower the other before one contraction.

    Returns:
        The coefficients and an estimate of the norm of their rounding errors for each term. Several
        auxiliaries that couple to the same quadrature can give large contributions with opposite signs, so
        the estimate follows the same steps with the magnitudes of all contributions.
    """
    batch, m = scaled.shape[:2]
    # Stacking the raised tensors briefly needs two copies. Magnitudes take half the space of complex values.
    _kernel_capacity(source, 0, (3 * size + 3 * _ORDER_BLOCK) * source[0].numel() * source.element_size())
    absolute = scaled.detach().abs()
    raised, raised_size = [values], [values.detach().abs()]
    for a in range(1, size if m == 2 else 1):
        raised.append(_shift_axes(raised[-1], scaled[:, 0], 1) / math.sqrt(a))
        raised_size.append(_shift_axes(raised_size[-1], absolute[:, 0], 1) / math.sqrt(a))
    raised = torch.stack(raised, dim=1).reshape(batch, len(raised), -1)
    raised_size = torch.stack(raised_size, dim=1).reshape(raised.shape)
    level, level_size, blocks, error = source, source.detach().abs(), [], 0
    for start in range(0, size, _ORDER_BLOCK):
        lowered, lowered_size = [], []
        for b in range(start, min(start + _ORDER_BLOCK, size)):
            if b:
                level = _shift_axes(level, scaled[:, m - 1], -1) / math.sqrt(b)
                level_size = _shift_axes(level_size, absolute[:, m - 1], -1) / math.sqrt(b)
            lowered.append(level)
            lowered_size.append(level_size)
        lowered = torch.stack(lowered, dim=1).reshape(batch, len(lowered), -1)
        lowered_size = torch.stack(lowered_size, dim=1).reshape(lowered.shape)
        blocks.append(raised @ lowered.mT)
        error = error + (raised_size @ lowered_size.mT).square().sum((-1, -2))
    result = torch.cat(blocks, dim=-1)
    error = torch.finfo(error.dtype).eps * error.sqrt()
    return result if m == 2 else result.squeeze(1), error


@lru_cache(maxsize=256)
@torch.inference_mode(False)
def _order_rotation(total: int) -> torch.Tensor:
    r"""Map orders :math:`(m,n)` of :math:`(x+y)/\sqrt2` and :math:`(x-y)/\sqrt2` to orders of :math:`x` and :math:`y`.

    Normalized monomials of one total order transform like the states of a balanced beam splitter,
    so the matrix is orthogonal.
    """
    order = torch.arange(total, dtype=torch.double)
    step = torch.sqrt((order + 1) * (total - order)) * math.pi / 4
    generator = torch.diag(step, -1) - torch.diag(step, 1)
    sign = 1 - 2 * (torch.arange(total, -1, -1, dtype=torch.double) % 2)
    return torch.linalg.matrix_exp(-generator) * sign


def _rotate_orders(coeff: torch.Tensor) -> torch.Tensor:
    """Transform coefficients for x + ip and x - ip to the orders of x and p at each total order."""
    size = coeff.shape[-1]
    source, targets, blocks = coeff.flatten(1), [], []
    for total in range(size):
        first = torch.arange(total + 1, device=coeff.device)
        targets.append(first * size + total - first)
        phase = torch.tensor([(1, -1j, -1, 1j)[b % 4] for b in range(total, -1, -1)], device=coeff.device)
        matrix = _order_rotation(total).to(coeff.real).mT * phase
        blocks.append(source[:, targets[-1]] @ matrix.to(coeff.dtype))
    return torch.zeros_like(source).index_copy(1, torch.cat(targets), torch.cat(blocks, dim=1)).reshape(coeff.shape)


def _shift_axes(tensor: torch.Tensor, weights: torch.Tensor, step: int) -> torch.Tensor:
    r"""Apply a linear form of ladder operators to normalized coefficients on the auxiliary axes.

    Lowering maps :math:`c_k` to :math:`\sum_jw_j\sqrt{k_j+1}\,c_{k+e_j}` for ``step=-1``. Raising maps it to
    :math:`\sum_jw_j\sqrt{k_j}\,c_{k-e_j}` for ``step=1`` and drops orders outside the tensor.
    """
    total = 0
    for j in range(weights.shape[-1]):
        axis, size = j + 1, tensor.shape[j + 1]
        weight = weights[:, j, None] * torch.arange(1, size, dtype=weights.real.dtype, device=weights.device).sqrt()
        weight = weight.reshape(len(weights), *([1] * j), size - 1, *([1] * (tensor.ndim - axis - 1)))
        term = tensor.narrow(axis, 1 if step < 0 else 0, size - 1) * weight
        edge = torch.zeros_like(tensor.narrow(axis, 0, 1))
        total = total + torch.cat([term, edge] if step < 0 else [edge, term], dim=axis)
    return total


def _quadrature_sources(generating: BargmannPolyExp, sources: torch.Tensor, s0: float) -> BargmannPolyExp:
    """Replace the normally ordered ladder sources with Weyl-ordered quadrature sources."""
    m = sources.shape[-1]
    transform = s0 * sources.to(generating.dtype)
    if generating.naux:
        transform = torch.block_diag(
            transform, torch.eye(generating.naux, dtype=generating.dtype, device=generating.device)
        )
    mat_a = transform.mT @ generating.mat_a @ transform
    order = torch.diag((torch.arange(mat_a.shape[-1], device=mat_a.device) < m).to(mat_a.dtype))
    return BargmannPolyExp._from_tensors(
        mat_a + s0**2 * order, generating.vec_b @ transform, generating.coeff_c, generating.aux_sizes
    )


class _GaussianTerms:
    """Phase-space Gaussians times polynomials, obtained from generating functions with one or two sources."""

    def __init__(
        self,
        generating: BargmannPolyExp,
        exponent: torch.Tensor,
        prefactor: torch.Tensor,
        log_scale: torch.Tensor,
        rounding: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        self.generating = generating
        m = self.dim = generating.nfree
        cov = generating.mat_a[..., :m, :m]
        self.mean = generating.vec_b[..., :m]
        # The real part of each covariance is positive. Successive pivots keep every square root on its analytic branch.
        pivot = cov[..., 0, 0]
        root = torch.sqrt(pivot)
        if m == 1:
            self.precision = (1 / pivot).unsqueeze(-1)
            self.cross = None
        else:
            slope = cov[..., 0, 1] / pivot
            schur = cov[..., 1, 1] - slope * cov[..., 0, 1]
            root = root * torch.sqrt(schur)
            self.precision = torch.stack([1 / pivot + slope**2 / schur, 1 / schur], dim=-1)
            self.cross = -slope / schur
        self.prefactor = prefactor / ((2 * math.pi) ** (m / 2) * root)
        self.exponent = exponent + log_scale
        self.rounding = rounding

    def _record_rounding(self, coeff: torch.Tensor, error: torch.Tensor) -> None:
        """Store the summed error estimate of a block of terms and the size of its largest term."""
        weight = (self.prefactor.detach().abs() * torch.exp(self.exponent.detach().real + self._joint_peak())).flatten()
        size = weight * coeff.detach().abs().square().flatten(1).sum(-1).sqrt()
        shape = self.exponent.shape
        self.rounding.append(((weight * error).reshape(shape).sum(-1), size.reshape(shape).amax(-1)))

    def _peak_exponents(self) -> torch.Tensor:
        """Largest real exponent of each one-dimensional Gaussian, which is nonzero for a complex mean."""
        return self._real_peak(self.precision, self.mean)

    @staticmethod
    def _real_peak(precision: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
        """Maximize the real part of a one-dimensional exponent over real arguments."""
        precision, mean = precision.detach(), mean.detach()
        linear = (precision * mean).real
        return linear**2 / (2 * precision.real) - (precision * mean**2).real / 2

    def _joint_peak(self) -> torch.Tensor:
        """Largest real exponent of each Gaussian over all of phase space."""
        if self.cross is None:
            return self._peak_exponents()[..., 0]
        precision, cross, mean = (x.detach() for x in (self.precision, self.cross, self.mean))
        (px, pp), (mx, mp) = precision.unbind(-1), mean.unbind(-1)
        vx, vp = (px * mx + cross * mp).real, (cross * mx + pp * mp).real
        det = px.real * pp.real - cross.real**2
        peak = (pp.real * vx**2 - 2 * cross.real * vx * vp + px.real * vp**2) / (2 * det)
        return peak - (px * mx**2 + 2 * cross * mx * mp + pp * mp**2).real / 2

    def bound(self) -> torch.Tensor:
        """Largest magnitude of each Gaussian term over all of phase space."""
        size = self.generating.coeff_c.abs() * self.prefactor.abs()
        return size * torch.exp(self.exponent.real + self._joint_peak())

    def evaluate(self, grids: tuple[torch.Tensor, ...], real: bool = True) -> torch.Tensor:
        """Sum all terms on the product grid. A Hermitian kernel only needs the real part."""
        if len(grids) < self.dim:
            return self._evaluate_projection(grids[0])
        target = grids[0]
        if self.mean.device != target.device:
            grids = tuple(grid.cpu().double() for grid in grids)
        offsets = [grid - self.mean[..., j, None] for j, grid in enumerate(grids)]
        if self.cross is not None and not self._is_separable():
            return self._evaluate_joint(offsets).to(target.dtype).to(target.device)
        # A quadratic phase makes the precision complex, while the Hermite functions follow the envelope.
        root = torch.sqrt(self.precision.real)
        coeff = self._hermite_coefficients(torch.diag_embed(root + 0j))
        peaks = self._peak_exponents()
        factors = [
            _hermite_functions(
                math.sqrt(2) * offset * root[..., j, None],
                -self.precision[..., j, None] * offset**2 / 2 - peaks[..., j, None],
                coeff.shape[-1],
            )
            for j, offset in enumerate(offsets)
        ]
        weight = self.prefactor * torch.exp(self.exponent + peaks.sum(-1))
        coeff = coeff * weight.reshape(*weight.shape, *([1] * self.dim))
        if self.dim == 1:
            value = torch.einsum('bla,blax->bx', coeff, factors[0])
            return value.real if real else value
        left, right = factors[0], torch.einsum('blac,blcp->blap', coeff, factors[1])
        # exp(-u) with u = cross * x * p below 1e-5. The quadratic terms also carry its derivatives when cross is zero.
        x, p = offsets[0].unsqueeze(2), offsets[1].unsqueeze(2)
        step = -self.cross[..., None, None] * x
        left = torch.cat([left, left * step, left * step**2 / 2], dim=2).flatten(1, 2)
        right = torch.cat([right, right * p, right * p**2], dim=2).flatten(1, 2)
        # The real part of a complex matrix product takes two real products.
        left, right = torch.cat([left.real, -left.imag], dim=1), torch.cat([right.real, right.imag], dim=1)
        if left.device != target.device:
            left, right = left.float().to(target.device), right.float().to(target.device)
        return left.mT @ right

    def _is_separable(self) -> bool:
        """Whether the correlation of x and p is negligible wherever a term is above the rounding error."""
        reach = self.mean.detach().imag.abs() + 9 / self.precision.detach().real.sqrt()
        with _validation_values(self.cross.detach().abs() * reach.prod(-1)) as (values, _):
            return bool((values < 1e-5).all())

    def _whitening(self) -> torch.Tensor:
        """Triangular root of the precision, whose first coordinate is independent of the second quadrature."""
        px, pp = self.precision.unbind(-1)
        root = torch.sqrt(pp)
        first = torch.stack([torch.sqrt(px - self.cross**2 / pp), torch.zeros_like(root)], -1)
        return torch.stack([first, torch.stack([self.cross / root, root], -1)], -2)

    def _evaluate_projection(self, grid: torch.Tensor) -> torch.Tensor:
        r"""Integrate the second quadrature of all terms analytically.

        In whitened coordinates only the factor of the second Hermite function remains,

        .. math::

            \int\frac{d\xi}{\sqrt{2\pi}}\frac{\mathrm{He}_b(\sqrt2\xi)}{\sqrt{b!}}e^{-\xi^2/2}
                = \sqrt{\binom{b}{b/2}2^{-b}}

        for even :math:`b`, and zero for odd :math:`b`.
        """
        root = self._whitening()
        coeff = self._hermite_coefficients(root)
        size = coeff.shape[-1]
        integrals = [0.0 if b % 2 else math.sqrt(math.comb(b, b // 2) / 2**b) for b in range(size)]
        coeff = coeff @ torch.tensor(integrals, dtype=coeff.dtype, device=coeff.device)
        root = root[..., 0, 0]
        peak = self._real_peak(root**2, self.mean[..., 0])
        z = root.unsqueeze(-1) * (grid - self.mean[..., 0, None])
        values = _hermite_functions(math.sqrt(2) * z, -(z**2) / 2 - peak.unsqueeze(-1), size)
        # The Gaussian normalization of the integrated quadrature.
        weight = self.prefactor * torch.exp(self.exponent + peak) * math.sqrt(2 * math.pi)
        weight = weight / torch.sqrt(self.precision[..., 1])
        return torch.einsum('bl,bla,blax->bx', weight, coeff, values).real

    def _evaluate_joint(self, offsets: list[torch.Tensor]) -> torch.Tensor:
        """Evaluate correlated Gaussians on the two-dimensional grid in small groups of terms."""
        x, p = offsets
        root = self._whitening()
        coeff = self._hermite_coefficients(root)
        orders = coeff.shape[-1]
        size = (4 + 2 * orders) * x.shape[-1] * p.shape[-1] * len(x) * x.dtype.itemsize

        def block(index: torch.Tensor) -> torch.Tensor:
            dx, dp = x[:, index, :, None], p[:, index, None, :]
            r00, r10, r11 = (root[:, index, i, j, None, None] for i, j in ((0, 0), (1, 0), (1, 1)))
            u, v = r00 * dx, r10 * dx + r11 * dp
            exponent = self.exponent[:, index, None, None] - (u**2 + v**2) / 2
            weight = coeff[:, index] * self.prefactor[:, index, None, None]
            if orders == 1:
                return (torch.exp(exponent) * weight).sum(1).real
            left = _hermite_functions(math.sqrt(2) * u, torch.zeros_like(u), orders)[..., 0]
            right = _hermite_functions(math.sqrt(2) * v, exponent, orders)
            return torch.einsum('blax,blac,blcxp->bxp', left, weight, right).real

        index = torch.arange(x.shape[1], device=x.device)
        inputs = (self.precision, self.mean, self.exponent, coeff)
        return _sum_blocks(block, index, _chunk_capacity(x.device, size), inputs)

    def _hermite_coefficients(self, root: torch.Tensor) -> torch.Tensor:
        r"""Coefficients of the normalized Hermite polynomials of each term, with one axis per quadrature.

        The polynomials have the arguments :math:`\sqrt2\,\mathrm{root}\,\delta`. The expansion is exact for any lower
        triangular root and free of large cancellations when :math:`\mathrm{root}^T\mathrm{root}` is close to the real
        part of :math:`P`.
        """
        generating, m = self.generating, self.dim
        batch, nlin = generating.batch_size, generating.nlin
        if not generating.naux:
            return generating.coeff_c.reshape(batch, nlin, *([1] * m))
        coupling = generating.mat_a[..., :m, m:]
        precision = torch.diag_embed(self.precision)
        if self.cross is not None:
            swap = precision.new_tensor([[0, 1], [1, 0]])
            precision = precision + self.cross[..., None, None] * swap
        slope = precision @ coupling
        if root.device.type == 'mps':
            # The root has just one or two rows. Avoid complex triangular solves on MPS.
            last = slope[..., -1, :] / root[..., -1, -1, None]
            scaled = last.unsqueeze(-2)
            if m == 2:
                first = (slope[..., 0, :] - root[..., 1, 0, None] * last) / root[..., 0, 0, None]
                scaled = torch.stack([first, last], -2)
            scaled = scaled / math.sqrt(2)
        else:
            scaled = torch.linalg.solve_triangular(root.mT, slope, upper=True) / math.sqrt(2)
        aux = generating.mat_a[..., m:, m:] - coupling.mT @ slope + scaled.mT @ scaled
        linear = generating.vec_b[..., m:]
        size = _polynomial_degree(generating) + 1
        if m == 2:
            # Derivatives along x + ip and x - ip keep the ket and bra variables apart.
            x, p = scaled.unbind(-2)
            scaled = torch.stack([x + 1j * p, x - 1j * p], dim=-2) / math.sqrt(2)
        if generating.naux > len(generating.aux_shape):
            # A total count couples a block of variables, so expand it together with the polynomial orders.
            zero = scaled.new_zeros(batch, nlin, m, m)
            mat_a = torch.cat([torch.cat([zero, scaled], -1), torch.cat([scaled.mT, aux], -1)], -2)
            vec_b = torch.cat([torch.zeros_like(self.mean), linear], -1)
            terms = BargmannPolyExp._from_tensors(mat_a, vec_b, generating.coeff_c, generating.aux_sizes)
            coeff = _regroup_terms(terms, (-1, 1))._coefficients((size,) * m, (1,) * m)
        else:
            shape = generating.aux_shape
            values = _fock_coefficients(
                aux.reshape(-1, *aux.shape[2:]),
                linear.reshape(-1, linear.shape[-1]),
                linear.new_ones(batch * nlin),
                shape,
            )
            source = generating.coeff_c.reshape(batch * nlin, *shape)
            coeff, error = _contract_orders(source, scaled.reshape(batch * nlin, m, -1), values, size)
            self._record_rounding(coeff, error)
        if m == 2:
            coeff = _rotate_orders(coeff)
        return coeff.reshape(batch, nlin, *((size,) * m))
