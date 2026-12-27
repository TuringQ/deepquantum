r"""Bargmann mathematical representations and numerical helpers.

Quantum states live in :mod:`deepquantum.photonic.state`. This module supplies
polynomial-exponential algebra, Fock and phase-space readout, Gaussian conversion and conditional projection.
Concrete gate and channel representations live with their operation classes.

Variables use free axes followed by auxiliary axes. Density kernels use ket variables
before bra variables. Operator kernels use output variables before input variables.
"""

import math
from collections.abc import Callable, Iterator
from functools import lru_cache
from typing import Any

import torch
from torch.autograd import forward_ad
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

import deepquantum.photonic as dqp

from ..utils import _default_complex_dtype, _validation_values
from .moments import (
    _zero_weight_centered_second,
    check_moment_weight,
    combine_factorial_moments,
    component_centered_moments,
    component_second_moments,
    ladder_photon_second_moments,
    required_factorial_orders,
    single_gaussian_moments,
    weighted_photon_wick,
    wick_moments,
)
from .qmath import quadrature_to_ladder
from .utils import _chunk_capacity, _device_budget, _set_device_budget

# Working-set bound for recurrence indices, coefficients and intermediates.
_max_work_bytes = 256 * 1024**2
_memory_limits: dict[torch.device, int] = {}
# Bound the CPU index and weight tensors retained across calls independently of the active recurrence.
_max_cache_bytes = 64 * 1024**2
_cached_plans = 4


def set_bargmann_memory_limit(device: torch.device | str, nbytes: int | None) -> None:
    """Limit estimated working memory for Bargmann recurrences and conditional kernels on a device.

    The default is 256 MiB. Each recurrence must fit its shared indices and at least one
    term of one sample. Raising this limit permits larger individual events while leaving
    the automatic chunk target set by :func:`deepquantum.photonic.set_chunk_budget` unchanged.
    Total memory use can exceed this limit because results, autograd, cached CPU plans
    and outer batches require additional memory.

    Args:
        device: Target device. An unindexed accelerator sets the default for that device type.
        nbytes: Positive number of bytes. Pass ``None`` to restore the inherited limit or default.
    """
    _set_device_budget(_memory_limits, device, nbytes)


def _memory_limit(device: torch.device) -> int:
    """Resolve the limit independently of the automatic chunk target."""
    return _device_budget(_memory_limits, device, _max_work_bytes)


class BargmannPolyExp:
    r"""A finite sum of polynomial-exponential Bargmann functions.

    A :class:`BargmannPolyExp` represents the function

    .. math::

        \begin{aligned}
            F(z) &= \sum_l P_l(z)\,
                \exp\!\left(\frac12 z^T A^{(l)}_{zz}z + b^{(l)T}_z z\right), \\[6pt]
            P_l(z) &= \sum_k c^{(l)}_k\,
                G_k\!\left(A^{(l)}_{yy},\,b^{(l)}_y + A^{(l)}_{yz}z\right).
        \end{aligned}

    Here :math:`z` are the ``nfree`` free complex variables and :math:`y` are auxiliary
    variables that are differentiated at :math:`y=0`. The renormalized Hermite tensor
    :math:`G_k` is defined by

    .. math::

        \exp\!\left(\frac12 y^T A y + \beta^T y\right)
        = \sum_k G_k(A,\beta)\,\frac{y^k}{\sqrt{k!}}.

    Thus ``coeff_c`` pairs directly with Fock coefficients. A Gaussian kernel is the special
    case with no auxiliary variables.

    By default each auxiliary axis of ``coeff_c`` specifies the derivative order for one variable.
    Entry ``coeff_c[batch, term, k0, k1, ...]`` multiplies
    :math:`\prod_j \partial_{y_j}^{k_j}/\sqrt{k_j!}`, evaluated at :math:`y=0`.
    Variable :math:`y_j` occupies index ``nfree + j`` in ``mat_a`` and ``vec_b``.

    A photon counter can also select a total over several modes. An axis with
    ``aux_sizes[j] = 2*m`` acts on a block of ``m`` ket variables followed by their bra partners.
    Its entry at order :math:`h` selects the sum of normalized derivatives with matching
    ket and bra occupations :math:`(n_1,\ldots,n_m)` and :math:`\sum_i n_i=h`.
    The blocks follow the order of the coefficient axes.

    Conventions:

    * ``A`` is complex symmetric. Quadratic forms use the transpose, not the adjoint.
    * Variables are ordered as all free variables followed by all auxiliary variables.
    * Axis layout: ``mat_a (B, L, N, N)``, ``vec_b (B, L, N)``, ``coeff_c (B, L, *aux_shape)``, where ``B`` is
      the batch axis and ``L`` the axis of a coherent linear superposition (summed over).
    * If ``log_scale`` is present, each term carries an additional real factor
      ``exp(log_scale[b, l])`` to retain small coefficients in single precision.
    * Integrals use the Bargmann measure :math:`d\mu(z)=e^{-|z|^2}d^2z/\pi`.

    Algebraic operations do not modify input coefficients in place.
    Auxiliary axes of length one represent substitution at zero and are eliminated.

    Parameters must be finite. Symmetry is checked against the transpose (not the
    conjugate transpose), with absolute and relative tolerances of 100 dtype eps.

    Args:
        mat_a: Complex symmetric tensor of shape ``(B, L, N, N)``.
        vec_b: Complex tensor of shape ``(B, L, N)``.
        coeff_c: Complex tensor of shape ``(B, L, *aux_shape)`` with one axis per derivative or total count.
        aux_sizes: Number of variables for each auxiliary axis. Use 1 for a derivative or twice the
            number of modes for a total count. By default each axis uses one variable.
    """

    def __init__(
        self,
        mat_a: torch.Tensor,
        vec_b: torch.Tensor,
        coeff_c: torch.Tensor,
        *,
        aux_sizes: tuple[int, ...] | None = None,
    ) -> None:
        if mat_a.ndim != 4 or mat_a.shape[-1] != mat_a.shape[-2]:
            raise ValueError('mat_a must have shape (B, L, N, N)')
        nvar = mat_a.shape[-1]
        if vec_b.shape != mat_a.shape[:-1]:
            raise ValueError('vec_b must have shape (B, L, N), matching mat_a')
        if coeff_c.ndim < 2 or coeff_c.shape[:2] != mat_a.shape[:2]:
            raise ValueError('coeff_c must have shape (B, L, *aux_shape), matching mat_a')
        if coeff_c.ndim - 2 > nvar or any(size == 0 for size in coeff_c.shape):
            raise ValueError('coeff_c must have nonempty axes, with at most one auxiliary axis per variable')
        if aux_sizes is not None:
            if len(aux_sizes) != coeff_c.ndim - 2 or any(
                type(s) is not int or s < 1 or (s != 1 and s % 2) for s in aux_sizes
            ):
                raise ValueError('aux_sizes requires one entry per auxiliary axis, each 1 or a positive even integer')
            if sum(aux_sizes) > nvar:
                raise ValueError('aux_sizes requires more variables than mat_a provides')
        if not (mat_a.is_complex() and mat_a.dtype == vec_b.dtype == coeff_c.dtype):
            raise ValueError('mat_a, vec_b and coeff_c must share one complex dtype')
        if not mat_a.device == vec_b.device == coeff_c.device:
            raise ValueError('mat_a, vec_b and coeff_c must be on the same device')
        for name, value in (('mat_a', mat_a), ('vec_b', vec_b), ('coeff_c', coeff_c)):
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f'{name} must contain only finite values')
        tolerance = 100 * torch.finfo(mat_a.real.dtype).eps
        if not torch.allclose(mat_a, mat_a.mT, atol=tolerance, rtol=tolerance):
            raise ValueError('mat_a must be complex symmetric (mat_a == mat_a.T), not necessarily Hermitian')
        self._set_tensors(mat_a, vec_b, coeff_c, aux_sizes)

    @classmethod
    def _from_tensors(
        cls,
        mat_a: torch.Tensor,
        vec_b: torch.Tensor,
        coeff_c: torch.Tensor,
        aux_sizes: tuple[int, ...] | None = None,
        log_scale: torch.Tensor | None = None,
    ) -> 'BargmannPolyExp':
        """Construct an internal result whose tensor layout and dtype are already established."""
        result = cls.__new__(cls)
        result._set_tensors(mat_a, vec_b, coeff_c, aux_sizes)
        result.log_scale = log_scale
        return result

    def _set_tensors(
        self, mat_a: torch.Tensor, vec_b: torch.Tensor, coeff_c: torch.Tensor, aux_sizes: tuple[int, ...] | None
    ) -> None:
        """Store coefficients, eliminating auxiliary variables with only a zeroth derivative."""
        aux_shape = coeff_c.shape[2:]
        self.aux_sizes = (1,) * len(aux_shape) if aux_sizes is None else tuple(aux_sizes)
        if 1 in aux_shape:
            offset = mat_a.shape[-1] - self.naux
            keep = list(range(offset))
            for order, size in zip(aux_shape, self.aux_sizes, strict=True):
                if order > 1:
                    keep.extend(range(offset, offset + size))
                offset += size
            self.aux_sizes = tuple(size for order, size in zip(aux_shape, self.aux_sizes, strict=True) if order > 1)
            mat_a = mat_a[..., keep, :][..., keep]
            vec_b = vec_b[..., keep]
            coeff_c = coeff_c[(slice(None), slice(None), *(0 if size == 1 else slice(None) for size in aux_shape))]
        self.mat_a, self.vec_b, self.coeff_c = mat_a, vec_b, coeff_c
        self.log_scale: torch.Tensor | None = None

    @property
    def nfree(self) -> int:
        """Number of free variables, excluding the auxiliary derivative variables."""
        return self.nvar - self.naux

    @property
    def batch_size(self) -> int:
        """Size of the batch axis."""
        return self.mat_a.shape[0]

    @property
    def nlin(self) -> int:
        """Number of terms in the linear superposition."""
        return self.mat_a.shape[1]

    @property
    def nvar(self) -> int:
        """Total number of variables."""
        return self.mat_a.shape[-1]

    @property
    def naux(self) -> int:
        """Number of auxiliary variables."""
        return sum(self.aux_sizes)

    @property
    def aux_shape(self) -> tuple[int, ...]:
        """Shape of the auxiliary axes of ``coeff_c``."""
        return tuple(self.coeff_c.shape[2:])

    @property
    def dtype(self) -> torch.dtype:
        """Complex dtype."""
        return self.mat_a.dtype

    @property
    def device(self) -> torch.device:
        """Device."""
        return self.mat_a.device

    def to(self, dtype: torch.dtype | None = None, device: torch.device | str | None = None) -> 'BargmannPolyExp':
        """Convert the complex dtype or device, returning self if neither changes."""
        if dtype is not None and not dtype.is_complex:
            raise ValueError('Bargmann coefficients require a complex dtype')
        if (dtype is None or dtype == self.dtype) and (device is None or torch.device(device) == self.device):
            return self
        mat_a = self.mat_a.to(device=device, dtype=dtype)
        return BargmannPolyExp._from_tensors(
            mat_a,
            self.vec_b.to(device=device, dtype=dtype),
            self.coeff_c.to(device=device, dtype=dtype),
            self.aux_sizes,
            None if self.log_scale is None else self.log_scale.to(mat_a.real),
        )

    def expand_batch(self, batch: int) -> 'BargmannPolyExp':
        """Broadcast a batch axis of size 1 to ``batch``."""
        if self.batch_size == batch:
            return self
        if self.batch_size != 1:
            raise ValueError(f'Cannot broadcast batch size {self.batch_size} to {batch}')
        return BargmannPolyExp._from_tensors(
            self.mat_a.expand(batch, *self.mat_a.shape[1:]),
            self.vec_b.expand(batch, *self.vec_b.shape[1:]),
            self.coeff_c.expand(batch, *self.coeff_c.shape[1:]),
            self.aux_sizes,
            None if self.log_scale is None else self.log_scale.expand(batch, -1),
        )

    def conj(self) -> 'BargmannPolyExp':
        r"""Complex-conjugate all coefficients, giving the kernel :math:`F^\#` of the bra side."""
        return BargmannPolyExp._from_tensors(
            self.mat_a.conj(), self.vec_b.conj(), self.coeff_c.conj(), self.aux_sizes, self.log_scale
        )

    def reorder(self, perm: list[int]) -> 'BargmannPolyExp':
        """Reorder free variables: new variable ``i`` is old variable ``perm[i]``."""
        if sorted(perm) != list(range(self.nfree)):
            raise ValueError('perm must be a permutation of the free variables')
        if list(perm) == list(range(self.nfree)):
            return self
        idx = torch.tensor(list(perm) + list(range(self.nfree, self.nvar)), dtype=torch.long, device=self.device)
        mat_a = self.mat_a[..., idx, :][..., :, idx]
        vec_b = self.vec_b[..., idx]
        return BargmannPolyExp._from_tensors(mat_a, vec_b, self.coeff_c, self.aux_sizes, self.log_scale)

    def _term_scales(self) -> torch.Tensor:
        """Return a real log scale for every term, including unscaled kernels."""
        return self.log_scale if self.log_scale is not None else self.mat_a.real.new_zeros(self.batch_size, self.nlin)

    def tensor_product(self, other: 'BargmannPolyExp') -> 'BargmannPolyExp':
        """Tensor product ``F(x) G(y)``.

        Free variables of ``self`` come first, then those of ``other``. Auxiliary variables follow
        in the same order. Batches broadcast and superposition axes form an outer product.
        """
        if self.dtype != other.dtype or self.device != other.device:
            raise ValueError('Tensor product requires a common dtype and device')
        batch = max(self.batch_size, other.batch_size)
        f, g = self.expand_batch(batch), other.expand_batch(batch)
        l1, l2 = f.nlin, g.nlin
        n1, n2 = f.nvar, g.nvar
        # Either factor can carry the mapped data axis, including a state followed by a fixed gate.
        top = functional.pad(f.mat_a, (0, n2))[:, :, None].expand(-1, -1, l2, -1, -1)
        bottom = functional.pad(g.mat_a, (n1, 0))[:, None].expand(-1, l1, -1, -1, -1)
        mat_a = torch.cat([top, bottom], dim=-2)
        vec_b = torch.cat([f.vec_b[:, :, None].expand(-1, -1, l2, -1), g.vec_b[:, None].expand(-1, l1, -1, -1)], dim=-1)
        d1, d2 = f.aux_shape, g.aux_shape
        coeff_c = f.coeff_c.reshape(batch, l1, 1, *d1, *([1] * len(d2))) * g.coeff_c.reshape(
            batch, 1, l2, *([1] * len(d1)), *d2
        )
        mat_a = mat_a.reshape(batch, l1 * l2, n1 + n2, n1 + n2)
        vec_b = vec_b.reshape(batch, l1 * l2, n1 + n2)
        # Move the right free variables ahead of the left auxiliary variables when both are present.
        if f.naux and g.nfree:
            end_free = n1 + g.nfree
            order = (
                list(range(f.nfree))
                + list(range(n1, end_free))
                + list(range(f.nfree, n1))
                + list(range(end_free, n1 + n2))
            )
            idx = torch.tensor(order, dtype=torch.long, device=f.device)
            mat_a = mat_a[..., idx[:, None], idx]
            vec_b = vec_b[..., idx]
        scale = None
        if f.log_scale is not None or g.log_scale is not None:
            scale = _pair_sums(f._term_scales(), g._term_scales())
        return BargmannPolyExp._from_tensors(
            mat_a, vec_b, coeff_c.reshape(batch, l1 * l2, *d1, *d2), f.aux_sizes + g.aux_sizes, scale
        )

    def _unit_terms(self) -> tuple['BargmannPolyExp', torch.Tensor]:
        r"""Rescale each term of a ket by the exponential part of its norm.

        For :math:`x=(b,b^*)`, the squared norm of :math:`\exp(z^TAz/2+b^Tz)` is proportional to
        :math:`e^{2g}` with

        .. math::

            g = \frac14 x^T \begin{pmatrix} -A & I \\ I & -A^* \end{pmatrix}^{-1} x.

        The coefficient of a normalized state contains a matching factor :math:`e^{-g}`.

        Returns:
            The terms with coefficients :math:`c e^g`, and :math:`-g` with shape ``(B, L)`` to restore them.
            The scales are constants, so derivatives do not pass through them.
        """
        n = self.nfree
        mat_a, vec_b = self.mat_a[..., :n, :n].detach(), self.vec_b[..., :n].detach()
        if self.device.type == 'mps':
            # The two halves of the solution are conjugates. Solve for real and imaginary
            # parts of the first half, since older MPS backends lack complex LU.
            eye = torch.eye(n, dtype=mat_a.real.dtype, device=self.device)
            top = torch.cat([eye - mat_a.real, mat_a.imag], -1)
            bottom = torch.cat([mat_a.imag, eye + mat_a.real], -1)
            matrix = torch.cat([top, bottom], -2)
            x = torch.cat([vec_b.real, -vec_b.imag], -1).unsqueeze(-1)
            solution = torch.linalg.solve_ex(matrix.flatten(0, 1), x.flatten(0, 1))[0].reshape_as(x)
            size = (x * solution).sum((-1, -2)) / 2
        else:
            eye = torch.eye(n, dtype=self.dtype, device=self.device).expand_as(mat_a)
            matrix = torch.cat([torch.cat([-mat_a, eye], -1), torch.cat([eye, -mat_a.conj()], -1)], -2)
            x = torch.cat([vec_b, vec_b.conj()], -1).unsqueeze(-1)
            size = (x * torch.linalg.solve_ex(matrix, x)[0]).sum((-1, -2)).real / 4
        # The contraction itself reports a singular integral.
        size = torch.where(torch.isfinite(size), size, 0)
        shift = size if self.log_scale is None else size + self.log_scale
        coeff_c = self.coeff_c * torch.exp(shift).reshape(*size.shape, *([1] * len(self.aux_sizes)))
        return BargmannPolyExp._from_tensors(self.mat_a, self.vec_b, coeff_c, self.aux_sizes), -size

    def _projector(self, other: 'BargmannPolyExp | None' = None) -> tuple['BargmannPolyExp', torch.Tensor]:
        """Form the kernel of ``|self><other|`` for kets, by default with ``other=self``.

        The product of two small coefficients can underflow although the contraction multiplies it by
        a large exponential. Use unit terms and return the logarithms to add to that exponent.
        """
        ket, ket_scale = self._unit_terms()
        bra, bra_scale = (ket, ket_scale) if other is None else other._unit_terms()
        return ket.tensor_product(bra.conj()), _pair_sums(ket_scale, bra_scale)

    def _joint_ket(self, other: 'BargmannPolyExp') -> 'BargmannPolyExp':
        """Tensor product of two kets without the negligible terms whose coefficients underflow."""
        product = self.tensor_product(other)
        if product.nlin == 1 or product.log_scale is not None:
            return product
        (left, left_scale), (right, right_scale) = self._unit_terms(), other._unit_terms()
        lost = _pair_sums(left_scale, right_scale) < _min_exponent(left_scale.dtype)
        if not _any(lost):
            return product
        weight = left._term_norms(left_scale).unsqueeze(-1) * right._term_norms(right_scale).unsqueeze(-2)
        weight = weight.flatten(-2)
        return product._drop_negligible(lost, weight, weight.amax(-1, keepdim=True))[0]

    def _density_kernel(self, traced: tuple[int, ...] | list[int] = ()) -> 'BargmannPolyExp':
        r"""Form :math:`|\psi\rangle\langle\psi|` for a ket and trace out the selected modes.

        Traced modes cancel only part of the exponent of a term. The rest belongs to the remaining
        modes, and a coefficient that underflows cannot compensate it in a later integral.
        """
        if self.nlin == 1 and not traced:
            return self.tensor_product(self.conj())
        n = self.nfree
        ket, scale = self._unit_terms()
        # The exponents of the remaining modes are bounded by those of the complete ket and bra.
        safe = self.nlin == 1 or len(traced) == n or not _any(2 * scale < _min_exponent(scale.dtype))
        if safe and not traced:
            return self.tensor_product(self.conj())
        product = ket.tensor_product(ket.conj())
        kernel, exponent, prefactor = product._integrate([(w, w + n) for w in traced])
        exponent = exponent + _pair_sums(scale, scale)
        if self.log_scale is not None:
            return kernel._scaled_exponential(exponent, prefactor)
        lost = exponent.real.detach() < _min_exponent(scale.dtype)
        if not safe and _any(lost):
            bound = ket._detached(fill=True)
            coeff_c = bound.tensor_product(bound.conj()).coeff_c
            terms = BargmannPolyExp._from_tensors(kernel.mat_a, kernel.vec_b, coeff_c, kernel.aux_sizes)
            weight = terms._trace_terms(exponent, lost) * prefactor.detach().abs()
            # Overlaps between different terms do not exceed the largest norm.
            largest = ket._term_norms(scale).amax(-1, keepdim=True) ** 2
            kernel, lost = kernel._drop_negligible(lost, weight, largest)
            exponent = exponent.masked_fill(lost, 0)
        return kernel._scale_terms(torch.exp(exponent) * prefactor)

    def _detached(self, fill: bool = False) -> 'BargmannPolyExp':
        """Detach a ket. With ``fill=True``, give terms with zero coefficients the size of the largest one.

        A zero amplitude has no weight, but its derivative can. The largest coefficient bounds both.
        """
        coeff_c = self.coeff_c.detach()
        if fill:
            size = coeff_c.abs().reshape(self.batch_size, self.nlin, -1).amax(-1)
            shape = (*size.shape, *([1] * len(self.aux_sizes)))
            largest = size.amax(-1, keepdim=True).expand_as(size).reshape(shape)
            coeff_c = torch.where((size == 0).reshape(shape), largest + 0j, coeff_c)
        return BargmannPolyExp._from_tensors(self.mat_a.detach(), self.vec_b.detach(), coeff_c, self.aux_sizes)

    def _trace_terms(self, exponent: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
        """Magnitudes of the selected terms in the trace of a density kernel, with zeros for the others."""
        source = self._detached()
        tensors = [x.reshape(-1, 1, *x.shape[2:]) for x in (source.mat_a, source.vec_b, source.coeff_c)]
        exponent, mask = exponent.detach().reshape(-1, 1), selected.reshape(-1)
        with _validation_values(selected) as (_, mapped):
            pass
        # Boolean indexing changes the shape and is not available under vmap.
        if not mapped:
            tensors, exponent = [x[mask] for x in tensors], exponent[mask]
        half = self.nfree // 2
        terms = BargmannPolyExp._from_tensors(*tensors, self.aux_sizes)
        value = terms._contract([(i, i + half) for i in range(half)], exponent).evaluate().abs()
        if not mapped:
            value = value.new_zeros(mask.shape).masked_scatter(mask, value)
        return value.reshape(selected.shape)

    def _term_norms(self, scale: torch.Tensor) -> torch.Tensor:
        """Norms of the unit terms and scales from :meth:`_unit_terms`, using the bound for zero coefficients."""
        source = self._detached(fill=True)
        tensors = (x.reshape(-1, 1, *x.shape[2:]) for x in (source.mat_a, source.vec_b, source.coeff_c))
        terms = BargmannPolyExp._from_tensors(*tensors, self.aux_sizes)
        pairs = [(i, i + self.nfree) for i in range(self.nfree)]
        value = terms.tensor_product(terms.conj())._contract(pairs, 2 * scale.reshape(-1, 1)).evaluate()
        return value.abs().sqrt().reshape(scale.shape)

    def _drop_negligible(
        self, lost: torch.Tensor, weight: torch.Tensor, largest: torch.Tensor
    ) -> tuple['BargmannPolyExp', torch.Tensor]:
        """Clear lost terms with weights below 1e-7 of the largest one and return their mask.

        The linear part of a cleared term would otherwise overflow in later integrals. A lost term with a
        larger weight is kept, and those integrals then report a nonfinite value.
        """
        lost = lost & (weight <= 1e-7 * largest)
        vec_b = self.vec_b.masked_fill(lost.unsqueeze(-1), 0)
        coeff_c = self.coeff_c.masked_fill(lost.reshape(*lost.shape, *([1] * len(self.aux_sizes))), 0)
        return BargmannPolyExp._from_tensors(self.mat_a, vec_b, coeff_c, self.aux_sizes), lost

    def _scale_terms(self, factor: torch.Tensor) -> 'BargmannPolyExp':
        """Multiply the terms by factors of shape ``(B, L)``."""
        coeff_c = self.coeff_c * factor.reshape(*factor.shape, *([1] * len(self.aux_sizes)))
        return BargmannPolyExp._from_tensors(self.mat_a, self.vec_b, coeff_c, self.aux_sizes)

    def _scaled_exponential(self, exponent: torch.Tensor, prefactor: torch.Tensor) -> 'BargmannPolyExp':
        """Keep the real exponential separate until the remaining variables are contracted."""
        shift = exponent.real.detach()
        kernel = self._scale_terms(torch.exp(exponent - shift) * prefactor)
        kernel.log_scale = shift
        return kernel

    def contract(self, pairs: list[tuple[int, int]]) -> 'BargmannPolyExp':
        """Integrate pairs of free variables with the Bargmann measure.

        The remaining free variables keep their relative order.
        """
        return self._contract(pairs)

    def _contract(self, pairs: list[tuple[int, int]], log_scale: torch.Tensor | None = None) -> 'BargmannPolyExp':
        """Integrate pairs of free variables, adding ``log_scale`` of shape ``(B, L)`` to the exponents."""
        kernel, exponent, prefactor = self._integrate(pairs)
        if log_scale is not None:
            exponent = exponent + log_scale
        if self.log_scale is not None and kernel.nfree:
            return kernel._scaled_exponential(exponent, prefactor)
        return kernel._scale_terms(torch.exp(exponent) * prefactor)

    def _integrate(self, pairs: list[tuple[int, int]]) -> tuple['BargmannPolyExp', torch.Tensor, torch.Tensor]:
        """Integrate pairs of free variables, returning the exponents and determinant factors separately."""
        if any(i >= self.nfree or j >= self.nfree for i, j in pairs):
            raise ValueError('Only free variables can be integrated')
        batch, nlin, nvar = self.batch_size, self.nlin, self.nvar
        mat_a = self.mat_a.reshape(batch * nlin, nvar, nvar)
        vec_b = self.vec_b.reshape(batch * nlin, nvar)
        mat_a, vec_b, exponent, prefactor, _ = _contract_exponent(mat_a, vec_b, pairs)
        nkeep = mat_a.shape[-1]
        kernel = BargmannPolyExp._from_tensors(
            mat_a.reshape(batch, nlin, nkeep, nkeep), vec_b.reshape(batch, nlin, nkeep), self.coeff_c, self.aux_sizes
        )
        exponent = exponent.reshape(batch, nlin)
        if self.log_scale is not None:
            exponent = exponent + self.log_scale
        return kernel, exponent, prefactor.reshape(batch, nlin)

    def _term_blocks(self, rows: slice, width: int) -> Iterator['BargmannPolyExp']:
        """Yield views of consecutive terms for a slice of batch rows."""
        for j in range(0, self.nlin, width):
            idx = (rows, slice(j, j + width))
            scale = None if self.log_scale is None else self.log_scale[idx]
            yield self._from_tensors(self.mat_a[idx], self.vec_b[idx], self.coeff_c[idx], self.aux_sizes, scale)

    def _sum_chunks(
        self, capacity: int, evaluate: Callable[..., torch.Tensor], *, projector: bool = False
    ) -> torch.Tensor:
        """Evaluate rows in blocks, forming ket-bra products within each block when computing a ket norm.

        With ``projector=True``, ``evaluate`` receives the product and its scales from :meth:`_projector`.
        """
        rows = max(1, capacity // (self.nlin**2 if projector else self.nlin))
        blocks = []
        for i in range(0, self.batch_size, rows):
            batch = slice(i, i + rows)
            if projector:
                # Include cross terms in ket-major order. A row wider than the budget splits the bra too.
                bras = list(self._term_blocks(batch, capacity))
                kets = self._term_blocks(batch, max(1, capacity // self.nlin))
                kernels = (ket._projector(bra) for ket in kets for bra in bras)
            else:
                kernels = ((part,) for part in self._term_blocks(batch, capacity))
            block = evaluate(*next(kernels))
            for kernel in kernels:
                block = block + evaluate(*kernel)
            blocks.append(block)
        return torch.cat(blocks)

    def to_fock(self, cutoffs: tuple[int, ...]) -> torch.Tensor:
        r"""Fock coefficients :math:`\psi_n=\sum_k c_k G_{(n,k)}(A,b)`, summed over the superposition axis.

        Args:
            cutoffs: Output dimension of each free variable.

        Returns:
            Tensor of shape ``(B, *cutoffs)``.
        """
        cutoffs = tuple(int(x) for x in cutoffs)
        if len(cutoffs) != self.nfree or any(x < 1 for x in cutoffs):
            raise ValueError('One positive cutoff is required for each free variable')
        return self._coefficients(cutoffs, (1,) * self.nfree)

    def _materialize_scales(self) -> 'BargmannPolyExp':
        """Restore scaled coefficients in double precision for recurrences starting at vacuum."""
        kernel = self.to(device='cpu') if self.device.type == 'mps' else self
        kernel = kernel.to(dtype=torch.cdouble)
        return kernel._scale_terms(kernel.log_scale.exp())

    def _coefficients(self, cutoffs: tuple[int, ...], free_sizes: tuple[int, ...]) -> torch.Tensor:
        """Read ordinary Fock axes or the total count of a port and contract the auxiliary axes."""
        if self.log_scale is not None:
            values = self._materialize_scales()._coefficients(cutoffs, free_sizes)
            return values.to(self.dtype).to(self.device)
        batch, nlin, nvar = self.batch_size, self.nlin, self.nvar
        bounds = cutoffs + self.aux_shape
        sizes = free_sizes + self.aux_sizes
        if not bounds:
            return self.coeff_c.sum(1)
        capacity = _coefficient_capacity(bounds, sizes, self.mat_a)
        if batch * nlin > capacity:
            return self._sum_chunks(capacity, lambda part: part._coefficients(cutoffs, free_sizes))
        mat_a = self.mat_a.reshape(batch * nlin, nvar, nvar)
        vec_b = self.vec_b.reshape(batch * nlin, nvar)
        if nvar == len(bounds):
            g = _fock_coefficients(mat_a, vec_b, mat_a.new_ones(batch * nlin), bounds)
        else:
            g = _grouped_coefficients(mat_a, vec_b, bounds, sizes)
        g = g.reshape(batch, nlin, *bounds)
        coeff_c = self.coeff_c.reshape(batch, nlin, *([1] * len(cutoffs)), *self.aux_shape)
        g = g * coeff_c
        if self.aux_sizes:
            g = g.flatten(2 + len(cutoffs)).sum(-1)
        return g.sum(1)

    def evaluate(self) -> torch.Tensor:
        """Value after eliminating all free variables, shape ``(B,)``."""
        if self.nfree:
            raise ValueError('evaluate() requires all free variables to be integrated')
        return self.to_fock(())

    def __repr__(self) -> str:
        return (
            f'BargmannPolyExp(batch={self.batch_size}, nlin={self.nlin}, nfree={self.nfree}, '
            f'aux_shape={self.aux_shape}, dtype={self.dtype})'
        )


def _any(mask: torch.Tensor) -> bool:
    """Check a mask for true entries, including all mapped samples under vmap."""
    with _validation_values(mask) as (values, _):
        return bool(values.any())


def _pair_sums(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Add per-term values of two factors in the term order of their tensor product."""
    return (left.unsqueeze(-1) + right.unsqueeze(-2)).flatten(-2)


def _min_exponent(dtype: torch.dtype) -> float:
    """Smallest exponent of a stored coefficient, leaving a range of e^20 for determinants and moments."""
    return math.log(torch.finfo(dtype).tiny) + 20


# State and gate conversions


def fock_to_bargmann(tensor: torch.Tensor, nvar: int) -> BargmannPolyExp:
    r"""Represent a batched Fock tensor with ``nvar`` axes exactly.

    Use ``coeff_c`` equal to the Fock tensor and

    .. math::

        A = \begin{pmatrix} 0 & I \\ I & 0 \end{pmatrix},
        \qquad b = 0,
        \qquad F(z) = \sum_n c_n\frac{z^n}{\sqrt{n!}}.

    Args:
        tensor: Complex tensor of shape ``(B, d_1, ..., d_nvar)``.
        nvar: Number of Fock axes (free variables).
    """
    if tensor.ndim != nvar + 1:
        raise ValueError('The Fock tensor must have a batch axis plus one axis per variable')
    if not tensor.is_complex() or not bool(torch.isfinite(tensor).all()):
        raise ValueError('Fock coefficients must be finite complex values')
    eye = torch.eye(nvar, dtype=tensor.dtype, device=tensor.device)
    zero = torch.zeros_like(eye)
    mat_a = torch.cat([torch.cat([zero, eye], -1), torch.cat([eye, zero], -1)], -2)
    batch = tensor.shape[0]
    mat_a = mat_a.expand(batch, 1, 2 * nvar, 2 * nvar)
    vec_b = tensor.new_zeros(batch, 1, 2 * nvar)
    return BargmannPolyExp._from_tensors(mat_a, vec_b, tensor.unsqueeze(1))


def vacuum_bargmann(
    nvar: int, dtype: torch.dtype | None = None, device: torch.device | str | None = None
) -> BargmannPolyExp:
    """Get the vacuum kernel :math:`F=1` on ``nvar`` free variables.

    Args:
        nvar: The number of free variables, one per mode for a ket or two per mode for a density operator.
        dtype: The complex dtype of the coefficients. By default, match the current floating-point precision.
        device: The device of the coefficients. Default: ``None``
    """
    if dtype is None:
        dtype = _default_complex_dtype()
    mat_a = torch.zeros(1, 1, nvar, nvar, dtype=dtype, device=device)
    vec_b = torch.zeros(1, 1, nvar, dtype=dtype, device=device)
    coeff_c = torch.ones(1, 1, dtype=dtype, device=device)
    return BargmannPolyExp._from_tensors(mat_a, vec_b, coeff_c)


def gaussian_to_bargmann(
    cov: torch.Tensor, mean: torch.Tensor, den_mat: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Convert Gaussian moments to a Bargmann ket or density kernel.

    Implements the Gaussian moment conversion with the unit and variable conventions below.

    With :math:`s=2\kappa^2/\hbar`, :math:`V=\mathrm{cov}` and :math:`d=\mathrm{mean}`, define

    .. math::

        W = \frac{1}{\sqrt{2}}\begin{pmatrix} I & iI \\ I & -iI \end{pmatrix},
        \qquad J = \begin{pmatrix} 0 & I \\ I & 0 \end{pmatrix}.

    .. math::

        \begin{aligned}
            \Gamma &= sV + I/2, \\[4pt]
            Q &= W\Gamma W^\dagger, \\[4pt]
            \beta &= \sqrt{s}\,Wd.
        \end{aligned}

    The Bargmann coefficients are

    .. math::

        \begin{aligned}
            A &= (I-Q^{-1})J, \\[4pt]
            b &= Q^{-1}\beta, \\[4pt]
            c &= \frac{\exp\!\left(-\beta^\dagger Q^{-1}\beta/2\right)}{\sqrt{\det\Gamma}}.
        \end{aligned}

    Here :math:`Q` is the Husimi covariance matrix, not the scalar Husimi Q function.
    For formal variables :math:`\xi=(z,w)`, the kernel is

    .. math::

        K_\rho(z,w) = c\,\exp\!\left(\frac12 \xi^T A\xi + b^T\xi\right)
        = \sum_{n,m}\rho_{n,m}\frac{z^n w^m}{\sqrt{n!m!}}.

    On the coherent-state diagonal, :math:`z=\alpha^*` and :math:`w=\alpha`.
    Eq.(45) of the paper orders variables as :math:`(w,z)`. Here they are :math:`(z,w)`.
    Thus :math:`A=J A_{\mathrm{paper}}J` and :math:`b=J b_{\mathrm{paper}}`.
    Use :math:`\hbar_{\mathrm{paper}}=\hbar/(2\kappa^2)` with the same moments.
    This explains the right-hand :math:`J` in :math:`A` and its absence in :math:`b`.
    The kernel form is Eq.(51) of the paper.

    See https://arxiv.org/pdf/2504.10455v3 Sections A.1, A.2 and A.4.1,
    Eqs.(45), (51) and (68)-(71).

    Args:
        cov: Real covariance tensor of shape ``(batch, 2M, 2M)`` in ``xxpp`` order.
        mean: Real mean tensor of shape ``(batch, 2M, 1)`` in the same units.
        den_mat: Whether to use density matrix representation. A ket requires pure inputs and fixes
            the vacuum amplitude to be positive. Default: ``True``

    Returns:
        Complex symmetric :math:`A` and complex :math:`b` with shapes ``(batch, 2M, 2M)``
        and ``(batch, 2M)``, and real vacuum probabilities :math:`c` of shape ``(batch,)``.
        The first :math:`M` variables label ket indices and the last :math:`M` label bra indices.
        For a ket, only the first :math:`M` variables are retained and :math:`c` is the vacuum amplitude.
    """
    if cov.ndim != 3 or cov.shape[-1] != cov.shape[-2] or cov.shape[-1] % 2 or cov.shape[-1] == 0:
        raise ValueError('cov must have shape (batch, 2M, 2M), with M > 0')
    if mean.ndim != 3 or mean.shape[-2:] != (cov.shape[-1], 1):
        raise ValueError('mean must have shape (batch, 2M, 1), matching cov')
    if cov.dtype not in (torch.float32, torch.float64) or mean.dtype != cov.dtype or mean.device != cov.device:
        raise ValueError('cov and mean must share a device and float32 or float64 dtype')
    if not bool(torch.isfinite(cov).all() & torch.isfinite(mean).all()):
        raise ValueError('Gaussian moments must be finite')
    try:
        batch = torch.broadcast_shapes(cov.shape[:1], mean.shape[:1])[0]
    except RuntimeError as exc:
        raise ValueError('cov and mean batch dimensions must be broadcastable') from exc
    cov = cov.expand(batch, -1, -1)
    mean = mean.expand(batch, -1, -1)
    identity = torch.eye(cov.shape[-1], dtype=cov.dtype, device=cov.device)
    # Q = W Gamma W^dagger with unitary W. Solve the real Gamma system:
    # this avoids a complex LU factorization (unsupported by PyTorch MPS).
    scale = 2 * dqp.kappa**2 / dqp.hbar
    gamma = scale * cov + identity / 2
    inverse = quadrature_to_ladder(torch.linalg.solve(gamma, identity.expand_as(gamma))) / scale
    beta = quadrature_to_ladder(mean)
    solved_mean = (inverse @ beta).squeeze(-1)
    nmode = cov.shape[-1] // 2
    exchange = identity.roll(nmode, dims=0).to(inverse.dtype)
    mat_a = (identity - inverse) @ exchange
    # A is complex symmetric (transpose, not conjugate transpose).
    mat_a = (mat_a + mat_a.mT) / 2
    log_c = -(torch.linalg.slogdet(gamma)[1] + (beta.squeeze(-1).conj() * solved_mean).sum(-1).real) / 2
    coeff_c = log_c.exp()
    if not den_mat:
        # The block vanishes for a pure state. Relative rounding errors of the moments change the inverse by at most
        # |inverse| |gamma| |inverse| elementwise, which grows with the squeezing. A fixed tolerance would reject
        # pure states with strong squeezing.
        # The exchange matrix moves the top-left inverse block to the ket-bra block.
        # Keep its entrywise bounds so squeezing in one mode cannot mask noise in an independent mode.
        magnitude = inverse.detach().abs()
        size = magnitude[:, :nmode, :] @ quadrature_to_ladder(gamma.detach()).abs() @ magnitude[:, :, :nmode] / scale
        eps = torch.finfo(cov.dtype).eps
        tolerance = 4 * eps * size
        # The kernel is normalizable within a distance of about 1 / |gamma|. Larger errors would spoil the ket.
        limit = 1e-2 / gamma.detach().abs().sum(-1, keepdim=True).amax(-2, keepdim=True)
        tolerance = torch.minimum(tolerance, limit).clamp_min(100 * eps)
        if not bool((mat_a[:, :nmode, nmode:].detach().abs() <= tolerance).all()):
            raise ValueError(
                'A ket requires a pure Gaussian input; set den_mat=True for mixed inputs, '
                'or use double precision for strong squeezing'
            )
        # The positive vacuum amplitude fixes the ket's otherwise undetermined global phase.
        mat_a, solved_mean, coeff_c = mat_a[:, :nmode, :nmode], solved_mean[:, :nmode], coeff_c.sqrt()
    return mat_a, solved_mean, coeff_c


def _gaussian_bargmann(mat_a: torch.Tensor, vec_b: torch.Tensor, coeff_c: torch.Tensor) -> BargmannPolyExp:
    """Add batch and superposition axes to an unbatched Gaussian triple."""
    nvar = mat_a.shape[-1]
    dtype = torch.promote_types(torch.promote_types(mat_a.dtype, vec_b.dtype), coeff_c.dtype)
    return BargmannPolyExp._from_tensors(
        mat_a.to(dtype).reshape(1, 1, nvar, nvar), vec_b.to(dtype).reshape(1, 1, nvar), coeff_c.to(dtype).reshape(1, 1)
    )


def gaussian_channel_to_bargmann(
    matrix_x: torch.Tensor, matrix_y: torch.Tensor, displacement: torch.Tensor | None = None
) -> BargmannPolyExp:
    r"""Construct the Bargmann kernel of a local affine Gaussian channel.

    In ``xxpp`` order the covariance and mean transform as
    :math:`V' = XVX^T + Y` and :math:`\mu' = X\mu + d`. For :math:`N` modes let
    :math:`s=2\kappa^2/\hbar`. The ladder basis change :math:`W` and exchange matrix
    :math:`J` are defined in :func:`gaussian_to_bargmann`. For a vacuum input define

    .. math::

        \begin{aligned}
            \Gamma &= s V'_{\mathrm{vac}} + I/2 = (I+XX^T)/2 + sY, & Q &= W\Gamma W^\dagger, \\
            M &= WXW^\dagger, & \beta &= \sqrt{s}\,Wd.
        \end{aligned}

    Write :math:`u=(z,w)` for the ket and bra output variables and :math:`v=(\alpha,\alpha^*)`
    for the input variables. A coherent input shifts the output mean from :math:`\beta` to
    :math:`\beta+Mv` in the ladder basis. Multiplying its output kernel by
    :math:`e^{\|\alpha\|^2}` removes the coherent-state normalization. The channel kernel is
    :math:`K(u,v)=c\exp(\xi^T A\xi/2+b^T\xi)`, where :math:`\xi=(u,v)` and

    .. math::

        \begin{aligned}
            C &= Q^{-1}M, & h &= Q^{-1}\beta, \\
            A &= \begin{pmatrix}
                (I-Q^{-1})J & C \\ C^T & J-M^T JC
            \end{pmatrix}, &
            b &= \begin{pmatrix} h \\ -M^T Jh \end{pmatrix}, \\
            c &= \frac{\exp(-\beta^\dagger h/2)}{\sqrt{\det\Gamma}}.
        \end{aligned}

    Here :math:`T` denotes transpose and :math:`\dagger` conjugate transpose.
    The scalar :math:`c` is the probability of vacuum output given vacuum input.
    See https://arxiv.org/pdf/2504.10455v3 Eqs.(87)-(89), with the variables reordered
    as above and :math:`\hbar_{\mathrm{paper}}=\hbar/(2\kappa^2)`.

    Args:
        matrix_x: The real matrix :math:`X` of shape :math:`(2N,2N)`.
        matrix_y: The real noise covariance :math:`Y`, with the same shape, dtype and device as ``matrix_x``.
        displacement: The real displacement :math:`d` of shape :math:`(2N,1)`. Default: ``None`` (zero)

    Returns:
        A :class:`BargmannPolyExp` with :math:`4N` free variables, ordered as ket output, bra output,
        ket input and bra input. For occupation multi-indices :math:`n,m,k,l`, its derivatives give

        .. math::

            \langle n|\mathcal E(|k\rangle\langle l|)|m\rangle
            = \frac{\partial_z^n\partial_w^m\partial_\alpha^k\partial_{\alpha^*}^l K(0)}
                   {\sqrt{n!\,m!\,k!\,l!}}.
    """
    if matrix_x.ndim != 2 or matrix_x.shape[0] != matrix_x.shape[1] or matrix_x.shape[0] % 2:
        raise ValueError('matrix_x must have shape (2M, 2M)')
    if matrix_y.shape != matrix_x.shape:
        raise ValueError('matrix_y must match matrix_x')
    if displacement is None:
        displacement = matrix_x.new_zeros(matrix_x.shape[0], 1)
    if displacement.shape != (matrix_x.shape[0], 1):
        raise ValueError('displacement must have shape (2M, 1)')
    identity = torch.eye(matrix_x.shape[0], dtype=matrix_x.dtype, device=matrix_x.device)
    gamma = (identity + matrix_x @ matrix_x.mT) / 2 + (2 * dqp.kappa**2 / dqp.hbar) * matrix_y
    inverse = quadrature_to_ladder(torch.linalg.solve(gamma, identity), symplectic=True)
    transform = quadrature_to_ladder(matrix_x, symplectic=True)
    beta = quadrature_to_ladder(displacement)
    exchange = identity.roll(matrix_x.shape[0] // 2, dims=0).to(inverse.dtype)
    cross = inverse @ transform
    output = (identity - inverse) @ exchange
    input_ = exchange - transform.mT @ exchange @ cross
    mat_a = torch.cat([torch.cat([output, cross], -1), torch.cat([cross.mT, input_], -1)], -2)
    mat_a = (mat_a + mat_a.mT) / 2
    solved = inverse @ beta
    vec_b = torch.cat([solved, -transform.mT @ exchange @ solved], -2).squeeze(-1)
    log_c = -(torch.linalg.slogdet(gamma)[1] + (beta.conj() * solved).sum().real) / 2
    return _gaussian_bargmann(mat_a, vec_b, log_c.exp().to(mat_a.dtype))


def passive_bargmann(unitary: torch.Tensor) -> BargmannPolyExp:
    r"""Get the Bargmann representation of a passive linear-optical gate.

    With the mode unitary :math:`u` defined by :math:`Ua^\dagger U^\dagger = u^T a^\dagger`,
    the kernel is

    .. math::

        K(z,w) = \exp\!\left(z^T u\,w\right).

    Args:
        unitary: The local unitary matrix acting on creation operators.
    """
    if unitary.ndim != 2 or unitary.shape[0] != unitary.shape[1]:
        raise ValueError('A passive mode transformation must be a square matrix')
    unitary = unitary + 0j
    nmode = unitary.shape[-1]
    zero = unitary.new_zeros(nmode, nmode)
    mat_a = torch.cat([torch.cat([zero, unitary], -1), torch.cat([unitary.mT, zero], -1)], -2)
    return _gaussian_bargmann(mat_a, unitary.new_zeros(2 * nmode), unitary.new_ones(()))


# Evolution and conditional projection


def _apply_bargmann(state: BargmannPolyExp, kernel: BargmannPolyExp, positions: list[int]) -> BargmannPolyExp:
    """Contract kernel inputs with the free variables at ``positions`` and put the outputs there.

    ``kernel`` has ``len(positions)`` output variables followed by as many input variables.
    """
    k = len(positions)
    if kernel.nfree != 2 * k:
        raise ValueError('The kernel must have one output and one input variable per position')
    dtype = torch.promote_types(state.dtype, kernel.dtype)
    state, kernel = state.to(dtype=dtype), kernel.to(dtype=dtype, device=state.device)
    joint = kernel.tensor_product(state)
    out = joint.contract([(k + j, 2 * k + p) for j, p in enumerate(positions)])
    current = list(positions) + [q for q in range(state.nfree) if q not in positions]
    return out.reorder([current.index(q) for q in range(state.nfree)])


def _project_pnr(
    polyexp: BargmannPolyExp, nmode: int, den_mat: bool, positions: tuple[int, ...], photons: tuple[int, ...]
) -> BargmannPolyExp:
    """Project validated modes onto Fock outcomes by converting free variables to auxiliary variables.

    Existing auxiliary axes precede the new measured axes. For a density operator, the projection
    acts on both ket and bra variables. Retained variables keep their original order.
    No Fock expansion or normalization of retained modes is performed.
    """
    measured = list(positions)
    if den_mat:
        measured += [p + nmode for p in positions]
        photons = photons * 2
    return _select_pnr_orders(polyexp, measured, photons, (1,) * len(photons))


def _select_pnr_orders(
    source: BargmannPolyExp, measured: list[int], photons: tuple[int, ...], sizes: tuple[int, ...]
) -> BargmannPolyExp:
    """Move measured variables after existing auxiliaries and select one coefficient for each outcome."""
    remaining = [p for p in range(source.nfree) if p not in measured]
    perm = remaining + list(range(source.nfree, source.nvar)) + measured
    bounds = tuple(h + 1 for h in photons)
    orders = source.aux_shape + tuple(bound for bound in bounds if bound > 1)
    active = source.aux_sizes + tuple(s for s, h in zip(sizes, photons, strict=True) if h)
    if orders:
        _coefficient_capacity(orders, active, source.mat_a)
    # The whole selector tensor must fit even when its later evaluation can be split.
    if math.prod(bounds) * source.coeff_c.numel() * source.coeff_c.element_size() > _memory_limit(source.device):
        raise MemoryError('PNR conditioning exceeds the Bargmann working-set limit')
    selector = source.coeff_c.new_zeros(bounds)
    selector[photons] = 1
    coeff_c = source.coeff_c.reshape(*source.coeff_c.shape, *([1] * len(photons))) * selector
    idx = torch.tensor(perm, device=source.device, dtype=torch.long)
    return BargmannPolyExp._from_tensors(
        source.mat_a[..., idx, :][..., idx], source.vec_b[..., idx], coeff_c, source.aux_sizes + sizes, source.log_scale
    )


def _total_photon_probabilities(polyexp: BargmannPolyExp, width: int) -> torch.Tensor:
    r"""Compute total-count weights for photon numbers 0 through ``width - 1``.

    Scale all ket and bra variables by :math:`\sqrt z` before tracing. Each diagonal
    element acquires :math:`z^{\sum_j n_j}`. With :math:`J` swapping the two sides
    and :math:`M=JA`, Gaussian integration gives the generating function of each Gaussian term

    .. math::

        G(z) = \sum_{n\ge 0} p_n z^n =
        c \frac{\exp(\tfrac z2 b^T (I-zM)^{-1} Jb)}{\sqrt{\det(I-zM)}}.

    Matching powers in :math:`zG'(z)=G(z)\sum_{k\ge 1}g_k z^k` gives a triangular system
    with :math:`p_0=c` and :math:`n p_n=\sum_{k=1}^n g_k p_{n-k}`, where
    :math:`2g_k=\operatorname{tr}(M^k)+k b^T M^{k-1}Jb`. Sum the terms after solving.
    """
    if polyexp.log_scale is not None:
        values = _total_photon_probabilities(polyexp._materialize_scales(), width)
        return values.to(polyexp.mat_a.real.dtype).to(polyexp.device)
    if width == 1:
        # Vacuum substitutes zero in each measured variable. Prior outcomes still act on the auxiliaries.
        aux = slice(polyexp.nfree, None)
        vacuum = BargmannPolyExp._from_tensors(
            polyexp.mat_a[..., aux, aux], polyexp.vec_b[..., aux], polyexp.coeff_c, polyexp.aux_sizes
        )
        return vacuum.evaluate().real.unsqueeze(-1)
    if polyexp.naux:
        return polyexp._coefficients((width,), (polyexp.nfree,)).real
    a, b, c = polyexp.mat_a, polyexp.vec_b, polyexp.coeff_c
    capacity = _count_capacity((), (width,), polyexp.nvar, a)
    if polyexp.batch_size * polyexp.nlin > capacity:
        return polyexp._sum_chunks(capacity, lambda part: _total_photon_probabilities(part, width))
    return _single_count_series(a, b, c, width).sum(1).real


def _single_count_series(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, width: int) -> torch.Tensor:
    """Evaluate one count axis without any other open variables."""
    steps, dim = width - 1, a.shape[-1]
    powers = _matrix_powers(a.roll(dim // 2, dims=-2), steps)
    trace = powers.diagonal(dim1=-2, dim2=-1).sum(-1)
    jb = b.roll(dim // 2, dims=-1)
    linear = jb.unsqueeze(-2)
    if steps > 1:
        linear = torch.cat((linear, (powers[..., :-1, :, :] @ jb[..., None, :, None]).squeeze(-1)), dim=-2)
    n = torch.arange(1, width, device=a.device)
    g = (trace + n * (b.unsqueeze(-2) * linear).sum(-1)) / 2
    lower = functional.pad(g, (1, 0))[..., (n[:, None] - n).clamp_min(0)]
    rhs = g * c.unsqueeze(-1)
    probs = torch.linalg.solve_triangular(n.diag() - lower, rhs.unsqueeze(-1), upper=False)
    return torch.cat((c.unsqueeze(-1), probs.squeeze(-1)), dim=-1)


def _coefficient_capacity(bounds: tuple[int, ...], sizes: tuple[int, ...], a: torch.Tensor) -> int:
    """Account for the ordinary Fock axes and total-count axes before building either grid."""
    if sum(sizes) == len(sizes):
        return _recurrence_capacity(bounds, a)
    fock = tuple(n for n, s in zip(bounds, sizes, strict=True) if s == 1)
    counts = tuple(n for n, s in zip(bounds, sizes, strict=True) if s > 1)
    return _count_capacity(fock, counts, sum(sizes), a)


def _count_capacity(fock: tuple[int, ...], counts: tuple[int, ...], dim: int, a: torch.Tensor) -> int:
    """Budget for matrix powers, the triangular solve and products of truncated series."""
    if not fock and len(counts) == 1:
        steps = max(counts[0] - 1, 1)
        shared = 2 * steps**2 * 8
        elements = 3 * steps * (dim**2 + steps)
    else:
        size, grid = math.prod(counts), math.prod(fock)
        shared = 8 * (4 * size**2 + 6 * size * dim) + 80 * grid * len(fock)
        elements = 4 * size * (dim**2 + size)
        if fock:
            # For each target in the widest possible layer we form products of two count series.
            layer = grid // max(fock)
            elements += 4 * grid * size + layer * size * (3 * size + 4 * (len(fock) + 1))
    return _kernel_capacity(a, shared, elements * a.element_size())


def _grouped_coefficients(
    a: torch.Tensor, b: torch.Tensor, bounds: tuple[int, ...], sizes: tuple[int, ...]
) -> torch.Tensor:
    """Temporarily put count blocks after the Fock variables and restore the requested axis order."""
    if len(bounds) == 1:
        return _single_count_series(a, b, a.new_ones(len(a)), bounds[0])
    axes = sorted(range(len(sizes)), key=lambda i: sizes[i] > 1)
    n = sizes.count(1)
    if axes != list(range(len(sizes))):
        offsets = [sum(sizes[:i]) for i in range(len(sizes))]
        order = [offsets[i] + k for i in axes for k in range(sizes[i])]
        a, b = a[:, order, :][:, :, order], b[:, order]
    fock = tuple(bounds[i] for i in axes[:n])
    groups = tuple(sizes[i] for i in axes[n:])
    counts = tuple(bounds[i] for i in axes[n:])
    result = _count_series(a, b, fock, groups, counts)
    return result.permute(0, *(1 + axes.index(i) for i in range(len(axes))))


def _matrix_powers(matrix: torch.Tensor, steps: int) -> torch.Tensor:
    """Return the first positive powers of a matrix, doubling the available range at each step."""
    powers = matrix.unsqueeze(-3)
    while (k := powers.shape[-3]) < steps:
        powers = torch.cat((powers, powers[..., -1:, :, :] @ powers[..., : steps - k, :, :]), dim=-3)
    return powers


def _count_resolvent(
    a: torch.Tensor, sizes: tuple[int, ...], bounds: tuple[int, ...], orders: torch.Tensor
) -> torch.Tensor:
    r"""Coefficients of :math:`R=(I-DA)^{-1}D`, with :math:`D=\bigoplus_i z_i J_i` swapping ket and bra.

    The first degree consists of the blocks of D. For each higher degree, rows in group
    i come from the same rows of JA times the coefficient at the previous order t-e_i.
    The constant term vanishes. Return positive orders in flat grid order.
    """
    batch, dim = a.shape[:2]
    swap, group = [], []
    for i, size in enumerate(sizes):
        start, half = len(swap), size // 2
        swap.extend(range(start + half, start + size))
        swap.extend(range(start, start + half))
        group.extend([i] * size)
    exchange = torch.eye(dim, dtype=a.dtype, device=a.device)[swap]
    matrix = a[:, swap]
    prev = exchange.expand(batch, 1, dim, dim)
    if len(bounds) == 1:
        if bounds[0] == 2:
            return prev
        return torch.cat([prev, _matrix_powers(matrix, bounds[0] - 2)[..., swap]], dim=1)
    strides = torch.tensor([math.prod(bounds[i + 1 :]) for i in range(len(bounds))], device='cpu')
    degrees = orders.sum(-1)
    offsets = torch.zeros_like(degrees)
    layers, targets = [], []
    for degree in range(1, sum(bounds) - len(bounds) + 1):
        ids = torch.where(degrees == degree)[0]
        if degree > 1:
            prev = matrix[:, None] @ prev
        parents = offsets[(ids[:, None] - strides).clamp_min(0)]
        rows = parents[:, group] * dim + torch.arange(dim, device='cpu')
        mask = orders[ids][:, group] == 0
        prev = prev.flatten(1, 2)[:, rows.to(a.device)].masked_fill(mask.to(a.device)[..., None], 0)
        offsets[ids] = torch.arange(len(ids), device='cpu')
        layers.append(prev)
        targets.append(ids)
    return torch.cat(layers, dim=1).index_select(1, torch.cat(targets).argsort().to(a.device))


def _count_series(
    a: torch.Tensor, b: torch.Tensor, bounds: tuple[int, ...], sizes: tuple[int, ...], counts: tuple[int, ...]
) -> torch.Tensor:
    r"""Extract the coefficients of a Gaussian in the remaining Fock variables and the port totals.

    Write the kernel in ordinary variables y and measured pairs x, with cross block C = A_yx.
    Tracing the pairs with one marker per port gives a Gaussian in y with series coefficients
    :math:`A_{yy}+CRC^T` and :math:`b_y+CRb_x`.
    At y=0 apply the Euler derivative to the logarithm of the trace. For each nonzero order t,
    :math:`2g_t=\operatorname{tr}(R_t A_{xx})+|t| b_x^T R_t b_x`, so
    :math:`|t|p_t=\sum_{0<u\le t}g_u p_{t-u}`. The prefactor is applied by the caller.
    """
    batch = a.shape[0]
    n, size = len(bounds), math.prod(counts)
    ap, bp = a[:, n:, n:], b[:, n:]
    orders = torch.cartesian_prod(*(torch.arange(c, device='cpu') for c in counts)).reshape(size, -1)
    r = _count_resolvent(ap, sizes, counts, orders)
    degrees = orders.sum(-1)[1:].to(a.device)
    trace = (r * ap.mT[:, None]).sum((-1, -2))
    linear = (r @ bp[:, None, :, None]).squeeze(-1)
    g = (trace + degrees * (linear * bp[:, None]).sum(-1)) / 2
    # Multiplication of two series uses u and t-u for every u <= t, component by component.
    indices = torch.arange(size, device=a.device)
    diff = indices[:, None] - indices
    valid = diff >= 0
    if len(counts) > 1:
        for column in orders.to(a.device).T:
            valid = valid & (column[:, None] >= column)
    lower = functional.pad(g, (1, 0))[:, diff[1:, 1:].masked_fill(~valid[1:, 1:], 0)]
    p = torch.linalg.solve_triangular(degrees.diag() - lower, g.unsqueeze(-1), upper=False).squeeze(-1)
    p = functional.pad(p, (1, 0), value=1)
    if not n:
        return p.reshape(batch, *counts)
    # The same normalized Fock recurrence now multiplies series. Stack [A | b] so one matrix
    # product collects both contributions before summing the pairs of orders (t-u, u).
    cross = torch.cat([a[:, :n, n:], bp[:, None]], dim=1)
    coeff = a[:, None, :n, n:] @ r @ cross[:, None].mT
    initial = torch.cat([a[:, :n, :n], b[:, :n, None]], dim=-1)
    coeff = torch.cat([initial[:, None], coeff], dim=1).transpose(1, 2)
    convolution = (diff * size + indices).masked_fill(~valid, -1)
    levels, targets = [p[:, None]], [indices[:1]]
    two_back = levels[0]
    for ids, mode, previous, lower, weights, inverse_sqrt in _device_layers(bounds, a):
        quadratic = two_back[:, lower] * weights[..., None]
        linear = levels[-1][:, previous] * inverse_sqrt[:, None]
        products = coeff[:, mode] @ torch.cat([quadratic, linear.unsqueeze(-2)], dim=-2)
        terms = functional.pad(products.flatten(-2), (0, 1))[..., convolution].sum(-1)
        two_back = levels[-1]
        levels.append(terms)
        targets.append(ids)
    order = torch.cat(targets).argsort()
    return torch.cat(levels, dim=1).index_select(1, order).reshape(batch, *bounds, *counts)


def _project_spatial_pnr(
    polyexp: BargmannPolyExp, groups: list[list[int]], photons: tuple[int, ...]
) -> BargmannPolyExp:
    """Select a spatial total by keeping each port's ket and bra variables in one auxiliary block."""
    nmode = polyexp.nfree // 2
    measured = [i + offset for group in groups for offset in (0, nmode) for i in group]
    return _select_pnr_orders(polyexp, measured, photons, tuple(2 * len(group) for group in groups))


def _project_threshold(
    polyexp: BargmannPolyExp, nmode: int, groups: list[list[int]], clicks: tuple[int, ...]
) -> BargmannPolyExp:
    r"""Condition a density kernel on ideal threshold outcomes and discard measured modes.

    A no-click event projects onto vacuum. A click applies the difference between
    a partial trace and a vacuum projection, since :math:`\Pi_1=I-|0\rangle\langle0|`.
    The result is an unnormalized density kernel with at most :math:`2^h`
    times as many terms for :math:`h` clicked modes. Auxiliary derivatives are retained throughout.

    See https://arxiv.org/pdf/2202.04600v2 Eqs.(1)-(4) for the threshold POVM.
    Here the same expansion retains the conditional density operator instead
    of tracing every mode to obtain only its probability.
    """
    vacuum = tuple(wire for group, click in zip(groups, clicks, strict=True) if click == 0 for wire in group)
    polyexp = _project_pnr(polyexp, nmode, True, vacuum, (0,) * len(vacuum))
    remaining = [wire for wire in range(nmode) if wire not in vacuum]
    for group, click in zip(groups, clicks, strict=True):
        if not click:
            continue
        positions = tuple(remaining.index(wire) for wire in group)
        nmode = len(remaining)
        traced = polyexp.contract([(pos, pos + nmode) for pos in positions])
        projected = _project_pnr(polyexp, nmode, True, positions, (0,) * len(group))
        size = traced.mat_a.numel() + traced.vec_b.numel() + traced.coeff_c.numel()
        if 2 * size * traced.mat_a.element_size() > _memory_limit(traced.device):
            raise ValueError('Threshold conditioning exceeds the Bargmann working-set limit')
        polyexp = BargmannPolyExp._from_tensors(
            torch.cat([traced.mat_a, projected.mat_a], dim=1),
            torch.cat([traced.vec_b, projected.vec_b], dim=1),
            torch.cat([traced.coeff_c, -projected.coeff_c], dim=1),
            traced.aux_sizes,
            None
            if traced.log_scale is None and projected.log_scale is None
            else torch.cat([traced._term_scales(), projected._term_scales()], dim=1),
        )
        remaining = [wire for wire in remaining if wire not in group]
    return polyexp


# Moment readout


def _moment_kernel(polyexp: BargmannPolyExp, positions: list[int]) -> BargmannPolyExp:
    r"""Add sources for the normally ordered moment generating function of a density kernel.

    Sources are ordered as creation variables ``s`` followed by annihilation
    variables ``t`` for the selected modes. The generating function is

    .. math::

        \begin{aligned}
            G(s,t) &= \operatorname{Tr}\!\left[\rho e^{s^T a^\dagger}e^{t^T a}\right] \\
                   &= \operatorname{Tr}\!\left[e^{t^T a}\rho e^{s^T a^\dagger}\right] \\
                   &= \int d\mu(\alpha)\,K_\rho(\alpha^*+t,\alpha+s).
        \end{aligned}

    The last equality follows here because left annihilation differentiates
    ket variables and right creation differentiates bra variables. Exponentiating
    these derivatives translates the kernel, including its auxiliary-variable
    couplings. No Fock cutoff is introduced. This function returns the integrand,
    with the sources before the ket and bra variables.
    """
    nmode, nsource = polyexp.nfree // 2, 2 * len(positions)
    mat_a = functional.pad(polyexp.mat_a, (nsource, 0, nsource, 0))
    selected = [p + nmode for p in positions] + positions
    mat_a[..., :nsource, :nsource] = polyexp.mat_a[..., selected, :][..., selected]
    mat_a[..., :nsource, nsource:] = polyexp.mat_a[..., selected, :]
    mat_a[..., nsource:, :nsource] = polyexp.mat_a[..., selected]
    vec_b = torch.cat([polyexp.vec_b[..., selected], polyexp.vec_b], dim=-1)
    return BargmannPolyExp._from_tensors(mat_a, vec_b, polyexp.coeff_c, polyexp.aux_sizes)


def _moment_generating(
    polyexp: BargmannPolyExp, positions: list[int], log_scale: torch.Tensor | None = None
) -> BargmannPolyExp:
    """Integrate :func:`_moment_kernel` to get the normally ordered moment generating function.

    ``log_scale`` holds the scales of a kernel from :meth:`BargmannPolyExp._projector`.
    """
    nmode, nsource = polyexp.nfree // 2, 2 * len(positions)
    pairs = [(nsource + p, nsource + p + nmode) for p in range(nmode)]
    return _moment_kernel(polyexp, positions)._contract(pairs, log_scale)


def _bargmann_derivative(polyexp: BargmannPolyExp, positions: tuple[int, ...]) -> torch.Tensor:
    """Evaluate a selected derivative at zero, retaining all auxiliary derivatives."""
    selected = sorted(set(positions))
    orders = tuple(positions.count(p) for p in selected)
    indices = selected + list(range(polyexp.nfree, polyexp.nvar))
    mat_a, vec_b = polyexp.mat_a[..., indices, :][..., indices], polyexp.vec_b[..., indices]
    factorial = math.prod(math.factorial(order) for order in orders)
    if factorial > torch.finfo(mat_a.real.dtype).max:
        # Absorb sqrt(k!) into each source's k derivatives before evaluating the Hermite coefficients.
        scales = [math.exp(math.lgamma(k + 1) / (2 * k)) for k in orders] + [1.0] * polyexp.naux
        scale = mat_a.real.new_tensor(scales)
        mat_a, vec_b = scale[:, None] * mat_a * scale, vec_b * scale
        factorial = 1
    reduced = BargmannPolyExp._from_tensors(mat_a, vec_b, polyexp.coeff_c, polyexp.aux_sizes)
    values = reduced.to_fock(tuple(order + 1 for order in orders))
    return values[(slice(None), *orders)] * math.sqrt(factorial)


def _annihilation_means(generating: BargmannPolyExp, wires: list[int] | None = None) -> torch.Tensor:
    r"""Read the unnormalized first moments :math:`\mathrm{Tr}(\rho a_i)` from the annihilation sources."""
    nwire = generating.nfree // 2
    if not generating.naux:
        # Each Gaussian term contributes its coefficient times its linear annihilation source.
        linear = generating.vec_b[..., nwire:]
        if wires is not None:
            linear = linear[..., wires]
        return (generating.coeff_c.unsqueeze(-1) * linear).sum(1)
    selected = range(nwire) if wires is None else wires
    return torch.stack([_bargmann_derivative(generating, (nwire + i,)) for i in selected], dim=-1)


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


def _homodyne_moments(
    generating: BargmannPolyExp,
    angles: torch.Tensor,
    powers: list[tuple[int, ...]],
    weight: torch.Tensor,
    *,
    centered: bool,
) -> torch.Tensor:
    r"""Differentiate the quadrature generating function of a possibly non-Gaussian state.

    For distinct modes let :math:`q_i=d_i a_i^\dagger+d_i^*a_i`, with
    :math:`d_i=e^{i\phi_i}\sqrt{\hbar}/(2\kappa)`. Normal ordering gives

    .. math::

        \operatorname{Tr}(\rho e^{u^T q}) =
        e^{\sum_i |d_i|^2 u_i^2/2} G(d u, d^* u),

    where the arguments of the normal generating function G are elementwise products.
    Auxiliary variables and their derivative coefficients retain their original order.
    Centering multiplies this function by :math:`e^{-u^T\langle q\rangle}` using the mean of the whole state.
    """
    scale = _vacuum_std()
    phase = torch.exp(1j * angles)
    sources = torch.cat([phase.diag(), phase.conj().diag()])
    projected = _quadrature_sources(generating, sources, scale)
    if centered:
        first = 2 * (_annihilation_means(generating) * (scale * phase.conj())).real
        denominator = torch.where(weight == 0, torch.ones_like(weight), weight)
        mean = first / denominator[:, None]
        projected.vec_b = projected.vec_b - functional.pad(mean[:, None, :], (0, generating.naux))
    if not generating.naux:
        moments = wick_moments(projected.mat_a, projected.vec_b, powers) * projected.coeff_c.unsqueeze(-1)
        return moments.sum(1).real
    indices = [tuple(i for i, n in enumerate(row) for _ in range(n)) for row in powers]
    return torch.stack([_bargmann_derivative(projected, term) for term in indices], dim=-1).real


def _generating_weight(generating: BargmannPolyExp) -> torch.Tensor:
    r"""Evaluate the state weight :math:`G(0, 0) = \operatorname{Tr}\rho` of a moment generating function."""
    if not generating.naux:
        # Each Gaussian term equals its coefficient at the origin.
        return generating.coeff_c.sum(1).real
    return _bargmann_derivative(generating, ()).real


def _photon_number_moments(
    generating: BargmannPolyExp,
    powers: list[tuple[int, ...]] | None,
    weight: torch.Tensor,
    *,
    normal_ordered: bool,
    centered: bool,
    normalize: bool,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    r"""Compute joint photon-number moments from :func:`_moment_generating`.

    Paired derivatives of the same generating function give the unnormalized factorial moment

    .. math::

        \left.\left(\prod_i \partial_{s_i}^{k_i}\partial_{t_i}^{k_i}\right)
        G(s,t)\right|_{s=t=0}
        = \operatorname{Tr}\!\left[\rho \prod_i (\hat a_i^\dagger)^{k_i}\hat a_i^{k_i}\right].
    """
    nwire = generating.nfree // 2
    weight_real = weight.real
    out_dtype = weight_real.dtype

    def eval_factorial(
        gen: BargmannPolyExp, w_eval: torch.Tensor, orders: list[tuple[int, ...]]
    ) -> dict[tuple[int, ...], torch.Tensor]:
        if not gen.naux:
            paired = [order + order for order in orders]
            vals = weighted_photon_wick(gen.mat_a, gen.vec_b, paired, gen.coeff_c).sum(1)
            return {order: vals[..., idx] for idx, order in enumerate(orders)}
        result: dict[tuple[int, ...], torch.Tensor] = {}
        for order in orders:
            positions = tuple(i for i, k in enumerate(order) for _ in range(k)) + tuple(
                i + nwire for i, k in enumerate(order) for _ in range(k)
            )
            result[order] = w_eval.to(gen.dtype) if not positions else _bargmann_derivative(gen, positions)
        return result

    if powers is None:
        check_moment_weight(weight_real, normalize)
        if not generating.naux:
            return component_second_moments(
                *ladder_photon_second_moments(generating.mat_a, generating.vec_b),
                generating.coeff_c,
                weight_real,
                normal_ordered=normal_ordered,
                centered=centered,
                normalize=normalize,
            )
        orders: list[tuple[int, ...]] = []
        unit_orders = [tuple(1 if j == i else 0 for j in range(nwire)) for i in range(nwire)]
        sq_orders = [tuple(2 if j == i else 0 for j in range(nwire)) for i in range(nwire)]
        orders.extend(unit_orders)
        orders.extend(sq_orders)
        pair_orders: dict[tuple[int, int], tuple[int, ...]] = {}
        for i in range(nwire):
            for j in range(i + 1, nwire):
                pair = tuple(1 if m in (i, j) else 0 for m in range(nwire))
                pair_orders[(i, j)] = pair
                orders.append(pair)
        fmap = eval_factorial(generating, weight, orders)
        first = torch.stack([fmap[u].real for u in unit_orders], dim=-1)
        g2 = first.new_zeros(first.shape[0], nwire, nwire)
        for i in range(nwire):
            g2[:, i, i] = fmap[sq_orders[i]].real
            for j in range(i + 1, nwire):
                val = fmap[pair_orders[(i, j)]].real
                g2[:, i, j] = val
                g2[:, j, i] = val
        if normal_ordered:
            second = g2
        elif centered:
            denom = torch.where(weight_real == 0, torch.ones_like(weight_real), weight_real)
            second = (g2 - first.unsqueeze(-1) * (first / denom[:, None]).unsqueeze(-2)) + first.diag_embed()
            if not normalize and bool((weight_real == 0).any()):
                second = _zero_weight_centered_second(second, weight_real, g2 + first.diag_embed(), first)
        else:
            second = g2 + first.diag_embed()
        if normalize:
            second = second / weight_real[:, None, None]
            first = first / weight_real[:, None]
        return second, first

    if not generating.naux and generating.nlin == 1:
        check_moment_weight(weight_real, normalize)
        return single_gaussian_moments(
            generating.mat_a[:, 0],
            generating.vec_b[:, 0],
            weight_real,
            powers,
            centered=centered,
            normal_ordered=normal_ordered,
            normalize=normalize,
            out_dtype=out_dtype,
        )

    if not generating.naux and centered:
        return component_centered_moments(
            generating.mat_a, generating.vec_b, generating.coeff_c, powers, normalize=normalize, out_dtype=out_dtype
        )
    gen_eval = generating
    if not normal_ordered and out_dtype == torch.float32 and generating.device.type != 'mps':
        gen_eval = generating.to(dtype=torch.complex128)
    # Central moments cancel terms of order mean**k, so a relative weight error eps becomes an absolute
    # error of about eps * mean**k. Take the weight G(0, 0) from the same generating function and
    # precision as the factorial moments instead of upcasting the lower-precision state weight.
    w_eval = _generating_weight(gen_eval)
    factorial_orders = required_factorial_orders(powers, normal_ordered=normal_ordered, centered=centered)
    fmap = eval_factorial(gen_eval, w_eval, factorial_orders)
    return combine_factorial_moments(
        fmap, powers, w_eval, normal_ordered=normal_ordered, centered=centered, normalize=normalize
    ).to(out_dtype)


# Phase-space readout

# A block of pairs below this size is evaluated without looking for negligible terms.
_MIN_SCREENED_TERMS = 1024
# Orders contracted together. A block balances the working memory and the size of the matrix products.
_ORDER_BLOCK = 32


def _quadrature_density(
    kernel: BargmannPolyExp, den_mat: bool, wire: int, phi: Any, grid: torch.Tensor
) -> torch.Tensor:
    r"""Evaluate the density of :math:`x\cos\phi+p\sin\phi` in one mode, with shape ``(batch, len(grid))``."""
    phi = torch.as_tensor(phi, dtype=grid.dtype, device=grid.device).reshape(())
    # Older Metal kernels give incorrect complex gradients even when the density is accurate.
    if kernel.device.type == 'mps' and _needs_complex_grad(kernel, phi):
        cpu = kernel.to(device='cpu').to(dtype=torch.cdouble)
        return _quadrature_density(cpu, den_mat, wire, phi.cpu().double(), grid.cpu().double()).float().to(grid.device)
    phase = torch.exp(1j * phi)
    if not den_mat and kernel.nfree == 1:
        return _pure_density(kernel, phase, grid)
    sources = torch.stack([phase, phase.conj()]).unsqueeze(-1)
    if kernel.naux:
        # Stable polynomial coefficients also need the conjugate quadrature, which is integrated out.
        sources = torch.cat([sources, sources * torch.tensor([[1j], [-1j]], device=grid.device)], dim=-1)
    return _phase_space_sum(kernel, den_mat, wire, sources, (grid,))


def _wigner_function(
    kernel: BargmannPolyExp, den_mat: bool, wire: int, xvec: torch.Tensor, pvec: torch.Tensor
) -> torch.Tensor:
    r"""Evaluate the Wigner function of one mode, with shape ``(batch, len(xvec), len(pvec))``.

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

    **Auxiliary derivatives.** With :math:`\delta=r-\mu`, :math:`P=V^{-1}` and :math:`D=PC`, the
    dependence on :math:`y` is
    :math:`\exp(\delta^TDy+\tfrac12y^T(A_{yy}-C^TPC)y+b_y^Ty)`. For any scales :math:`\nu_j`,

    .. math::

        e^{\delta_jd_j} = e^{\nu_j^2d_j^2/2}\sum_a\frac{\mathrm{He}_a(\delta_j/\nu_j)}{\sqrt{a!}}
            \frac{(\nu_jd_j)^a}{\sqrt{a!}},

    so the :math:`y` derivatives reduce to one set of coefficients per term, independent of the grid.
    The scale :math:`\nu_j^2=1/(2\operatorname{Re}P_{jj})` turns the polynomials times the Gaussian into orthonormal
    Hermite functions, whose coefficients are bounded by the norm of the Wigner function.

    **Stable coefficients.** For a Fock state :math:`\ket n`, applying the derivatives along :math:`x` and
    :math:`p` in turn produces intermediate values of order :math:`2^n`. Each direction mixes the ket and bra
    variables. The combinations :math:`x\pm ip` separate them, as for the Laguerre functions of the matrix
    elements :math:`\ket m\bra n`. We form the coefficients for :math:`x\pm ip` and map them to :math:`(x,p)`
    by one orthogonal matrix for each total order. The density of one quadrature uses the same coefficients
    and integrates the conjugate quadrature analytically.

    **Exponents.** The coefficient, the overlap of ket and bra and the interference of distant peaks contribute large
    exponents of both signs. Their sum is bounded, so it is formed before taking the exponential.
    """
    # Interference exponents can cancel by hundreds of units. Prepare the Gaussian
    # factors in double precision, retaining the separable grid product on Metal.
    if kernel.device.type == 'mps' and (kernel.log_scale is not None or _needs_complex_grad(kernel)):
        kernel = kernel.to(device='cpu').to(dtype=torch.cdouble)
    sources = torch.tensor([[1, 1j], [1, -1j]], dtype=kernel.dtype, device=kernel.device)
    return _phase_space_sum(kernel, den_mat, wire, sources, (xvec, pvec))


def _characteristic_function(
    kernel: BargmannPolyExp, den_mat: bool, points: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Evaluate :math:`\operatorname{Tr}(\rho\,e^{iw^T\hat r})` of one mode for :math:`[\hat q,\hat p]=i`.

    The coefficients :math:`C_{mn}` for :math:`x\pm ip` in :func:`_wigner_function` are those of an operator with
    finitely many photons. The Fourier transform of its Laguerre functions gives the elements of a displacement,

    .. math::

        \operatorname{Tr}(\rho\,e^{iw^T\hat r}) = c\,e^{E+iw^T\mu}\sum_{mn}C_{mn}\bra m D(\beta)\ket n,

    where :math:`|\beta|^2=w^TVw`. These elements are bounded by one, unlike the monomials of the expanded
    polynomial, which cancel at high photon numbers. Their common factor :math:`e^{-|\beta|^2/2}` underflows
    along a strongly antisqueezed quadrature, so only its logarithm is formed.

    Args:
        kernel: The kernel of a one-mode ket or density operator.
        den_mat: Whether the kernel represents a density operator.
        points: The real arguments :math:`w` for :math:`\hat r=(\hat q,\hat p)`, with shape ``(npoints, 2)``.

    Returns:
        A real logarithm without derivatives and a complex factor, both with shape ``(batch, npoints)``.
        The result is ``torch.exp(log_scale) * factor``.
    """
    # Only the coefficients of a single ket term are needed, not their products with the conjugate ones.
    factored = not den_mat and kernel.nlin == 1 and 0 < kernel.naux == len(kernel.aux_shape)
    if den_mat:
        density, log_scale = kernel, kernel._term_scales()
    elif factored:
        # The exponents do not depend on the coefficients. Keep all auxiliaries with the smallest placeholder.
        unit = kernel.coeff_c.new_ones(()).expand(kernel.batch_size, 1, *([2] * kernel.naux))
        unit = BargmannPolyExp._from_tensors(kernel.mat_a, kernel.vec_b, unit, kernel.aux_sizes)
        density, log_scale = unit.tensor_product(unit.conj()), 2 * kernel._term_scales()
    else:
        density, log_scale = kernel._projector()
    points = points.to(kernel.mat_a.real).mT + 0j
    sources = torch.tensor([[1, 1j], [1, -1j]], dtype=kernel.dtype, device=kernel.device)
    rounding, exponents, factors = [], [], []
    for part in torch.arange(density.nlin, device=kernel.device).split(_block_size(density, True, ())):
        moment = _moment_kernel(_select_terms(density, part), [0])
        generating, exponent, prefactor = moment._integrate([(2, 3)])
        generating = _quadrature_sources(generating, sources, 0.5**0.5)
        terms = _GaussianTerms(generating, exponent, prefactor, log_scale[:, part], rounding)
        root = terms._whitening()
        coeff = terms._projector_coefficients(root, kernel) if factored else terms._ladder_coefficients(root)
        first, second = torch.linalg.solve_triangular(root.mT, points, upper=True).unbind(-2)
        plus, minus = first + 1j * second, first - 1j * second
        elements, scale = _displacement_elements(1j * minus, 1j * plus, plus * minus, coeff.shape[-1])
        elements = coeff.unsqueeze(2) * elements
        largest = _largest_exponent(scale, elements, (-2, -1))
        factors.append(prefactor.unsqueeze(-1) * (elements * torch.exp(scale - largest)).sum((-2, -1)))
        exponent = terms.exponent.unsqueeze(-1) + 1j * (terms.mean @ points) - plus * minus / 2
        exponents.append(exponent + largest[..., 0, 0])
    _check_rounding(rounding)
    exponent, factor = torch.cat(exponents, dim=1), torch.cat(factors, dim=1)
    largest = _largest_exponent(exponent.real, factor, (1,))
    return largest.squeeze(1), (factor * torch.exp(exponent - largest)).sum(1)


def _largest_exponent(exponent: torch.Tensor, factor: torch.Tensor, dim: tuple[int, ...]) -> torch.Tensor:
    """Get the logarithm of the largest product ``exp(exponent) * factor``, or zero if all products vanish."""
    largest = (exponent.detach() + factor.detach().abs().log()).amax(dim, keepdim=True)
    return torch.where(largest == -torch.inf, 0, largest)


def _displacement_elements(
    raising: torch.Tensor, lowering: torch.Tensor, square: torch.Tensor, size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Evaluate :math:`e^{|\beta|^2/2}\bra m D(\beta)\ket n` for ``size`` levels as ``values * exp(log_scale)``.

    For :math:`m\geq n` and :math:`d=m-n`, the elements are
    :math:`\sqrt{n!/m!}\,\beta^dL_n^{(d)}(|\beta|^2)`. Those with :math:`m<n` have
    :math:`-\beta^*` in place of :math:`\beta`. The recurrence in the lower level at fixed :math:`d` acts on these
    normalized elements and moves their growth to the logarithm.

    Args:
        raising: The amplitude :math:`\beta`.
        lowering: The amplitude :math:`-\beta^*`.
        square: The square :math:`|\beta|^2`, which is complex for the interference of two kernels.
        size: The number of levels.
    """
    square = square.unsqueeze(-1)
    if size == 1:
        return torch.ones_like(square).unsqueeze(-1), torch.zeros_like(square.real).unsqueeze(-1)
    d = torch.arange(size, dtype=square.real.dtype, device=square.device)
    unit = square.detach().abs().sqrt().clamp_min(1)
    raising, lowering = (
        torch.cat([torch.ones_like(square), (x.unsqueeze(-1) / unit).expand(*x.shape, size - 1)], -1).cumprod(-1)
        for x in (raising, lowering)
    )
    current = torch.ones_like(raising)
    previous, log_scale = torch.zeros_like(current), d * unit.log() - torch.lgamma(d + 1) / 2
    values, scales = [current], [log_scale]
    for k in range(size - 1):
        following = (2 * k + 1 + d - square) * current - torch.sqrt(k * (k + d)) * previous
        following = following / torch.sqrt((k + 1) * (k + 1 + d))
        growth = torch.maximum(following.detach().abs(), current.detach().abs())
        previous, current, log_scale = current / growth, following / growth, log_scale + growth.log()
        values.append(current)
        scales.append(log_scale)
    row = torch.arange(size, device=square.device)[:, None]
    lower, distance = torch.minimum(row, row.mT), (row - row.mT).abs()
    power = torch.where(row >= row.mT, raising[..., distance], lowering[..., distance])
    values, scales = (torch.stack(x, dim=-2)[..., lower, distance] for x in (values, scales))
    return values * power, scales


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
        coeff = self._ladder_coefficients(root)
        if self.dim == 2 and self.generating.naux:
            coeff = _rotate_orders(coeff.flatten(0, 1)).reshape(coeff.shape)
        return coeff

    def _auxiliary_forms(self, root: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get the linear forms of the auxiliaries in the expansion variables, and their remaining exponent.

        With two quadratures the expansion variables are x + ip and x - ip in whitened coordinates.
        """
        generating, m = self.generating, self.dim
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
        if m == 2:
            # Derivatives along x + ip and x - ip keep the ket and bra variables apart.
            x, p = scaled.unbind(-2)
            scaled = torch.stack([x + 1j * p, x - 1j * p], dim=-2) / math.sqrt(2)
        return scaled, aux, generating.vec_b[..., m:]

    def _projector_coefficients(self, root: torch.Tensor, ket: BargmannPolyExp) -> torch.Tensor:
        """Expand a single ket term and form the coefficients of its projector.

        The form along x + ip contains only the ket auxiliaries, and the one along x - ip only their conjugates.
        """
        batch, n = ket.batch_size, ket.naux
        scaled, aux, linear = self._auxiliary_forms(root)
        values = _fock_coefficients(aux[:, 0, :n, :n], linear[:, 0, :n], linear.new_ones(batch), ket.aux_shape)
        source = ket.coeff_c.reshape(batch, *ket.aux_shape)
        coeff, error = _contract_orders(source, scaled[:, 0, :1, :n], values, _polynomial_degree(ket) + 1)
        norm = torch.linalg.vector_norm(coeff.detach(), dim=-1)
        self.rounding.append((2 * error * norm, norm**2))
        return (coeff.unsqueeze(-1) * coeff.conj().unsqueeze(-2)).unsqueeze(1)

    def _ladder_coefficients(self, root: torch.Tensor) -> torch.Tensor:
        """Get the coefficients of each term in the expansion variables of :meth:`_auxiliary_forms`."""
        generating, m = self.generating, self.dim
        batch, nlin = generating.batch_size, generating.nlin
        if not generating.naux:
            return generating.coeff_c.reshape(batch, nlin, *([1] * m))
        scaled, aux, linear = self._auxiliary_forms(root)
        size = _polynomial_degree(generating) + 1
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
        return coeff.reshape(batch, nlin, *((size,) * m))


# Conditional Fock readout for Gaussian states


def conditional_fock(
    cov: torch.Tensor,
    mean: torch.Tensor,
    wires: tuple[int, ...],
    herald: tuple[int, ...],
    cutoff: int,
    den_mat: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Return an unnormalized PNR conditional tensor and its marginal event probability.

    PNR projection follows Eqs.(22), (25) and (28). For density matrices,
    apply it on both sides as in Eq.(8).

    With measured modes :math:`H`, retained modes :math:`R` and photon pattern :math:`h`, projection gives

    .. math::

        \begin{aligned}
            \widetilde\psi_n &= \psi_{(h,n)}, \\[4pt]
            \widetilde\rho_{n,m} &= \rho_{(h,n),(h,m)}, \\[4pt]
            p_h &= \langle h|\operatorname{Tr}_R(\rho)|h\rangle.
        \end{aligned}

    The tuples above illustrate an H,R reordering. Returned axes retain their
    original mode order. Gaussian marginal moments are obtained by selecting
    the measured ``xxpp`` rows/columns, then converting that marginal afresh.
    Selecting a subblock of the full Bargmann A would instead project the other
    modes onto vacuum, and would not compute a partial trace.

    See https://arxiv.org/pdf/2504.10455v3 Sections 2.1 and 3.1, Eqs.(8), (22), (25) and (28).
    See https://the-walrus.readthedocs.io/en/latest/gbs.html for Gaussian marginals.

    Args:
        cov: Batched xxpp covariances, shape ``(batch, 2M, 2M)``.
        mean: Batched xxpp means, shape ``(batch, 2M, 1)``.
        wires: Validated, unique measured mode indices, in herald order.
        herald: Nonnegative integer photon numbers, one for each measured mode.
        cutoff: The Fock space truncation for readout.
        den_mat: Whether to use density matrix representation. A ket requires every Gaussian input
            in the batch to be pure. Default: ``False``

    Returns:
        Conditional Fock tensor (batch first, ket axes before bra axes), event
        probabilities of shape ``(batch,)``.
        Probabilities are computed from measured marginal moments and do not
        depend on the output cutoff. No normalization is applied.
    """
    mat_a, vec_b, coeff_c = gaussian_to_bargmann(cov, mean, den_mat=den_mat)
    nmode = cov.shape[-1] // 2
    selected = dict(zip(wires, herald, strict=True))
    bounds = tuple(selected[i] + 1 if i in selected else cutoff for i in range(nmode))
    indices = tuple(selected.get(i, slice(None)) for i in range(nmode))
    if not den_mat:
        state = _fock_coefficients(mat_a, vec_b, coeff_c, bounds, indices)
    elif nmode - len(wires) == 1:
        state = _single_mode_density(mat_a, vec_b, coeff_c, wires, herald, cutoff)
    else:
        state = _fock_coefficients(mat_a, vec_b, coeff_c, bounds * 2, indices * 2)
    if not wires:
        probability = torch.ones_like(coeff_c)
    else:
        # p_h = (rho_H)_{h,h} sums over all retained occupations, independent of output cutoff.
        marginal = list(wires) + [i + nmode for i in wires]
        mat_a_marginal, vec_b_marginal, coeff_c_marginal = gaussian_to_bargmann(
            cov[:, marginal][:, :, marginal], mean[:, marginal]
        )
        probability = _fock_coefficients(
            mat_a_marginal, vec_b_marginal, coeff_c_marginal, tuple(h + 1 for h in herald) * 2, herald * 2
        ).real
    return state, probability


def _single_mode_density(
    mat_a: torch.Tensor,
    vec_b: torch.Tensor,
    coeff_c: torch.Tensor,
    wires: tuple[int, ...],
    herald: tuple[int, ...],
    cutoff: int,
) -> torch.Tensor:
    r"""Extract one remaining mode via a finite polynomial times a two-variable Gaussian.

    Let :math:`x=(z,w)` be the retained ket/bra variables and :math:`y` the measured ones.
    With :math:`K=A_{HH}`, :math:`L=A_{HR}` and :math:`G(x)=c e^{x^T A_{RR}x/2+b_R^Tx}`,

    .. math::

        \begin{aligned}
            K_\rho(x,y) &= G(x)\,\exp\!\left(\frac12 y^T K y + (b_H+Lx)^T y\right) \\[6pt]
                &= G(x)\sum_q P_q(x)\frac{y^q}{\sqrt{q!}}.
        \end{aligned}

    The recurrence above, now with polynomial-valued linear terms, yields

    .. math::

        P_{q+e_i}(x) = \frac{[b_{H,i}+(Lx)_i]P_q(x)
            + \sum_j K_{ij}\sqrt{q_j}\,P_{q-e_j}(x)}{\sqrt{q_i+1}},
        \qquad P_0 = 1.

    PNR projection selects :math:`q=(h,h)`, so the conditional kernel is :math:`G(x)P_{(h,h)}(x)`.
    The polynomial has total degree at most :math:`D=2\sum_j h_j`.
    Derived by replacing the linear term in Eq.(57) of the paper, with a polynomial.
    Projection follows Eq.(25) on each density-kernel side. The polynomial
    recurrence and factorial convolution are local derivations, not numbered
    equations quoted from the paper.

    See https://arxiv.org/pdf/2504.10455v3 Sections 3.1 and A.3.1, Eqs.(25) and (57).
    """
    nmode = mat_a.shape[-1] // 2
    keep = next(i for i in range(nmode) if i not in wires)
    measured = list(wires) + [i + nmode for i in wires]
    output = [keep, keep + nmode]
    photons = herald * 2
    degree = sum(photons)
    bounds = tuple(h + 1 for h in photons)
    batch = mat_a.shape[0]
    capacity = min(
        _recurrence_capacity(bounds, mat_a, (degree + 1) ** 2),
        _recurrence_capacity((cutoff, cutoff), mat_a),
    )
    if batch > capacity:
        return torch.cat(
            [
                _single_mode_density(a, b, c, wires, herald, cutoff)
                for a, b, c in zip(mat_a.split(capacity), vec_b.split(capacity), coeff_c.split(capacity), strict=True)
            ]
        )
    mat_a_measured = mat_a[:, measured][:, :, measured]
    mat_a_cross = mat_a[:, measured][:, :, output]
    vec_b_measured = vec_b[:, measured]
    # poly[..., u, v] stores ordinary monomial coefficients of z^u w^v, with P_0 = 1.
    poly = mat_a.new_ones(batch, 1, 1, 1)
    poly = functional.pad(poly, (0, degree, 0, degree))
    old_poly = poly
    layers = _device_layers(bounds, mat_a) if bounds else ()
    for _, mode, previous, lower, weights, inverse_sqrt in layers:
        before = poly[:, previous]
        # Shifts multiply P by z or w in (b_H + L x) P.
        linear_z = functional.pad(before[:, :, :-1, :], (0, 0, 1, 0))
        linear_w = functional.pad(before[:, :, :, :-1], (1, 0, 0, 0))
        current = (
            mat_a_cross[:, mode, 0, None, None] * linear_z
            + mat_a_cross[:, mode, 1, None, None] * linear_w
            + vec_b_measured[:, mode, None, None] * before
        ) * inverse_sqrt[None, :, None, None]
        for j in range(len(photons)):
            current = current + (mat_a_measured[:, mode, j] * weights[:, j])[..., None, None] * old_poly[:, lower[:, j]]
        old_poly, poly = poly, current
    polynomial = poly[:, -1]
    base = _fock_coefficients(mat_a[:, output][:, :, output], vec_b[:, output], coeff_c, (cutoff, cutoff))
    # If P = sum p_uv z^u w^v and base_nm are normalized Fock coefficients of G,
    # result_nm = sum_{u<=n,v<=m} p_uv base_{n-u,m-v} sqrt(n! m! / ((n-u)! (m-v)!)).
    # lgamma(n + 1) = log(n!) supplies this change-of-basis factor stably.
    factorial = torch.lgamma(torch.arange(cutoff, dtype=mat_a.real.dtype, device=mat_a.device) + 1)
    result = mat_a.new_zeros(batch, cutoff, cutoff)
    for u in range(min(degree + 1, cutoff)):
        for v in range(min(degree - u + 1, cutoff)):
            # Do not skip terms based on a currently zero trainable displacement.
            factors = torch.exp(
                (factorial[u:] - factorial[: cutoff - u])[:, None] / 2
                + (factorial[v:] - factorial[: cutoff - v])[None, :] / 2
            )
            term = polynomial[:, u, v, None, None] * base[:, : cutoff - u, : cutoff - v] * factors
            result = result + functional.pad(term, (v, 0, u, 0))
    return result


# Gaussian integration


def gaussian_contract(
    mat_a: torch.Tensor, vec_b: torch.Tensor, pairs: list[tuple[int, int]]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    r"""Integrate pairs of variables of a batched Gaussian kernel.

    Split the variables into the kept set :math:`o` and the integrated set
    :math:`i=(u_1,\dots,u_p,v_1,\dots,v_p)`. For the kernel
    :math:`\exp(x^T A x / 2 + b^T x)`, define

    .. math::

        \Omega = \begin{pmatrix} 0 & I_p \\ I_p & 0 \end{pmatrix},
        \qquad M = \Omega - A_{ii}.

    The integrated kernel has coefficients

    .. math::

        \begin{aligned}
            A' &= A_{oo} + A_{oi} M^{-1} A_{io}, \\[4pt]
            b' &= b_o + A_{oi} M^{-1} b_i, \\[4pt]
            f &= \frac{\exp\!\left(b_i^T M^{-1} b_i / 2\right)}
                {\sqrt{\det(I - \Omega A_{ii})}}.
        \end{aligned}

    The scalar ``f`` multiplies the coefficient tensor of the kernel. Integrate pairs
    one at a time so each square root follows the analytic branch. Taking the principal
    square root of the combined complex determinant can introduce a sign error.
    Auxiliary variables are kept, so delayed derivatives commute with the integral.

    Args:
        mat_a: Complex symmetric tensor of shape ``(K, N, N)``.
        vec_b: Complex tensor of shape ``(K, N)``.
        pairs: Pairs of distinct variable indices to integrate.

    Returns:
        ``(mat_a, vec_b, factor, keep)`` where ``mat_a`` has shape ``(K, n, n)``, ``vec_b`` has shape
        ``(K, n)``, ``factor`` has shape ``(K,)`` and ``keep`` lists the original indices of the
        kept variables, in their original order.
    """
    mat_a, vec_b, exponent, prefactor, keep = _contract_exponent(mat_a, vec_b, pairs)
    return mat_a, vec_b, torch.exp(exponent) * prefactor, keep


def _contract_exponent(
    mat_a: torch.Tensor, vec_b: torch.Tensor, pairs: list[tuple[int, int]]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Integrate as in :func:`gaussian_contract`, returning the exponent and determinant part of ``f`` separately."""
    nvar = mat_a.shape[-1]
    first = [int(i) for i, _ in pairs]
    second = [int(j) for _, j in pairs]
    integrated = first + second
    if len(set(integrated)) != len(integrated) or any(i < 0 or i >= nvar for i in integrated):
        raise ValueError('Integrated variable pairs must use distinct valid indices')
    remaining = list(range(nvar))
    exponent, prefactor = mat_a.new_zeros(mat_a.shape[0]), mat_a.new_ones(mat_a.shape[0])
    omega = mat_a.new_tensor([[0, 1], [1, 0]])
    eye = torch.eye(2, dtype=mat_a.dtype, device=mat_a.device)
    for first, second in pairs:
        pair_idx = [remaining.index(first), remaining.index(second)]
        keep_positions = [k for k in range(len(remaining)) if k not in pair_idx]
        idx = torch.tensor(pair_idx, dtype=torch.long, device=mat_a.device)
        keep_idx = torch.tensor(keep_positions, dtype=torch.long, device=mat_a.device)
        mat_a_ii = mat_a[:, idx][:, :, idx]
        mat_a_oi = mat_a[:, keep_idx][:, :, idx]
        mat_a_oo = mat_a[:, keep_idx][:, :, keep_idx]
        vec_b_i = vec_b[:, idx]
        vec_b_o = vec_b[:, keep_idx]
        rhs = torch.cat([mat_a_oi.mT, vec_b_i.unsqueeze(-1)], dim=-1)
        if mat_a.device.type == 'mps':
            # Every contraction eliminates a pair. Compute the 2x2 solve and
            # det(I - omega A) = -det(omega - A) together without complex LU.
            a, b, c, d = (omega - mat_a_ii).flatten(-2).unbind(-1)
            det = b * c - a * d
            with _validation_values(det) as (values, _):
                if bool((values == 0).any()):
                    raise ValueError('Singular Gaussian integral; the kernel is not integrable over these variables')
            u, v = rhs.unbind(-2)
            sol = torch.stack([b[:, None] * v - d[:, None] * u, c[:, None] * u - a[:, None] * v], -2)
            sol = sol / det[:, None, None]
        else:
            try:
                sol = torch.linalg.solve(omega - mat_a_ii, rhs)
            except RuntimeError as exc:
                if 'singular' not in str(exc).lower():
                    raise
                raise ValueError(
                    'Singular Gaussian integral; the kernel is not integrable over these variables'
                ) from exc
            det = torch.linalg.det(eye - omega @ mat_a_ii)
        mat_a = mat_a_oo + mat_a_oi @ sol[..., :-1]
        mat_a = (mat_a + mat_a.mT) / 2
        vec_b = vec_b_o + (mat_a_oi @ sol[..., -1:]).squeeze(-1)
        exponent = exponent + (vec_b_i * sol[..., -1]).sum(-1) / 2
        prefactor = prefactor / torch.sqrt(det)
        remaining = [remaining[k] for k in keep_positions]
    return mat_a, vec_b, exponent, prefactor, remaining


# Fock coefficient recurrence


def _fock_coefficients(
    mat_a: torch.Tensor,
    vec_b: torch.Tensor,
    coeff_c: torch.Tensor,
    bounds: tuple[int, ...],
    indices: tuple[int | slice, ...] = (),
) -> torch.Tensor:
    r"""Evaluate normalized Taylor coefficients on a rectangular index set.

    Uses Eqs.(54)-(55) for coefficient normalization and Eq.(57) for recursion.

    For multi-indices :math:`k`, with :math:`k!=\prod_j k_j!`, use

    .. math::

        \begin{aligned}
            G(\xi) &= c\, e^{\xi^T A \xi / 2 + b^T \xi}
                = \sum_k g_k \frac{\xi^k}{\sqrt{k!}}, \\[6pt]
            \partial_i G &= \left(b_i + \sum_j A_{ij} \xi_j\right)G.
        \end{aligned}

    Matching powers gives Eq.(57) of the paper:

    .. math::

        g_{k+e_i} = \frac{b_i g_k + \sum_j A_{ij}\sqrt{k_j}\,g_{k-e_j}}
            {\sqrt{k_i+1}},
        \qquad g_0 = c.

    Negative-index coefficients are zero. In code, the target is :math:`t=k+e_i`:
    ``inverse_sqrt`` is :math:`1/\sqrt{t_i}` and ``weights`` contains
    :math:`\sqrt{(t_j-\delta_{ij})/t_i}`. Thus ``terms`` implements the two summands.
    For a pure-state kernel :math:`g_n=\psi_n`. For a density kernel :math:`g_{(n,m)}=\rho_{n,m}`.
    These are Fock coefficients, not ordinary Taylor coefficients :math:`g_k/\sqrt{k!}`.
    No further factorial division or state normalization is needed here.

    See https://arxiv.org/pdf/2504.10455v3 Section A.3.1, Eqs.(54)-(55) and (57).
    """
    batch = mat_a.shape[0]
    if not bounds:
        return coeff_c.to(mat_a.dtype)
    capacity = _recurrence_capacity(bounds, mat_a)
    if batch > capacity:
        blocks = []
        for i in range(0, batch, capacity):
            rows = slice(i, i + capacity)
            part = _fock_coefficients(mat_a[rows], vec_b[rows], coeff_c[rows], bounds, indices)
            # A heralded slice would otherwise retain the full grid from every block.
            blocks.append(part.clone() if indices else part)
        return torch.cat(blocks)
    # A target only depends on the previous two total degrees. Assemble the rectangular grid once.
    levels = [coeff_c.to(mat_a.dtype)[:, None]]
    targets = [torch.zeros(1, dtype=torch.long, device=mat_a.device)]
    two_back = levels[0]
    for ids, mode, previous, lower, weights, inverse_sqrt in _device_layers(bounds, mat_a):
        terms = (mat_a[:, mode, :] * weights * two_back[:, lower]).sum(-1)
        terms = terms + vec_b[:, mode] * inverse_sqrt * levels[-1][:, previous]
        two_back = levels[-1]
        levels.append(terms)
        targets.append(ids)
    ids = torch.cat(targets)
    # Invert the permutation from total-degree order to flat Fock indices.
    order = torch.empty_like(ids).scatter_(0, ids, torch.arange(len(ids), device=ids.device))
    values = torch.cat(levels, dim=1).index_select(1, order).reshape(batch, *bounds)
    return values[(slice(None), *indices)] if indices else values


def _recurrence_capacity(bounds: tuple[int, ...], mat_a: torch.Tensor, polynomial_size: int = 1) -> int:
    """Estimate how many independent kernels fit alongside one shared recurrence plan."""
    size = math.prod(bounds)
    # Allow for the CPU grid, layer indices and weights, including temporary arrays during construction.
    shared = size * 80 * max(len(bounds), 1)
    elements = 4 * size * polynomial_size
    # At fixed degree the other coordinates determine the one with the largest bound.
    # Only a wide, shallow grid can gather more than a full grid in a single layer.
    if size > 1 and max(bounds) < len(bounds) and shared < _memory_limit(mat_a.device):
        # Coefficients of the product of (1 + z + ... + z**(bound-1)) count targets by degree.
        counts = [1]
        for bound in bounds:
            counts = [sum(counts[max(0, k - bound + 1) : k + 1]) for k in range(len(counts) + bound - 1)]
        # Reserve coefficient storage plus the two gathers, weighted matrix rows and their product.
        elements = max(elements, 2 * size + 4 * len(bounds) * max(counts))
    per_kernel = elements * mat_a.element_size()
    return _kernel_capacity(mat_a, shared, per_kernel)


def _kernel_capacity(mat_a: torch.Tensor, shared: int, per_kernel: int) -> int:
    """Reserve shared storage once, then check that a single recurrence fits before allocating it."""
    budget = _memory_limit(mat_a.device)
    if shared + per_kernel > budget:
        raise MemoryError(
            f'A single Bargmann recurrence needs an estimated {shared + per_kernel} bytes, '
            f'exceeding the working-set limit of {budget} bytes. Reduce the cutoff or herald photon numbers, '
            'or raise the limit with deepquantum.photonic.set_bargmann_memory_limit if memory permits.'
        )
    # Use the usual automatic chunk target for splittable work, even if one term can use a larger budget.
    return min((budget - shared) // per_kernel, _chunk_capacity(mat_a.device, per_kernel))


@lru_cache(maxsize=_cached_plans)
@torch.inference_mode(False)
def _recurrence_plan(bounds: tuple[int, ...]) -> tuple[tuple[torch.Tensor, ...], ...]:
    """Cache constants that can also be saved for backward after an inference-only readout."""
    return tuple(_recurrence_layers(bounds))


def _recurrence_layers(bounds: tuple[int, ...]) -> Iterator[tuple[torch.Tensor, ...]]:
    """Generate the CPU indices and constant weights for Eq.(57) of https://arxiv.org/pdf/2504.10455v3."""
    ranges = [torch.arange(bound, device='cpu') for bound in bounds]
    states = torch.cartesian_prod(*ranges).reshape(-1, len(bounds))
    strides = torch.tensor([math.prod(bounds[i + 1 :]) for i in range(len(bounds))], device='cpu')
    totals = states.sum(-1)
    positions = torch.zeros_like(totals)
    for degree in range(1, int(totals.max()) + 1):
        ids = torch.where(totals == degree)[0]
        selected = states[ids]
        mode = (selected > 0).long().argmax(-1)
        row = torch.arange(len(ids), device='cpu')
        # Eq.(57) uses one pivot i per target. Eq.(58) averages over all pivots.
        # Target t = selected, i = mode, k = t - e_i. Dependencies have lower total degree.
        previous = selected.clone()
        previous[row, mode] -= 1
        previous_ids = (previous * strides).sum(-1)
        valid = previous > 0
        # Map flat indices to positions within the two preceding degree layers.
        positions[ids] = row
        lower = positions[(previous_ids[:, None] - strides).clamp_min(0)].masked_fill(~valid, 0)
        number = selected[row, mode].double()
        # weights_j = sqrt((t_j - delta_ij) / t_i). Negative-index terms have zero weight.
        weights = (previous / number[:, None]).sqrt() * valid
        yield ids, mode, positions[previous_ids], lower, weights, number.rsqrt()


def _device_layers(bounds: tuple[int, ...], mat_a: torch.Tensor) -> Iterator[tuple[torch.Tensor, ...]]:
    """Stream large plans without evicting the smaller reusable CPU plans."""
    # Each nonzero target has three indices, an inverse square root and two vectors, all 64-bit.
    plan_bytes = (math.prod(bounds) - 1) * (4 + 2 * len(bounds)) * 8
    layers = _recurrence_plan(bounds) if plan_bytes <= _max_cache_bytes // _cached_plans else _recurrence_layers(bounds)
    for layer in layers:
        yield tuple(
            t.to(device=mat_a.device, dtype=mat_a.real.dtype if t.is_floating_point() else t.dtype) for t in layer
        )
