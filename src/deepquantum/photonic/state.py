"""Quantum states"""

import math
from collections.abc import Sequence
from operator import index
from typing import Any, overload

import numpy as np
import torch
from scipy.special import comb
from torch import nn, vmap

import deepquantum.photonic as dqp

from ..communication import _needs_shard_grad, _share_with_shards, comm_get_rank, comm_get_world_size
from ..qmath import is_power, list_to_decimal, multi_kron
from ..utils import _as_real_tensor, _default_complex_dtype, _validation_values, apply_complex_fix
from .bargmann import (
    BargmannPolyExp,
    _annihilation_means,
    _apply_bargmann,
    _bargmann_derivative,
    _coefficient_capacity,
    _gaussian_density_kernel,
    _homodyne_moments,
    _moment_generating,
    _photon_number_moments,
    _project_pnr,
    _project_spatial_pnr,
    _project_threshold,
    _quadrature_density,
    _wigner_function,
    fock_to_bargmann,
    gaussian_to_bargmann,
    vacuum_bargmann,
)
from .draw import GaussianGraphVisualizer, plot_marginal, plot_wigner
from .gradient import _loss_readout, _merge_fields
from .moments import (
    first_order_indices,
    moment_powers,
    moment_wires,
    project_quadrature_moments,
    quadrature_angles,
    quadrature_mean_ladder,
    quadrature_moments_ladder,
    resolve_photon_centering,
)
from .qmath import (
    _phase_grid,
    _weighted_exp,
    _wigner_grid,
    align_shape,
    cv_to_wigner,
    dirac_rep,
    fock_to_wigner,
    xpxp_to_xxpp,
    xxpp_to_xpxp,
)


def _has_derivative(tensor: torch.Tensor) -> bool:
    """Check whether a zero coefficient can contribute to reverse or forward AD."""
    return tensor.requires_grad or torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None


class FockState(nn.Module):
    """A Fock state of n modes, including Fock basis states and Fock state tensors.

    Args:
        state: The Fock state. It can be a vacuum state with ``'vac'`` or ``'zeros'``.
            It can be a Fock basis state, e.g., ``[1,0,0]``, or a Fock state tensor,
            e.g., ``[(1/2**0.5, [1,0]), (1/2**0.5, [0,1])]``. Alternatively, it can be a tensor representation.
            In a list of terms, tensor amplitudes must share a device. Python amplitudes use the default
            precision and all terms are promoted to a common complex dtype.
        nmode: The number of modes in the state. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        basis: Whether the state is a Fock basis state or not. Default: ``True``
        den_mat: Whether to use density matrix representation. Applies when ``basis=False``. Default: ``False``
    """

    def __init__(
        self, state: Any, nmode: int | None = None, cutoff: int | None = None, basis: bool = True, den_mat: bool = False
    ) -> None:
        super().__init__()
        self.basis = basis
        self.den_mat = den_mat
        if self.basis:
            if state in ('vac', 'zeros'):
                state = [0] * nmode
            # Process Fock basis state
            state = torch.tensor(state, dtype=torch.long) if not isinstance(state, torch.Tensor) else state.long()
            if state.ndim == 1:
                state = state.unsqueeze(0)
            assert state.ndim == 2
            if nmode is None:
                nmode = state.shape[-1]
            if cutoff is None:
                cutoff = torch.max(torch.sum(state, dim=-1)).item() + 1
            self.nmode = nmode
            self.cutoff = cutoff
            batch, size = state.shape
            state_ts = torch.zeros([batch, nmode], dtype=torch.long, device=state.device)
            if nmode > size:
                state_ts[:, :size] = state[:, :]
            else:
                state_ts[:, :] = state[:, :nmode]
            state_ts = state_ts.squeeze(0)
            assert state_ts.max() < self.cutoff
        else:
            if state in ('vac', 'zeros'):
                state = [(1, [0] * nmode)]
            # Process Fock state tensor
            if isinstance(state, torch.Tensor):  # with the dimension of batch size
                if nmode is None:
                    nmode = (state.ndim - 1) // 2 if den_mat else state.ndim - 1
                if cutoff is None:
                    cutoff = state.shape[-1]
                self.nmode = nmode
                self.cutoff = cutoff
                state_ts = state
            else:
                # Process Fock state tensor from Fock basis states
                assert isinstance(state, list)
                if all(isinstance(i, int) for i in state):
                    state = [(1.0, state)]
                assert all(isinstance(i, tuple) for i in state)
                nphoton = 0
                # Determine the number of photons and modes
                for s in state:
                    nphoton = max(nphoton, sum(s[1]))
                    if nmode is None:
                        nmode = len(s[1])
                if cutoff is None:
                    cutoff = nphoton + 1
                self.nmode = nmode
                self.cutoff = cutoff
                state_ts = _allocate_fock_tensor(state, [self.cutoff] * self.nmode)
                # Populate Fock state tensor with the input Fock basis states
                for s in state:
                    amp = s[0]
                    fock_basis = tuple(s[1])
                    state_ts[fock_basis] = amp
                state_ts = state_ts.unsqueeze(0)  # add additional batch size
                if den_mat:
                    state_ts = state_ts.reshape([self.cutoff**self.nmode, 1])
                    state_ts = (state_ts @ state_ts.mH).reshape([-1] + [self.cutoff] * 2 * self.nmode)
            if den_mat:
                assert state_ts.ndim == 2 * self.nmode + 1
            else:
                assert state_ts.ndim == self.nmode + 1
            assert all(i == self.cutoff for i in state_ts.shape[1:])
        self.register_buffer('state', state_ts)

    def _apply(self, fn: Any) -> 'FockState':
        if self.basis:
            super()._apply(fn)
        else:
            tensors_dict = {}
            name = 'state'
            tensor = self._buffers.pop(name)
            if tensor is not None:
                tensors_dict[name] = tensor
            super()._apply(fn)
            corrected = apply_complex_fix(fn, tensors_dict)
            for key, value in corrected.items():
                self.register_buffer(key, value)
        return self

    def wigner(
        self,
        wire: int,
        xrange: int | list = 10,
        prange: int | list = 10,
        npoints: int | list = 100,
        plot: bool = True,
        k: int = 0,
    ) -> torch.Tensor:
        """Get the discretized Wigner function of the specified mode.

        Args:
            wire: The Wigner function for the given wire.
            xrange: The range of quadrature x. Default: 10
            prange: The range of quadrature p. Default: 10
            npoints: The number of discretization points for quadratures. Default: 100
            plot: Whether to plot the Wigner function. Default: ``True``
            k: The index of the Wigner function within the batch to plot. Default: 0
        """
        return fock_to_wigner(self.state, wire, self.nmode, self.cutoff, self.den_mat, xrange, prange, npoints, plot, k)

    def __repr__(self) -> str:
        """Return a string representation of the ``FockState``."""
        if self.basis:
            # Represent Fock basis state as a string
            if self.state.ndim == 1:
                state_str = ''.join(map(str, self.state.tolist()))
                return f'|{state_str}>'
            else:
                repr_str = ''
                for i in range(self.state.shape[0]):
                    state_str = ''.join(map(str, self.state[i].tolist()))
                    repr_str += f'state_{i}: |{state_str}>\n'
                return repr_str
        else:
            # Represent Fock state tensor using Dirac notation
            ket_dict = dirac_rep(self.state, self.den_mat)
            repr_str = ''
            for key, value in ket_dict.items():
                repr_str += f'{key}: {value}\n'
            return repr_str

    def __eq__(self, other: 'FockState') -> bool:
        """Check if two ``FockState`` instances are equal."""
        return all([self.nmode == other.nmode, self.state.equal(other.state)])

    def __hash__(self) -> int:
        """Compute the hash value for the ``FockState``."""
        if self.state.device.type == 'meta':
            return hash(id(self))
        return hash(self.__repr__())

    def __lt__(self, other: 'FockState') -> bool:
        tuple_self = tuple(self.state.tolist())
        tuple_other = tuple(other.state.tolist())
        return tuple_self < tuple_other


class GaussianState(nn.Module):
    r"""A Gaussian state of n modes, representing by covariance matrix and displacement vector.

    Args:
        state: The Gaussian state. It can be a vacuum state with ``'vac'``, or arbitrary Gaussian state
            with ``[cov, mean]``. ``cov`` and ``mean`` are the covariance matrix and the displacement vector of
            the Gaussian state, respectively. Use ``xxpp`` convention and :math:`\hbar=2` by default.
            Default: ``'vac'``
        nmode: The number of modes in the state. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
    """

    def __init__(self, state: str | list = 'vac', nmode: int | None = None, cutoff: int | None = None) -> None:
        super().__init__()
        if state == 'vac':
            if nmode is None:
                nmode = 1
            cov = torch.eye(2 * nmode) * dqp.hbar / (4 * dqp.kappa**2)
            mean = torch.zeros(2 * nmode, 1)
        elif isinstance(state, list):
            cov = _as_real_tensor(state[0])
            mean = _as_real_tensor(state[1])
            if nmode is None:
                nmode = cov.shape[-1] // 2
        cov = cov.reshape(-1, 2 * nmode, 2 * nmode)
        mean = mean.reshape(-1, 2 * nmode, 1)
        assert cov.ndim == mean.ndim == 3
        assert cov.shape[-2] == cov.shape[-1] == 2 * nmode, (
            'The shape of the covariance matrix should be (2*nmode, 2*nmode)'
        )
        assert mean.shape[-2] == 2 * nmode, 'The length of the mean vector should be 2*nmode'
        self.register_buffer('cov', cov)
        self.register_buffer('mean', mean)
        self.nmode = nmode
        if cutoff is None:
            cutoff = 5
        self.cutoff = cutoff
        self.is_pure = self.check_purity()

    def check_purity(self, rtol: float = 3e-4, atol: float = 3e-4) -> bool:
        """Check if the Gaussian state is pure state

        See https://arxiv.org/pdf/quant-ph/0503237.pdf Eq.(2.5)
        """
        return bool(self._purity_mask(self.cov, rtol, atol).all())

    @staticmethod
    def _purity_mask(cov: torch.Tensor, rtol: float = 3e-4, atol: float = 3e-4) -> torch.Tensor:
        """Check each covariance matrix against the Gaussian pure-state determinant."""
        sign, log_det = torch.linalg.slogdet(4 * dqp.kappa**2 / dqp.hbar * cov)
        return (sign > 0) & torch.isclose(log_det, log_det.new_zeros(()), rtol=rtol, atol=atol)

    def wigner(
        self,
        wire: int,
        xrange: int | list = 10,
        prange: int | list = 10,
        npoints: int | list = 100,
        plot: bool = True,
        k: int = 0,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Get the discretized Wigner function of the specified mode.

        Args:
            wire: The Wigner function for the given wire.
            xrange: The range of quadrature x. Default: 10
            prange: The range of quadrature p. Default: 10
            npoints: The number of discretization points for quadratures. Default: 100
            plot: Whether to plot the Wigner function. Default: ``True``
            k: The index of the Wigner function within the batch to plot. Default: 0
            normalize: Whether to normalize the Wigner function. Default: ``True``
        """
        return cv_to_wigner([self.cov, self.mean], wire, xrange, prange, npoints, plot, k, normalize)

    def graph(
        self, k: int = 0, threshold: float = 1e-3, layout: str = 'spring', mode: str = 'simplified'
    ) -> GaussianGraphVisualizer:
        r"""Draw a Gaussian graph state.

        Args:
            k: The batch index for covariance matrix.
            threshold: The smallest edge weight to display.
            layout: The layout algorithm (``'spring'``, ``'circular'`` or ``'kamada_kawai'``).
                Also accepts ``'kamada'`` for Kamada-Kawai layout. Default: ``'spring'``
            mode: Use ``'simplified'`` for node squeezing :math:`\operatorname{Im}Z_{jj}` and edge entanglement
                :math:`\operatorname{Re}Z_{jk}`. Use ``'full'`` to also show local shear :math:`\operatorname{Re}Z_{jj}`
                and correlated noise :math:`\operatorname{Im}Z_{jk}`. Default: ``'simplified'``
        """
        assert self.is_pure, 'The visualization is valid for Gaussian pure state'
        cov = 2 * dqp.kappa**2 / dqp.hbar * self.cov[k]
        graph_visualizer = GaussianGraphVisualizer(cov, threshold, mode)
        graph_visualizer.draw(layout=layout)
        return graph_visualizer


class BargmannState(nn.Module):
    r"""A Bargmann state of n modes, represented by a polynomial-exponential function.

    The buffers ``mat_a``, ``vec_b`` and ``coeff_c`` store the coefficients of a
    :class:`BargmannPolyExp`. A ket on ``M`` modes has ``M`` free variables in local mode order.
    With ``den_mat=True``, the kernel of the density operator has ``2M`` free variables,
    with ket variables followed by bra variables:

    .. math::

        \begin{aligned}
            K_\psi(z) &= \sum_n \psi_n \frac{z^n}{\sqrt{n!}}, \\[6pt]
            K_\rho(z,w) &= \sum_{n,m} \rho_{n,m} \frac{z^n w^m}{\sqrt{n!m!}}.
        \end{aligned}

    Gaussian states have no auxiliary variables. Non-Gaussian states can use derivatives,
    total photon counts or sums of exponential terms. For an unresolved count, ``state.polyexp.aux_sizes``
    identifies the ket and bra variables that share the count. The state is not normalized automatically.

    Args:
        state: The Bargmann state. It can be a vacuum state with ``'vac'`` or ``'zeros'``,
            a ``BargmannState`` or a ``BargmannPolyExp``.
            Gaussian inputs can be a ``GaussianState`` or ``[cov, mean]`` in ``xxpp`` order,
            using the current ``hbar`` and ``kappa``.
            Fock inputs can be a ``FockState``, a basis state such as ``[1, 0, 2]``, a superposition
            ``[(amp, [n0, n1, ...]), ...]`` or a tensor with an optional leading batch axis.
            Density tensors place all ket axes before all bra axes. Default: ``'vac'``
        nmode: The number of modes in the state. Required for Fock tensor inputs. Default: ``None``
        cutoff: The Fock space truncation for readout. It does not truncate Bargmann evolution.
            Default: ``None`` (which means 5)
        den_mat: Whether to use density matrix representation. Default: ``False`` (a ket)

    Note:
        Products and precision changes can store a real exponent per term in ``state.polyexp.log_scale``.
        When present, it multiplies each stored coefficient by ``exp(log_scale)``. Pass the state or
        its complete ``polyexp`` to keep this factor separate until contractions cancel the exponent.

        When moving a double-precision state to MPS, the buffers use complex64. Wigner evaluation
        of scaled states prepares Gaussian factors on the CPU in double precision and returns the
        result on MPS. Differentiable phase-space readouts also use CPU double precision for complex arithmetic.

        Gaussian moments are converted at their input precision. Use float64 moments for
        double-precision conversion. A Gaussian ket requires pure input and fixes the vacuum
        amplitude to be real and positive.
        With ``nmode=1, den_mat=True``, a rank-2 tensor is interpreted as an unbatched density matrix.
        To convert a batch of one-mode kets, wrap it in ``FockState(..., basis=False)`` first.
    """

    def __init__(
        self, state: Any = 'vac', nmode: int | None = None, cutoff: int | None = None, den_mat: bool = False
    ) -> None:
        super().__init__()
        self.den_mat = den_mat
        polyexp, nmode = self._to_polyexp(state, nmode)
        self.nmode = nmode
        self._aux_sizes = polyexp.aux_sizes
        self.cutoff = 5 if cutoff is None else int(cutoff)
        for name in ('mat_a', 'vec_b', 'coeff_c'):
            self.register_buffer(name, getattr(polyexp, name))
        self.register_buffer('_log_scale', polyexp.log_scale)

    def _to_polyexp(self, state: Any, nmode: int | None) -> tuple[BargmannPolyExp, int]:
        """Convert the initial state to the requested ket or density representation."""
        den_mat = self.den_mat
        if isinstance(state, BargmannState):
            if state.den_mat != den_mat:
                raise ValueError('den_mat does not match the representation of the given BargmannState')
            return state.polyexp, state.nmode
        if isinstance(state, BargmannPolyExp):
            if nmode is None:
                nmode = state.nfree // 2 if den_mat else state.nfree
            if state.nfree != (2 * nmode if den_mat else nmode):
                raise ValueError('The kernel needs one free variable per mode for a ket or two for a density operator')
            return state, nmode
        if isinstance(state, str):
            if state not in ('vac', 'zeros'):
                raise ValueError(f'Unknown state {state!r}')
            nmode = 1 if nmode is None else nmode
            return vacuum_bargmann(2 * nmode if den_mat else nmode), nmode
        if isinstance(state, GaussianState) or (
            isinstance(state, list) and len(state) == 2 and all(isinstance(s, torch.Tensor) for s in state)
        ):
            if not isinstance(state, GaussianState):
                state = GaussianState(state, nmode=nmode)
            mat_a, vec_b, coeff_c = gaussian_to_bargmann(state.cov, state.mean, den_mat=den_mat)
            polyexp = BargmannPolyExp._from_tensors(
                mat_a.unsqueeze(1), vec_b.unsqueeze(1), coeff_c.to(mat_a.dtype).unsqueeze(1)
            )
            return polyexp, state.nmode
        if isinstance(state, list):
            if all(isinstance(s, int) for s in state):
                return self._from_fock_basis(state), len(state)
            state = FockState(state, nmode=nmode, basis=False, den_mat=False)
        if isinstance(state, FockState):
            if state.basis:
                pattern = state.state.reshape(-1).tolist()
                if state.state.ndim != 1:
                    raise ValueError('Batched Fock basis states are not supported; use a Fock tensor')
                return self._from_fock_basis(pattern), state.nmode
            tensor, is_dm, nmode = state.state, state.den_mat, state.nmode
        elif isinstance(state, torch.Tensor):
            if nmode is None:
                raise ValueError('nmode is required for a Fock tensor input')
            tensor = state
            if tensor.ndim == nmode:
                tensor = tensor.unsqueeze(0)
                is_dm = False
            elif tensor.ndim == 2 * nmode and den_mat:
                tensor = tensor.unsqueeze(0)
                is_dm = True
            else:
                is_dm = tensor.ndim == 2 * nmode + 1
        else:
            raise ValueError(f'Unsupported state type {type(state).__name__}')
        if not tensor.is_complex():
            tensor = tensor + 0j
        if is_dm and not den_mat:
            raise ValueError('A density-matrix input requires den_mat=True')
        # Drop only exact trailing zeros shared by the batch, before forming a projector.
        # A zero amplitude with a tangent or a gradient still contributes to derivatives.
        if not _has_derivative(tensor):
            occupied = tensor != 0
            for axis in range(1, tensor.ndim):
                other = tuple(i for i in range(tensor.ndim) if i != axis)
                levels = occupied.any(dim=other).nonzero()
                size = int(levels[-1, 0]) + 1 if levels.numel() else 1
                tensor = tensor.narrow(axis, 0, min(size, tensor.shape[axis]))
        if den_mat and not is_dm:
            batch = tensor.shape[0]
            ket = tensor.reshape(batch, -1)
            tensor = (ket[:, :, None] * ket.conj()[:, None, :]).reshape(batch, *tensor.shape[1:], *tensor.shape[1:])
        nvar = 2 * nmode if den_mat else nmode
        if tensor.ndim != nvar + 1:
            raise ValueError('The Fock tensor shape does not match nmode')
        return fock_to_bargmann(tensor, nvar), nmode

    def _from_fock_basis(self, pattern: list[int]) -> BargmannPolyExp:
        """Construct the Bargmann kernel of a Fock basis ket or its projector."""
        if any(n < 0 for n in pattern):
            raise ValueError('Photon numbers must be nonnegative')
        pattern = pattern * (2 if self.den_mat else 1)
        tensor = torch.zeros(1, *[n + 1 for n in pattern], dtype=_default_complex_dtype())
        tensor[(0, *pattern)] = 1
        return fock_to_bargmann(tensor, tensor.ndim - 1)

    def _apply(self, fn: Any) -> 'BargmannState':
        # Convert before replacing any buffer, so failed device moves leave the state intact.
        try:
            probe = fn(self.mat_a.real.new_empty(0))
        except TypeError as exc:
            # A device-only move from complex128 to Metal requires an implicit precision change.
            if self.mat_a.dtype != torch.cdouble or 'mps' not in str(exc).lower():
                raise
            probe = fn(self.mat_a.real.new_empty(0, dtype=torch.float))
            if probe.device.type != 'mps':
                raise
        dtype = {torch.float: torch.cfloat, torch.double: torch.cdouble}.get(probe.dtype, probe.dtype)
        kernel = self.polyexp
        if kernel.dtype == torch.cdouble and dtype == torch.cfloat:
            kernel = kernel._for_product(torch.float)
        if probe.device.type == 'mps' and kernel.device.type != 'mps':
            kernel = kernel.to(dtype=dtype)
        kernel = kernel.to(dtype=dtype, device=probe.device)
        for name in ('mat_a', 'vec_b', 'coeff_c', '_log_scale'):
            self._buffers.pop(name)
        super()._apply(fn)
        for name in ('mat_a', 'vec_b', 'coeff_c'):
            self.register_buffer(name, getattr(kernel, name))
        self.register_buffer('_log_scale', kernel.log_scale)
        return self

    def _load_from_state_dict(self, state_dict: dict[str, torch.Tensor], prefix: str, *args: Any) -> None:
        # A checkpoint and its destination can use different coefficient representations.
        keys = [prefix + name for name in ('mat_a', 'vec_b', 'coeff_c')]
        scale_key = prefix + '_log_scale'
        if all(key in state_dict for key in keys):
            # PyTorch may cast on the source device before copying into a double buffer.
            if self.mat_a.dtype == torch.cdouble and state_dict[keys[0]].device.type == 'mps':
                for key in (*keys, scale_key):
                    if key in state_dict:
                        state_dict[key] = state_dict[key].cpu()
            if self.mat_a.dtype == torch.cfloat and state_dict[keys[0]].dtype == torch.cdouble:
                kernel = BargmannPolyExp._from_tensors(
                    *(state_dict[k] for k in keys), self._aux_sizes, state_dict.get(scale_key)
                )
                kernel = kernel._for_product(torch.float)
                if kernel.log_scale is not None:
                    state_dict[keys[2]], state_dict[scale_key] = kernel.coeff_c, kernel.log_scale
            if scale_key in state_dict:
                self._log_scale = self.mat_a.real.new_empty(self.mat_a.shape[:2])
            else:
                self._log_scale = None
        super()._load_from_state_dict(state_dict, prefix, *args)

    def _new(self, polyexp: BargmannPolyExp, den_mat: bool | None = None) -> 'BargmannState':
        """Wrap an evolution result with the same default readout cutoff."""
        den_mat = self.den_mat if den_mat is None else den_mat
        state = BargmannState(polyexp, den_mat=den_mat, cutoff=self.cutoff)
        if fields := getattr(self, '_loss_fields', None):
            state._loss_fields = fields
        return state

    @property
    def device(self) -> torch.device:
        """Device of the Bargmann coefficients."""
        return self.mat_a.device

    @property
    def dtype(self) -> torch.dtype:
        """Complex dtype of the Bargmann coefficients."""
        return self.mat_a.dtype

    @property
    def polyexp(self) -> BargmannPolyExp:
        """Get the :class:`BargmannPolyExp` view of the current coefficient buffers."""
        return BargmannPolyExp._from_tensors(self.mat_a, self.vec_b, self.coeff_c, self._aux_sizes, self._log_scale)

    def _with_tensors(
        self, mat_a: torch.Tensor, vec_b: torch.Tensor, coeff_c: torch.Tensor, log_scale: torch.Tensor | None = None
    ) -> 'BargmannState':
        """Replace the coefficient buffers while preserving the auxiliary variables of each count."""
        if log_scale is None and self._log_scale is not None:
            log_scale = self._log_scale.expand(mat_a.shape[:2])
        return self._new(BargmannPolyExp._from_tensors(mat_a, vec_b, coeff_c, self._aux_sizes, log_scale))

    def _select_batch(self, index: int | torch.Tensor) -> 'BargmannState':
        """Gather batch rows, retaining the batch axis for a single index."""
        sl = slice(index, index + 1) if isinstance(index, int) else index.reshape(-1)
        scale = None if self._log_scale is None else self._log_scale[sl]
        return self._new(
            BargmannPolyExp._from_tensors(self.mat_a[sl], self.vec_b[sl], self.coeff_c[sl], self._aux_sizes, scale)
        )

    @staticmethod
    def _common_dtype(states: Sequence['BargmannState']) -> tuple['BargmannState', ...]:
        """Promote independent kernels to their common precision before forming a tensor product."""
        dtype = max(states, key=lambda state: state.mat_a.element_size()).mat_a.dtype
        return tuple(s if s.mat_a.dtype == dtype else s._new(s.polyexp.to(dtype=dtype)) for s in states)

    @staticmethod
    def _cat_batch(states: list['BargmannState']) -> 'BargmannState':
        """Concatenate kernels on the same modes, padding absent terms and polynomial orders with zeros."""
        first = states[0]
        sizes = max((s._aux_sizes for s in states), key=len)
        if any(s._aux_sizes != sizes[: len(s._aux_sizes)] for s in states):
            raise ValueError('Incompatible auxiliary variables in the same Bargmann batch')
        scale = None
        if any(s._log_scale is not None for s in states):
            width = max(s.polyexp.nlin for s in states)
            scale = torch.cat(
                [torch.nn.functional.pad(s.polyexp._term_scales(), (0, width - s.polyexp.nlin)) for s in states]
            )
        if all(s.coeff_c.shape[1:] == first.coeff_c.shape[1:] for s in states):
            values = [torch.cat([getattr(s, name) for s in states]) for name in ('mat_a', 'vec_b', 'coeff_c')]
            return first._new(BargmannPolyExp._from_tensors(*values, sizes, scale))
        shapes = [(*s.coeff_c.shape[1:], *((1,) * (len(sizes) - len(s._aux_sizes)))) for s in states]
        target = tuple(map(max, zip(*shapes, strict=True)))
        matrices, vectors, coefficients = [], [], []
        for state, shape in zip(states, shapes, strict=True):
            extra, terms = sum(sizes) - sum(state._aux_sizes), target[0] - shape[0]
            matrices.append(torch.nn.functional.pad(state.mat_a, (0, extra, 0, extra, 0, terms)))
            vectors.append(torch.nn.functional.pad(state.vec_b, (0, extra, 0, terms)))
            pads = tuple(v for n, m in reversed(list(zip(shape, target, strict=True))) for v in (0, m - n))
            coefficients.append(torch.nn.functional.pad(state.coeff_c.reshape(-1, *shape), pads))
        polyexp = BargmannPolyExp._from_tensors(
            torch.cat(matrices), torch.cat(vectors), torch.cat(coefficients), sizes, scale
        )
        return first._new(polyexp)

    def apply_unitary(self, kernel: BargmannPolyExp, wires: list[int]) -> 'BargmannState':
        r"""Apply a unitary operation as :math:`U|\psi\rangle` or :math:`U\rho U^\dagger`.

        Args:
            kernel: The Bargmann representation of the gate, with output variables before input variables.
            wires: The indices of the modes that the quantum operation acts on.
        """
        pos = list(wires)
        if len(set(pos)) != len(pos) or any(w < 0 or w >= self.nmode for w in pos):
            raise ValueError('wires must contain distinct local mode indices')
        polyexp = _apply_bargmann(self.polyexp, kernel, pos)
        if self.den_mat:
            polyexp = _apply_bargmann(polyexp, kernel.conj(), [p + self.nmode for p in pos])
        return self._new(polyexp)

    def apply_channel(self, kernel: BargmannPolyExp, wires: list[int]) -> 'BargmannState':
        """Apply a quantum channel to the Bargmann kernel of a density operator.

        Args:
            kernel: The Bargmann representation of the channel, ordered as ket output, bra output,
                ket input and bra input.
            wires: The indices of the modes that the quantum operation acts on.
        """
        if not self.den_mat:
            raise ValueError('Bargmann channels act on density operators and require den_mat=True')
        pos = list(wires)
        if len(set(pos)) != len(pos) or any(w < 0 or w >= self.nmode for w in pos):
            raise ValueError('wires must contain distinct local mode indices')
        polyexp = _apply_bargmann(self.polyexp, kernel, pos + [p + self.nmode for p in pos])
        return self._new(polyexp)

    def to_dm(self) -> 'BargmannState':
        r"""Get the kernel of the density operator, forming :math:`|\psi\rangle\langle\psi|` for a ket.

        Small coefficients retain their Gaussian exponents in ``polyexp.log_scale`` to preserve interference.
        """
        if self.den_mat:
            return self
        return self._new(self.polyexp._density_kernel(), den_mat=True)

    def _density_terms(self) -> tuple[BargmannPolyExp, torch.Tensor | None]:
        """Get the density kernel and the logarithmic scales of its terms, if they are stored separately."""
        if not self.den_mat:
            return self.polyexp._projector()
        return BargmannPolyExp._from_tensors(self.mat_a, self.vec_b, self.coeff_c, self._aux_sizes), self._log_scale

    @_loss_readout
    def to_bosonic(self) -> 'BosonicState':
        """Convert a finite Gaussian sum to Bosonic components, preserving its trace.

        A ket with K Gaussian terms gives K squared components including the coherences.
        Individual weights and displacements may be complex. Subnormal single-precision
        coherences use double precision on devices that support it. Each covariance must be real
        and positive definite. Kernels with auxiliary derivatives, including a general
        photon-counted state, have no such termwise conversion.
        """
        if self.polyexp.naux:
            raise ValueError('Cannot convert auxiliary derivatives to a finite sum of Gaussian components.')
        density, scale = self._density_terms()
        positions = list(range(self.nmode))
        generating = _moment_generating(density, positions, scale)
        # A tiny coherence can have a Wigner adjoint larger than float32. Widen before
        # exponentiation so that the derivative reaches the original kernel in range.
        weight = generating.coeff_c
        if self.dtype == torch.cfloat and self.device.type != 'mps':
            tiny = (weight.abs() < torch.finfo(torch.float32).tiny) & (density.coeff_c != 0)
            if bool(tiny.any()):
                weight = _moment_generating(density.to(dtype=torch.cdouble), positions, scale).coeff_c
        # Sources are ordered (creation, annihilation). Keep complex displacements
        # for each coherence. Normal ordering removes the vacuum covariance.
        identity = torch.eye(self.nmode, device=self.device, dtype=self.dtype)
        transform = torch.cat([torch.cat([identity, identity], -1), torch.cat([1j * identity, -1j * identity], -1)])
        vacuum = dqp.hbar / (4 * dqp.kappa**2)
        mean = vacuum**0.5 * (transform @ generating.vec_b.unsqueeze(-1))
        cov = vacuum * (
            transform @ generating.mat_a @ transform.mT
            + torch.eye(2 * self.nmode, device=self.device, dtype=self.dtype)
        )
        if not bool(torch.isfinite(weight).all() & torch.isfinite(mean).all()):
            raise ValueError('Bosonic components must be finite. Check the input kernel and precision.')
        if bool(((weight == 0) & (density.coeff_c != 0)).any()):
            raise ValueError('A coherence underflowed in Bosonic conversion. Use higher precision.')
        return BosonicState([_bosonic_covariance(cov), mean, weight], cutoff=self.cutoff)

    def tensor_product(self, other: 'BargmannState') -> 'BargmannState':
        """Append independent modes, broadcasting batches and promoting kets when either state is mixed.

        The result uses this state's default readout cutoff. Coefficients must
        have the same dtype and device. State weights multiply.
        """
        return self._tensor_product(other, None)

    def _tensor_product(self, other: 'BargmannState', order: list[int] | None) -> 'BargmannState':
        """Form the tensor product in the requested permutation of the concatenated modes."""
        first, second = self, other
        if first.den_mat or second.den_mat:
            first, second = first.to_dm(), second.to_dm()
        polyexp = first.polyexp._for_product().tensor_product(second.polyexp._for_product())
        if first.den_mat:
            n, m = first.nmode, second.nmode
            ket = list(range(n)) + list(range(2 * n, 2 * n + m))
            bra = list(range(n, 2 * n)) + list(range(2 * n + m, 2 * (n + m)))
            if order is not None:
                ket = [ket[w] for w in order]
                bra = [bra[w] for w in order]
            order = ket + bra
        if order is not None:
            polyexp = polyexp.reorder(order)
        result = self._new(polyexp, den_mat=first.den_mat)
        if getattr(other, '_loss_fields', None):
            result._loss_fields = _merge_fields(self, other)
        return result

    def reorder(self, wires: list[int]) -> 'BargmannState':
        """Permute modes so new mode :math:`i` is old mode ``wires[i]``, reordering both ket and bra variables."""
        if sorted(wires) != list(range(self.nmode)):
            raise ValueError('wires must be a permutation of all modes')
        order = list(wires)
        if self.den_mat:
            order += [wire + self.nmode for wire in wires]
        return self._new(self.polyexp.reorder(order))

    def _transform_modes(self, isometry: torch.Tensor) -> 'BargmannState':
        r"""Substitute :math:`z_{\rm in}=U^T z_{\rm out}` for a passive basis change or vacuum embedding."""
        transform = isometry.to(self.mat_a)
        if self.den_mat:
            transform = torch.block_diag(transform, transform.conj())
        if self.polyexp.naux:
            identity = torch.eye(self.polyexp.naux, dtype=transform.dtype, device=transform.device)
            transform = torch.block_diag(transform, identity)
        return self._with_tensors(
            transform @ self.mat_a @ transform.mT, (transform @ self.vec_b.unsqueeze(-1)).squeeze(-1), self.coeff_c
        )

    def partial_trace(self, wires: int | list[int]) -> 'BargmannState':
        """Trace out modes analytically and return the kernel of the reduced density operator with its original weight.

        Remaining modes retain their relative order and are numbered consecutively.
        """
        wires = [wires] if isinstance(wires, int) else list(wires)
        if len(set(wires)) != len(wires) or any(w < 0 or w >= self.nmode for w in wires):
            raise ValueError('wires must contain distinct valid mode indices')
        if self.den_mat:
            return self._new(self.polyexp.contract([(wire, wire + self.nmode) for wire in wires]))
        return self._new(self.polyexp._density_kernel(wires), den_mat=True)

    def _marginal(self, keep: list[int]) -> 'BargmannState':
        """Retain the specified modes in order, tracing the rest without renormalizing."""
        if keep == list(range(self.nmode)):
            return self
        order = {w: i for i, w in enumerate(sorted(keep))}
        discard = [w for w in range(self.nmode) if w not in order]
        state = self.partial_trace(discard) if discard else self
        return state if keep == sorted(keep) else state.reorder([order[w] for w in keep])

    def _remove_vacuum(self, wires: list[int]) -> 'BargmannState':
        """Return the remaining state only if every selected mode is in vacuum."""
        rest = self._condition_on_counts([[w] for w in wires], (0,) * len(wires), 'pnrd')
        if not torch.allclose(rest.norm(), self.norm(), rtol=100 * torch.finfo(self.mat_a.real.dtype).eps, atol=0):
            raise ValueError('Independent input preparation requires vacuum on the selected input wires')
        return rest

    def _replace_modes(self, wires: list[int], replacement: 'BargmannState') -> 'BargmannState':
        """Reset selected modes to an independent preparation, preserving the incoming weight."""
        if replacement.nmode != len(wires):
            raise ValueError('One replacement mode is required per selected wire')
        rest = self.partial_trace(wires) if self.den_mat else self._remove_vacuum(wires)
        order = [w for w in range(self.nmode) if w not in wires] + list(wires)
        return rest._tensor_product(replacement, [order.index(w) for w in range(self.nmode)])

    def _condition_on_counts(self, groups: list[list[int]], counts: tuple[int, ...], detector: str) -> 'BargmannState':
        """Return the unnormalized conditional state, summing indistinguishable occupations for each port."""
        if detector == 'pnrd':
            if all(len(group) == 1 for group in groups):
                positions = tuple(group[0] for group in groups)
                return self._new(_project_pnr(self.polyexp, self.nmode, self.den_mat, positions, counts))
            kernel = _project_spatial_pnr(self.to_dm().polyexp, groups, counts)
        elif detector == 'threshold':
            kernel = _project_threshold(self.to_dm().polyexp, self.nmode, groups, counts)
        else:
            raise NotImplementedError('Bargmann photon counting supports PNR and threshold detectors.')
        return self._new(kernel, den_mat=True)

    @_loss_readout
    def norm(self) -> torch.Tensor:
        r"""Get the squared norm :math:`\langle\psi|\psi\rangle` of a ket or the trace of a density operator.

        Computed by Gaussian integration, independently of any Fock cutoff.
        A nonfinite result :math:`z` or :math:`|\operatorname{Im}z|>100\epsilon(1+|\operatorname{Re}z|)`
        raises ``ValueError``, where :math:`\epsilon` is the dtype precision. Roundoff imaginary parts are discarded.

        Returns:
            The squared norm or trace, with shape ``(batch,)``.
        """
        return self._norm(input_dtype=self.mat_a.real.dtype)

    def _norm(self, *, input_dtype: torch.dtype) -> torch.Tensor:
        """Check trace roundoff at the input precision, even when sampling in higher precision."""
        polyexp = self.polyexp
        pairs = [(j, j + self.nmode) for j in range(self.nmode)]
        if not self.den_mat:
            # A heralded ket needs derivatives on both sides. Split before allocating their outer product.
            kernels = polyexp.batch_size * polyexp.nlin**2
            capacity = (
                _coefficient_capacity(polyexp.aux_shape * 2, polyexp.aux_sizes * 2, polyexp.mat_a)
                if polyexp.naux
                else kernels
            )
            if kernels > capacity:
                value = polyexp._sum_chunks(
                    capacity, lambda part, scale: part._contract(pairs, scale).evaluate(), projector=True
                )
                return self._check_trace(value, input_dtype)
        polyexp, log_scale = self._density_terms()
        return self._check_trace(polyexp._contract(pairs, log_scale).evaluate(), input_dtype)

    @staticmethod
    def _check_trace(value: torch.Tensor, input_dtype: torch.dtype) -> torch.Tensor:
        """Return the real part of a finite trace after checking its imaginary roundoff."""
        if not bool(torch.isfinite(value).all()):
            raise ValueError('State norm or trace must be finite')
        tolerance = 100 * torch.finfo(input_dtype).eps * (1 + value.real.abs())
        if bool((value.imag.abs() > tolerance).any()):
            raise ValueError('State norm or trace has a significant imaginary component')
        return value.real

    def _normalize(self, probability: torch.Tensor) -> 'BargmannState':
        """Normalize using an already validated positive squared norm or trace."""
        denominator = probability if self.den_mat else probability.sqrt()
        coeff_c = self.coeff_c / denominator.reshape(-1, *([1] * (self.coeff_c.ndim - 1)))
        return self._with_tensors(self.mat_a, self.vec_b, coeff_c)

    def _prepare_moments(
        self, wires: int | list[int] | None, *, require_positive: bool = True
    ) -> tuple[BargmannPolyExp, torch.Tensor]:
        """Validate selected modes and construct the moment generating function and state weight."""
        wires = moment_wires(wires, self.nmode)
        polyexp, log_scale = self._density_terms()
        trace = polyexp._contract([(j, j + self.nmode) for j in range(self.nmode)], log_scale).evaluate()
        weight = self._check_trace(trace, self.mat_a.real.dtype)
        if require_positive and bool((weight <= 0).any()):
            raise ValueError('Normalized moments require a positive state weight')
        return _moment_generating(polyexp, wires, log_scale), weight

    @_loss_readout
    def quadrature_mean(
        self, wires: int | list[int] | None = None, phi: Any = None, *, normalize: bool = True
    ) -> torch.Tensor:
        r"""Get the expectation of :math:`\hat{x}\cos\phi+\hat{p}\sin\phi` without Fock truncation.

        Args:
            wires: The indices of the modes to measure, in output order. Default: ``None`` (all modes)
            phi: The quadrature angle in radians, shared or one per selected mode. Default: ``None`` (zero)
            normalize: Divide by the state weight, which must then be positive. Default: ``True``

        Returns:
            Real tensor of shape ``(batch, len(wires), 1)`` in the current ``hbar`` and ``kappa`` units.
        """
        generating, weight = self._prepare_moments(wires, require_positive=normalize)
        first = quadrature_mean_ladder(_annihilation_means(generating), phi)
        return first / weight[:, None, None] if normalize else first

    @overload
    def quadrature_moments(
        self,
        wires: int | list[int] | None = None,
        phi: Any = None,
        *,
        powers: None = None,
        centered: bool | None = None,
        normalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @overload
    def quadrature_moments(
        self,
        wires: int | list[int] | None = None,
        phi: Any = None,
        *,
        powers: Sequence[Sequence[int]] | torch.Tensor,
        centered: bool | None = None,
        normalize: bool = True,
    ) -> torch.Tensor: ...

    @_loss_readout
    def quadrature_moments(
        self,
        wires: int | list[int] | None = None,
        phi: Any = None,
        *,
        powers: Sequence[Sequence[int]] | torch.Tensor | None = None,
        centered: bool | None = None,
        normalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        r"""Get quadrature moments of the complete Bargmann state without a Fock cutoff.

        For normalized mean :math:`\mu=\operatorname{Tr}(\rho r)/w` and state weight
        :math:`w=\operatorname{Tr}\rho`, the default pair is :math:`(V,\mu)`, where
        :math:`V_{ij}=\langle\{r_i-\mu_i,r_j-\mu_j\}\rangle/2`. The coordinates :math:`r`
        use ``xxpp`` order, or one quadrature :math:`q_i=x_{w_i}\cos\phi_i+p_{w_i}\sin\phi_i`
        per selected mode when ``phi`` is supplied.

        With ``powers``, each row :math:`k` selects the product :math:`O_k=\prod_i q_i^{k_i}`
        of simultaneous Homodyne outcomes. With ``centered=True``, each factor uses
        :math:`q_i-\langle q_i\rangle` about this state's normalized mean.

        Args:
            wires: Distinct local modes in output order. Default: ``None`` (all modes)
            phi: A shared angle in radians or one per selected wire. Omitting it selects ``xxpp`` for the
                pair or the x quadrature on each wire for ``powers``.
            powers: Rows of nonnegative exponents in wire order. Default: ``None`` (return the pair)
            centered: Center the second moment of the pair or the requested products.
                The pair always includes the first moment. Default: covariance for the pair,
                raw moments for explicit powers
            normalize: Divide by the state weight, which must then be positive for every batch entry.
                Default: ``True``

        Returns:
            Without ``powers``, two tensors of shapes ``(batch, D, D)`` and ``(batch, D, 1)``,
            where ``D`` counts the selected quadrature coordinates. With ``powers``, a real tensor
            of shape ``(batch, len(powers))`` in request order. Both forms use current quadrature units.

            With ``centered=False, normalize=False``, the pair gives the event-weighted symmetrized
            second moment and first moment. Each requested product then gives
            :math:`\operatorname{Tr}(\rho O_k)`. An all-zero row returns the state weight.
            To retain the event probability in the state, also pass ``normalize=False`` to ``post_select``.
        """
        generating, weight = self._prepare_moments(wires, require_positive=normalize)
        nwire = generating.nfree // 2
        if centered is None:
            centered = powers is None
        if powers is not None:
            angles = quadrature_angles(phi, nwire, weight)
            terms = moment_powers(powers, nwire)
            columns = first_order_indices(terms)
            if columns is None:
                moments = _homodyne_moments(generating, angles, terms, weight, centered=centered)
            else:
                first = quadrature_mean_ladder(_annihilation_means(generating, columns), angles[columns])
                moments = first.squeeze(-1)
                if centered:
                    moments = moments * 0
            return moments / weight[:, None] if normalize else moments
        if centered and generating.naux == 0 and generating.mat_a.shape[1] == 1:
            # The log of a single Gaussian generating function is quadratic.
            # Its Hessian is the centered second cumulant, independent of the
            # displacement, including at a zero reflected or transmitted field.
            matrix, linear = generating.mat_a[:, 0], generating.vec_b[:, 0, nwire:]
            covariance, _ = quadrature_moments_ladder(
                torch.zeros_like(linear),
                matrix[:, :nwire, nwire:],
                matrix[:, nwire:, nwire:],
                torch.ones_like(weight),
                centered=False,
                normalize=False,
            )
            scale = dqp.hbar**0.5 / dqp.kappa
            first = scale * torch.cat([linear.real, linear.imag], dim=-1).unsqueeze(-1)
            # A normalized moment has zero sensitivity to an independent overall weight.
            factor = (1 + weight * 0 if normalize else weight)[:, None, None]
            covariance, first = covariance * factor, first * factor
            return (covariance, first) if phi is None else project_quadrature_moments(covariance, first, phi)
        alpha = _annihilation_means(generating)
        normal, anomalous = [], []
        for i in range(nwire):
            normal.append(torch.stack([_bargmann_derivative(generating, (i, j + nwire)) for j in range(nwire)], -1))
            anomalous.append(
                torch.stack([_bargmann_derivative(generating, (i + nwire, j + nwire)) for j in range(nwire)], -1)
            )
        normal = torch.stack(normal, dim=-2)
        anomalous = torch.stack(anomalous, dim=-2)
        second, first = quadrature_moments_ladder(
            alpha, normal, anomalous, weight, centered=centered, normalize=normalize
        )
        return (second, first) if phi is None else project_quadrature_moments(second, first, phi)

    @_loss_readout
    def photon_number_mean_var(self, wires: int | list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Get normalized photon-number expectation and variance without Fock truncation.

        The variance uses :math:`n^2=(a^\dagger)^2a^2+n`, so non-Gaussian fourth
        moments are evaluated explicitly.

        Args:
            wires: The indices of the modes to measure, in output order. Default: ``None`` (all modes)

        Returns:
            ``(mean, var)``, each with shape ``(batch, len(wires))``.
            The state weight must be positive.
        """
        wires = moment_wires(wires, self.nmode)
        return self._photon_number_groups([[wire] for wire in wires])

    def _photon_number_groups(self, groups: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Read the mean and variance of the sum of photon numbers in each group."""
        wires = [w for group in groups for w in group]
        generating, weight = self._prepare_moments(wires)
        nwire = len(wires)
        mean, factorial = [], []
        start = 0
        for group in groups:
            indices = range(start, start + len(group))
            mean.append(sum(_bargmann_derivative(generating, (i, i + nwire)) for i in indices))
            factorial.append(
                sum(
                    (1 if i == j else 2) * _bargmann_derivative(generating, (i, j, i + nwire, j + nwire))
                    for i in indices
                    for j in range(i, indices.stop)
                )
            )
            start = indices.stop
        mean = torch.stack(mean, dim=-1).real / weight[:, None]
        factorial = torch.stack(factorial, dim=-1).real / weight[:, None]
        return mean, factorial + mean - mean.square()

    @overload
    def photon_number_moments(
        self,
        wires: int | list[int] | None = None,
        *,
        powers: None = None,
        normal_ordered: bool = False,
        centered: bool | None = None,
        normalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @overload
    def photon_number_moments(
        self,
        wires: int | list[int] | None = None,
        *,
        powers: Sequence[Sequence[int]] | torch.Tensor,
        normal_ordered: bool = False,
        centered: bool | None = None,
        normalize: bool = True,
    ) -> torch.Tensor: ...

    @_loss_readout
    def photon_number_moments(
        self,
        wires: int | list[int] | None = None,
        *,
        powers: Sequence[Sequence[int]] | torch.Tensor | None = None,
        normal_ordered: bool = False,
        centered: bool | None = None,
        normalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        r"""Compute photon-number moments of this Bargmann state without a Fock cutoff.

        After ``post_select(..., normalize=False)``, set ``normalize=False`` here to retain the
        branch weight :math:`W=\operatorname{Tr}\rho`. An all-zero exponent row then returns :math:`W`.
        See :meth:`~deepquantum.photonic.circuit.QumodeCircuit.photon_number_moments` for the
        moment definitions and the derivatives at zero weight.

        Args:
            wires: Distinct local modes in output order. Default: ``None`` (all modes)
            powers: Rows of nonnegative integer exponents in ``wires`` order. Default: ``None``
            normal_ordered: Use falling factorials. Incompatible with ``centered=True``. Default: ``False``
            centered: Subtract the normalized mean of each mode before taking powers.
                Default: ``None`` (center only when ``powers=None`` and ``normal_ordered=False``)
            normalize: Divide by the branch weight, which must then be positive. Default: ``True``

        Returns:
            For :math:`K` modes, ``(second, mean)`` of shape ``(batch, K, K)`` and ``(batch, K)``
            if ``powers=None``. Otherwise, a real tensor of shape ``(batch, len(powers))`` in request order.
        """
        resolved_centered = resolve_photon_centering(powers, normal_ordered, centered)
        generating, weight = self._prepare_moments(wires, require_positive=normalize)
        nwire = generating.nfree // 2
        terms = None if powers is None else moment_powers(powers, nwire)
        return _photon_number_moments(
            generating,
            terms,
            weight,
            normal_ordered=normal_ordered,
            centered=resolved_centered,
            normalize=normalize,
        )

    def wigner(
        self,
        wire: int,
        xrange: int | list = 10,
        prange: int | list = 10,
        npoints: int | list = 100,
        plot: bool = True,
        k: int = 0,
        normalize: bool = True,
    ) -> torch.Tensor:
        r"""Get the discretized Wigner function of the specified mode without Fock truncation.

        Other modes are traced out. The function of the reduced density operator :math:`\rho` is

        .. math::

            W(x,p) = \int\frac{du\,dv}{(2\pi)^2}\,e^{-i(ux+vp)}
                \operatorname{Tr}\!\left[\rho\,e^{i(u\hat x+v\hat p)}\right],

        so that :math:`\iint W\,dx\,dp=\operatorname{Tr}\rho` in the current ``hbar`` and ``kappa`` units.

        Args:
            wire: The Wigner function for the given wire.
            xrange: The range of quadrature x, as a half-width or ``[min, max]``. Default: 10
            prange: The range of quadrature p, as a half-width or ``[min, max]``. Default: 10
            npoints: The number of discretization points, shared or as ``[nx, np]``. Default: 100
            plot: Whether to plot the Wigner function. Default: ``True``
            k: The index of the Wigner function within the batch to plot. Default: 0
            normalize: Whether to divide by the sum over the grid times the cell area. With ``False``, return the
                analytic values including the state weight, such as the event probability of a conditional
                state from ``post_select(..., normalize=False)``. A grid whose sum is not positive, for example
                far from the state or inside a negative region, raises ``ValueError``. Default: ``True``

        Returns:
            Real tensor of shape ``(batch, nx, np)``.

        Note:
            The cost grows with the number of terms times ``nx * np``. A ket with :math:`L` terms has
            :math:`L(L+1)/2` ket-bra pairs. Pairs whose combined effect is below the rounding error are skipped.
            Interference of many photons between modes can cancel the terms of a reduced state. An estimated
            relative error above 1e-6 raises ``ValueError``.
        """
        wire = self._check_wire(wire)
        kernel = self._readout_kernel()
        xvec, pvec = _wigner_grid(xrange, prange, npoints, kernel.mat_a, normalize)
        values = self._wigner_values(kernel, wire, xvec, pvec)
        if normalize:
            cell = (xvec[1] - xvec[0]) * (pvec[1] - pvec[0])
            values = values / self._grid_integral(values * cell)
        values = values.to(self.mat_a.real.dtype)
        if plot:
            plot_wigner(values, xvec, pvec, k)
        return values

    def marginal(
        self, wire: int, phi: Any = 0.0, xrange: int | list = 10, npoints: int = 100, plot: bool = True, k: int = 0
    ) -> torch.Tensor:
        r"""Get the discretized probability density of :math:`x\cos\phi + p\sin\phi` in the specified mode.

        Other modes are traced out. The density is evaluated analytically, without a Wigner function or a
        Fock truncation, in the current ``hbar`` and ``kappa`` units. It integrates to the state weight and is not
        normalized on the grid.

        Args:
            wire: The marginal function for the given wire.
            phi: The quadrature angle in radians. A tensor can carry gradients. Default: 0
            xrange: The range of the quadrature, as a half-width or ``[min, max]``. Default: 10
            npoints: The number of discretization points for the quadrature. Default: 100
            plot: Whether to plot the marginal function. Default: ``True``
            k: The index of the marginal function within the batch to plot. Default: 0

        Returns:
            Real tensor of shape ``(batch, npoints)``.

        Note:
            A one-mode ket uses the squared wavefunction, so its density is nonnegative. In other cases the terms
            can cancel, which leaves errors of the order of the machine precision times the largest density.
            As in :meth:`wigner`, an estimated relative error above 1e-6 raises ``ValueError``.
        """
        wire = self._check_wire(wire)
        kernel = self._readout_kernel()
        grid = _phase_grid(xrange, npoints, 'xrange', kernel.mat_a)
        values = self._marginal_values(kernel, wire, phi, grid).to(self.mat_a.real.dtype)
        if plot:
            plot_marginal(values, grid, k)
        return values

    def _check_wire(self, wire: int | torch.Tensor) -> int:
        """Validate the mode of a single-mode readout."""
        wire = index(wire)
        if not 0 <= wire < self.nmode:
            raise ValueError(f'wire must be between 0 and {self.nmode - 1}, got {wire}')
        return wire

    def _readout_kernel(self) -> BargmannPolyExp:
        """Use double precision for phase-space sums where the device supports it."""
        return self.polyexp if self.mat_a.device.type == 'mps' else self.polyexp.to(dtype=torch.complex128)

    @staticmethod
    def _grid_integral(values: torch.Tensor) -> torch.Tensor:
        """Sum the cells of each Wigner function and require a positive result above its rounding error."""
        total = values.sum(dim=(1, 2), keepdim=True)
        # Compare with the sum of magnitudes, since a conditional state can have a very small weight.
        size = values.detach().abs().sum(dim=(1, 2), keepdim=True)
        limit = values.shape[1] * values.shape[2] * torch.finfo(values.dtype).eps * size
        with _validation_values(torch.isfinite(total) & (total.detach() > limit)) as (valid, _):
            if not bool(valid.all()):
                raise ValueError(
                    'Grid normalization requires a finite positive sum of the Wigner function in every batch entry. '
                    'Enlarge xrange and prange, increase npoints, or use normalize=False'
                )
        return total

    @_loss_readout
    def _wigner_values(
        self, kernel: BargmannPolyExp, wire: int, xvec: torch.Tensor, pvec: torch.Tensor
    ) -> torch.Tensor:
        return self._check_density(_wigner_function(kernel, self.den_mat, wire, xvec, pvec))

    @_loss_readout
    def _marginal_values(self, kernel: BargmannPolyExp, wire: int, phi: Any, grid: torch.Tensor) -> torch.Tensor:
        return self._check_density(_quadrature_density(kernel, self.den_mat, wire, phi, grid))

    @staticmethod
    def _check_density(values: torch.Tensor) -> torch.Tensor:
        """Reject the result of a kernel whose coefficients cannot represent the state."""
        with _validation_values(values) as (checked, _):
            if not bool(torch.isfinite(checked).all()):
                raise ValueError('Phase-space values must be finite')
        return values

    @_loss_readout
    def to_fock(self, cutoff: int | None = None) -> torch.Tensor:
        """Get the Fock state tensor.

        Axes follow local mode order. ``cutoff=C`` keeps photon numbers ``0, ..., C - 1``.
        The recurrence can split batches and superpositions according to :func:`deepquantum.photonic.set_chunk_budget`.
        Shared indices and a single term, including its auxiliary derivatives, must fit the
        limit set by :func:`deepquantum.photonic.set_bargmann_memory_limit`.

        Args:
            cutoff: The Fock space truncation for readout. Default: ``None`` (which means ``self.cutoff``)

        Returns:
            Fock amplitudes with shape ``(batch, C, ..., C)`` or a density matrix with shape
            ``(batch, ket axes..., bra axes...)``.
        """
        cutoff = self.cutoff if cutoff is None else int(cutoff)
        polyexp = self.polyexp
        return polyexp.to_fock((cutoff,) * polyexp.nfree)

    def __repr__(self) -> str:
        """Return a string representation of the ``BargmannState``."""
        return (
            f'BargmannState(nmode={self.nmode}, den_mat={self.den_mat}, '
            f'batch={self.mat_a.shape[0]}, aux_shape={tuple(self.coeff_c.shape[2:])}, dtype={self.mat_a.dtype})'
        )


def _bosonic_covariance(cov: torch.Tensor) -> torch.Tensor:
    """Allow roundoff in real symmetric Gaussian components without discarding complex covariances."""
    real = cov.real
    vacuum = dqp.hbar / (4 * dqp.kappa**2)
    tolerance = 100 * torch.finfo(real.dtype).eps * (vacuum + real.abs())
    valid = torch.isfinite(cov) & ((real - real.mT).abs() <= tolerance)
    if cov.is_complex():
        valid = valid & (cov.imag.abs() <= tolerance)
    symmetric = (real + real.mT) / 2
    if not bool(valid.all()) or bool(torch.linalg.cholesky_ex(symmetric).info.any()):
        raise ValueError('Bosonic conversion requires real positive-definite symmetric component covariances.')
    return symmetric


class BosonicState(nn.Module):
    r"""A Bosoncic state of n modes, representing by a linear combination of Gaussian states.

    Args:
        state: The Bosoncic state. It can be a vacuum state with ``'vac'``, or arbitrary
            linear combinations of Gaussian states with ``[cov, mean, weight]``. ``cov``,``mean`` and ``weight`` are
            the covariance matrices, the displacement vectors and the weights of the Gaussian states, respectively.
            Use ``xxpp`` convention and :math:`\hbar=2` by default.
            Default: ``'vac'``
        nmode: The number of modes in the state. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
    """

    def __init__(self, state: str | list = 'vac', nmode: int | None = None, cutoff: int | None = None) -> None:
        super().__init__()
        self._normalized_source = state == 'vac'
        if state == 'vac':
            if nmode is None:
                nmode = 1
            cov = torch.eye(2 * nmode) * dqp.hbar / (4 * dqp.kappa**2)
            mean = torch.zeros(2 * nmode, 1) + 0j
            weight = torch.tensor([1]) + 0j
        elif isinstance(state, list):
            cov = _as_real_tensor(state[0])
            mean = state[1]
            weight = state[2]
            if not isinstance(mean, torch.Tensor):
                mean = torch.tensor(mean, dtype=_default_complex_dtype())
            if not isinstance(weight, torch.Tensor):
                weight = torch.tensor(weight, dtype=_default_complex_dtype())
            if nmode is None:
                nmode = cov.shape[-1] // 2
        ncomb = weight.shape[-1]
        if cov.ndim == 2:
            cov = cov.reshape(1, 1, 2 * nmode, 2 * nmode)
        elif cov.ndim == 3:
            cov = cov.reshape(-1, ncomb, 2 * nmode, 2 * nmode)
        if mean.ndim == 2:
            if mean.shape[-1] == 1:
                mean = mean.reshape(1, 1, 2 * nmode, 1)
            elif mean.shape[0] == ncomb:
                mean = mean.reshape(1, ncomb, 2 * nmode, 1)
        elif mean.ndim == 3:
            mean = mean.reshape(-1, ncomb, 2 * nmode, 1)
        weight = weight.reshape(-1, ncomb)
        assert cov.ndim == mean.ndim == 4
        assert cov.shape[0] == mean.shape[0]
        assert cov.shape[-2] == cov.shape[-1] == 2 * nmode, (
            'The shape of the covariance matrix should be (2*nmode, 2*nmode)'
        )
        assert mean.shape[-2] == 2 * nmode, 'The length of the mean vector should be 2*nmode'
        self.register_buffer('cov', cov)
        self.register_buffer('mean', mean)
        self.register_buffer('weight', weight)
        self.nmode = nmode
        if cutoff is None:
            cutoff = 5
        self.cutoff = cutoff

    def _apply(self, fn: Any) -> 'BosonicState':
        # Keep buffer order stable when a subclass registers additional grid settings.
        tensors = apply_complex_fix(fn, {'mean': self.mean, 'weight': self.weight})
        # A float32 move must not undo the extra precision of small coherences.
        target = tensors['weight']
        if self.weight.real.dtype == torch.double and target.dtype == torch.cfloat:
            with _validation_values(self.weight) as (weight, _):
                if ((weight != 0) & (weight.abs() < torch.finfo(torch.float32).tiny)).any():
                    if target.device.type == 'mps':
                        raise ValueError('Small Bosonic coherences require double precision.')
                    tensors['weight'] = self.weight.to(target.device)
        self.mean = self.weight = None
        try:
            super()._apply(fn)
        finally:
            self._buffers.update(tensors)
        return self

    def _replace_mode(self, wire: int, local: 'BosonicState') -> 'BosonicState':
        """Replace one mode by an independent built-in source with a shared covariance.

        Each incoming Gaussian retains its marginal on the untouched modes. Its weight is
        multiplied by every local weight, with the local component index varying fastest.
        """
        indices = [wire, wire + self.nmode]
        cov_dtype, mean_dtype, weight_dtype = _bosonic_field_dtypes([self, local])
        mean = self.mean.to(mean_dtype)
        cov = self.cov.to(cov_dtype, copy=True)
        local_cov = local.cov.to(cov.dtype)
        cov[..., indices, :] = 0
        cov[..., :, indices] = 0
        cov[..., wire, indices] = local_cov[..., 0, :]
        cov[..., wire + self.nmode, indices] = local_cov[..., 1, :]
        count = local.weight.shape[1]
        if cov.shape[1] != 1:
            cov = cov.repeat_interleave(count, dim=1)
        mean = mean[:, :, None].expand(-1, self.weight.shape[1], count, -1, -1).clone()
        mean[..., indices, :] = local.mean.to(mean_dtype)[:, None]
        weight = self.weight.to(weight_dtype)[:, :, None] * local.weight.to(weight_dtype)[:, None, :]
        result = BosonicState([cov, mean.flatten(1, 2), weight.flatten(1, 2)], self.nmode, self.cutoff)
        result._normalized_source = self._normalized_source and local._normalized_source
        return result

    def tensor_product(self, state: 'BosonicState') -> 'BosonicState':
        """Get the tensor product of two Bosonic states."""
        return combine_bosonic_states([self, state])

    @_loss_readout
    def to_bargmann(self) -> BargmannState:
        """Convert the stored Gaussian expansion to a Bargmann density kernel without a Fock cutoff.

        Each Gaussian contributes one term, including signed or complex coherences.
        Covariances must be real, symmetric and positive definite. Means and weights can be complex.
        This preserves the supplied weights and any approximation already made in the
        expansion, e.g. the amplitude threshold of a finite GKP sum.
        """
        dtype = torch.promote_types(
            self.cov.real.dtype, torch.promote_types(self.mean.real.dtype, self.weight.real.dtype)
        )
        dtype = torch.float64 if dtype == torch.float64 else torch.float32
        cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        cov = _bosonic_covariance(self.cov.to(cdtype if self.cov.is_complex() else dtype))
        mean, weight = self.mean.to(cdtype), self.weight.to(cdtype)
        batch, nlin = torch.broadcast_shapes(cov.shape[:2], mean.shape[:2], weight.shape)
        a, b, c = _gaussian_density_kernel(cov, mean)
        coeff = c * weight
        if not bool(torch.isfinite(coeff).all()) or bool(((coeff == 0) & (weight != 0)).any()):
            raise ValueError('Gaussian coefficients exceed the available precision. Use higher precision.')
        kernel = BargmannPolyExp._from_tensors(a.expand(batch, nlin, -1, -1), b.expand(batch, nlin, -1), coeff)
        return BargmannState(kernel, den_mat=True, cutoff=self.cutoff)

    @_loss_readout
    def wigner(
        self,
        wire: int,
        xrange: int | list = 10,
        prange: int | list = 10,
        npoints: int | list = 100,
        plot: bool = True,
        k: int = 0,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Get the discretized Wigner function of the specified mode.

        Args:
            wire: The Wigner function for the given wire.
            xrange: The range of quadrature x. Default: 10
            prange: The range of quadrature p. Default: 10
            npoints: The number of discretization points for quadratures. Default: 100
            plot: Whether to plot the Wigner function. Default: ``True``
            k: The index of the Wigner function within the batch to plot. Default: 0
            normalize: Whether to normalize the Wigner function. Default: ``True``
        """
        return cv_to_wigner([self.cov, self.mean, self.weight], wire, xrange, prange, npoints, plot, k, normalize)

    @_loss_readout
    def marginal(
        self, wire: int, phi: float = 0.0, xrange: int | list = 10, npoints: int = 100, plot: bool = True, k: int = 0
    ) -> torch.Tensor:
        r"""Get the discretized marginal distribution of the specified mode along :math:`x\cos\phi + p\sin\phi`.

        Args:
            wire: The marginal function for given wire.
            phi: The angle used to compute the linear combination of quadratures. Default: 0
            xrange: The range of quadrature. Default: 10
            npoints: The number of discretization points for quadrature. Default: 100
            plot: Whether to plot the marginal function. Default: ``True``
            k: The index of the marginal function within the batch to plot. Default: 0
        """
        from .gate import PhaseShift

        xvec = _phase_grid(xrange, npoints, 'xrange', self.cov)
        if not isinstance(wire, torch.Tensor):
            wire = torch.tensor(wire, device=self.cov.device).reshape(1)
        idx = torch.cat([wire, wire + self.nmode])  # xxpp order
        cov = self.cov[..., idx[:, None], idx]
        mean = self.mean[..., idx, :]
        r = PhaseShift(inputs=-phi, nmode=1, wires=[0], cutoff=self.cutoff)
        r.to(cov.device, cov.dtype)
        cov, mean = r([cov, mean])  # (batch, ncomb, 2, 2)
        cov = cov[..., 0, 0].unsqueeze(1)
        mean = mean[..., 0, 0].unsqueeze(1)
        prefactor = 1 / (torch.sqrt(2 * torch.pi * cov))  # (batch, 1, ncomb)
        coeff = self.weight.unsqueeze(1) * prefactor
        exponent = -0.5 * (xvec.reshape(-1, 1) - mean) ** 2 / cov
        marginal_vals = _weighted_exp(coeff, exponent).sum(2).real.to(cov.dtype)
        if plot:
            plot_marginal(marginal_vals, xvec, k)
        return marginal_vals


def _cat_overlap(intensity: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the relative bra phase, coherent overlap and half the cat norm squared."""
    # Keep the small difference 1 - exp(-2 |alpha|^2) for an odd cat.
    exponent = -2 * intensity
    overlap = exponent.exp()
    # Integer parity has an exact real phase, including for floating-point tensors.
    parity = p.round() if p.is_floating_point() else p
    phase = 1 - 2 * (parity % 2)
    if p.is_floating_point():
        phase = phase * torch.exp(-1j * torch.pi * (p - parity))
    norm = -exponent.expm1() + (1 + phase.real) * overlap
    with _validation_values(norm) as (values, _):
        if (values == 0).any():
            raise ValueError('An odd cat state requires a nonzero displacement.')
    return phase, overlap, norm


class CatState(BosonicState):
    r"""Single-mode cat state.

    The cat state is a superposition of coherent states. Very small single-precision
    coherences use double-precision weights where available to retain their gradients.

    See https://arxiv.org/abs/2103.05530 Section IV B.

    Args:
        r: Displacement magnitude :math:`|r|`. Default: ``None``
        theta: Displacement angle :math:`\theta`. Default: ``None``
        p: Parity setting the relative phase :math:`p\pi`. Use ``0`` for an even cat or ``1`` for an odd cat.
            An odd cat requires a nonzero displacement. Default: 1
        cutoff: The Fock space truncation. Default: ``None``
    """

    def __init__(self, r: Any = None, theta: Any = None, p: int = 1, cutoff: int | None = None) -> None:
        nmode = 1
        if r is None:
            r = torch.rand(1)[0]
        if theta is None:
            theta = torch.rand(1)[0] * 2 * torch.pi
        r = _as_real_tensor(r)
        theta = _as_real_tensor(theta)
        if not isinstance(p, torch.Tensor):
            p = torch.as_tensor(p, device=r.device)
        alpha = torch.stack([r * theta.cos(), r * theta.sin()])
        covs = torch.eye(2, dtype=alpha.dtype, device=alpha.device) * (dqp.hbar / (4 * dqp.kappa**2))
        cross = torch.stack([alpha[1], -alpha[0]]) * 1j
        axis = alpha + 0j
        means = torch.stack([axis, -axis, cross, -cross]) * (dqp.hbar**0.5 / dqp.kappa)

        intensity = alpha.square().sum(0)
        phase, overlap, norm = _cat_overlap(intensity, p)
        # The Wigner derivative with respect to the overlap can exceed float32.
        with _validation_values(overlap) as (values, _):
            if (
                intensity.dtype == torch.float32
                and intensity.device.type != 'mps'
                and (values < 2 * torch.finfo(intensity.dtype).tiny).any()
            ):
                overlap = (-2 * intensity.double()).exp()
        # Each diagonal term and its interference partner contribute 1/2 to the real trace.
        interference = 0.5 * overlap * phase / norm + 0j
        with _validation_values(interference) as (values, _):
            if (values == 0).any():
                raise ValueError('A cat coherence underflowed. Use higher precision.')
        diagonal = 0.5 - interference.real + 0j
        weights = torch.stack([diagonal, diagonal, interference, interference.conj()])
        state = [covs, means, weights]
        super().__init__(state, nmode, cutoff)
        self._normalized_source = True


def _check_grid_params(epsilon: Any, threshold: Any, name: str) -> tuple[float, float]:
    """Validate the damping and the backend-specific threshold without detaching the state parameters."""
    eps, threshold = (float(x.detach() if isinstance(x, torch.Tensor) else x) for x in (epsilon, threshold))
    if not 0 < eps < math.inf:
        raise ValueError('epsilon must be finite and positive')
    if not 0 < threshold < 1:
        raise ValueError(f'{name} must be between 0 and 1')
    return eps, threshold


def _bosonic_grid_params(epsilon: Any, amp_cutoff: float | None) -> tuple[torch.Tensor, float, float]:
    """Choose the weight threshold at the damping precision before truncating the signed Gaussian sum."""
    damping = _as_real_tensor(epsilon)
    if amp_cutoff is None:
        amp_cutoff = 1e-12 if damping.dtype == torch.double else 1e-9
    eps, threshold = _check_grid_params(epsilon, amp_cutoff, 'amp_cutoff')
    return damping, eps, threshold


def _grid_ket(spacing: float, amplitudes: torch.Tensor, epsilon: Any, env_cutoff: float) -> BargmannPolyExp:
    r"""Construct the normalized Bargmann ket of a damped grid of position eigenstates.

    With :math:`[\hat{q},\hat{p}]=i`, damping the peak at :math:`x_s` gives

    .. math::

        e^{-\epsilon\hat{n}}\ket{x_s} \mapsto
        \exp\left(-\frac{e^{-2\epsilon}}{2} z^2 + \sqrt{2}e^{-\epsilon}x_s z - \frac{x_s^2}{2}\right).

    Args:
        spacing: Distance between neighboring peaks for :math:`\hbar=1`.
        amplitudes: Complex amplitudes of one or two interleaved combs, assigned to the peaks in turn.
        epsilon: The finite energy damping parameter.
        env_cutoff: Damping envelope threshold relative to the largest peak of the same comb.
    """
    eps, env_cutoff = _check_grid_params(epsilon, env_cutoff, 'env_cutoff')
    # The envelope exp(-x**2 * tanh(epsilon) / 2) selects the peaks. Leaving out the amplitudes keeps the
    # truncated combs fixed for all Bloch angles, including zero amplitudes with nonzero angle derivatives.
    ncomb = len(amplitudes)
    bound = -2 * math.log(env_cutoff) / math.tanh(eps) / spacing**2
    smax = math.isqrt(math.floor(bound + ncomb - 1))
    if (smax * spacing) ** 2 / 2 > -math.log(torch.finfo(torch.double).tiny):
        raise ValueError('The squeezing exceeds the double-precision range of the ket. Increase epsilon or env_cutoff')
    # The coefficients exp(-x**2 / 2) underflow in single precision at moderate squeezing.
    epsilon = torch.as_tensor(epsilon, dtype=torch.double)
    s = torch.arange(-smax, smax + 1, device=epsilon.device)
    s = s[s**2 - (s % ncomb) ** 2 < bound]
    amplitudes = amplitudes.to(epsilon.device)[s % ncomb]
    x = s.double() * spacing
    nterm = len(x)
    # Buffers need their own memory to be restored from a state_dict.
    mat_a = (-torch.exp(-2 * epsilon) + 0j).expand(1, nterm, 1, 1).clone()
    vec_b = (2**0.5 * torch.exp(-epsilon) * x + 0j).reshape(1, nterm, 1)
    coeff_c = (amplitudes * torch.exp(-(x**2) / 2)).reshape(1, nterm)
    kernel = BargmannPolyExp._from_tensors(mat_a, vec_b, coeff_c)
    # Compare the residual with the sum of magnitudes before normalizing a nearly cancelled comb.
    projector, scale = kernel._projector()
    overlaps = projector._contract([(0, 1)], scale).coeff_c
    norm = BargmannState._check_trace(overlaps.sum(1), torch.double)
    # Require at least half the significant digits to survive the sum.
    tolerance = math.sqrt(torch.finfo(norm.dtype).eps) * overlaps.detach().abs().sum(1)
    with _validation_values(norm <= tolerance) as (unreliable, _):
        if bool(unreliable.any()):
            raise ValueError('Destructive interference prevents reliable normalization in double precision')
    return kernel._scale_terms(norm.rsqrt().unsqueeze(1))


class GKPStateBargmann(BargmannState):
    r"""Normalized finite-energy GKP ket in the Bargmann representation.

    The logical amplitudes are :math:`\cos(\theta/2)` and :math:`e^{-i\phi}\sin(\theta/2)`.
    Both combs retain their peaks even at zero amplitude, preserving angle derivatives.

    Args:
        theta: Bloch polar angle in radians. Default: a random angle.
        phi: Bloch azimuth in radians. Default: a random angle.
        epsilon: Positive finite-energy damping in :math:`e^{-\epsilon\hat n}`. Default: 0.05.
        env_cutoff: Damping envelope threshold relative to the largest peak of each comb. Default: 1e-4.
        cutoff: Fock dimension for readout only. Default: 5.

    Note:
        Construction uses double precision. Destructive interference that prevents reliable
        normalization raises ``ValueError``. With the default envelope threshold, ket norms and
        density traces have been tested at 18 dB for one mode and 16 dB for two, using
        :math:`-10\log_{10}\tanh\epsilon`. See :class:`BargmannState` for ``polyexp.log_scale``.
    """

    def __init__(
        self,
        theta: Any = None,
        phi: Any = None,
        epsilon: Any = 0.05,
        env_cutoff: float = 1e-4,
        cutoff: int | None = None,
    ) -> None:
        theta, phi = (torch.rand(1)[0] * 2 * torch.pi if x is None else x for x in (theta, phi))
        theta, phi = (torch.as_tensor(x, dtype=torch.double).reshape(()) for x in (theta, phi))
        amplitudes = torch.stack([torch.cos(theta / 2) + 0j, torch.exp(-1j * phi) * torch.sin(theta / 2)])
        super().__init__(_grid_ket(math.sqrt(math.pi), amplitudes, epsilon, env_cutoff), cutoff=cutoff)


class QunaughtStateBargmann(BargmannState):
    r"""Normalized double-precision Bargmann ket of a finite-energy qunaught.

    The comb spacing is :math:`\sqrt{2\pi}` in both quadratures for :math:`\hbar=1`.
    See :class:`GKPStateBargmann` for squeezing and :class:`BargmannState` for ``polyexp.log_scale``.

    Args:
        epsilon: Positive finite-energy damping in :math:`e^{-\epsilon\hat n}`. Default: 0.05.
        env_cutoff: Damping envelope threshold relative to the largest peak. Default: 1e-4.
        cutoff: Fock dimension for readout only. Default: 5.
    """

    def __init__(self, epsilon: Any = 0.05, env_cutoff: float = 1e-4, cutoff: int | None = None) -> None:
        amplitudes = torch.ones(1, dtype=torch.cdouble)
        super().__init__(_grid_ket(math.sqrt(2 * math.pi), amplitudes, epsilon, env_cutoff), cutoff=cutoff)


# ruff: noqa: E741
class _GridStateBosonic(BosonicState):
    """Store preparation settings as snapshots. Gradients flow through the original inputs."""

    _version = 2  # Version 1 stored only cov, mean and weight.

    def __init__(self, state: list, epsilon: float, amp_cutoff: float, cutoff: int | None) -> None:
        super().__init__(state, 1, cutoff)
        self.register_buffer('epsilon', self.cov.new_tensor(epsilon))
        self.register_buffer('amp_cutoff', self.cov.new_tensor(amp_cutoff))
        self._normalized_source = True

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        # Old pickles can contain stale constructor attributes instead of saved buffers.
        if 'amp_cutoff' not in self._buffers:
            for name in ('epsilon', 'amp_cutoff'):
                if hasattr(self, name):
                    delattr(self, name)
                self.register_buffer(name, self.cov.new_zeros(()))

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        grid = {prefix + name for name in ('cov', 'mean', 'weight')}
        keys = grid | {prefix + 'epsilon', prefix + 'amp_cutoff'}
        present = keys.intersection(state_dict)
        if present == grid and local_metadata.get('version', 1) < 2:
            for name in ('epsilon', 'amp_cutoff'):
                state_dict[prefix + name] = state_dict[prefix + 'cov'].new_zeros(())
        errors = len(error_msgs)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        # Partial or failed loads can leave old peaks in place. Do not mutate assigned checkpoint tensors.
        if present and (present != keys or len(error_msgs) > errors):
            self.epsilon = self.cov.new_zeros(())
            self.amp_cutoff = self.cov.new_zeros(())


class GKPStateBosonic(_GridStateBosonic):
    r"""Finite-energy GKP state represented as a signed sum of Gaussians.

    The logical amplitudes are :math:`\cos(\theta/2)` and :math:`e^{-i\phi}\sin(\theta/2)`.
    See https://arxiv.org/abs/2103.05530 Section IV A.

    Args:
        theta: Bloch polar angle in radians. Default: a random angle.
        phi: Bloch azimuth in radians. Default: a random angle.
        epsilon: Positive finite-energy damping parameter. Default: 0.05.
        amp_cutoff: Threshold on absolute Gaussian weights before normalization. When either angle
            requires gradients or carries a forward-mode tangent, only the damping envelope is thresholded.
            Default: ``None`` uses 1e-9 for single-precision ``epsilon`` and 1e-12 for double precision.
        cutoff: Fock dimension for readout only. Default: 5.

    Note:
        Trainable angles retain terms with zero weight but nonzero derivatives. This can change
        the forward approximation, especially for loose cutoffs. Use the same differentiation mode
        when comparing nearby angles. At single-precision ``epsilon=0.05``, logical zero retains
        831 components with fixed angles and 1649 with trainable angles at the default cutoff.
        Component counts multiply across independent modes. A larger ``amp_cutoff`` reduces cost
        but can produce negative photon statistics when positive and negative weights cancel.
    """

    def __init__(
        self,
        theta: Any = None,
        phi: Any = None,
        epsilon: Any = 0.05,
        amp_cutoff: float | None = None,
        cutoff: int | None = None,
    ) -> None:
        epsilon, eps, threshold = _bosonic_grid_params(epsilon, amp_cutoff)

        def angle_input(value):
            if value is None:
                return torch.rand(1)[0] * 2 * torch.pi
            if isinstance(value, (list, tuple)):
                (value,) = value
            return value

        theta, phi = angle_input(theta), angle_input(phi)
        exp_eps = torch.exp(-2 * epsilon)
        # Only the discrete grid size is detached. The weights and peak locations retain gradients.
        z_max = math.ceil(math.sqrt(-4 * math.log(threshold) / (math.pi * math.tanh(eps))))
        coords = torch.arange(-z_max, z_max + 1, dtype=exp_eps.dtype, device=epsilon.device)
        grid_x, grid_y = torch.meshgrid(coords, coords, indexing='ij')
        means = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=1)

        # Compute the envelope on the floating-point grid before converting indices to integers.
        radius_sq = means.square().sum(-1)
        envelope = torch.exp(-0.25 * torch.pi * radius_sq * (1 - exp_eps) / (1 + exp_eps))
        coefficients = self._lattice_coefficients(theta, phi, envelope)
        row, col = means.long().remainder(4).unbind(-1)
        weights = coefficients[row, col] * envelope
        # Only angular derivatives can survive at a zero of a logical coefficient.
        trainable = any(isinstance(a, torch.Tensor) and _has_derivative(a) for a in (theta, phi))
        filt = (envelope if trainable else weights.abs()) > exp_eps.new_tensor(threshold)
        weights = weights[filt] + 0j
        weights /= torch.sum(weights)
        means = means[filt]
        means = means * torch.exp(-epsilon) / (1 + exp_eps) * (torch.pi * dqp.hbar / 2) ** 0.5 / dqp.kappa + 0j
        covs = (
            torch.eye(2, dtype=exp_eps.dtype, device=epsilon.device)
            * dqp.hbar
            / (4 * dqp.kappa**2)
            * (1 - exp_eps)
            / (1 + exp_eps)
        )
        super().__init__([covs, means, weights], eps, threshold, cutoff)

    @staticmethod
    def _lattice_coefficients(theta: Any, phi: Any, envelope: torch.Tensor) -> torch.Tensor:
        """Return the 4-by-4 periodic coefficients in Eq. (43) and Appendix B of arXiv:2103.05530."""
        dtype = envelope.dtype
        for angle in (theta, phi):
            if isinstance(angle, torch.Tensor):
                dtype = torch.promote_types(dtype, angle.dtype)

        def sincos(angle: Any) -> tuple[torch.Tensor, torch.Tensor]:
            if isinstance(angle, torch.Tensor):
                angle = angle.to(device=envelope.device, dtype=dtype).reshape(())
                return angle.sin(), angle.cos()
            # Preserve exact zeros of the logical labels before rounding Python angles to FP32.
            sine = 0.0 if angle == math.pi else math.sin(angle)
            cosine = 0.0 if abs(angle) == math.pi / 2 else math.cos(angle)
            return envelope.new_tensor([sine, cosine], dtype=dtype).unbind()

        sin_theta, z = sincos(theta)
        sin_phi, cos_phi = sincos(phi)
        x, y = sin_theta * cos_phi, sin_theta * sin_phi
        one = torch.ones_like(z)
        return torch.stack(
            [
                torch.stack([one, z, one, z]),
                torch.stack([x, -y, -x, y]),
                torch.stack([one, -z, one, -z]),
                torch.stack([x, y, -x, -y]),
            ]
        )


class QunaughtStateBosonic(_GridStateBosonic):
    r"""Finite-energy qunaught represented as a signed sum of Gaussians.

    Its peaks are spaced by :math:`\sqrt{2\pi}` in both quadratures for :math:`\hbar=1`.
    A balanced beam splitter turns two qunaught states into a Bell pair of square GKP states.
    See https://arxiv.org/abs/2008.12791.

    Args:
        epsilon: Positive finite-energy damping parameter. Default: 0.05.
        amp_cutoff: Threshold on absolute Gaussian component weights before normalization.
            Default: ``None`` uses 1e-9 for single precision and 1e-12 for double precision.
        cutoff: Fock dimension for readout only. Default: 5.
    """

    def __init__(self, epsilon: Any = 0.05, amp_cutoff: float | None = None, cutoff: int | None = None) -> None:
        damping, eps, amp_cutoff = _bosonic_grid_params(epsilon, amp_cutoff)
        tanh = torch.tanh(damping)
        kmax = math.ceil(math.sqrt(-2 * math.log(amp_cutoff) / (math.pi * math.tanh(eps))))
        coords = torch.arange(-kmax, kmax + 1, device=tanh.device)
        k, l = (grid.reshape(-1) for grid in torch.meshgrid(coords, coords, indexing='ij'))
        # The ideal Wigner function has peaks at sqrt(pi / 2) * (k, l) with signs (-1)**(k * l).
        sign = 1 - 2 * (k * l % 2)
        points = torch.stack([k, l], dim=1).to(tanh.dtype)
        weights = sign * torch.exp(-0.5 * torch.pi * tanh * (points**2).sum(-1))
        filt = weights.detach().abs() > amp_cutoff
        weights = weights[filt] + 0j
        weights = weights / weights.sum()
        # Damping scales the ideal peak positions by 1 / cosh(epsilon).
        # Differentiating sqrt(1 - tanh**2) is singular when tanh rounds to one.
        decay = torch.exp(-damping)
        scale = (torch.pi * dqp.hbar) ** 0.5 / dqp.kappa * decay / (1 + decay.square())
        means = points[filt] * scale + 0j
        covs = torch.eye(2, dtype=tanh.dtype, device=tanh.device) * dqp.hbar / (4 * dqp.kappa**2) * tanh
        super().__init__([covs, means, weights], eps, amp_cutoff, cutoff)


class FockStateBosonic(BosonicState):
    """Single-mode Fock state, representing by a linear combination of Gaussian states.

    See https://arxiv.org/abs/2103.05530 Section IV C.

    Args:
        n: Particle number.
        r: The quality parameter for the approximation. Default: 0.05
        cutoff: The Fock space truncation. Default: ``None``
    """

    def __init__(self, n: int, r: Any = 0.05, cutoff: int | None = None) -> None:
        assert r**2 < 1 / n, 'NOT a physical state'
        nmode = 1
        m = np.arange(n + 1)
        combs = comb(n, m)
        weight = (1 - n * r**2) / (1 - (n - m) * r**2) * combs * (-1) ** (n - m)
        weight = torch.tensor(weight / weight.sum(), dtype=_default_complex_dtype())
        mean = torch.zeros([n + 1, 2, 1]) + 0j
        m = torch.tensor(m).reshape(-1, 1, 1)
        cov = torch.eye(2) * dqp.hbar / (4 * dqp.kappa**2) * (1 + (n - m) * r**2) / (1 - (n - m) * r**2)
        state = [cov, mean, weight]
        if cutoff is None:
            cutoff = n + 1
        super().__init__(state, nmode, cutoff)


class DistributedFockState(nn.Module):
    """A Fock state of n modes distributed between w nodes.

    Args:
        state: The Fock state. It can be a vacuum state with ``'vac'`` or ``'zeros'``.
            It can be a Fock basis state, e.g., ``[1,0,0]``, or a Fock state tensor,
            e.g., ``[(1/2**0.5, [1,0]), (1/2**0.5, [0,1])]``.
            Amplitude lists follow the dtype and device rules of ``FockState`` on each rank.
        nmode: The number of modes in the state. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
    """

    def __init__(self, state: Any, nmode: int | None = None, cutoff: int | None = None) -> None:
        super().__init__()
        self.world_size = comm_get_world_size()
        self.rank = comm_get_rank()
        assert 0 <= self.rank < self.world_size
        if state in ('vac', 'zeros'):
            state = [(1, [0] * nmode)]
        assert isinstance(state, list)
        if all(isinstance(i, int) for i in state):
            state = [(1.0, state)]
        assert all(isinstance(i, tuple) for i in state)
        nphoton = 0
        for s in state:
            nphoton = max(nphoton, sum(s[1]))
            if nmode is None:
                nmode = len(s[1])
        if cutoff is None:
            cutoff = nphoton + 1
        self.state = state  # list of tuples
        self.nmode = nmode
        self.cutoff = cutoff
        assert is_power(self.world_size, self.cutoff)
        assert cutoff**nmode >= self.world_size
        self.nmode_global = int(np.round(np.emath.logn(self.cutoff, self.world_size)))
        self.nmode_local = self.nmode - self.nmode_global
        self.num_amps_per_node = self.cutoff**self.nmode_local
        amps = _allocate_fock_tensor(state, [self.cutoff] * self.nmode_local)
        buffer = torch.zeros_like(amps)
        self.register_buffer('amps', amps)
        self.register_buffer('buffer', buffer)
        self.reset()

    def _apply(self, fn: Any) -> 'DistributedFockState':
        tensors_dict = {}
        names = ['amps', 'buffer']
        tensors_dict = {name: tensor for name in names if (tensor := self._buffers.pop(name)) is not None}
        super()._apply(fn)
        corrected = apply_complex_fix(fn, tensors_dict)
        for key, value in corrected.items():
            self.register_buffer(key, value)
        return self

    def reset(self) -> None:
        """Restore the local shard from the shared list of Fock amplitudes."""
        if self.amps.requires_grad or self.amps.is_inference():
            # Preserve earlier graphs and allow a differentiable run after inference.
            self.amps = torch.empty_like(self.amps)
        if self.buffer.is_inference():
            self.buffer = torch.zeros_like(self.buffer)
        else:
            self.buffer.zero_()
        shared = None
        if self.world_size > 1 and any(
            isinstance(amp, torch.Tensor) and _needs_shard_grad(amp) for amp, _ in self.state
        ):
            values = torch.stack(
                [
                    torch.as_tensor(amp, device=self.amps.device, dtype=self.amps.dtype).reshape(())
                    for amp, _ in self.state
                ]
            )
            shared = _share_with_shards(values)
            # Even an empty shard must contribute a zero gradient to the shared input.
            self.amps.fill_(shared[:0].sum())
        else:
            self.amps.zero_()
        for i, (amp, occupation) in enumerate(self.state):
            rank = list_to_decimal(occupation[: self.nmode_global], self.cutoff)
            if self.rank == rank:
                fock_basis = tuple(occupation[self.nmode_global :])
                self.amps[fock_basis] = amp if shared is None else shared[i]


def _allocate_fock_tensor(terms: list, shape: list[int]) -> torch.Tensor:
    """Allocate the state on the tensor amplitudes' device at their common complex precision."""
    dtype = torch.cfloat
    device = None
    for amplitude, _ in terms:
        if isinstance(amplitude, torch.Tensor):
            if device is not None and device != amplitude.device:
                raise ValueError('Tensor amplitudes must be on the same device.')
            device = amplitude.device
            dtype = torch.promote_types(dtype, amplitude.dtype)
        else:
            dtype = torch.promote_types(dtype, _default_complex_dtype())
    return torch.zeros(shape, dtype=dtype, device=device)


def combine_tensors(tensors: list[torch.Tensor], ndim_ds: int = 2) -> torch.Tensor:
    """Combine a list of 3D tensors for Bosonic states according to the dimension of direct sum.

    Args:
        tensors: The list of 3D tensors to combine.
        ndim_ds: The dimension of direct sum. Use 1 for direct sum along rows,
            or use 2 for direct sum along both rows and columns. Default: 2
    """
    assert ndim_ds in (1, 2)
    # Get number of tensors and their shapes
    n = len(tensors)
    shape_lst = [tensor.shape for tensor in tensors]
    len_lst, hs, ws = map(list, zip(*shape_lst, strict=True))
    size_h = sum(hs)
    if ndim_ds == 1:
        size_w = ws[0]
    elif ndim_ds == 2:
        size_w = sum(ws)
    # Expand tensors to combination dimensions
    expanded_tensors = []
    for i in range(n):
        # Insert new dimensions and expand for combination
        view_shape = [1] * n + list(tensors[i].shape[1:])  # tensors[i]: (len_i, h_i, w_i)
        view_shape[i] = tensors[i].shape[0]
        expand_shape = len_lst + list(tensors[i].shape[1:])
        expanded = tensors[i].view(*view_shape).expand(*expand_shape)
        expanded_tensors.append(expanded)
    # Create zero-initialized result template (len_1, len_2, ..., len_n, size_h, size_w)
    result = tensors[0].new_zeros(*len_lst, size_h, size_w)
    # Calculate block offsets
    row_offsets = torch.cumsum(torch.tensor([0] + hs[:-1]), 0).tolist()
    if ndim_ds == 2:
        col_offsets = torch.cumsum(torch.tensor([0] + ws[:-1]), 0).tolist()
    # Place each block in corresponding position
    for i in range(n):
        h, w = hs[i], ws[i]
        row_start = row_offsets[i]
        if ndim_ds == 1:
            result[..., row_start : row_start + h, :w] = expanded_tensors[i]
        elif ndim_ds == 2:
            col_start = col_offsets[i]
            result[..., row_start : row_start + h, col_start : col_start + w] = expanded_tensors[i]
    # Flatten result to (len_1*len_2*...*len_n, size_h, size_w)
    return result.view(-1, size_h, size_w)


def _bosonic_dtype(states: Sequence[BosonicState]) -> torch.dtype:
    """Match covariance and mean precision before combining independent sources."""
    dtype = states[0].cov.dtype
    for state in states:
        for tensor in (state.cov, state.mean, state.weight):
            dtype = torch.promote_types(dtype, tensor.dtype)
    return dtype


def _bosonic_field_dtypes(states: Sequence[BosonicState]) -> tuple[torch.dtype, torch.dtype, torch.dtype]:
    """Match precision across fields while keeping each all-real field real."""
    dtype = _bosonic_dtype(states)
    real = dtype.to_real()
    return (
        dtype if any(s.cov.is_complex() for s in states) else real,
        dtype if any(s.mean.is_complex() for s in states) else real,
        dtype if any(s.weight.is_complex() for s in states) else real,
    )


def combine_bosonic_states(states: list[BosonicState], cutoff: int | None = None) -> BosonicState:
    """Combine multiple Bosonic states into a single state.

    Args:
        states: List of Bosonic states to combine.
        cutoff: The Fock space truncation. If ``None``, the cutoff of the first state is used. Default: ``None``
    """
    covs = []
    means = []
    weights = []
    nmode = 0
    if cutoff is None:
        cutoff = states[0].cutoff
    cov_dtype, mean_dtype, weight_dtype = _bosonic_field_dtypes(states)
    shared_cov = all(state.cov.shape[1] == 1 for state in states)
    shared_weight = all(state.weight.shape[0] == 1 for state in states)
    for state in states:
        # Each Cartesian product must follow the weight order, even with a shared factor.
        cov, mean, weight = align_shape(state.cov, state.mean, state.weight)
        covs.append(xxpp_to_xpxp(state.cov if shared_cov else cov).to(cov_dtype))
        means.append(xxpp_to_xpxp(mean.to(mean_dtype)))
        weights.append((state.weight if shared_weight else weight).to(weight_dtype))
        nmode += state.nmode
    cov = xpxp_to_xxpp(vmap(combine_tensors)(covs))
    mean = xpxp_to_xxpp(vmap(combine_tensors)(means, ndim_ds=1))
    weight = vmap(multi_kron)(weights)
    combined = BosonicState([cov, mean, weight], nmode, cutoff)
    combined._normalized_source = all(state._normalized_source for state in states)
    if fields := _merge_fields(*states):
        combined._loss_fields = fields
    return combined
