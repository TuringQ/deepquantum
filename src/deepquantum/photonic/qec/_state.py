"""Opt-in QEC state views with precision guards and structure-aware readouts."""

import math
import re
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

import torch

from ..bargmann import BargmannPolyExp, _check_work
from ..gradient import _loss_readout
from ..moments import (
    check_moment_weight,
    moment_wires,
    project_quadrature_mean,
    project_quadrature_moments,
    quadrature_angles,
    resolve_photon_centering,
)
from ..state import BargmannState, BosonicState, FockState
from ._calibration import check_units, remember_readout, unit_scale
from ._kernel import _can_specialize, _is_fock_lift, scaled_contract
from .capacity import check_memory, dense_kernel_bytes


def _memory_bytes(max_memory: int | str | None) -> int | None:
    """Parse positive byte counts, allowing decimal SI and binary IEC units."""
    if max_memory is None:
        return None
    if isinstance(max_memory, str):
        match = re.fullmatch(r'(\d+(?:\.\d+)?)\s*([KMGT]I?)?B', max_memory.strip().upper())
        if match:
            value, unit = match.groups()
            power = 'BKMGT'.index(unit[0]) if unit else 0
            scale = 1024 if unit and unit.endswith('I') else 1000
            max_memory = int(Decimal(value) * scale**power)
    if not isinstance(max_memory, int) or isinstance(max_memory, bool) or max_memory <= 0:
        raise ValueError("max_memory must be a positive number of bytes or a size such as '8GB' or '8GiB'")
    return max_memory


def _min_memory(*limits: int | None) -> int | None:
    """Keep the strictest explicit limit across inputs and operations."""
    return min((limit for limit in limits if limit is not None), default=None)


def _collect_loss_fields(states):
    """Collect signed fields once, including repeated states and batch views."""
    return list({id(pair[0]): pair for state in states for pair in getattr(state, '_loss_fields', ())}.values())


def _native_readout(method, *args, **kwargs):
    """Keep shared native recurrence plans usable by subsequent autograd calls."""
    if torch.is_inference_mode_enabled():
        # Upstream caches CPU index tensors from the first call for each shape.
        # Inference tensors cannot be saved for backward on a later training pass.
        with torch.inference_mode(False), torch.no_grad():
            return method(*args, **kwargs)
    return method(*args, **kwargs)


class _KernelState:
    """Preserve precision and calibration for QEC states inside native circuits."""

    _gkp_finite = False
    _max_memory: int | None = None

    def _inherit_metadata(self, state):
        for key in ('_gkp_finite', '_max_memory', '_gkp_frequencies', '_gkp_scale', '_loss_fields', '_tomography'):
            if hasattr(state, key):
                setattr(self, key, getattr(state, key))

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        # PyTorch module metadata adds no required tensor keys to old snapshots.
        if hasattr(destination, '_metadata'):
            record = destination._metadata[prefix[:-1]]
            if self._gkp_finite:
                record['gkp_finite'] = True
            if self._max_memory is not None:
                record['max_memory'] = self._max_memory
            if hasattr(self, '_gkp_frequencies'):
                record['gkp_frequencies'] = self._gkp_frequencies
            if hasattr(self, '_gkp_scale'):
                record['gkp_scale'] = self._gkp_scale
            if hasattr(self, '_tomography'):
                record['tomography'] = self._tomography

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        from ._checkpoint import check_buffers, prepare_buffers

        budget = _min_memory(self._max_memory, _memory_bytes(local_metadata.get('max_memory')))
        protected = self._gkp_finite or local_metadata.get('gkp_finite', False)
        assign = local_metadata.get('assign_to_params_buffers', False)
        check_buffers(self, state_dict, prefix, assign, finite=protected)
        prepare_buffers(self, state_dict, prefix, assign)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)
        self._gkp_finite = protected
        self._max_memory = budget
        if 'gkp_frequencies' in local_metadata:
            self._gkp_frequencies = local_metadata['gkp_frequencies']
        if 'gkp_scale' in local_metadata:
            self._gkp_scale = local_metadata['gkp_scale']
        if 'tomography' in local_metadata:
            self._tomography = local_metadata['tomography']
        elif all(prefix + key in state_dict for key in self._buffers):
            self.__dict__.pop('_tomography', None)


class QECBargmannState(_KernelState, BargmannState):
    """Bargmann state with QEC readouts, protected casts and optional memory limits.

    Accepts the same inputs as :class:`~deepquantum.photonic.state.BargmannState`.
    Direct Fock tensor inputs retain their original size for padded checkpoints.
    """

    _fock_input_size: int | None = None
    _gkp_grid = False
    _gkp_bell = False
    _prepared_grid_buffers = None

    def __init__(
        self, state: Any = 'vac', nmode: int | None = None, cutoff: int | None = None, den_mat: bool = False
    ) -> None:
        super().__init__(state, nmode=nmode, cutoff=cutoff, den_mat=den_mat)
        if isinstance(state, BargmannState):
            self._inherit_metadata(state)
            for key in ('_fock_input_size', '_gkp_grid', '_gkp_bell', '_prepared_grid_buffers'):
                if hasattr(state, key):
                    setattr(self, key, getattr(state, key))
            if isinstance(state, QECBargmannState) and state._has_bell_source():
                self._set_bell_source(*state._bell_source[:2], state._bell_mask)
        if self.nmode == 1 and self._fock_input_size is None:
            if isinstance(state, FockState) and not state.basis:
                state = state.state
            if isinstance(state, torch.Tensor):
                self._fock_input_size = state.shape[-1]

    def _check_comb_precision(self, c: torch.Tensor, target: torch.dtype) -> None:
        """Check casts of finite combs before moving buffers or loading a resource checkpoint."""
        if target not in (torch.float32, torch.float64):
            raise ValueError('GKP kernels require single or double precision')
        if torch.finfo(target).tiny > torch.finfo(c.real.dtype).tiny:
            # For kets, the coefficient and its conjugate must survive the outer product.
            floor = torch.finfo(target).tiny if self.den_mat else math.sqrt(torch.finfo(target).tiny)
            if ((c != 0) & (c.abs() < floor)).any():
                raise ValueError('Comb coefficients would underflow. Keep the state in double precision')

    def _apply(self, fn: Any) -> 'BargmannState':
        # A circuit can share this module with its GKP resource. Check before
        # removing or casting any buffer, including when the circuit owns the cast.
        if self._gkp_finite:
            c = self.coeff_c
            target = fn(c.real.new_empty(0)).real.dtype
            self._check_comb_precision(c, target)
        prepared = self._has_prepared_buffers()
        bell = self._has_bell_source()
        super()._apply(fn)
        if bell:
            self._set_bell_source(*self._bell_source[:2], self._bell_mask)
        elif prepared:
            self._prepared_grid_buffers = self._grid_buffer_versions()
        return self

    def _new(self, polyexp: BargmannPolyExp, den_mat: bool | None = None) -> 'BargmannState':
        """Wrap an evolution result with the same default readout cutoff."""
        den_mat = self.den_mat if den_mat is None else den_mat
        state = QECBargmannState(polyexp, den_mat=den_mat, cutoff=self.cutoff)
        state._max_memory = self._max_memory
        state._gkp_finite = self._gkp_finite
        # Gates preserve the reference observable, not the prepared-state fast paths.
        if state.nmode == self.nmode and hasattr(self, '_gkp_frequencies'):
            state._gkp_frequencies = self._gkp_frequencies
        if fields := getattr(self, '_loss_fields', None):
            state._loss_fields = fields
        return state

    def _fock_input(self) -> torch.Tensor | None:
        """Read an unchanged one-mode Fock lift at its actual support, independent of the readout cutoff."""
        if self.nmode != 1 or self.coeff_c.ndim != 3 + int(self.den_mat) or getattr(self, '_loss_fields', None):
            return None
        poly = self.polyexp
        if not _is_fock_lift(poly, (poly.aux_shape[0],) * poly.nfree):
            return None
        return self.coeff_c[:, 0] if poly.nlin == 1 else self.coeff_c.sum(1)

    def _select_batch(self, index: int | torch.Tensor) -> 'BargmannState':
        """Gather batch rows, retaining the batch axis for a single index."""
        sl = slice(index, index + 1) if isinstance(index, int) else index.reshape(-1)
        return self._reindexed(BargmannPolyExp._from_tensors(self.mat_a[sl], self.vec_b[sl], self.coeff_c[sl]))

    def _reindexed(self, polyexp: BargmannPolyExp) -> 'BargmannState':
        """Reindexing, unlike optical evolution, leaves the prepared lattice intact."""
        result = self._new(polyexp)
        result._fock_input_size = self._fock_input_size
        if hasattr(self, '_tomography'):
            result._tomography = self._tomography
        if hasattr(self, '_gkp_frequencies'):
            result._gkp_frequencies = self._gkp_frequencies
        result._gkp_grid = self._gkp_grid
        result._gkp_bell = self._gkp_bell
        if self._has_bell_source() and result.vec_b is self.vec_b and result.coeff_c is self.coeff_c:
            result._set_bell_source(*self._bell_source[:2], self._bell_mask)
        elif self._has_prepared_buffers():
            result._prepared_grid_buffers = result._grid_buffer_versions()
        return result

    @staticmethod
    def _cat_batch(states: list[BargmannState]) -> 'QECBargmannState':
        """Preserve the strictest guard and any shared calibration across a batch."""
        states = [as_qec(state) for state in states]
        provenance = getattr(states[0], '_tomography', None)
        if any(getattr(s, '_tomography', None) != provenance for s in states[1:]):
            raise ValueError('Cannot combine different tomography records into a single calibration')
        budget = _min_memory(*(s._max_memory for s in states))
        if budget is not None:
            # Native concatenation pads terms and each polynomial axis independently.
            naux = max(s.polyexp.naux for s in states)
            shapes = [(*s.coeff_c.shape[1:], *((1,) * (naux - s.polyexp.naux))) for s in states]
            terms, *aux = map(max, zip(*shapes, strict=True))
            batch = sum(s.mat_a.shape[0] for s in states)
            width = max(s.mat_a.element_size() for s in states)
            size = dense_kernel_bytes(batch, terms, states[0].polyexp.nfree + naux, math.prod(aux), width)
            check_memory('bargmann.cat_batch', size, budget, 'Bargmann batch')
        result = BargmannState._cat_batch(states)
        if provenance is not None:
            result._tomography = provenance
        if fields := _collect_loss_fields(states):
            result._loss_fields = fields
        result._max_memory = budget
        result._gkp_finite = any(s._gkp_finite for s in states)
        freq = getattr(states[0], '_gkp_frequencies', None)
        if freq is not None and all(getattr(s, '_gkp_frequencies', None) == freq for s in states):
            result._gkp_frequencies = freq
        elif hasattr(result, '_gkp_frequencies'):
            del result._gkp_frequencies
        return result

    def _kernel_bytes(self, den_mat: bool, other: 'BargmannState | None' = None) -> int:
        """Count dense coefficients after broadcasting and any ket promotions."""
        batch, terms, nvar, orders = 1, 1, 0, 1
        for state in (self,) if other is None else (self, other):
            copies = 2 if den_mat and not state.den_mat else 1
            batch = max(batch, state.mat_a.shape[0])
            terms *= state.mat_a.shape[1] ** copies
            nvar += copies * state.mat_a.shape[-1]
            orders *= math.prod(state.coeff_c.shape[2:]) ** copies
        return dense_kernel_bytes(batch, terms, nvar, orders, self.mat_a.element_size())

    def estimate_dm_bytes(self) -> int:
        """Return the dense density kernel size in bytes, including auxiliary coefficients.

        Counts the three output buffers, excluding temporary storage and autograd.
        This estimate does not materialize the kernel.
        """
        return self._kernel_bytes(True)

    @staticmethod
    def _check_comb_product(states: Sequence['BargmannState'], *, den_mat: bool) -> None:
        """Reject underflow before multiplying nonzero GKP coefficients, including ket outer products."""
        if not any(getattr(state, '_gkp_finite', False) for state in states):
            return
        first = states[0]
        tiny = torch.finfo(first.coeff_c.real.dtype).tiny
        if all(state is first for state in states):
            # Outer products and repeated copies need only one comparison per coefficient.
            copies = len(states) * (2 if den_mat and not first.den_mat else 1)
            c = first.coeff_c.detach().abs()
            unsafe = ((c != 0) & (c < tiny ** (1 / copies))).any()
        else:
            if any(
                s.coeff_c.device != first.coeff_c.device or s.coeff_c.dtype != first.coeff_c.dtype for s in states[1:]
            ):
                raise ValueError('Tensor product requires a common dtype and device')
            batch = max(state.coeff_c.shape[0] for state in states)
            minimum = 0
            for state in states:
                if state.coeff_c.shape[0] not in (1, batch):
                    raise ValueError(f'Cannot broadcast batch size {state.coeff_c.shape[0]} to {batch}')
                c = state.coeff_c.detach().abs().flatten(1)
                copies = 2 if den_mat and not state.den_mat else 1
                minimum = minimum + copies * c.masked_fill(c == 0, torch.inf).amin(1).log()
            unsafe = (minimum < math.log(tiny)).any()
        if unsafe:
            kind = 'density' if den_mat else 'ket'
            raise ValueError(f'Joint {kind} coefficients would underflow. Read the independent factors directly.')

    def _check_product(
        self, den_mat: bool, max_memory: int | str | None = None, other: 'BargmannState | None' = None
    ) -> int | None:
        """Reject oversized products before forming either mixed input or the joint kernel."""
        budget = _min_memory(self._max_memory, getattr(other, '_max_memory', None), _memory_bytes(max_memory))
        limit = budget
        if self.mat_a.is_cuda and (self._gkp_finite or getattr(other, '_gkp_finite', False)):
            capacity = torch.cuda.get_device_properties(self.mat_a.device).total_memory
            limit = capacity if limit is None else min(capacity, limit)
        if limit is not None:
            stage = 'bargmann.to_dm' if other is None else 'bargmann.tensor_product'
            kind = 'density' if den_mat else 'ket'
            check_memory(stage, self._kernel_bytes(den_mat, other), limit, f'Bargmann {kind} kernel')
        self._check_comb_product((self,) if other is None else (self, other), den_mat=den_mat)
        return budget

    def to_dm(self, *, max_memory: int | str | None = None) -> 'BargmannState':
        r"""Get the density kernel, forming :math:`|\psi\rangle\langle\psi|` for a ket.

        Args:
            max_memory: Optional limit on newly materialized kernel buffers in bytes
                or with units such as ``'8GB'`` or ``'8GiB'``. Existing density operators
                are returned unchanged. This does not bound temporary storage.

        Raises:
            MemoryError: The dense output would exceed the memory limit.
            ValueError: A protected GKP outer product would exceed the working precision.
        """
        if self.den_mat:
            return self
        budget = self._check_product(True, max_memory)
        density = super().to_dm()
        density._max_memory = budget
        if hasattr(self, '_gkp_frequencies'):
            density._gkp_frequencies = self._gkp_frequencies
        return density

    def tensor_product(self, other: 'BargmannState', *, max_memory: int | str | None = None) -> 'BargmannState':
        """Append independent modes, broadcasting batches and promoting kets when either state is mixed.

        The result uses this state's default readout cutoff. Coefficients must
        have the same dtype and device. State weights multiply. For finite GKP
        inputs, the product is checked for coefficient underflow before expansion.

        Args:
            other: Independent state to append.
            max_memory: Limit on dense output buffers as for ``to_dm``. New kernels
                inherit the smallest explicit limit from this call and both inputs.
        """
        return self._tensor_product(other, None, max_memory)

    def _tensor_product(
        self, other: 'BargmannState', order: list[int] | None, max_memory: int | str | None = None
    ) -> 'BargmannState':
        """Form the tensor product in the requested permutation of the concatenated modes."""
        other = as_qec(other)
        budget = self._check_product(self.den_mat or other.den_mat, max_memory, other)
        result = super()._tensor_product(other, order)
        if getattr(other, '_loss_fields', None):
            result._loss_fields = _collect_loss_fields((self, other))
        result._max_memory = budget
        result._gkp_finite = self._gkp_finite or other._gkp_finite
        return result

    def reorder(self, wires: list[int]) -> 'BargmannState':
        """Permute modes so new mode :math:`i` is old mode ``wires[i]``, reordering both ket and bra variables."""
        if sorted(wires) != list(range(self.nmode)):
            raise ValueError('wires must be a permutation of all modes')
        order = list(wires)
        if self.den_mat:
            order += [wire + self.nmode for wire in wires]
        return self._reindexed(self.polyexp.reorder(order))

    def _grid_buffer_versions(self) -> tuple | None:
        """Identify unchanged prepared buffers without a CUDA synchronization or a graph reference."""
        a, b = self.mat_a, self.vec_b
        if a.is_inference() or b.is_inference():
            return None
        return id(a), a._version, a.requires_grad, id(b), b._version, b.requires_grad

    def _has_prepared_buffers(self) -> bool:
        """Equal-valued replacements can have independent derivatives, even for non-leaves."""
        return self._prepared_grid_buffers is not None and self._prepared_grid_buffers == self._grid_buffer_versions()

    def _is_gkp_grid(self) -> bool:
        """Check actual widths and centers, including after a raw checkpoint or buffer edit."""
        if not self._gkp_grid or self.den_mat or self.nmode != 1 or self.polyexp.naux:
            return False
        if self._has_prepared_buffers():
            return True
        a, b = self.mat_a, self.vec_b
        if not (_can_specialize(a) and _can_specialize(b)):
            return False
        return torch.equal(a, a[:1, :1].real.expand_as(a)) and torch.equal(b, b[:1].real.expand_as(b))

    def _set_bell_source(self, method: str, shape: tuple[int, int], mask: torch.Tensor | None) -> None:
        """Track an unchanged input grid without serializing the derived support."""
        # Inference tensors have no version counter. Give just the small final
        # ket versioned storage so later edits invalidate the shortcut safely.
        if self.mat_a.is_inference():
            with torch.inference_mode(False), torch.no_grad():
                self.mat_a, self.vec_b, self.coeff_c = self.mat_a.clone(), self.vec_b.clone(), self.coeff_c.clone()
                if mask is not None:
                    mask = mask.clone()
        self._prepared_grid_buffers = self._grid_buffer_versions()
        c = self.coeff_c
        self._bell_source = (method, shape, id(c), c._version, c.requires_grad)
        self.register_buffer('_bell_mask', mask, persistent=False)

    def _has_bell_source(self) -> bool:
        """Only unchanged source coefficients have the original joint support and parity."""
        source = getattr(self, '_bell_source', None)
        return (
            source is not None
            and self.mat_a.dtype == torch.cdouble
            and self._has_prepared_buffers()
            and id(self.coeff_c) == source[2]
            and self.coeff_c._version == source[3]
            and self.coeff_c.requires_grad == source[4]
        )

    def _is_gkp_bell(self) -> bool:
        """Only fresh two-mode pure kernels with a shared quadratic form support the Bell shortcut."""
        if self._has_bell_source():
            return True
        return (
            self._gkp_bell
            and not self.den_mat
            and self.nmode == 2
            and self.mat_a.dtype == torch.cdouble
            and self.mat_a.shape[0] == 1
            and (self._has_prepared_buffers() or _can_specialize(self.mat_a))
            and not self.polyexp.naux
            and torch.equal(self.mat_a, self.mat_a[:, :1].expand_as(self.mat_a))
        )

    def _norm(self, *, input_dtype: torch.dtype) -> torch.Tensor:
        """Check trace roundoff at the input precision, even when sampling in higher precision."""
        if (coeff := self._fock_input()) is not None:
            if self.den_mat:
                return self._real_norm(coeff.diagonal(dim1=-2, dim2=-1).sum(-1), input_dtype=input_dtype)
            mass = (coeff.real.square() + coeff.imag.square()).sum(-1)
            check_moment_weight(mass, normalize=False)
            return mass
        if self._is_gkp_grid():
            from ._grid import grid_norm

            value = grid_norm(self)
        elif self._is_gkp_bell():
            from ._bell_moments import bell_norm

            value = bell_norm(self)
        else:
            poly = self.polyexp
            ket_coeff = None
            if not self.den_mat:
                self._check_product(True)
                # Preserve small ket amplitudes separately until the Gaussian
                # overlap compensates their product, which can underflow.
                if not poly.naux:
                    ket_coeff = self.coeff_c
                poly = poly.tensor_product(poly.conj())
            pairs = [(j, j + self.nmode) for j in range(self.nmode)]
            contraction = scaled_contract(poly, pairs, ket_coeff=ket_coeff)
            value = _native_readout(contraction.evaluate)
        return self._real_norm(value, input_dtype=input_dtype)

    @staticmethod
    def _real_norm(value: torch.Tensor, *, input_dtype: torch.dtype | None = None) -> torch.Tensor:
        """Discard trace roundoff only after validating the complex result."""
        if input_dtype is None:
            input_dtype = value.real.dtype
        if not bool(torch.isfinite(value).all()):
            raise ValueError('State norm or trace must be finite')
        tolerance = 100 * torch.finfo(input_dtype).eps * (1 + value.real.abs())
        if bool((value.imag.abs() > tolerance).any()):
            raise ValueError('State norm or trace has a significant imaginary component')
        return value.real

    @_loss_readout
    def quadrature_mean(
        self, wires: int | list[int] | None = None, phi: Any = None, *, normalize: bool = True
    ) -> torch.Tensor:
        if self._has_bell_source() or self._is_gkp_grid():
            selected = moment_wires(wires, self.nmode)
            angles = quadrature_angles(phi, len(selected), self.vec_b, flatten=True)
            if self.nmode == 1:
                from ._grid import grid_quadrature_mean

                first = grid_quadrature_mean(self, normalize)
            else:
                # Fresh Bell sources have inversion symmetry at every input squeezing.
                # Retain the zero derivative in both the state and the homodyne angle.
                zero = self.vec_b[:, :1, :1].real * 0
                first = zero.expand(-1, 2 * len(selected), -1)
            return project_quadrature_mean(first, angles)
        return _native_readout(super().quadrature_mean, wires, phi, normalize=normalize)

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
        if powers is None and centered is not False and normalize and (self._has_bell_source() or self._is_gkp_grid()):
            from ._bell_moments import bell_quadrature_moments
            from ._grid import grid_quadrature_moments

            selected = moment_wires(wires, self.nmode)
            if self.nmode == 1:
                cov, mean = grid_quadrature_moments(self)
            else:
                cov, mean = bell_quadrature_moments(self)
                indices = selected + [i + self.nmode for i in selected]
                cov, mean = cov[:, indices][:, :, indices], mean[:, indices]
            return (cov, mean) if phi is None else project_quadrature_moments(cov, mean, phi)
        return _native_readout(
            super().quadrature_moments, wires, phi, powers=powers, centered=centered, normalize=normalize
        )

    @_loss_readout
    def photon_number_mean_var(self, wires: int | list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        wires = moment_wires(wires, self.nmode)
        if (pair := self._single_mode_number_moments()) is not None:
            return pair
        if self._is_gkp_bell():
            from ._bell_moments import bell_photon_moments

            mean, var = bell_photon_moments(self)
            return mean[:, wires], var[:, wires]
        return _native_readout(self._photon_number_groups, [[wire] for wire in wires])

    def _single_mode_number_moments(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Read the normalized mean and variance directly for one-mode Fock and grid inputs."""
        if self.nmode != 1:
            return None
        if (coeff := self._fock_input()) is not None:
            from ._diagnostics import _fock_number

            return _fock_number(coeff)
        if self._is_gkp_grid():
            from ._grid import grid_moments

            weight, mean, var = grid_moments(self, None)
            if not (torch.isfinite(weight) & (weight > 0)).all():
                raise ValueError('Normalized moments require a finite positive state weight')
            return mean, var
        from ._diagnostics import evolved_number

        return evolved_number(self)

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
        resolved_centered = resolve_photon_centering(powers, normal_ordered, centered)
        if powers is None and resolved_centered and normalize and self.nmode == 1:
            wires = moment_wires(wires, self.nmode)
            if (pair := self._single_mode_number_moments()) is not None:
                mean, var = pair
                return var.diag_embed(), mean
        if powers is None and resolved_centered and normalize and self._has_bell_source():
            from ._bell_moments import bell_number_moments

            cov, mean = bell_number_moments(self)
            if wires is None:
                return cov, mean
            selected = moment_wires(wires, self.nmode)
            return cov[:, selected][:, :, selected], mean[:, selected]
        return _native_readout(
            super().photon_number_moments,
            wires,
            powers=powers,
            normal_ordered=normal_ordered,
            centered=centered,
            normalize=normalize,
        )

    @_loss_readout
    def to_fock(self, cutoff: int | None = None) -> torch.Tensor:
        """Slice or zero-pad unchanged Fock inputs without a Taylor recurrence."""
        cutoff = self.cutoff if cutoff is None else int(cutoff)
        poly = self.polyexp
        if cutoff > 0 and poly.naux == poly.nfree and _is_fock_lift(poly, poly.aux_shape):
            if cutoff > min(poly.aux_shape):
                # Padding may allocate a much larger output even when the input is tiny.
                _check_work((cutoff,) * poly.nfree, poly.batch_size, self.coeff_c.element_size())
            slices = (slice(None), slice(None)) + (slice(cutoff),) * poly.nfree
            coeff = self.coeff_c[slices].sum(1)
            pad = tuple(v for size in reversed(poly.aux_shape) for v in (0, max(cutoff - size, 0)))
            return torch.nn.functional.pad(coeff, pad) if any(pad) else coeff
        return _native_readout(super().to_fock, cutoff)


class QECBosonicState(_KernelState, BosonicState):
    """Bosonic state with QEC precision checks and differentiable loss readouts."""

    def __init__(self, state: str | list = 'vac', nmode: int | None = None, cutoff: int | None = None) -> None:
        fields = _collect_loss_fields(state) if isinstance(state, list) else []
        if fields:
            state = [getattr(value, '_loss_input', value) for value in state]
        super().__init__(state, nmode=nmode, cutoff=cutoff)
        self._gkp_scale = unit_scale()
        if fields:
            self._loss_fields = fields

    @staticmethod
    def _check_weight_precision(weight: torch.Tensor, target: torch.dtype) -> None:
        """Keep interference weights in the normal range of a narrower dtype."""
        if not weight.real.is_floating_point() or not target.is_floating_point:
            return
        if torch.finfo(target).tiny > torch.finfo(weight.real.dtype).tiny:
            # A complex mean can amplify even the rounding of a subnormal weight
            # into a visible change in a higher harmonic.
            values = weight.detach()
            if values.is_complex():
                values = torch.view_as_real(values.resolve_conj())
            if ((values != 0) & (values.abs() < torch.finfo(target).tiny)).any():
                raise ValueError('Bosonic weights would underflow. Keep the state in double precision')

    def _check_cast(self, fn: Any) -> None:
        # apply_complex_fix chooses the precision of both tensors from the mean.
        self._check_weight_precision(self.weight, fn(self.mean.real.new_empty(0)).real.dtype)

    def _apply(self, fn: Any) -> 'BosonicState':
        if self._gkp_finite:
            self._check_cast(fn)
        result = super()._apply(fn)
        remember_readout(result)
        return result

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        remember_readout(self)

    def estimate_product_bytes(self, state: BosonicState) -> int:
        """Count output bytes for the native Bosonic product, excluding temporary storage.

        Covariances, means and weights have independent component axes. The native
        direct sums use the left operand's dtype, while the weight product promotes it.
        """
        if self.cov.shape[0] != state.cov.shape[0] or self.weight.shape[0] != state.weight.shape[0]:
            raise ValueError('Bosonic tensor products require matching batch sizes for each buffer')
        n = 2 * (self.nmode + state.nmode)
        covs = self.cov.shape[0] * self.cov.shape[1] * state.cov.shape[1]
        means = self.mean.shape[0] * self.mean.shape[1] * state.mean.shape[1]
        weights = self.weight.numel() * state.weight.shape[1]
        return (
            covs * n**2 * self.cov.element_size()
            + means * n * self.mean.element_size()
            + weights * torch.promote_types(self.weight.dtype, state.weight.dtype).itemsize
        )

    def tensor_product(self, state: BosonicState, *, max_memory: int | str | None = None) -> 'QECBosonicState':
        """Append independent modes within the smallest output budget from both inputs and this call."""
        check_units(self)
        check_units(state)
        budget = _min_memory(self._max_memory, getattr(state, '_max_memory', None), _memory_bytes(max_memory))
        if budget is not None:
            check_memory('bosonic.tensor_product', self.estimate_product_bytes(state), budget, 'Bosonic tensor product')
        result = as_qec(super().tensor_product(state))
        result._gkp_finite = self._gkp_finite or getattr(state, '_gkp_finite', False)
        result._max_memory = budget
        if fields := _collect_loss_fields((self, state)):
            result._loss_fields = fields
        remember_readout(result)
        return result


def as_qec(state: BargmannState | BosonicState) -> QECBargmannState | QECBosonicState:
    """Share native buffers with a QEC view, leaving the original module unchanged."""
    if isinstance(state, (QECBargmannState, QECBosonicState)):
        return state
    if isinstance(state, BargmannState):
        return QECBargmannState(state, den_mat=state.den_mat, cutoff=state.cutoff)
    if isinstance(state, BosonicState):
        result = QECBosonicState([state.cov, state.mean, state.weight], nmode=state.nmode, cutoff=state.cutoff)
        # The native constructor reshapes the weight. Preserve exact buffer identity.
        result.weight = state.weight
        result._normalized_source = state._normalized_source
        result._inherit_metadata(state)
        return result
    raise TypeError('Expected a BargmannState or BosonicState')
