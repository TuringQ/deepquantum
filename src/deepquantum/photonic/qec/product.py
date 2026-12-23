"""Products of independent optical resources with local readout and explicit expansion."""

import math
import warnings

import torch
from torch import nn

import deepquantum.photonic as dqp

from ..gradient import _loss_readout
from ..moments import moment_wires, project_quadrature_moments
from ..state import BargmannState, BosonicState
from ._bell_moments import bell_characteristic
from ._calibration import check_units
from ._checkpoint import check_buffers, isolate_buffer_views, prepare_buffers, same_record
from ._diagnostics import (
    _BOSONIC_BLOCK_BYTES,
    _xxpp_frequencies,
    bosonic_characteristic,
    bosonic_moments,
    displaced_trace,
    fock_characteristic,
)
from ._grid import grid_characteristic
from ._state import QECBargmannState, _memory_bytes, _min_memory, as_qec
from .bridge import _bosonic_kernel_dtype, bosonic_to_bargmann
from .capacity import check_memory, dense_kernel_bytes
from .factorized import FactorizedBell
from .resource import GKPResource, _SQUARE, _conversion_failure


def _local_pair(state, quadratures: bool):
    """Read one normalized factor in its native representation."""
    if isinstance(state, BosonicState):
        check_units(state)
        if quadratures:
            # Center the components first so a large displacement cannot
            # obscure the local variance in a subtraction of raw moments.
            w = state.weight[..., None, None]
            w = w / w.sum(1, keepdim=True)
            first = (state.mean * w).sum(1)
            delta = state.mean - first[:, None]
            cov = ((state.cov + delta @ delta.mT) * w).sum(1)
            return cov.real, first.real
        _, mean, var = bosonic_moments(state, None)
        return var.diag_embed(), mean
    if quadratures:
        return state.quadrature_moments()
    if state.nmode == 1:
        mean, var = state.photon_number_mean_var()
        return var.diag_embed(), mean
    return state.photon_number_moments()


def _bosonic_characteristic(state: BosonicState, k: torch.Tensor, budget: int | None) -> torch.Tensor:
    """Read independent copies of one Gaussian sum in bounded frequency blocks."""
    check_units(state)
    k = k * (math.sqrt(2 / dqp.hbar) * dqp.kappa)
    # The trace is real. An imaginary residual could introduce a spurious
    # odd field derivative at complete loss.
    trace = state.weight.sum(-1, dtype=torch.cdouble if k.ndim == 2 else None).real
    if k.ndim == 1:
        center = state.mean.squeeze(-1) @ k.to(state.mean.dtype)
        var = ((state.cov @ k.to(state.cov.dtype)) * k).sum(-1)
        return bosonic_characteristic(state.weight, center, var) / trace

    batch, terms = torch.broadcast_shapes(state.cov.shape[:2], state.mean.shape[:2], state.weight.shape)
    limit = min(budget or _BOSONIC_BLOCK_BYTES, _BOSONIC_BLOCK_BYTES)
    block = max(1, limit // (12 * torch.cdouble.itemsize * batch * terms))
    result = 1
    for chunk in k.split(block):
        vectors = chunk.T.contiguous()
        center = state.mean.squeeze(-1) @ vectors.to(state.mean.dtype)
        var = ((state.cov @ vectors.to(state.cov.dtype)) * vectors).sum(-2)
        values = bosonic_characteristic(state.weight[..., None], center, var)
        result = result * (values / trace[:, None]).prod(-1, dtype=torch.cdouble)
    return result


def _characteristic(state, k, budget):
    """Evaluate local displacements, combining repeated references by identity."""
    if isinstance(state, FactorizedBell):
        values = state.characteristic(k)
        return values if values.ndim == 0 else values.prod()
    budget = _min_memory(budget, getattr(state, '_max_memory', None))
    if isinstance(state, BosonicState):
        return _bosonic_characteristic(state, k, budget)
    if state._is_gkp_grid():
        # A one-ulp normalization error per copy can make |chi(0)| exceed one.
        if k.ndim > 1 and state.mat_a.dtype == torch.cfloat:
            state = state._reindexed(state.polyexp.to(dtype=torch.cdouble))
        return grid_characteristic(state, k.to(state.vec_b.real.dtype), budget)
    if state.polyexp.naux:
        direct = fock_characteristic(state, k)
        if direct is not None:
            return direct
    if state._has_bell_source():
        if k.ndim == 1:
            return bell_characteristic(state, k)
        return torch.stack([bell_characteristic(state, v) for v in k]).prod(0)
    values = displaced_trace(state, k, normalize=True)
    return values if k.ndim == 1 else values.prod(-1, dtype=torch.cdouble)


class GKPProduct(nn.Module):
    """An ordered product of independent resources, allowing entanglement within each factor.

    Args:
        *factors: Finite GKPResource objects, native Bargmann states, single-mode
            Bosonic states, or FactorizedBell pairs. Singleton batches broadcast.
            Wires follow factor order and then local mode order.
        max_memory: Limit for explicit joint kernels, combined with the budgets of
            the individual sources. Defaults to 1 GiB. Pass None for no additional limit.

    Products do not couple modes. Evaluate source moments directly, or call
    'to_bargmann()' before a gate which couples different factors. Local
    readouts preserve every within-factor correlation.
    """

    def __init__(self, *factors, max_memory: int | str | None = '1GiB') -> None:
        super().__init__()
        if not factors:
            raise ValueError('Provide at least one finite optical resource')
        self.factors = nn.ModuleList()
        self.last_conversion: dict | None = None
        self.max_memory = _memory_bytes(max_memory)
        self.nmode = 0
        self.batch = 1
        devices = set()
        fields = {}
        for factor in factors:
            if isinstance(factor, BosonicState):
                factor = GKPResource(factor, backend='auto')
            state = factor.for_circuit() if isinstance(factor, GKPResource) else factor
            if isinstance(state, BosonicState):
                batch = max(len(state.mean), len(state.weight))
            elif isinstance(state, BargmannState):
                batch = len(state.mat_a)
            elif isinstance(state, FactorizedBell):
                batch = 1
            else:
                raise ValueError('Expected a finite GKP resource, native state or factorized Bell pair')
            if self.batch != batch and min(self.batch, batch) != 1:
                raise ValueError('Independent factors must have broadcastable batch sizes')
            devices.add(next(state.buffers()).device)
            for pair in getattr(state, '_loss_fields', ()):
                fields[id(pair[0])] = pair
            self.batch = max(self.batch, batch)
            self.nmode += state.nmode
            self.factors.append(factor)
        if len(devices) != 1:
            raise ValueError('Independent factors must share one device')
        if fields:
            self._loss_fields = list(fields.values())

    def _apply(self, fn):
        # A factor may also belong to a circuit. Check precision for every
        # protected source before changing any of those shared modules.
        for factor in self.factors:
            if isinstance(factor, GKPResource):
                factor._check_probability_cast(fn)
            state = factor.state if isinstance(factor, GKPResource) else factor
            if not isinstance(state, FactorizedBell):
                state = as_qec(state)
            if isinstance(state, (FactorizedBell, BosonicState)):
                state._check_cast(fn)
            elif isinstance(state, BargmannState) and state._gkp_finite:
                c = state.coeff_c
                state._check_comb_precision(c, fn(c.real.new_empty(0)).real.dtype)
        return super()._apply(fn)

    def _states(self, *, readout: bool = False):
        # Use a view per native object for this call only. Never attach QEC
        # methods to a caller's state, or reuse a view across a buffer update.
        views = {}
        states = []
        for factor in self.factors:
            state = factor.for_circuit() if isinstance(factor, GKPResource) else factor
            if state not in views:
                views[state] = as_qec(state) if isinstance(state, BargmannState) else state
            states.append(views[state])
        if readout and any(next(s.buffers()).real.dtype == torch.double for s in states):
            # Match the precision of the joint kernel before computing local variances.
            promoted = {}
            for i, state in enumerate(states):
                if isinstance(state, BargmannState) and state.mat_a.dtype == torch.cfloat:
                    if state not in promoted:
                        promoted[state] = state._reindexed(state.polyexp.to(dtype=torch.cdouble))
                    states[i] = promoted[state]
        return states

    def get_extra_state(self) -> dict:
        """Save calibration for native factors without changing bare Bargmann checkpoints."""
        native = {}
        for i, state in enumerate(self.factors):
            if isinstance(state, BargmannState):
                state = as_qec(state)
                native[i] = dict(
                    den_mat=state.den_mat,
                    cutoff=state.cutoff,
                    max_memory=state._max_memory,
                    frequencies=getattr(state, '_gkp_frequencies', None),
                    finite=state._gkp_finite,
                    grid=state._is_gkp_grid(),
                    bell=state._gkp_bell,
                )
        return {'max_memory': self.max_memory, 'native': native}

    def set_extra_state(self, record: dict) -> None:
        """Keep the stricter budget when restoring a compatible product."""
        self.last_conversion = None
        self.max_memory = _min_memory(self.max_memory, record['max_memory'])
        for i, options in record.get('native', {}).items():
            state = self.factors[i]
            state.cutoff = options['cutoff']
            state._max_memory = _min_memory(getattr(state, '_max_memory', None), options['max_memory'])
            state._gkp_finite = options['finite']
            state._gkp_grid = options['grid']
            state._gkp_bell = options['bell']
            if options['frequencies'] is None:
                state.__dict__.pop('_gkp_frequencies', None)
            else:
                state._gkp_frequencies = options['frequencies']

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        # PyTorch visits a shared submodule once per path. Reject conflicting
        # entries before the first copy, including aliases below a wrapper.
        seen = {}
        restored = set()

        def check_shared(target, value):
            if not same_record(seen.setdefault(target, value), value):
                raise ValueError('Conflicting values for a shared factor. Use independent receiving factors.')

        assign = local_metadata.get('assign_to_params_buffers', False)
        native = state_dict.get(prefix + '_extra_state', {}).get('native')
        indices = {i for i, f in enumerate(self.factors) if isinstance(f, BargmannState)}
        if native is None and indices:
            warnings.warn('Legacy GKP product lacks native calibration. Keeping receiving settings.', stacklevel=3)
        if native is not None and native.keys() != indices:
            raise ValueError('Incompatible native factors in GKP product checkpoint')
        for i, factor in enumerate(self.factors):
            path = f'{prefix}factors.{i}.'
            record = state_dict.get(path + '_extra_state', {})
            state = factor
            if isinstance(factor, GKPResource):
                factor._check_checkpoint(state_dict, path, assign)
                # Skip only omitted aliases. A legacy state without a record
                # can still reset a shared probability to unknown.
                probability = state_dict.get(path + 'probability')
                path += 'state.'
                state = factor.state
                if record or probability is not None or any(path + name in state_dict for name in state._buffers):
                    check_shared(factor, (record, probability))
                frequencies = record.get('metadata', {}).get('frequencies')
            elif isinstance(factor, BargmannState):
                record = native[i] if native is not None else {}
                if record.get('den_mat', state.den_mat) != state.den_mat:
                    raise ValueError('GKP checkpoint ket/density mismatch')
                check_buffers(
                    state, state_dict, path, assign, record.get('finite', getattr(state, '_gkp_finite', False))
                )
                frequencies = record.get('frequencies') or _SQUARE
            else:
                factor._check_checkpoint(state_dict, path, assign)
                if record:
                    check_shared(state, record)
            if record and not isinstance(state, FactorizedBell):
                keys = ('cutoff', 'max_memory', 'grid', 'finite', 'unit_scale')
                check_shared(state, (frequencies, *(record.get(key) for key in keys)))
            for name, tensor in state.named_buffers(recurse=False):
                if path + name in state_dict:
                    check_shared(tensor, state_dict[path + name])
                    restored.add(state)

        if not assign:
            isolate_buffer_views(self, state_dict, prefix)
        for i in indices:
            prepare_buffers(self.factors[i], state_dict, f'{prefix}factors.{i}.', assign)
        if restored and getattr(self, '_loss_fields', None):
            # Untouched states still need their signed fields at complete loss.
            states = (f.state if isinstance(f, GKPResource) else f for f in self.factors)
            keep = {id(p[0]) for s in states if s not in restored for p in getattr(s, '_loss_fields', ())}
            self._loss_fields = [p for p in self._loss_fields if id(p[0]) in keep]
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    @_loss_readout
    def norm(self) -> torch.Tensor:
        """Return the product of squared ket norms or density traces per batch."""
        mass = 1
        local = {}
        for state in self._states(readout=True):
            if state not in local:
                if isinstance(state, BosonicState):
                    local[state] = state.weight.sum(-1).real
                else:
                    local[state] = state.norm()
            mass = mass * local[state]
        return mass.expand(self.batch)

    @_loss_readout
    def characteristic(self, frequencies: torch.Tensor | list) -> torch.Tensor:
        r"""Evaluate one joint exp(i k^T r) expectation per batch in canonical xxpp order.

        The real frequency vector has length twice the total mode count.
        Repeated references to a factorized Bell source, a Gaussian sum, a
        Fock lift or a prepared grid can share a batched evaluation. An
        unstructured factor may require its own density kernel.
        """
        states = self._states(readout=True)
        device = next(states[0].buffers()).device
        k = _xxpp_frequencies(frequencies, device)
        if k.shape != (2 * self.nmode,) or not torch.isfinite(k).all():
            raise ValueError('Expected a finite xxpp frequency vector with two entries per mode')
        xp = k.reshape(2, self.nmode)
        result = k.new_ones(self.batch, dtype=torch.cdouble)
        shared = {}
        start = 0
        for state in states:
            stop = start + state.nmode
            local = xp[:, start:stop]
            shared.setdefault(state, []).append(local)
            start = stop
        for state, vectors in shared.items():
            probes = vectors[0].flatten() if len(vectors) == 1 else torch.stack(vectors).flatten(1)
            result = result * _characteristic(state, probes, self.max_memory)
        # A normalized expectation of a unitary has magnitude at most one.
        # Mixed products can include factors evaluated in single precision.
        if not (result.abs() <= 1 + 100 * torch.finfo(torch.float32).eps).all():
            raise ValueError('Invalid characteristic magnitude. Check local weights and numerical precision')
        return result

    def _moments(self, wires, quadratures, diagonal=False):
        wires = moment_wires(wires, self.nmode)
        pairs, order = [], []
        start = 0
        selected = set(wires)
        # A repeated source represents independent copies with shared parameters.
        # Reuse only identical objects within this call, never across updates.
        local = {}
        for state in self._states(readout=True):
            modes = list(range(start, start + state.nmode))
            if not selected.isdisjoint(modes):
                if state not in local:
                    if diagonal and not isinstance(state, BosonicState):
                        mean, var = state.photon_number_mean_var()
                        local[state] = (var, mean)
                    else:
                        cov, mean = _local_pair(state, quadratures)
                        local[state] = (cov.squeeze(-1) if diagonal else cov, mean)
                pairs.append(local[state])
                order.extend(modes)
                if quadratures:
                    order.extend(w + self.nmode for w in modes)
            start += state.nmode
        if quadratures:
            wires += [w + self.nmode for w in wires]
        # Independent factors have zero centered cross-covariance. Reorder
        # each local xxpp block to global xxpp after concatenation.
        offsets = {w: i for i, w in enumerate(order)}
        indices = [offsets[w] for w in wires]
        mean = torch.cat([m.expand(self.batch, *m.shape[1:]) for _, m in pairs], dim=1)
        if diagonal:
            var = torch.cat([v.expand(self.batch, -1) for v, _ in pairs], dim=1)
            return mean[:, indices], var[:, indices]
        cov = mean.new_zeros(self.batch, len(order), len(order))
        start = 0
        for block, _ in pairs:
            stop = start + block.shape[-1]
            cov[:, start:stop, start:stop] = block
            start = stop
        return cov[:, indices][:, :, indices], mean[:, indices]

    @_loss_readout
    def quadrature_moments(self, wires: int | list[int] | None = None, phi=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return covariance and mean in xxpp order or along selected quadrature angles."""
        cov, mean = self._moments(wires, True)
        return (cov, mean) if phi is None else project_quadrature_moments(cov, mean, phi)

    @_loss_readout
    def photon_number_moments(self, wires: int | list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return photon-number covariance and mean without a joint density kernel."""
        return self._moments(wires, False)

    @_loss_readout
    def photon_number_mean_var(self, wires: int | list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return photon-number mean and variance in the requested wire order."""
        return self._moments(wires, False, diagonal=True)

    def estimate_bytes(self, *, den_mat: bool = False) -> int:
        """Return joint Bargmann buffer bytes, including promotions and polynomial axes."""
        return self._output_spec(self._states(), den_mat)[0]

    def _output_spec(self, states, den_mat):
        den_mat = den_mat or any(isinstance(s, BosonicState) or getattr(s, 'den_mat', False) for s in states)
        terms, orders, nvar, width = 1, 1, 0, 0
        for state in states:
            if isinstance(state, BosonicState):
                terms *= state.weight.shape[-1]
                nvar += 2
                width = max(width, _bosonic_kernel_dtype(state).itemsize)
                continue
            copies = 2 if den_mat and not getattr(state, 'den_mat', False) else 1
            if isinstance(state, FactorizedBell):
                terms *= math.prod(state.input_components) ** copies
                nvar += 2 * copies
                width = max(width, 16)
            else:
                terms *= state.polyexp.nlin**copies
                orders *= math.prod(state.polyexp.aux_shape) ** copies
                nvar += state.mat_a.shape[-1] * copies
                width = max(width, state.mat_a.element_size())
        return dense_kernel_bytes(self.batch, terms, nvar, orders, width), den_mat

    def estimate_dm_bytes(self) -> int:
        """Return the dense density estimate without materializing any factor."""
        return self.estimate_bytes(den_mat=True)

    def to_bargmann(self, *, den_mat: bool = False, max_memory: int | str | None = None) -> BargmannState:
        """Form a joint ket, or a density when requested or required by a mixed factor.

        The precision check applies to the requested representation. A later density expansion
        can still underflow. Read independent moments directly from this product in that case.
        The transient ``last_conversion`` records the most recent attempt without changing
        the conversion history of the individual resources.
        """
        report = dict(stage='product.to_bargmann', source='product', reason='explicit')
        self.last_conversion = report
        try:
            states = self._states()
            limits = [
                s.max_memory if isinstance(s, FactorizedBell) else getattr(s, '_max_memory', None) for s in states
            ]
            budget = _min_memory(self.max_memory, _memory_bytes(max_memory), *limits)
            device = next(states[0].buffers()).device
            limit = _min_memory(
                budget, torch.cuda.get_device_properties(device).total_memory if device.type == 'cuda' else None
            )
            size, density = self._output_spec(states, den_mat)
            report.update(target='dm' if density else 'ket', required_bytes=size, budget_bytes=limit)
            if density and not den_mat:
                report['reason'] = 'mixed_input'
            check_memory(report['stage'], size, limit, 'Joint Bargmann kernel')
            joint = self._materialize(states, density, budget)
        except (MemoryError, ValueError, RuntimeError) as exc:
            report.update(_conversion_failure(exc))
            raise
        report.update(status='success', output_components=joint.polyexp.nlin)
        return joint

    @staticmethod
    def _materialize(states, den_mat, budget):
        native = []
        for state in states:
            if isinstance(state, FactorizedBell):
                state = state.to_bargmann(max_memory=budget)
            elif isinstance(state, BosonicState):
                state = bosonic_to_bargmann(state)
            native.append(state)
        native = BargmannState._common_dtype(native)
        # Preflight all factors before intermediate products. A pair of pure kets
        # is already checked by tensor_product before its only allocation.
        if len(native) > 2 or (den_mat and len(native) > 1):
            QECBargmannState._check_comb_product(native, den_mat=den_mat)
        if den_mat:
            native = [state.to_dm(max_memory=budget) for state in native]
        joint = native[0]
        for state in native[1:]:
            joint = joint.tensor_product(state, max_memory=budget)
        if len(native) == 1 and budget != joint._max_memory:
            joint = joint._reindexed(joint.polyexp)
            joint._max_memory = budget
        return joint
