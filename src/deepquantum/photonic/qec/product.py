"""Products of independent optical resources with local readout and explicit expansion."""

import math

import torch
from torch import nn

import deepquantum.photonic as dqp

from ..bargmann import BargmannPolyExp
from ..qmath import _moment_wires, _project_quadrature_moments
from ..state import BargmannState, BosonicState, _memory_bytes, _min_memory
from ._bell_moments import bell_characteristic
from ._diagnostics import _xxpp_frequencies, bosonic_moments
from ._grid import grid_characteristic
from .bridge import _check_units, bosonic_to_bargmann
from .factorized import FactorizedBell
from .resource import GKPResource


def _local_pair(state, quadratures: bool):
    """Read one normalized factor in its native representation."""
    if isinstance(state, BosonicState):
        _check_units(state)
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


def _characteristic(state, k):
    """Evaluate one normalized local factor of a joint displacement."""
    if isinstance(state, BosonicState):
        _check_units(state)
        k = k * (math.sqrt(2 / dqp.hbar) * dqp.kappa)
        center = state.mean.squeeze(-1) @ k.to(state.mean.dtype)
        var = ((state.cov @ k.to(state.cov.dtype)) * k).sum(-1)
        half = (0.5j * center - var / 4).exp()
        return (state.weight * half * half).sum(-1) / state.weight.sum(-1)
    k = k.to(state.vec_b.real.dtype)
    if state._is_gkp_grid():
        return grid_characteristic(state, k)
    if state._has_bell_source():
        return bell_characteristic(state, k)

    # External and evolved kernels can require a local density. Contract
    # Tr[rho D(alpha)] in Cartesian coordinates, including at alpha=0.
    dm = state.to_dm()
    n = state.nmode
    q, p = k.chunk(2)
    alpha = torch.complex(-p, q) / math.sqrt(2)
    a = torch.eye(2 * n, device=k.device, dtype=alpha.dtype).roll(n, dims=0)
    b = torch.cat((alpha, -alpha.conj()))
    c = (-k.square().sum() / 4).exp().to(alpha.dtype)
    gate = BargmannPolyExp(a[None, None], b[None, None], c.reshape(1, 1))
    joint = dm.polyexp.tensor_product(gate)
    pairs = [(i, 2 * n + (i + n) % (2 * n)) for i in range(2 * n)]
    return joint.contract(pairs).evaluate() / dm.norm()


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
        self.max_memory = _memory_bytes(max_memory)
        self.nmode = 0
        self.batch = 1
        devices = set()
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
            self.batch = max(self.batch, batch)
            self.nmode += state.nmode
            self.factors.append(factor)
        if len(devices) != 1:
            raise ValueError('Independent factors must share one device')

    def _apply(self, fn):
        # A factor may also belong to a circuit. Check precision for every
        # protected source before changing any of those shared modules.
        for factor in self.factors:
            state = factor.state if isinstance(factor, GKPResource) else factor
            if isinstance(state, FactorizedBell):
                state._check_cast(fn)
            elif isinstance(state, BargmannState) and state._gkp_finite:
                c = state.coeff_c
                state._check_comb_precision(c, fn(c.real.new_empty(0)).real.dtype)
        return super()._apply(fn)

    def _states(self, *, readout: bool = False):
        states = [f.for_circuit() if isinstance(f, GKPResource) else f for f in self.factors]
        if readout and any(next(s.buffers()).real.dtype == torch.double for s in states):
            # Match the precision of the joint kernel before computing local variances.
            for i, state in enumerate(states):
                if isinstance(state, BargmannState) and state.mat_a.dtype == torch.cfloat:
                    states[i] = state._reindexed(state.polyexp.to(dtype=torch.cdouble))
        return states

    def get_extra_state(self) -> dict:
        """Persist the joint memory budget separately from individual factors."""
        return {'max_memory': self.max_memory}

    def set_extra_state(self, record: dict) -> None:
        """Keep the stricter budget when restoring a compatible product."""
        self.max_memory = _min_memory(self.max_memory, record['max_memory'])

    def norm(self) -> torch.Tensor:
        """Return the product of squared ket norms or density traces per batch."""
        mass = 1
        local = {}
        for state in self._states(readout=True):
            if state not in local:
                local[state] = state.weight.sum(-1).real if isinstance(state, BosonicState) else state.norm()
            mass = mass * local[state]
        return mass.expand(self.batch)

    def characteristic(self, frequencies: torch.Tensor | list) -> torch.Tensor:
        r"""Evaluate one joint exp(i k^T r) expectation per batch in canonical xxpp order.

        The real frequency vector has length twice the total mode count.
        Repeated references to a factorized Bell source share one batched
        evaluation with independent frequencies. An unstructured factor may
        require its own density kernel.
        """
        states = self._states(readout=True)
        device = next(states[0].buffers()).device
        k = _xxpp_frequencies(frequencies, device)
        if k.shape != (2 * self.nmode,) or not torch.isfinite(k).all():
            raise ValueError('Expected a finite xxpp frequency vector with two entries per mode')
        xp = k.reshape(2, self.nmode)
        result = k.new_ones(self.batch, dtype=torch.cdouble)
        bells = {}
        start = 0
        for state in states:
            stop = start + state.nmode
            local = xp[:, start:stop]
            if isinstance(state, FactorizedBell):
                bells.setdefault(state, []).append(local)
            else:
                result = result * _characteristic(state, local.flatten())
            start = stop
        # Evaluate each shared source once, keeping distinct frequencies and their derivatives.
        for state, vectors in bells.items():
            # Stack views only once, avoiding a separate allocation per copy.
            values = state.characteristic(
                vectors[0].flatten() if len(vectors) == 1 else torch.stack(vectors).flatten(1)
            )
            result = result * (values if values.ndim == 0 else values.prod())
        if not torch.isfinite(result).all():
            raise ValueError('Nonfinite characteristic function. Check local weights and numerical precision')
        return result

    def _moments(self, wires, quadratures, diagonal=False):
        wires = _moment_wires(wires, self.nmode)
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

    def quadrature_moments(self, wires: int | list[int] | None = None, phi=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return covariance and mean in xxpp order or along selected quadrature angles."""
        cov, mean = self._moments(wires, True)
        return (cov, mean) if phi is None else _project_quadrature_moments(cov, mean, phi)

    def photon_number_moments(self, wires: int | list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return photon-number covariance and mean without a joint density kernel."""
        return self._moments(wires, False)

    def photon_number_mean_var(self, wires: int | list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return photon-number mean and variance in the requested wire order."""
        return self._moments(wires, False, diagonal=True)

    def estimate_bytes(self, *, den_mat: bool = False) -> int:
        """Return joint Bargmann buffer bytes, including promotions and polynomial axes."""
        states = self._states()
        den_mat = den_mat or any(isinstance(s, BosonicState) or getattr(s, 'den_mat', False) for s in states)
        terms, orders, nvar, width = 1, 1, 0, 0
        for state in states:
            if isinstance(state, BosonicState):
                terms *= state.weight.shape[-1]
                nvar += 2
                width = max(width, *(2 * t.real.element_size() for t in state.buffers()))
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
        return self.batch * terms * (nvar**2 + nvar + orders) * width

    def estimate_dm_bytes(self) -> int:
        """Return the dense density estimate without materializing any factor."""
        return self.estimate_bytes(den_mat=True)

    def to_bargmann(self, *, den_mat: bool = False, max_memory: int | str | None = None) -> BargmannState:
        """Form a native joint kernel only after checking its complete size and coefficient range."""
        states = self._states()
        limits = [s.max_memory if isinstance(s, FactorizedBell) else getattr(s, '_max_memory', None) for s in states]
        budget = _min_memory(self.max_memory, _memory_bytes(max_memory), *limits)
        device = next(states[0].buffers()).device
        limit = _min_memory(
            budget, torch.cuda.get_device_properties(device).total_memory if device.type == 'cuda' else None
        )
        size = self.estimate_bytes(den_mat=den_mat)
        if limit is not None and size > limit:
            raise MemoryError(f'Joint Bargmann kernel requires {size} bytes, exceeding the {limit} byte limit')
        native = []
        for state in states:
            if isinstance(state, FactorizedBell):
                state = state.to_bargmann(max_memory=budget)
            elif isinstance(state, BosonicState):
                state = bosonic_to_bargmann(state)
            native.append(state)
        native = BargmannState._common_dtype(native)
        # Check the joint density range before allocating even the individual outer products.
        if len(native) > 1:
            BargmannState._check_comb_product(native, den_mat=True)
        if den_mat or any(state.den_mat for state in native):
            native = [state.to_dm(max_memory=budget) for state in native]
        joint = native[0]
        for state in native[1:]:
            joint = joint.tensor_product(state, max_memory=budget)
        if len(native) == 1 and budget != joint._max_memory:
            joint = joint._reindexed(joint.polyexp)
            joint._max_memory = budget
        return joint
