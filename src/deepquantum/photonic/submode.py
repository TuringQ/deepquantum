"""Photonic circuit evolution in an orthogonal mode basis and spatial readout."""

import itertools
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from copy import copy
from dataclasses import dataclass, replace
from typing import Any, TypeVar, overload

import torch
from numpy.typing import ArrayLike
from torch import nn, vmap
from torch.utils._pytree import register_pytree_node

import deepquantum.photonic as dqp

from ..utils import _default_complex_dtype
from .bargmann import BargmannPolyExp
from .channel import DisplacementChannel, OPA, PhotonLoss
from .circuit import QumodeCircuit
from .gate import (
    Barrier,
    BeamSplitter,
    BeamSplitterPhi,
    BeamSplitterSingle,
    BeamSplitterTheta,
    Displacement,
    DisplacementMomentum,
    DisplacementPosition,
    MZI,
    PhaseShift,
    Squeezing,
    Squeezing2,
    UAnyGate,
)
from .hardware import HardwareModel, Loss, _HardwareRun, _PluginBinding
from .moments import (
    fock_annihilation_means,
    fock_state_weight,
    project_quadrature_moments,
    quadrature_mean_ladder,
    quadrature_moments_fock,
    quadrature_weight,
)
from .operation import Delay, Operation
from .qmath import (
    _convolve_counts,
    _fock_conditional_blocks,
    _fock_isometry,
    _group_count_axes,
    _normalize_coefficients,
    fock_combinations,
    group_probabilities,
)
from .source import SinglePhotonSource, Submodes
from .state import BargmannState, BosonicState, FockState, GaussianState

_PASSIVE = (BeamSplitter, BeamSplitterPhi, BeamSplitterSingle, BeamSplitterTheta, MZI, PhaseShift, UAnyGate, PhotonLoss)
_ACTIVE = (Squeezing, Squeezing2, Displacement, DisplacementPosition, DisplacementMomentum, OPA, DisplacementChannel)

_OpticalState = torch.Tensor | list[torch.Tensor] | BargmannState
_StateT = TypeVar('_StateT', bound=_OpticalState)
_BackendOutput = _OpticalState | dict[FockState, torch.Tensor]
_Counts = dict[FockState, int | tuple[int, torch.Tensor]]
_TensorState = TypeVar('_TensorState', torch.Tensor, list[torch.Tensor])


@dataclass(frozen=True)
class SubmodeResult:
    """Circuit output in a common orthogonal basis.

    ``nmode`` counts spatial modes and ``nsubmode`` counts basis modes per spatial mode.
    A single TDM step includes both spatial outputs and loop positions in concurrent wire order.
    In a TDM output marginal, each selected (time, wire) pair counts as one spatial mode.
    ``partition`` gives the basis-mode indices evolved together in each independent group.
    ``factorized`` records a product across groups established by the circuit structure.
    ``to_joint()`` returns the full state in spatial-then-basis order, taking the tensor product
    of independent groups when needed. With explicit ``blocks``, ``data`` holds one state per block.
    Factorized Gaussian or Fock tensors without explicit blocks have leading ``(batch, nsubmode)`` axes.
    Gaussian data contain [cov, mean]. Fock state tensors may be pure or mixed.
    Bargmann data are a native state or a tuple of states indexed by ``blocks``.
    Bosonic and Fock basis outputs use joint data. Fock basis data are a transfer matrix
    when ``is_prob`` is ``None``.
    """

    data: _BackendOutput | tuple[_OpticalState, ...]
    nmode: int
    nsubmode: int
    backend: str
    den_mat: bool
    factorized: bool
    blocks: tuple[tuple[int, ...], ...] = ()

    @classmethod
    def _from_blocks(
        cls,
        states: Sequence[_OpticalState],
        blocks: tuple[tuple[int, ...], ...],
        nmode: int,
        backend: str,
        den_mat: bool,
    ) -> 'SubmodeResult':
        """Wrap one joint state or an ordered collection of independent blocks."""
        if backend == 'bargmann':
            den_mat = states[0].den_mat
        factorized = len(blocks) > 1
        return cls(
            tuple(states) if factorized else states[0],
            nmode,
            sum(map(len, blocks)),
            backend,
            den_mat,
            factorized,
            blocks if factorized else (),
        )

    @property
    def partition(self) -> tuple[tuple[int, ...], ...]:
        """Orthogonal-basis mode indices evolved jointly in each independent block."""
        return self.blocks or (
            tuple((k,) for k in range(self.nsubmode)) if self.factorized else (tuple(range(self.nsubmode)),)
        )

    def _factors(self) -> list[tuple[tuple[int, ...], _BackendOutput]]:
        """Return independent state blocks with their orthogonal-basis mode indices."""
        if self.blocks:
            return list(zip(self.blocks, self.data, strict=True))
        if not self.factorized:
            return [(tuple(range(self.nsubmode)), self.data)]
        axis = -(1 + self.nmode * (2 if self.den_mat else 1)) if self.backend == 'fock' else -3
        return [
            (
                (k,),
                self.data.select(axis, k) if self.backend == 'fock' else [value.select(axis, k) for value in self.data],
            )
            for k in range(self.nsubmode)
        ]

    def to_joint(self) -> _BackendOutput:
        """Return the joint backend state in spatial-then-basis order, forming a tensor product if needed."""
        if not self.factorized:
            return self.data
        blocks, states = zip(*self._factors(), strict=True)
        return _join_states(states, blocks, self.nmode, self.nsubmode, self.backend, self.den_mat)

    def _condition_bargmann_on_counts(
        self,
        wires: tuple[int, ...],
        photons: tuple[int, ...],
        detector: str,
        *,
        keep: list[int] | None = None,
        submode: int | None = None,
        lo: Any = None,
    ) -> tuple[BargmannState, torch.Tensor]:
        """Project spatial counts without resolving which basis mode supplied each photon."""
        joint = self.to_joint()
        if detector == 'threshold' and any(n not in (0, 1) for n in photons):
            raise ValueError('Threshold outcomes must be 0 or 1')
        groups = [[w * self.nsubmode + k for k in range(self.nsubmode)] for w in wires]
        state = joint._condition_on_counts(groups, photons, detector)
        probability = state.norm()
        if keep is None:
            return state, probability
        remaining = [w for w in range(self.nmode) if w not in wires]
        positions = [remaining.index(w) for w in keep]
        if lo is not None:
            reduced = SubmodeResult(state, len(remaining), self.nsubmode, 'bargmann', state.den_mat, False)
            return _bargmann_lo_state(reduced, positions, lo), probability
        basis = range(self.nsubmode) if submode is None else [submode]
        return state._marginal([w * self.nsubmode + k for w in positions for k in basis]), probability


register_pytree_node(
    SubmodeResult,
    lambda state: (
        [state.data],
        (state.nmode, state.nsubmode, state.backend, state.den_mat, state.factorized, state.blocks),
    ),
    lambda values, context: SubmodeResult(values[0], *context),
)


def _basis_wires(spatial: Sequence[int], size: int) -> list[int]:
    """Map spatial wires to their consecutive indices in one orthogonal-basis block."""
    return [w * size + k for w in spatial for k in range(size)]


def _post_select_spatial(
    result: SubmodeResult,
    cutoff: int,
    wires: list[int],
    photons: list[int],
    keep: list[int],
    detector: str = 'pnrd',
    *,
    retained_submodes: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine conditional operators, tracing unretained orthogonal basis modes first."""
    if detector == 'threshold':
        return _post_select_threshold(result, cutoff, wires, photons, keep, retained_submodes)
    if detector != 'pnrd':
        raise NotImplementedError(f'Spatial post-selection does not support detector={detector!r}')
    accumulated, labels = None, []
    factors = sorted(result._factors(), key=lambda item: bool(set(retained_submodes).intersection(item[0])))
    for block, state in factors:
        size = len(block)
        retained = [(w, k) for w in keep for k in block if k in retained_submodes]
        selected = [w * size + block.index(k) for w, k in retained]
        measured = [w * size + k for w in wires for k in range(size)]
        values = _fock_conditional_blocks(state, result.nmode * size, cutoff, measured, selected, result.den_mat)
        if size == 1:
            values = values[(slice(None),) + tuple(slice(0, n + 1) for n in photons)]
        else:
            groups = [list(range(j * size, (j + 1) * size)) for j in range(len(wires))]
            values = _group_count_axes(values, groups, photons, operators=True)
        accumulated = values if accumulated is None else _convolve_counts(accumulated, values, photons, operators=True)
        labels.extend(retained)
    if any(n >= size for n, size in zip(photons, accumulated.shape[1:-2], strict=True)):
        density = accumulated.new_zeros(accumulated.shape[0], *accumulated.shape[-2:])
    else:
        density = accumulated[(slice(None),) + tuple(photons)]
    probability = density.diagonal(dim1=-2, dim2=-1).sum(-1).real
    order = [labels.index((w, k)) for w in keep for k in retained_submodes]
    density = density.reshape([-1] + [cutoff] * (2 * len(labels)))
    return density.permute([0] + [i + 1 for i in order] + [i + len(labels) + 1 for i in order]), probability


def _post_select_threshold(
    result: SubmodeResult,
    cutoff: int,
    wires: list[int],
    photons: list[int],
    keep: list[int],
    retained_submodes: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand spatial click events into vacuum projections on independent blocks."""
    vacuum = [wire for wire, click in zip(wires, photons, strict=True) if click == 0]
    clicked = [wire for wire, click in zip(wires, photons, strict=True) if click == 1]
    density, probability = 0, 0
    for mask in range(1 << len(clicked)):
        selected = vacuum + [wire for i, wire in enumerate(clicked) if mask & (1 << i)]
        term, weight = _post_select_spatial(
            result, cutoff, selected, [0] * len(selected), keep, retained_submodes=retained_submodes
        )
        sign = (-1) ** mask.bit_count()
        density = density + sign * term
        probability = probability + sign * weight
    return density, probability


def _join_states(
    states: Sequence[_StateT],
    blocks: Sequence[Sequence[int]],
    nmode: int,
    nsubmode: int,
    backend: str,
    den_mat: bool,
) -> _StateT:
    """Tensor independent blocks, then restore spatial-major coordinates."""
    labels = [(w, k) for block in blocks for w in range(nmode) for k in block]
    order = [labels.index((w, k)) for w in range(nmode) for k in range(nsubmode)]
    total = nmode * nsubmode
    if backend == 'bargmann':
        joint = states[0]
        for state in states[1:]:
            joint = joint.tensor_product(state)
        return joint.reorder(order)
    if backend == 'gaussian':
        covs, means = zip(*states, strict=True)
        sizes = [cov.shape[-1] for cov in covs]
        rows = []
        for i, value in enumerate(covs):
            rows.append(torch.nn.functional.pad(value, (sum(sizes[:i]), sum(sizes[i + 1 :]))))
        cov = torch.cat(rows, -2)
        mean = torch.cat(means, -2)
        offset, x, p = 0, [], []
        for size in sizes:
            x += list(range(offset, offset + size // 2))
            p += list(range(offset + size // 2, offset + size))
            offset += size
        indices = [x[i] for i in order] + [p[i] for i in order]
        return [cov[..., indices, :][..., indices], mean[..., indices, :]]
    cutoff = states[0].shape[-1]
    rank = 2 if den_mat else 1
    batch_shape = states[0].shape[: -rank * nmode * len(blocks[0])]
    factors = [
        s.reshape(*batch_shape, *([cutoff ** (nmode * len(b))] * rank)) for s, b in zip(states, blocks, strict=True)
    ]
    result = factors[0]
    for value in factors[1:]:
        if den_mat:
            size = result.shape[-1] * value.shape[-1]
            result = torch.einsum('...ij,...kl->...ikjl', result, value).reshape(*batch_shape, size, size)
        else:
            result = (result.unsqueeze(-1) * value.unsqueeze(-2)).flatten(-2)
    result = result.reshape(*batch_shape, *([cutoff] * (rank * total)))
    leading = len(batch_shape)
    axes = list(range(leading)) + [i + leading for i in order]
    if den_mat:
        axes += [i + leading + total for i in order]
    return result.permute(axes)


def _profile_rotations(coefficients: torch.Tensor) -> list[tuple[list[int], torch.Tensor]]:
    """Complete the specified orthogonal basis and decompose its unitary into two-mode rotations."""
    columns = coefficients.mT
    n, p = columns.shape
    remaining = columns
    if n > p:
        complement = torch.linalg.qr(columns.detach(), mode='complete').Q[:, p:]
        for vector in complement.unbind(-1):
            vector = vector - remaining @ (remaining.mH @ vector)
            remaining = torch.cat([remaining, (vector / vector.norm()).unsqueeze(-1)], -1)
    rotations = []
    for col in range(n):
        for row in range(n - 1, col, -1):
            a, b = remaining[col, col], remaining[row, col]
            norm = (a.abs().square() + b.abs().square()).sqrt()
            denominator = torch.where(norm > 0, norm, torch.ones_like(norm))
            g = torch.stack([torch.stack([a.conj(), b.conj()]), torch.stack([-b, a])]) / denominator
            g = torch.where(norm > 0, g, torch.eye(2, device=g.device, dtype=g.dtype))
            indices = torch.tensor([col, row], device=g.device)
            remaining = remaining.index_copy(0, indices, g @ remaining[indices])
            rotations.append(([col, row], g.mH.resolve_conj()))
    phases = [([i], remaining[i, i].reshape(1, 1)) for i in range(n)]
    return phases + rotations[::-1]


def _lo_coefficients(
    lo: torch.Tensor | ArrayLike | None, nwire: int, nsubmode: int, reference: torch.Tensor
) -> torch.Tensor:
    """Normalize LO coefficients in the common orthogonal basis for each measured spatial mode."""
    dtype = torch.complex128 if reference.dtype in (torch.float64, torch.complex128) else torch.complex64
    if lo is None:
        coefficients = reference.new_zeros(nwire, nsubmode, dtype=dtype)
        coefficients[:, 0] = 1
        return coefficients
    coefficients = torch.as_tensor(lo, device=reference.device, dtype=dtype)
    if coefficients.ndim == 1:
        coefficients = coefficients.unsqueeze(0).expand(nwire, -1)
    if coefficients.ndim != 2 or coefficients.shape[0] != nwire or not 0 < coefficients.shape[1] <= nsubmode:
        raise ValueError(
            'lo must be a coefficient vector or one row per selected spatial wire, in the common orthogonal basis.'
        )
    if not torch.isfinite(coefficients).all() or (coefficients.abs().amax(dim=-1) == 0).any():
        raise ValueError('LO coefficient rows must be finite and nonzero.')
    return torch.nn.functional.pad(_normalize_coefficients(coefficients), (0, nsubmode - coefficients.shape[1]))


def _lo_xp_projection(embedding: torch.Tensor) -> torch.Tensor:
    """Project xxpp coordinates onto modes with annihilators b = embedding.conj() @ a."""
    return torch.cat(
        [torch.cat([embedding.real, embedding.imag], -1), torch.cat([-embedding.imag, embedding.real], -1)], -2
    )


def _fock_lo_moments(
    result: SubmodeResult, cutoff: int, wires: list[int], phi: Any, *, centered: bool | None, normalize: bool, lo: Any
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Project saved Fock moments linearly, preserving occupations at the cutoff boundary."""
    factors = result._factors()
    coefficients = _lo_coefficients(lo, len(wires), result.nsubmode, factors[0][1])
    first, covariance, mass = 0, 0, 1
    for block, state in factors:
        nmode = result.nmode * len(block)
        selected = [w * len(block) + k for w in wires for k in range(len(block))]
        weight = fock_state_weight(state, nmode, cutoff, result.den_mat)
        safe = torch.where(weight == 0, 1, weight)
        profile = coefficients[:, list(block)]
        if centered is None:
            alpha = fock_annihilation_means(state, nmode, cutoff, selected, result.den_mat)
            alpha = (profile.conj() * alpha.reshape(-1, *profile.shape)).sum(-1)
            first = first + alpha / safe[:, None]
        else:
            cov, mean = quadrature_moments_fock(state, nmode, cutoff, selected, result.den_mat, normalize=False)
            projection = _lo_xp_projection(torch.block_diag(*profile.unbind()))
            first = first + (projection @ mean) / safe[:, None, None]
            covariance = covariance + (projection @ cov @ projection.mT) / safe[:, None, None]
        mass = mass * weight
    weight = quadrature_weight(mass, normalize)
    if centered is None:
        mean = quadrature_mean_ladder(first, phi)
        return mean if normalize else weight * mean
    if not centered:
        covariance = covariance + first @ first.mT
    if not normalize:
        covariance, first = weight * covariance, weight * first
    return (covariance, first) if phi is None else project_quadrature_moments(covariance, first, phi)


def _bargmann_lo_state(result: SubmodeResult, wires: list[int], lo: Any) -> BargmannState:
    """Trace unobserved modes in each block, then rotate each retained wire into its LO basis."""
    factors = result._factors()
    coefficients = _lo_coefficients(lo, len(wires), result.nsubmode, factors[0][1].mat_a)
    active = (
        list(range(result.nsubmode))
        if coefficients.requires_grad
        else coefficients.abs().sum(0).nonzero().flatten().tolist()
    )
    states, blocks = [], []
    weight = None
    for block, state in factors:
        kept = [k for k in block if k in active]
        if kept:
            selected = [w * len(block) + block.index(k) for w in wires for k in kept]
            states.append(state._marginal(selected))
            blocks.append([active.index(k) for k in kept])
        else:
            mass = state.norm()
            weight = mass if weight is None else weight * mass
    state = _join_states(states, blocks, len(wires), len(active), 'bargmann', result.den_mat)
    # Complete each LO column by a unitary rank-one update. Choosing the sign keeps
    # the denominator away from zero, including for a trainable coordinate vector.
    profile = coefficients[:, active]
    eye = torch.eye(len(active), dtype=profile.dtype, device=profile.device)
    sign = torch.where(profile[:, :1].real >= 0, -1, 1)
    delta = profile - sign * eye[0]
    unitary = sign[..., None] * (
        eye - delta.unsqueeze(-1) * delta.conj().unsqueeze(-2) / (1 - sign * profile[:, :1].conj()).unsqueeze(-1)
    )
    state = state._transform_modes(torch.block_diag(*unitary.mH.unbind()))
    state = state._marginal([i * len(active) for i in range(len(wires))])
    if weight is not None:
        state = state.to_dm()
        poly = state.polyexp.expand_batch(max(len(weight), state.polyexp.batch_size))
        coeff = poly.coeff_c * weight.reshape(-1, *([1] * (poly.coeff_c.ndim - 1)))
        state = state._new(BargmannPolyExp._from_tensors(poly.mat_a, poly.vec_b, coeff))
    return state


def _lo_view(
    result: SubmodeResult, cutoff: int, wires: list[int], lo: torch.Tensor | ArrayLike | None = None
) -> QumodeCircuit:
    r"""Reduce saved states to the LO modes without constructing the evolved joint state.

    See https://arxiv.org/pdf/quant-ph/0511044v2 Eq.(11)-(14) for mode-selective homodyne detection.
    Here the selected annihilation operator is :math:`b=\sum_k u_k^* a_k`, where :math:`u_k` is ``lo[k]``.
    """
    factors = result._factors()
    reference = factors[0][1] if result.backend == 'fock' else factors[0][1][0]
    coefficients = _lo_coefficients(lo, len(wires), result.nsubmode, reference)
    if result.backend in ('gaussian', 'bosonic'):
        cov, mean = 0, 0
        for block, state in factors:
            n = result.nmode * len(block)
            amplitude = coefficients[:, list(block)]
            embedding = amplitude.new_zeros(len(wires), n)
            for i, wire in enumerate(wires):
                embedding[i, wire * len(block) : (wire + 1) * len(block)] = amplitude[i]
            # b_g = ell^dagger a: x_g = Re(ell) x + Im(ell) p.
            projection = _lo_xp_projection(embedding).to(state[0])
            cov = cov + projection @ state[0] @ projection.mT
            mean = mean + projection.to(state[1].dtype) @ state[1]
        data = [cov, mean] + ([factors[0][1][2]] if result.backend == 'bosonic' else [])
    else:
        active = (coefficients.abs().sum(0) != 0).nonzero().flatten().tolist()
        reduced, blocks, mass = [], [], 1
        for block, state in factors:
            kept = [k for k in block if k in active]
            selected = [w * len(block) + block.index(k) for w in wires for k in kept]
            density = _fock_conditional_blocks(state, result.nmode * len(block), cutoff, [], selected, result.den_mat)
            if kept:
                reduced.append(density.reshape([-1] + [cutoff] * (2 * len(selected))))
                blocks.append(tuple(active.index(k) for k in kept))
            else:
                mass = mass * density[:, 0, 0].real
        n = len(wires) * len(active)
        data = _join_states(reduced, blocks, len(wires), len(active), 'fock', True)
        if isinstance(mass, torch.Tensor):
            data = data * mass.reshape([-1] + [1] * (2 * n))
        for i, profile in enumerate(coefficients[:, active]):
            for local, matrix in reversed(_profile_rotations(profile.unsqueeze(0))):
                gate = UAnyGate(
                    matrix.mH.resolve_conj(), n, [i * len(active) + k for k in local], cutoff=cutoff, den_mat=True
                )
                data = gate(data)
        data = _fock_conditional_blocks(data, n, cutoff, [], [i * len(active) for i in range(len(wires))], den_mat=True)
        data = data.reshape([-1] + [cutoff] * (2 * len(wires)))
    view = QumodeCircuit(len(wires), 'vac', cutoff=cutoff, backend=result.backend, basis=False, den_mat=True)
    view.__dict__['state'] = data
    return view


def _spatial_counts(final_state: Any, nmode: int) -> list[int]:
    """Validate one unresolved nonnegative photon count per spatial output."""
    counts = final_state.state if isinstance(final_state, FockState) else torch.as_tensor(final_state)
    if (
        counts.ndim != 1
        or len(counts) != nmode
        or counts.is_complex()
        or (counts < 0).any()
        or (counts != counts.long()).any()
    ):
        raise ValueError('Specify one nonnegative integer count per spatial output.')
    return counts.long().tolist()


def _clone_operation(op: Operation, wires: Sequence[int], nmode: int) -> Operation:
    """Copy an operation onto new wires while sharing its parameter and buffer tensors."""
    cloned = copy(op)
    cloned._parameters = op._parameters.copy()
    cloned._buffers = op._buffers.copy()
    cloned.wires, cloned.nmode = list(wires), nmode
    return cloned


def _embed_fock(state: torch.Tensor, profiles: torch.Tensor, cutoff: int, den_mat: bool) -> torch.Tensor:
    """Apply one isometry per spatial ket/bra axis, preserving number coherences."""
    nspatial, nsubmode = profiles.shape
    state = state.to(torch.promote_types(state.dtype, profiles.dtype))
    state = state.reshape([-1] + [cutoff] * nspatial * (2 if den_mat else 1))
    isometries = [_fock_isometry(profile, cutoff).to(state) for profile in profiles]
    for axis in range(state.ndim - 1, 0, -1):
        matrix = isometries[(axis - 1) % nspatial]
        if axis > nspatial:
            matrix = matrix.conj()
        state = torch.tensordot(state, matrix, dims=([axis], [-1]))
        end = state.ndim - nsubmode
        state = state.permute(list(range(axis)) + list(range(end, state.ndim)) + list(range(axis, end)))
    return state


class _SubmodeOperation(nn.Module):
    """Expose physical controls to HardwareModel while adapting their action on modes."""

    operation: Operation
    circuit: '_SubmodeCircuit'

    def __init__(
        self, operation: Operation, circuit: '_SubmodeCircuit', modes: Submodes | None, run: _HardwareRun
    ) -> None:
        """Bind the physical operation and execution view with shared control tensors."""
        super().__init__()
        object.__setattr__(self, 'operation', operation)
        object.__setattr__(self, 'circuit', circuit)
        self._parameters = operation._parameters.copy()
        self._buffers = operation._buffers.copy()
        self.wires = operation.wires if circuit.factorized else _basis_wires(operation.wires, circuit.nsubmode)
        self.modes, self.run = modes, run

    def forward(self, state: _OpticalState | None) -> _OpticalState | None:
        """Apply the operation's current controls to the addressed orthogonal basis modes."""
        operation = _clone_operation(self.operation, self.operation.wires, self.operation.nmode)
        operation._parameters, operation._buffers = self._parameters.copy(), self._buffers.copy()
        return self.circuit._lift(operation, state, self.modes, self.run)


class _SubmodeCircuit(QumodeCircuit):
    r"""Ephemeral execution view that reuses the ordinary backend and measurement kernels.

    See https://arxiv.org/pdf/1110.3234v1 Eq.(25) for Gaussian covariance evolution.
    With vacuum auxiliary modes and an isometric quadrature embedding :math:`E`,
    :math:`V_{\rm out}=E(V-v_0 I)E^T+v_0 I` and :math:`\mu_{\rm out}=E\mu`, where
    :math:`v_0=\hbar/(4\kappa^2)`. The added term supplies vacuum in the orthogonal complement.
    """

    parent: QumodeCircuit

    def __init__(
        self, parent: QumodeCircuit, state: Any = None, *, nsubmode: int | None = None, joint: bool = False
    ) -> None:
        """Embed spatial inputs and configure joint or independent orthogonal-basis evolution."""
        if parent.mps:
            raise NotImplementedError('Circuits with orthogonal basis modes do not support MPS.')
        model = parent.hardware_model if parent.hardware_model is not None else HardwareModel()
        d = (
            nsubmode
            if nsubmode is not None
            else max(
                [model.nsubmode]
                + [s.components.shape[0] for s in parent.sources.values() if isinstance(s, SinglePhotonSource)]
            )
        )
        factorized = (
            not joint
            and d > 1
            and (parent.backend == 'gaussian' or parent.backend == 'fock' and not parent.basis)
            and not any(isinstance(source, SinglePhotonSource) for source in parent.sources.values())
            and all(b.plugin.components is None for b in model.bindings.values() if isinstance(b.plugin, Submodes))
        )
        nmode = parent.nmode if factorized else parent.nmode * d
        source = parent.init_state if state is None else state
        if parent.backend == 'bosonic' and state is None and parent._bosonic_states is not None:
            from .state import combine_bosonic_states

            source = combine_bosonic_states(parent._bosonic_states, cutoff=parent.cutoff)
        if not isinstance(source, (FockState, GaussianState, BosonicState, BargmannState)):
            if parent.backend == 'fock':
                source = FockState(source, parent.nmode, parent.cutoff, parent.basis, parent.den_mat)
            else:
                source = (GaussianState if parent.backend == 'gaussian' else BosonicState)(
                    source, parent.nmode, parent.cutoff
                )
        if source.nmode != parent.nmode:
            raise ValueError('Provide one input mode per spatial wire.')
        input_modes = {}
        for binding, wires in model._io_bindings(parent.wires, 'input'):
            if isinstance(binding.plugin, Submodes):
                input_modes.update(dict.fromkeys(wires, binding.plugin))
        for wire, preparation in parent.sources.items():
            if (
                parent.backend == 'fock'
                and isinstance(preparation, SinglePhotonSource)
                and preparation.is_pure
                and not parent.den_mat
            ):
                profile = Submodes(torch.ones(preparation.components.shape[0]))
                profile.components = torch.view_as_real(preparation.coefficients.resolve_conj()).unsqueeze(0)
                input_modes[int(wire)] = profile
        reference = (
            source.mat_a if parent.backend == 'bargmann' else source.state if parent.backend == 'fock' else source.cov
        )
        dtype = torch.complex128 if reference.dtype in (torch.float64, torch.complex128) else torch.complex64
        default = torch.zeros(d, dtype=dtype, device=reference.device)
        default[0] = 1
        profiles = torch.stack(
            [
                torch.nn.functional.pad(
                    input_modes[wire].coefficients[0].to(default), (0, d - input_modes[wire].nsubmode)
                )
                if wire in input_modes
                else default
                for wire in parent.wires
            ]
        )
        if parent.backend == 'bargmann':
            initial = source._transform_modes(torch.block_diag(*profiles.unsqueeze(-1).unbind()))
        elif factorized:
            initial = source.state if parent.backend == 'fock' else [source.cov, source.mean]
        elif parent.backend == 'fock':
            if parent.basis:
                initial = torch.nn.functional.pad(source.state.unsqueeze(-1), (0, d - 1))
                initial = initial.reshape(*source.state.shape[:-1], nmode)
            else:
                initial = _embed_fock(source.state, profiles, parent.cutoff, parent.den_mat)
        else:
            identity = torch.eye(parent.nmode, dtype=profiles.dtype, device=profiles.device)
            embedding = (profiles.unsqueeze(-1) * identity.unsqueeze(1)).reshape(nmode, parent.nmode)
            real = torch.cat(
                [torch.cat([embedding.real, -embedding.imag], -1), torch.cat([embedding.imag, embedding.real], -1)], -2
            ).to(source.cov)
            vacuum = dqp.hbar / (4 * dqp.kappa**2)
            initial = [
                real
                @ (source.cov - vacuum * torch.eye(2 * parent.nmode, device=real.device, dtype=real.dtype))
                @ real.mT
                + vacuum * torch.eye(2 * nmode, device=real.device, dtype=real.dtype),
                real.to(source.mean.dtype) @ source.mean,
            ]
            if parent.backend == 'bosonic':
                initial.append(source.weight)
        if isinstance(initial, BargmannState):
            initial_state = initial
        else:
            # The vacuum embedding preserves the input metadata, including Gaussian purity.
            initial_state = copy(source)
            initial_state._buffers = source._buffers.copy()
            initial_state.nmode = nmode
            if parent.backend == 'fock':
                initial_state.state = initial
            else:
                initial_state.cov, initial_state.mean = initial[:2]
        super().__init__(
            nmode,
            initial_state,
            cutoff=parent.cutoff,
            backend=parent.backend,
            basis=parent.basis,
            den_mat=parent.den_mat,
        )
        object.__setattr__(self, 'parent', parent)
        self.factorized = factorized
        self.nsubmode = d
        self.groups = [list(range(w * d, (w + 1) * d)) for w in parent.wires]
        self.input_modes = input_modes
        self.hardware_model: HardwareModel = model
        self.ndata = parent.ndata
        self._bindings = model._bind(parent.operators)
        self._rotations: dict[Submodes, list[tuple[list[int], torch.Tensor]]] = {}
        if any(
            not isinstance(gate, _PASSIVE + _ACTIVE + (Barrier,))
            for op in parent.operators
            for gate in (op.gates if isinstance(op, Delay) else (op,))
        ):
            raise NotImplementedError(
                'Circuits with submodes support passive optics, squeezing, displacement, OPA and loss.'
            )

    def forward(
        self,
        data: torch.Tensor | None = None,
        state: Any = None,
        is_prob: bool | None = None,
        detector: str | None = None,
        sort: bool = True,
    ) -> _BackendOutput:
        """Run the circuit in the orthogonal mode basis and store its backend output."""
        if self.backend == 'bargmann':
            (result,) = _evolve_bargmann_blocks([self], self.parent, self.hardware_model, data)
            self.__dict__['state'] = result
            return result
        if self.backend == 'fock':
            result = self._forward_fock(data, state, is_prob, sort)
            if not self.basis and result.ndim == self.nmode * (2 if self.den_mat else 1) + self.factorized:
                result = result.unsqueeze(0)
        else:
            result = self._forward_cv(data, state, is_prob, detector, True)
            if self.factorized and result[0].ndim == 3:
                result = [value.unsqueeze(0) for value in result]
        self.state = result
        return result

    def result(self) -> SubmodeResult:
        """Wrap the saved backend state with its spatial and orthogonal-basis mode layout."""
        return SubmodeResult(self.state, self.parent.nmode, self.nsubmode, self.backend, self.den_mat, self.factorized)

    def encode(self, data: torch.Tensor | None) -> None:
        """Encode data into the parent circuit's physical controls."""
        self.parent.encode(data)

    def _prepare_init_state(
        self, state: torch.Tensor, reset_fock_basis: bool = False, nloss: int | None = None
    ) -> torch.Tensor:
        """Prepare the Fock input in the orthogonal mode basis and allocate vacuum modes for loss."""
        if nloss is None:
            nloss = self.nsubmode * (
                sum(isinstance(op, PhotonLoss) for op in self.parent.operators)
                + self.hardware_model._loss_count(self.parent.operators, self.parent.wires)
            )
        self._nloss = nloss
        self._lossy = self._nloss > 0
        return super()._prepare_init_state(state, reset_fock_basis, self._nloss)

    def _primitive(self, op: Operation, state: _OpticalState | None, run: _HardwareRun) -> _OpticalState:
        """Apply one backend operation to a state or Fock basis transfer matrix."""
        if not run.basis:
            return op(state)
        if isinstance(op, PhotonLoss):
            return PhotonLoss._apply_unitary(state, op.gate.update_matrix(), op.wires, self.nmode)
        matrix = op.update_matrix()
        if matrix.shape != (len(op.wires), len(op.wires)):
            raise NotImplementedError('Active operations require Fock state tensors (basis=False).')
        if state is None:
            state = torch.eye(self.nmode, dtype=matrix.dtype, device=matrix.device)
        dtype = torch.promote_types(state.dtype, matrix.dtype)
        state, matrix = state.to(dtype), matrix.to(device=state.device, dtype=dtype)
        rows = torch.tensor(op.wires, device=state.device)
        cols = torch.arange(state.shape[-1], device=state.device)
        return state.index_put((rows[:, None], cols), matrix @ state[rows])

    def _rotate(
        self, state: _OpticalState | None, modes: Submodes, wire: int, run: _HardwareRun, inverse: bool = False
    ) -> _OpticalState | None:
        """Rotate one spatial mode between the common and addressed orthogonal bases."""
        if modes.components is None or not len(modes.relative_r):
            return state
        if modes not in self._rotations:
            components = (
                modes.components.to(state[0].real) if self.backend in ('gaussian', 'bosonic') else modes.components
            )
            self._rotations[modes] = _profile_rotations(torch.view_as_complex(components.contiguous()))
        rotations = reversed(self._rotations[modes]) if inverse else self._rotations[modes]
        for local, matrix in rotations:
            wires = [wire * self.nsubmode + k for k in local]
            # Validate the constant identity at construction, not a mapped tensor
            # inside vmap. The compiled matrix is unitary by construction.
            gate = UAnyGate(
                torch.eye(len(wires), dtype=matrix.dtype, device=matrix.device),
                run.nmode,
                wires=wires,
                cutoff=self.cutoff,
                den_mat=self.den_mat,
            )
            gate.matrix = matrix.mH.resolve_conj() if inverse else matrix
            state = self._primitive(gate, state, run)
        return state

    def _lift(
        self, op: Operation, state: _OpticalState | None, modes: Submodes | None, run: _HardwareRun
    ) -> _OpticalState | None:
        """Apply a spatial operation to its addressed orthogonal basis modes."""
        if isinstance(op, Barrier):
            return state
        active = isinstance(op, _ACTIVE)
        if active:
            controls = ('amplitude',) if isinstance(op, DisplacementChannel) else ('r',)
            reference = getattr(op, controls[0])
            ratios = reference.new_zeros(self.nsubmode)
            if modes is None:
                ratios[0] = 1
            else:
                ratios = torch.nn.functional.pad(
                    modes.relative_r.to(reference), (0, self.nsubmode - len(modes.relative_r))
                )

        def scaled_gate(wires: Sequence[int], ratio: torch.Tensor) -> Operation:
            """Scale gain or drive while retaining the device loss on every basis mode."""
            gate = _clone_operation(op, wires, run.nmode)
            for name in controls:
                gate._parameters.pop(name, None)
                gate._buffers[name] = getattr(op, name) * ratio
            return gate

        if self.factorized:
            if not active:
                return op(state)
            values = state if self.backend == 'fock' else state[0]
            batch = values.shape[0] // self.nsubmode
            blocks = self._reshape_blocks(state, batch)

            def apply(block: _TensorState, ratio: torch.Tensor) -> _TensorState:
                return scaled_gate(op.wires, ratio)(block)

            result = vmap(apply, randomness='same')(blocks, ratios)
            return self._flatten_blocks(result)
        if modes is not None:
            for wire in op.wires:
                state = self._rotate(state, modes, wire, run, inverse=True)
        uniform_loss = isinstance(op, (DisplacementChannel, OPA))
        count = self.nsubmode if not active or uniform_loss else 1 if modes is None else len(modes.relative_r)
        for k in range(count):
            wires = [w * self.nsubmode + k for w in op.wires]
            gate = scaled_gate(wires, ratios[k]) if active else _clone_operation(op, wires, run.nmode)
            state = self._primitive(gate, state, run)
        if modes is not None:
            for wire in op.wires:
                state = self._rotate(state, modes, wire, run)
        return state

    def _reshape_blocks(self, state: _TensorState, batch: int) -> _TensorState:
        """Separate the flattened orthogonal-basis and sample batch axes."""
        if isinstance(state, list):
            return [value.reshape(self.nsubmode, batch, *value.shape[1:]) for value in state]
        return state.reshape(self.nsubmode, batch, *state.shape[1:])

    def _flatten_blocks(self, state: _TensorState) -> _TensorState:
        """Merge the orthogonal-basis and sample axes for native backend execution."""
        if isinstance(state, list):
            return [value.flatten(0, 1) for value in state]
        return state.flatten(0, 1)

    def _factor_input(self, state: _TensorState) -> _TensorState:
        """Place the input in the first orthogonal basis mode and initialize the rest in vacuum."""
        if self.backend == 'fock':
            vacuum = torch.zeros_like(state)
            vacuum[(slice(None),) + (0,) * (state.ndim - 1)] = 1
            return torch.stack([state] + [vacuum] * (self.nsubmode - 1)).flatten(0, 1)
        cov, mean = state
        vacuum = torch.eye(2 * self.nmode, dtype=cov.dtype, device=cov.device).expand_as(cov)
        vacuum = vacuum * dqp.hbar / (4 * dqp.kappa**2)
        return [
            torch.stack([cov] + [vacuum] * (self.nsubmode - 1)).flatten(0, 1),
            torch.stack([mean] + [torch.zeros_like(mean)] * (self.nsubmode - 1)).flatten(0, 1),
        ]

    def _io(
        self, state: _OpticalState | None, run: _HardwareRun, where: str, spatial: Sequence[int]
    ) -> _OpticalState | None:
        """Apply spatial input or output loss to the corresponding orthogonal basis modes."""
        for binding, wires in self.hardware_model._io_bindings(spatial, where):
            plugin = binding.plugin
            if isinstance(plugin, Submodes):
                continue
            if isinstance(plugin, Loss):
                selected = tuple(wires) if self.factorized else tuple(_basis_wires(wires, self.nsubmode))
                state = plugin(state, replace(run, wires=selected))
            else:
                raise NotImplementedError('Submode input/output plugins support mode coefficients and loss.')
        return state

    @overload
    def _execute(self, state: None, basis: bool = False, run: _HardwareRun | None = None) -> torch.Tensor: ...

    @overload
    def _execute(self, state: _StateT, basis: bool = False, run: _HardwareRun | None = None) -> _StateT: ...

    def _execute(
        self, state: _OpticalState | None, basis: bool = False, run: _HardwareRun | None = None
    ) -> _OpticalState:
        """Evolve the orthogonal basis modes with the parent operations and shared hardware controls."""
        if run is None:
            run = self.hardware_model._new_run(self.backend, range(self.nmode), basis)
        else:
            run = replace(run, wires=tuple(range(self.nmode)), nmode=self.nmode, basis=basis)
        if self.factorized:
            state = self._factor_input(state)
        if basis:
            for wire, modes in self.input_modes.items():
                state = self._rotate(state, modes, wire, run)
        state = self._prepare_photons(state, run)
        gates = ((op, op) for op in self.parent.operators)
        state = self._apply_optics(state, run, self.parent.wires, gates)
        if state is None:
            state = torch.eye(self.nmode, dtype=_default_complex_dtype())
        return state

    def _prepare_photons(self, state: _OpticalState | None, run: _HardwareRun) -> _OpticalState | None:
        """Prepare single photons on the fresh spatial inputs in this basis block."""
        if self.den_mat or self.backend == 'bargmann':
            for wire, preparation in self.parent.sources.items():
                if isinstance(preparation, SinglePhotonSource):
                    state = preparation(state, replace(run, wires=tuple(self.groups[int(wire)])))
        return state

    def _apply_optics(
        self,
        state: _OpticalState | None,
        run: _HardwareRun,
        spatial: list[int],
        gates: Iterable[tuple[Operation, Operation]],
    ) -> _OpticalState | None:
        """Apply I/O plugins and mapped gates using bindings on the original operations."""
        state = self._io(state, run, 'input', spatial)
        for source, op in gates:
            bindings = self._bindings.get(source, ())
            modes = next((b.plugin for b, _ in bindings if isinstance(b.plugin, Submodes)), None)
            if all(isinstance(binding.plugin, Submodes) for binding, _ in bindings):
                state = self._lift(op, state, modes, run)
                continue
            if any(
                binding.where in ('before', 'after') and not isinstance(binding.plugin, Loss) for binding, _ in bindings
            ):
                raise NotImplementedError('Submode gate boundaries support loss.')
            lifted = _SubmodeOperation(op, self, modes, run)
            state = self.hardware_model._apply_operation(state, lifted, run, bindings, source=source)
        return self._io(state, run, 'output', spatial)

    def _get_unitary(self, _operators: nn.Sequential, _model: HardwareModel | None = None) -> torch.Tensor:
        """Compute the unitary in the orthogonal mode basis for the parent's current controls."""
        # Parent hooks pass these arguments; this view executes the compiled parent circuit.
        return self._execute(None, basis=True)

    def _forward_helper_tensor(
        self, data: torch.Tensor | None = None, state: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Evolve one encoded Fock state tensor."""
        self.encode(data)
        state = self.init_state.state if state is None else state
        result = self._execute(self.tensor_rep(state))
        if self.factorized:
            result = self._reshape_blocks(result, result.shape[0] // self.nsubmode).movedim(0, 1)
        return result.squeeze(0)

    def _forward_helper_gaussian(
        self, data: torch.Tensor | None = None, state: list[torch.Tensor] | None = None, _stepwise: bool = True
    ) -> list[torch.Tensor]:
        """Evolve one encoded Gaussian state in the orthogonal mode basis."""
        # The parent CV hook supplies a flag; submode operations always execute stepwise.
        self.encode(data)
        state = [self.init_state.cov, self.init_state.mean] if state is None else state
        result = self._execute(state)
        if self.factorized:
            result = [
                value.movedim(0, 1) for value in self._reshape_blocks(result, result[0].shape[0] // self.nsubmode)
            ]
        return [x.squeeze(0) for x in result]

    def readout_view(self) -> '_SubmodeCircuit':
        """Expose saved factors as a native backend batch without changing the parent."""
        view = copy(self)
        if self.factorized:
            view.state = (
                [value.flatten(0, 1) for value in self.state]
                if isinstance(self.state, list)
                else self.state.flatten(0, 1)
            )
        return view

    def _probabilities(self, wires: list[int] | None = None, limits: Sequence[int] | None = None) -> torch.Tensor:
        """Resolved probabilities, with (batch, nsubmode) leading axes for product states."""
        selected = self.wires if wires is None else wires
        view = self.readout_view()
        if self.backend == 'fock':
            state = view.state
            if self.den_mat:
                state = state.reshape(-1, self.cutoff**self.nmode, self.cutoff**self.nmode)
                prob = state.diagonal(dim1=-2, dim2=-1).real.reshape([-1] + [self.cutoff] * self.nmode)
            else:
                prob = state.abs().square().reshape([-1] + [self.cutoff] * self.nmode)
            traced = tuple(w + 1 for w in self.wires if w not in selected)
            if traced:
                prob = prob.sum(traced)
            order = sorted(selected)
            prob = prob.permute([0] + [order.index(w) + 1 for w in selected])
            if limits is not None:
                prob = prob[(slice(None),) + tuple(slice(0, n + 1) for n in limits)]
        elif self.backend == 'gaussian':
            if selected != self.wires:
                indices = selected + [w + self.nmode for w in selected]
                cov, mean = view.state
                view.state = [cov[:, indices, :][:, :, indices], mean[:, indices]]
                view.nmode, view.wires = len(selected), list(range(len(selected)))
            if limits is None:
                probabilities = view._forward_cv_prob(*view.state, detector='pnrd')
                prob = torch.stack(
                    [
                        probabilities[FockState(pattern)]
                        for pattern in itertools.product(range(self.cutoff), repeat=view.nmode)
                    ],
                    -1,
                ).reshape([-1] + [self.cutoff] * view.nmode)
            else:
                shape = [min(self.cutoff, n + 1) for n in limits]
                terms = [
                    view.get_prob(pattern).reshape(-1) for pattern in itertools.product(*(range(n) for n in shape))
                ]
                prob = torch.stack(terms, -1).reshape([-1] + shape)
        else:
            raise NotImplementedError('Bosonic photon-count probabilities are not supported.')
        if self.factorized:
            prob = prob.reshape(-1, self.nsubmode, *prob.shape[1:])
        return prob

    def spatial_probabilities(self, detector: str = 'pnrd') -> dict[FockState, torch.Tensor]:
        """Return PNR probabilities after summing counts over orthogonal basis modes."""
        if detector != 'pnrd':
            raise NotImplementedError('Unresolved submode readout currently supports PNR detection.')
        if isinstance(self.state, dict):
            return group_probabilities(self.state, self.groups)
        if self.backend == 'fock' and self.basis:
            unitary = self.state.unsqueeze(0) if self.state.ndim == 2 else self.state
            initial = self._init_state_forward.reshape(-1, self._init_state_forward.shape[-1])
            probabilities = vmap(self._get_fock_basis_results, in_dims=(0, 0, None))(
                unitary, initial.expand(len(unitary), -1), True
            )
            return group_probabilities(probabilities, self.groups)
        prob = self._probabilities()
        if self.factorized:
            result = prob[:, 0]
            for k in range(1, self.nsubmode):
                result = _convolve_counts(result, prob[:, k])
            return group_probabilities(result, [[w] for w in self.wires])
        return group_probabilities(prob, self.groups)

    def _factor_probability(self, counts: Sequence[int], wires: list[int] | None = None) -> torch.Tensor:
        """Convolve independent count distributions for one spatial PNR outcome."""
        prob = self._probabilities(wires, counts)
        result = prob[:, 0]
        for k in range(1, self.nsubmode):
            result = _convolve_counts(result, prob[:, k], counts)
        if any(n >= size for n, size in zip(counts, result.shape[1:], strict=True)):
            return result.new_zeros(result.shape[0])
        return result[(slice(None),) + tuple(counts)]

    def get_spatial_prob(self, final_state: FockState | torch.Tensor | ArrayLike) -> torch.Tensor:
        """Return the probability of total photon counts at the spatial outputs."""
        counts = _spatial_counts(final_state, len(self.groups))
        if self.factorized:
            return self._factor_probability(counts)
        partitions = [fock_combinations(self.nsubmode, n, self.cutoff) for n in counts]
        patterns = [tuple(k for group in groups for k in group) for groups in itertools.product(*partitions)]
        if self.backend == 'fock' and not self.basis:
            prob = self._probabilities()
            if not patterns:
                return prob.new_zeros(prob.shape[0])
            indices = torch.tensor(patterns, device=prob.device).mT.unbind(0)
            return prob[(slice(None),) + indices].sum(-1)
        terms = []
        for pattern in patterns:
            if self.backend == 'fock':
                if isinstance(self.state, dict):
                    value = self.state.get(FockState(pattern), torch.zeros_like(next(iter(self.state.values()))))
                else:
                    unitary = self.state.unsqueeze(0) if self.state.ndim == 2 else self.state
                    initial = self._init_state_forward.reshape(-1, self._init_state_forward.shape[-1])
                    value = torch.stack(
                        [
                            super(_SubmodeCircuit, self).get_prob(pattern, initial[min(i, len(initial) - 1)], u)
                            for i, u in enumerate(unitary)
                        ]
                    ).flatten()
            elif self.backend == 'gaussian':
                value = super().get_prob(pattern).reshape(-1)
            else:
                raise NotImplementedError('Bosonic photon-count probabilities are not supported.')
            terms.append(value)
        if terms:
            return sum(terms)
        if isinstance(self.state, dict):
            return torch.zeros_like(next(iter(self.state.values())))
        reference = self.state[0] if isinstance(self.state, list) else self.state
        return reference.real.new_zeros(1 if self.basis and reference.ndim == 2 else reference.shape[0])

    def measure_spatial(
        self, shots: int, with_prob: bool, wires: int | list[int] | None, detector: str, mcmc: bool
    ) -> _Counts | list[_Counts]:
        """Sample spatial photon counts without resolving orthogonal basis modes."""
        if detector != 'pnrd':
            raise NotImplementedError('Submode readout currently supports PNR detection.')
        selected = self.parent.wires if wires is None else self.parent._convert_indices(wires)
        if self.factorized:
            if self.backend == 'fock':
                probabilities = self._probabilities(selected)
                batch = probabilities.shape[0]
                draws = torch.multinomial(probabilities.reshape(batch * self.nsubmode, -1), shots, replacement=True)
                patterns = torch.stack(
                    [(draws // self.cutoff**i) % self.cutoff for i in reversed(range(len(selected)))], -1
                )
                samples = patterns.reshape(batch, self.nsubmode, shots, len(selected)).sum(1)
            else:
                # Existing Gaussian samplers work on a batch of independent blocks.
                # Shuffle the shots independently before combining counts from different blocks.
                resolved = self.readout_view().measure(shots, False, selected, 'pnrd', mcmc)
                resolved = [resolved] if isinstance(resolved, dict) else resolved
                draws = []
                for values in resolved:
                    events = torch.stack([key.state for key, count in values.items() for _ in range(count)])
                    draws.append(events[torch.randperm(shots)])
                samples = torch.stack(draws).reshape(-1, self.nsubmode, shots, len(selected)).sum(1)
            results = []
            for i, samples_batch in enumerate(samples):
                counts = Counter(tuple(pattern) for pattern in samples_batch.tolist())
                if with_prob:
                    counts = {
                        FockState(pattern): (n, self._factor_probability(list(pattern), selected)[i])
                        for pattern, n in counts.items()
                    }
                else:
                    counts = {FockState(pattern): n for pattern, n in counts.items()}
                results.append(counts)
            return results[0] if len(results) == 1 else results
        if with_prob or self.backend == 'fock' and not self.basis:
            probabilities = self.spatial_probabilities()
            result = self.parent._measure_dict(shots, with_prob, sorted(selected), state=probabilities)
            return result[0] if len(result) == 1 else result
        resolved = super().measure(shots, False, [k for w in selected for k in self.groups[w]], 'pnrd', mcmc)
        batches = [resolved] if isinstance(resolved, dict) else resolved
        results = []
        for batch in batches:
            counts = {}
            for pattern, occurrences in batch.items():
                key = FockState(pattern.state.reshape(-1, self.nsubmode).sum(-1))
                counts[key] = counts.get(key, 0) + occurrences
            results.append(counts)
        return results[0] if len(results) == 1 else results

    def spatial_photon_number_mean_var(self, wires: int | list[int] | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return spatial photon-number mean and variance with shape ``(batch, len(wires))``."""
        selected = self.parent.wires if wires is None else self.parent._convert_indices(wires)
        if self.backend == 'bargmann':
            return self.state._photon_number_groups([self.groups[w] for w in selected])
        if self.factorized:
            if self.backend == 'gaussian':
                mean, variance = self.readout_view().photon_number_mean_var(selected)
                batch = self.state[0].shape[0]
                shape = (batch, self.nsubmode, len(selected))
                return mean.reshape(shape).sum(1), variance.reshape(shape).sum(1)
            prob = self._probabilities(selected)
            shape = [1] * prob.ndim
            mass = prob.flatten(2).sum(-1)
            safe_mass = torch.where(mass > 0, mass, torch.ones_like(mass))
            total_mass = mass.prod(-1)
            means, variances = [], []
            for j in range(len(selected)):
                shape[j + 2] = self.cutoff
                numbers = torch.arange(self.cutoff, dtype=prob.dtype, device=prob.device).reshape(shape)
                first = (prob * numbers).flatten(2).sum(-1) / safe_mass
                second = (prob * numbers.square()).flatten(2).sum(-1) / safe_mass
                shape[j + 2] = 1
                mean = first.sum(-1)
                variance = (second - first.square()).sum(-1)
                means.append(total_mass * mean)
                variances.append(total_mass * (variance + mean.square()) - means[-1].square())
            return torch.stack(means, -1), torch.stack(variances, -1)
        if self.backend == 'fock':
            probabilities = self.spatial_probabilities()
            exp, square = 0, 0
            for pattern, probability in probabilities.items():
                counts = pattern.state[selected].to(probability)
                exp = exp + probability.reshape(-1, 1) * counts
                square = square + probability.reshape(-1, 1) * counts.square()
            return exp, square - exp.square()
        cov, mean = self.state[:2]
        vacuum = dqp.hbar / (4 * dqp.kappa**2)
        exps, variances = [], []
        for wire in selected:
            indices = self.groups[wire] + [w + self.nmode for w in self.groups[wire]]
            v, m = cov[..., indices, :][..., indices], mean[..., indices, :]
            exp = (v.diagonal(dim1=-2, dim2=-1).sum(-1) + (m.mT @ m).squeeze(-1).squeeze(-1)) / (4 * vacuum)
            exp = exp - self.nsubmode / 2
            var = (v @ v).diagonal(dim1=-2, dim2=-1).sum(-1) / (8 * vacuum**2)
            var = var + (m.mT @ v.to(m.dtype) @ m).squeeze(-1).squeeze(-1) / (4 * vacuum**2) - self.nsubmode / 4
            if self.backend == 'bosonic':
                weights = self.state[2]
                second = ((var + exp.square()) * weights).sum(-1)
                exp = (exp * weights).sum(-1)
                var = second - exp.square()
            exps.append(exp.real)
            variances.append(var.real)
        return torch.stack(exps, -1), torch.stack(variances, -1)


def _slice_profiles(modes: Submodes, block: Sequence[int]) -> Submodes:
    """Restrict orthogonal-basis coefficients without renormalizing their squeezing reference."""
    rows = [i for i, support in enumerate(modes.supports) if support and set(support) <= set(block)]
    result = copy(modes)
    result._buffers = modes._buffers.copy()
    if modes.components is not None:
        coefficients = modes.coefficients
        size = max(block, default=-1) + 1
        coefficients = torch.nn.functional.pad(coefficients, (0, max(0, size - coefficients.shape[-1])))
        result.components = torch.view_as_real(coefficients[rows][:, list(block)].resolve_conj())
    result.relative_r = modes.relative_r[rows]
    result.supports = tuple(tuple(block.index(k) for k in modes.supports[i]) for i in rows)
    return result


def _build_submode_circuit(
    parent: QumodeCircuit, state: Any = None, *, joint: bool = False, batch_blocks: bool = False
) -> '_SubmodeCircuit | _SubmodeBlocks':
    """Build the submode circuit, grouping basis modes coupled by inputs or operations."""
    model = parent.hardware_model if parent.hardware_model is not None else HardwareModel()
    photons = [s for s in parent.sources.values() if isinstance(s, SinglePhotonSource)]
    d = max([model.nsubmode] + [s.components.shape[0] for s in photons])
    if parent.backend == 'bargmann':
        state = parent.init_state if state is None else state
        if not isinstance(state, BargmannState):
            state = BargmannState(state, nmode=parent.nmode, cutoff=parent.cutoff, den_mat=parent.den_mat)
        if parent.den_mat:
            state = state.to_dm()
        elif state.den_mat:
            raise ValueError('A Bargmann kernel representing a density operator requires den_mat=True')
    # Preserve the batched native-kernel path for operations diagonal in the common orthogonal basis.
    profiles = [b.plugin for b in model.bindings.values() if isinstance(b.plugin, Submodes)]
    if (
        joint
        or d == 1
        or parent.basis
        and parent.backend == 'fock'
        or parent.backend == 'bosonic'
        or (
            (not parent._with_delay or batch_blocks)
            and parent.backend != 'bargmann'
            and not photons
            and all(p.components is None for p in profiles)
        )
    ):
        return _SubmodeCircuit(parent, state, nsubmode=d, joint=joint)
    components = [{k} for k in range(d)]

    def connect(indices: Collection[int]) -> None:
        """Merge groups linked by the supplied orthogonal-basis mode indices."""
        touched = [group for group in components if group.intersection(indices)]
        if touched:
            merged = set().union(*touched)
            components[:] = [group for group in components if group not in touched] + [merged]

    # An arbitrary spatial input may correlate the orthogonal basis modes it occupies.
    inputs = {w: (0,) for w in parent.wires}
    for binding, wires in model._io_bindings(parent.wires, 'input'):
        if isinstance(binding.plugin, Submodes):
            inputs.update(dict.fromkeys(wires, binding.plugin.supports[0]))
    for wire, preparation in parent.sources.items():
        if isinstance(preparation, SinglePhotonSource):
            inputs[int(wire)] = tuple(range(preparation.components.shape[0]))
    initial_support = set(k for support in inputs.values() for k in support)
    connect(initial_support)
    for bindings in model._bind(parent.operators).values():
        for binding, _ in bindings:
            if isinstance(binding.plugin, Submodes):
                for support in binding.plugin.supports:
                    connect(support)
    blocks = tuple(sorted((tuple(sorted(group)) for group in components), key=lambda group: group[0]))
    if len(blocks) == 1:
        return _SubmodeCircuit(parent, state, nsubmode=d, joint=True)
    return _SubmodeBlocks(parent, state, blocks, initial_support)


def _tdm_submode_inputs(
    plan: '_SubmodeCircuit | _SubmodeBlocks',
) -> list[tuple[tuple[int, ...], _SubmodeCircuit, list[torch.Tensor] | BargmannState]]:
    """Prepare independent spatial inputs and the optical operations for each basis block."""
    groups = (
        zip(plan.blocks, plan.circuits, strict=True)
        if isinstance(plan, _SubmodeBlocks)
        else [(tuple(range(plan.nsubmode)), plan)]
    )
    inputs = []
    for block, view in groups:
        state = view.init_state
        if isinstance(state, BargmannState):
            state = view._prepare_photons(state, view.hardware_model._new_run(view.backend, view.wires))
        else:
            state = [state.cov, state.mean]
            if view.factorized:
                state = view._reshape_blocks(view._factor_input(state), state[0].shape[0])
        inputs.append((block, view, state))
    return inputs


def _evolve_bargmann_blocks(
    circuits: list[_SubmodeCircuit], parent: QumodeCircuit, model: HardwareModel, data: torch.Tensor | None
) -> list[BargmannState]:
    """Evolve native blocks with paired input batches and one physical hardware realization."""
    initial = [cir.init_state for cir in circuits]
    run = model._new_run('bargmann', parent.wires)
    if data is None or not parent.ndata or data.ndim == 1:
        parent.encode(data if parent.ndata else None)
        return [cir._execute(state, run=run) for cir, state in zip(circuits, initial, strict=True)]
    if data.ndim != 2 or not len(data) or any(state.polyexp.batch_size not in (1, len(data)) for state in initial):
        raise ValueError('Expected a nonempty batch of controls compatible with the spatial input batch.')
    collected = [[] for _ in circuits]
    for i, row in enumerate(data):
        parent.encode(row)
        for cir, state, outputs in zip(circuits, initial, collected, strict=True):
            sample = state if state.polyexp.batch_size == 1 else state._select_batch(i)
            outputs.append(cir._execute(sample, run=run))
    return [BargmannState._cat_batch(outputs) for outputs in collected]


class _SubmodeBlocks:
    """Small execution plan for independent groups of coupled orthogonal basis modes."""

    def __init__(
        self, parent: QumodeCircuit, state: Any, blocks: tuple[tuple[int, ...], ...], initial_support: set[int]
    ) -> None:
        """Build one execution circuit for each independent group of orthogonal basis modes."""
        self.parent, self.blocks = parent, blocks
        self.backend, self.den_mat = parent.backend, parent.den_mat
        self.nsubmode = sum(map(len, blocks))
        self.factorized = True
        self.circuits = []
        self.state: tuple[_OpticalState, ...] | None = None
        model = parent.hardware_model if parent.hardware_model is not None else HardwareModel()
        self.model = model
        source = parent.init_state if state is None else state
        if not isinstance(source, (FockState, GaussianState, BargmannState)):
            source = (
                FockState(source, parent.nmode, parent.cutoff, parent.basis, parent.den_mat)
                if parent.backend == 'fock'
                else GaussianState(source, parent.nmode, parent.cutoff)
            )
        reference = (
            source.mat_a if parent.backend == 'bargmann' else source.state if parent.backend == 'fock' else source.cov
        )
        resolved = model._bind(parent.operators)
        for block in blocks:
            view = copy(parent)
            view._modules = parent._modules.copy()
            local = copy(model)
            local._modules = model._modules.copy()
            local.bindings = nn.ModuleDict()
            for name, binding in model.bindings.items():
                if isinstance(binding.plugin, Submodes):
                    if binding.where == 'input' and not initial_support <= set(block):
                        continue
                    narrowed = copy(binding)
                    narrowed._modules = binding._modules.copy()
                    narrowed.plugin = _slice_profiles(binding.plugin, block)
                    if binding.where == 'input' and not len(narrowed.plugin.relative_r):
                        continue
                    local.bindings[name] = narrowed
                else:
                    # Identity matters: all blocks share one physical noise realization.
                    local.bindings[name] = binding
            if 0 not in block:
                empty = _slice_profiles(Submodes(relative_r=torch.ones(self.nsubmode)), ())
                empty.components = reference.real.new_zeros(0, len(block), 2)
                gates = (gate for op in parent.operators for gate in (op.gates if isinstance(op, Delay) else (op,)))
                for i, op in enumerate(gates):
                    if isinstance(op, _ACTIVE) and not any(
                        isinstance(b.plugin, Submodes) for b, _ in resolved.get(op, ())
                    ):
                        local.bindings[f'default_{i}'] = _PluginBinding(
                            empty, type(op), None, where='modes', bound_ops=frozenset([op])
                        )
            view.hardware_model = local
            view.sources = nn.ModuleDict()
            for wire, preparation in parent.sources.items():
                if isinstance(preparation, SinglePhotonSource) and set(range(preparation.components.shape[0])) <= set(
                    block
                ):
                    narrowed = copy(preparation)
                    narrowed._parameters = preparation._parameters.copy()
                    narrowed._buffers = preparation._buffers.copy()
                    narrowed._parameters.pop('components', None)
                    components = preparation.components
                    padding = self.nsubmode - components.shape[0]
                    narrowed._buffers['components'] = torch.nn.functional.pad(components, (0, 0, 0, 0, 0, padding))[
                        list(block)
                    ]
                    view.sources[wire] = narrowed
            if initial_support <= set(block):
                initial = source
            elif parent.backend == 'bargmann':
                initial = BargmannState('vac', parent.nmode, parent.cutoff, parent.den_mat).to(reference.real)
            elif parent.backend == 'fock':
                initial = FockState('vac', parent.nmode, parent.cutoff, basis=False, den_mat=parent.den_mat).to(
                    reference.real
                )
                initial.state = initial.state.expand(reference.shape[0], *initial.state.shape[1:])
            else:
                initial = GaussianState('vac', parent.nmode, parent.cutoff).to(reference)
                initial.cov = initial.cov.expand(reference.shape[0], -1, -1)
                initial.mean = initial.mean.expand(reference.shape[0], -1, -1)
            self.circuits.append(_SubmodeCircuit(view, initial, nsubmode=len(block), joint=True))

    def forward(self, data: torch.Tensor | None = None) -> tuple[_OpticalState, ...]:
        """Evolve independent blocks with one shared realization of hardware controls."""
        if self.backend == 'bargmann':
            states = _evolve_bargmann_blocks(self.circuits, self.parent, self.model, data)
            # A higher-precision gate may act on only one block. Native tensor products
            # and the spatial LO must then use that precision across the complete state.
            self.state = BargmannState._common_dtype(states)
            for cir, state in zip(self.circuits, self.state, strict=True):
                cir.__dict__['state'] = state
            return self.state
        initial = [
            cir.tensor_rep(cir.init_state.state)
            if self.backend == 'fock'
            else [cir.init_state.cov, cir.init_state.mean]
            for cir in self.circuits
        ]

        def execute(values: torch.Tensor | None, inputs: Sequence[_TensorState]) -> list[_TensorState]:
            """Run all blocks for one encoded sample with a shared hardware context."""
            self.parent.encode(values)
            run = self.model._new_run(self.backend, self.parent.wires)
            return [cir._execute(value, run=run) for cir, value in zip(self.circuits, inputs, strict=True)]

        if data is None or data.ndim == 1:
            output = execute(data, initial)
        else:
            batch = (initial[0] if self.backend == 'fock' else initial[0][0]).shape[0]
            randomness = 'same'
            if batch == 1:
                output = vmap(lambda value: execute(value, initial), randomness=randomness)(data)
            else:
                if data.shape[0] == 1:
                    data = data.expand(batch, -1)

                def one(value: torch.Tensor, inputs: Sequence[_TensorState]) -> list[_TensorState]:
                    """Restore singleton state batch axes for one mapped data and input pair."""
                    inputs = (
                        [x.unsqueeze(0) for x in inputs]
                        if self.backend == 'fock'
                        else [[x.unsqueeze(0) for x in block] for block in inputs]
                    )
                    return execute(value, inputs)

                output = vmap(one, randomness=randomness)(data, initial)
            output = (
                [x.squeeze(1) for x in output]
                if self.backend == 'fock'
                else [[x.squeeze(1) for x in block] for block in output]
            )
            self.parent.encode(data[-1])
        for cir, value in zip(self.circuits, output, strict=True):
            cir.state = value
        self.state = tuple(output)
        return self.state

    __call__ = forward

    def result(self) -> SubmodeResult:
        """Wrap the saved block states with their orthogonal-basis partition."""
        return SubmodeResult._from_blocks(self.state, self.blocks, self.parent.nmode, self.backend, self.den_mat)

    def _probability(self, wires: Sequence[int], limits: Sequence[int] | None = None) -> torch.Tensor:
        """Convolve spatial photon-count distributions across independent blocks."""
        accumulated = None
        for cir in self.circuits:
            selected = [k for w in wires for k in cir.groups[w]]
            local_limits = None if limits is None else [n for n in limits for _ in range(cir.nsubmode)]
            values = cir._probabilities(selected, local_limits)
            groups = [list(range(j * cir.nsubmode, (j + 1) * cir.nsubmode)) for j in range(len(wires))]
            values = _group_count_axes(values, groups, limits)
            accumulated = values if accumulated is None else _convolve_counts(accumulated, values, limits)
        return accumulated

    def spatial_probabilities(self, detector: str = 'pnrd') -> dict[FockState, torch.Tensor]:
        """Return PNR probabilities after summing counts over orthogonal basis modes."""
        if detector != 'pnrd':
            raise NotImplementedError('Submode readout currently supports PNR detection.')
        return group_probabilities(self._probability(self.parent.wires), [[w] for w in self.parent.wires])

    def get_spatial_prob(self, final_state: FockState | torch.Tensor | ArrayLike) -> torch.Tensor:
        """Return the probability of total photon counts at the spatial outputs."""
        counts = _spatial_counts(final_state, self.parent.nmode)
        result = self._probability(self.parent.wires, counts)
        if any(n >= size for n, size in zip(counts, result.shape[1:], strict=True)):
            return result.new_zeros(result.shape[0])
        return result[(slice(None),) + tuple(counts)]

    def measure_spatial(
        self, shots: int, with_prob: bool, wires: int | list[int] | None, detector: str, mcmc: bool
    ) -> _Counts | list[_Counts]:
        """Sample spatial photon counts without resolving orthogonal basis modes."""
        if detector != 'pnrd':
            raise NotImplementedError('Submode readout currently supports PNR detection.')
        selected = self.parent.wires if wires is None else self.parent._convert_indices(wires)
        samples = []
        for cir in self.circuits:
            measured = cir.measure_spatial(shots, False, selected, 'pnrd', mcmc)
            batches = [measured] if isinstance(measured, dict) else measured
            samples.append(
                torch.stack(
                    [
                        torch.stack([key.state for key, count in batch.items() for _ in range(count)])[
                            torch.randperm(shots)
                        ]
                        for batch in batches
                    ]
                )
            )
        output = []
        probabilities = self._probability(selected) if with_prob else None
        for i, events in enumerate(torch.stack(samples).sum(0)):
            counts = Counter(map(tuple, events.tolist()))
            output.append(
                {
                    FockState(pattern): (count, probabilities[(i,) + pattern]) if with_prob else count
                    for pattern, count in counts.items()
                }
            )
        return output[0] if len(output) == 1 else output

    def spatial_photon_number_mean_var(self, wires: int | list[int] | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return spatial photon-number mean and variance with shape ``(batch, len(wires))``."""
        selected = self.parent.wires if wires is None else self.parent._convert_indices(wires)
        if self.backend in ('gaussian', 'bargmann'):
            moments = [cir.spatial_photon_number_mean_var(selected) for cir in self.circuits]
            return tuple(sum(value[j] for value in moments) for j in range(2))
        total_mass, mean, variance = 1, 0, 0
        for cir in self.circuits:
            batch = cir.state.shape[0]
            if cir.den_mat:
                mass = cir.state.reshape(batch, cir.cutoff**cir.nmode, -1).diagonal(dim1=-2, dim2=-1).real.sum(-1)
            else:
                mass = cir.state.abs().square().flatten(1).sum(-1)
            mass = mass[:, None]
            safe = torch.where(mass > 0, mass, 1)
            first, var = cir.spatial_photon_number_mean_var(selected)
            mean = mean + first / safe
            variance = variance + (var + first.square()) / safe - (first / safe).square()
            total_mass = total_mass * mass
        return total_mass * mean, total_mass * (variance + mean.square()) - (total_mass * mean).square()
