"""Import single-mode Fock tomography at its measured reference plane."""

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from numbers import Integral, Real
from typing import Any

import torch

import deepquantum.photonic as dqp

from ..state import BargmannState
from ._state import QECBargmannState

_Event = tuple[int, ...]
_PROVENANCE = {
    'source',
    'reference_plane',
    'lattice',
    'phase',
    'offset',
    'basis',
    'cutoff',
    'mode_order',
    'events',
    'fractions',
    'validation',
    'sample_count',
    'hbar',
    'kappa',
}


@dataclass(frozen=True)
class TomographyRecord:
    """A reconstructed density kernel, optional absolute preparation probability and provenance.

    Use ``state`` for source diagnostics and ``for_qec()`` to check square-lattice compatibility.
    A missing probability precludes estimating preparation costs from this record.
    """

    state: BargmannState
    probability: float | None
    metadata: dict[str, Any]

    def for_qec(self) -> BargmannState:
        """Return the reconstructed state only for an explicitly aligned square lattice."""
        # Changing the public metadata does not physically adapt the measured kernel.
        saved = getattr(self.state, '_tomography', None)
        info = self.metadata if saved is None else saved[1]
        if not _aligned_square(info):
            raise ValueError('QEC requires an aligned square lattice. Model any adaptation and its loss explicitly.')
        return self.state


def _aligned_square(info: dict) -> bool:
    return info['lattice'] == 'square' and info['phase'] == 0 and tuple(info['offset']) == (0, 0)


def _tomography_record(value) -> TomographyRecord | None:
    """Recover the measured calibration without overwriting live GKPResource options."""
    record = value if isinstance(value, TomographyRecord) else None
    state = record.state if record is not None else value
    saved = getattr(state, '_tomography', None)
    if saved is None:
        if record is None:
            return None
        saved = record.probability, record.metadata
    probability, source = saved
    info = deepcopy({key: source[key] for key in source.keys() & _PROVENANCE})
    for key in ('hbar', 'kappa'):
        if key in info:
            info['source_' + key] = info.pop(key)
    if record is not None:
        extra = {key: value for key, value in record.metadata.items() if key not in _PROVENANCE}
        if extra:
            info['source_metadata'] = extra
    return TomographyRecord(state, probability, info)


def _restore_tomography(resource, incompatible_keys) -> None:
    """Recover provenance after a native receiver or a legacy kernel has loaded its buffers."""
    info = resource.metadata
    if info.get('basis') != 'fock' or 'validation' not in info:
        return
    for key in ('hbar', 'kappa'):
        if 'source_' + key not in info:
            # Older resource records combined source and simulation units.
            info['source_' + key] = info[key]
            info[key] = getattr(dqp, key)
    if not hasattr(resource.state, '_tomography'):
        source = deepcopy({key: info[key] for key in _PROVENANCE})
        source.update(hbar=info['source_hbar'], kappa=info['source_kappa'])
        probability = resource.probability
        resource.state._tomography = (None if probability is None else probability.item(), source)


def _calibration(metadata: Mapping[str, Any] | None) -> dict:
    """Normalize source scalars and coordinates to checkpoint-safe Python values."""
    info = dict(metadata or {})
    for key, default in (('hbar', dqp.hbar), ('kappa', dqp.kappa), ('phase', 0.0)):
        value = info.get(key, default)
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f'{key} must be a finite real number')
        if key != 'phase' and value <= 0:
            raise ValueError(f'{key} must be positive')
        info[key] = float(value)
    try:
        offset = tuple(info.get('offset', (0.0, 0.0)))
        mode_order = tuple(info.get('mode_order', (0,)))
    except TypeError as exc:
        raise ValueError('Expected sequences for offset and mode_order') from exc
    if len(offset) != 2 or any(isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) for x in offset):
        raise ValueError('offset must contain two finite real coordinates')
    if len(mode_order) != 1:
        raise ValueError('mode_order must identify exactly one source mode')
    count = info.get('sample_count')
    for key, value in (('mode_order', mode_order[0]), ('sample_count', count)):
        if key == 'sample_count' and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f'{key} requires a nonnegative integer')
    info['offset'] = tuple(map(float, offset))
    info['mode_order'] = (int(mode_order[0]),)
    info['sample_count'] = None if count is None else int(count)
    return info


def _validate_density(rho: torch.Tensor, atol: float | None) -> tuple[torch.Tensor, dict]:
    """Check each conditional matrix before mixing, and record roundoff corrections."""
    if rho.ndim != 2 or not rho.numel() or rho.shape[0] != rho.shape[1]:
        raise ValueError('Expected one square, non-empty Fock density matrix per event')
    if rho.dtype not in (torch.float32, torch.float64, torch.complex64, torch.complex128):
        raise ValueError('Expected single or double precision Fock coefficients')
    if not torch.isfinite(rho).all():
        raise ValueError('Density matrix entries must be finite')
    if atol is None:
        atol = max(1e-10, 100 * torch.finfo(rho.real.dtype).eps)
    if not 0 <= atol < 1:
        raise ValueError('atol must be in [0, 1)')
    trace_error = (rho.trace() - 1).abs().item()
    hermitian_error = (rho - rho.mH).abs().max().item()
    if trace_error > atol or hermitian_error > atol:
        raise ValueError('Density matrix must be Hermitian with unit trace')
    matrix = (rho + rho.mH) / 2
    values, vectors = torch.linalg.eigh(matrix)
    minimum = values[0].item()
    if minimum < -atol:
        raise ValueError(f'Density matrix must be positive semidefinite, minimum eigenvalue {minimum}')
    if minimum < 0:
        matrix = (vectors * values.clamp_min(0)) @ vectors.mH
    matrix = matrix / matrix.trace().real
    return matrix, {
        'sha256': sha256(rho.detach().resolve_conj().resolve_neg().cpu().numpy().tobytes()).hexdigest(),
        'trace_error': trace_error,
        'hermitian_error': hermitian_error,
        'min_eigenvalue': minimum,
        'max_correction': (matrix - rho).abs().max().item(),
        'atol': float(atol),
    }


def import_tomography(
    density: torch.Tensor | Mapping[_Event, torch.Tensor],
    *,
    source: str,
    reference_plane: str,
    lattice: str,
    events: Sequence[_Event] = (),
    probabilities: Mapping[_Event, float] | None = None,
    weights: Mapping[_Event, float] | None = None,
    metadata: Mapping[str, Any] | None = None,
    atol: float | None = None,
) -> TomographyRecord:
    """Import a conditional Fock density matrix or a weighted mixture of heralding events.

    This function applies no optical transformation or loss correction. Include only downstream
    losses in subsequent simulations. All events must share a cutoff, grid and reference plane.

    Args:
        density: A matrix in ket, bra order or a mapping from detector records to matrices.
        source: Dataset or experiment identifier. Each input matrix is also hashed.
        reference_plane: Optical location represented by the reconstruction, including prior losses.
        lattice: Use ``'square'`` only for a calibrated square grid. Other grids allow diagnostics.
        events: Selected photon-count tuples. Required for mappings. The empty tuple denotes
            an unlabelled input when a single density matrix is supplied.
        probabilities: Absolute probabilities for the selected disjoint events, when known.
        weights: Relative mixture weights if the absolute preparation rate is unknown.
        metadata: Source hbar and kappa (positive), phase in radians and (q, p) offset
            (default zero), single source mode index in mode_order and optional sample_count.
            GKPResource records the units as source_hbar and source_kappa. Other annotations
            such as the dataset version are available under source_metadata when passing
            the full record. The bare state retains only the validated preparation fields.
        atol: Absolute tolerance for trace, Hermiticity and positivity. Accepted matrices are
            symmetrized, projected onto the positive cone and normalized.

    Returns:
        A record with the conditional state and per-event validation errors.

    Example:
        >>> import torch
        >>> rho = torch.diag(torch.tensor([0.8, 0.2]))
        >>> record = import_tomography(
        ...     {(3, 3, 3): rho}, source='synthetic', reference_plane='detector',
        ...     lattice='rectangular', events=[(3, 3, 3)]
        ... )
        >>> record.state.to_fock().shape
        torch.Size([1, 2, 2])
    """
    if any(not isinstance(key, str) or not key.strip() for key in (source, reference_plane, lattice)):
        raise ValueError('Specify source, reference_plane and lattice')
    info = _calibration(metadata)
    events = tuple(events)
    if any(not isinstance(e, tuple) or any(not isinstance(n, Integral) or n < 0 for n in e) for e in events):
        raise ValueError('Each detector event must be a tuple of nonnegative counts')
    # NumPy integer scalars are valid counts but cannot be loaded with weights_only=True.
    events = tuple(tuple(int(n) for n in e) for e in events)
    if len({len(e) for e in events}) > 1:
        raise ValueError('Selected events must refer to the same detector list')
    if not isinstance(density, Mapping):
        if len(events) > 1:
            raise ValueError('A single density matrix can identify at most one event')
        events = events or ((),)
        density = {events[0]: density}
    if not events or len(set(events)) != len(events):
        raise ValueError('Select one or more distinct events')
    if weights is not None and probabilities is not None:
        raise ValueError('Specify either probabilities or weights')
    rates = probabilities if probabilities is not None else weights
    if len(events) > 1 and rates is None:
        raise ValueError('Mixing events requires probabilities or weights')
    if any(e not in density or (rates is not None and e not in rates) for e in events):
        raise ValueError('Missing density matrix or weight for a selected event')
    values = [float(rates[e]) for e in events] if rates is not None else [1.0]
    total = sum(values)
    if not math.isfinite(total) or min(values) <= 0 or (probabilities is not None and total > 1):
        raise ValueError('Weights must be finite and positive and probabilities must sum to at most one')
    fractions = [v / total for v in values]
    matrices, checks = zip(*(_validate_density(torch.as_tensor(density[e]), atol) for e in events), strict=True)
    if any(m.shape != matrices[0].shape or m.device != matrices[0].device for m in matrices):
        raise ValueError('Selected matrices must share a cutoff and device')
    rho = sum(w * m for w, m in zip(fractions, matrices, strict=True))
    state = QECBargmannState(rho, nmode=1, cutoff=rho.shape[0], den_mat=True)
    if info.get('basis', 'fock') != 'fock' or info.get('cutoff', state.cutoff) != state.cutoff:
        raise ValueError('Metadata must agree with the Fock basis and matrix cutoff')
    info.update(
        source=str(source),
        reference_plane=str(reference_plane),
        lattice=str(lattice),
        basis='fock',
        cutoff=state.cutoff,
        events=events,
        fractions=tuple(fractions),
        validation=checks,
    )
    probability = total if probabilities is not None else None
    # Keep a small independent snapshot, never a reference cycle back to the state.
    state._tomography = probability, deepcopy({key: info[key] for key in _PROVENANCE})
    return TomographyRecord(state, probability, info)
