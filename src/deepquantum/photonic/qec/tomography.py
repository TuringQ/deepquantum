"""Import single-mode Fock tomography at its measured reference plane."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from numbers import Integral
from typing import Any

import torch

import deepquantum.photonic as dqp

from ..state import BargmannState
from ._state import QECBargmannState

_Event = tuple[int, ...]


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
        info = self.metadata
        if info['lattice'] != 'square' or info['phase'] != 0 or tuple(info['offset']) != (0, 0):
            raise ValueError('QEC requires an aligned square lattice. Model any adaptation and its loss explicitly.')
        return self.state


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
        'atol': atol,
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
        metadata: Additional provenance such as version, sample counts, detector order, source
            units, phase in radians and the (q, p) offset. Phase and offset default to zero.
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
    if not source or not reference_plane or not lattice:
        raise ValueError('Specify source, reference_plane and lattice')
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
    info = {'phase': 0.0, 'offset': (0.0, 0.0), 'hbar': dqp.hbar, 'kappa': dqp.kappa, 'sample_count': None}
    info.update(metadata or {})
    if isinstance(info['sample_count'], Integral):
        info['sample_count'] = int(info['sample_count'])
    if info.get('basis', 'fock') != 'fock' or info.get('cutoff', state.cutoff) != state.cutoff:
        raise ValueError('Metadata must agree with the Fock basis and matrix cutoff')
    info.setdefault('mode_order', (0,))
    info.update(
        source=source,
        reference_plane=reference_plane,
        lattice=lattice,
        basis='fock',
        cutoff=state.cutoff,
        events=events,
        fractions=tuple(fractions),
        validation=checks,
    )
    return TomographyRecord(state, total if probabilities is not None else None, info)
