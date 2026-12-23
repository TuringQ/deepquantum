"""QEC-owned quadrature units and optical readout references."""

import math
import weakref
from dataclasses import dataclass

import torch
from torch.utils.weak import WeakTensorKeyDictionary

import deepquantum.photonic as dqp

from ..state import BosonicState


def unit_scale() -> float:
    """Return the factor taking the current covariance to vacuum variance 1/2."""
    return 2 * dqp.kappa**2 / dqp.hbar


@dataclass(frozen=True)
class _Readout:
    """Only scalar calibration survives a circuit, never a state or its computation graph."""

    cutoff: int
    _gkp_scale: float
    _gkp_frequencies: tuple[float, float] | None
    _gkp_finite: bool
    _max_memory: int | None
    _owner: weakref.ReferenceType | None = None

    @property
    def _loss_fields(self) -> tuple:
        """Forward autograd information without keeping the preparation graph alive."""
        state = self._owner() if self._owner is not None else None
        return getattr(state, '_loss_fields', ())


# A native Bosonic optical circuit forwards the input weight tensor unchanged.
# Weak tensor identity avoids both value-based grid guesses and owning the buffers.
_references = WeakTensorKeyDictionary()
_covariance_units = WeakTensorKeyDictionary()


def remember_readout(state: BosonicState) -> None:
    """Associate a finished QEC state's weight buffer with its reference observables."""
    _references[state.weight] = _Readout(
        state.cutoff,
        state._gkp_scale,
        getattr(state, '_gkp_frequencies', None),
        state._gkp_finite,
        state._max_memory,
        weakref.ref(state),
    )


def readout_for(weight: torch.Tensor) -> _Readout | None:
    """Look up the exact input buffer, without inspecting its numerical contents."""
    return _references.get(weight)


def check_units(state, expected: float | None = None) -> None:
    """Check the preparation, optional circuit and current quadrature scales."""
    scale = unit_scale()
    prepared = getattr(state, '_gkp_scale', None)
    if prepared is None and isinstance(state, BosonicState):
        reference = readout_for(state.weight)
        prepared = reference._gkp_scale if reference else _covariance_units.get(state.cov)
    if any(s is not None and not math.isclose(s, scale) for s in (prepared, expected)):
        raise ValueError('Photonic units changed. Restore hbar and kappa before mixing different quadrature units')


def check_joint_input(state: BosonicState | list[torch.Tensor]) -> BosonicState:
    """Validate a joint state and remember the units of previously unlabelled tensors."""
    if isinstance(state, list) and len(state) == 3 and all(isinstance(t, torch.Tensor) for t in state):
        reference = readout_for(state[2])
        joint = BosonicState(state, cutoff=reference.cutoff if reference else None)
        check_units(joint, reference._gkp_scale if reference else None)
        if reference is None:
            _references[state[2]] = _Readout(joint.cutoff, unit_scale(), None, False, None)
    elif isinstance(state, BosonicState):
        joint = state
        check_units(joint)
    else:
        raise TypeError('Expected a BosonicState or [cov, mean, weight]')
    _covariance_units[joint.cov] = unit_scale()
    return joint
