"""Native Bargmann preparation and homodyne conditioning shared by the GKP protocols."""

import torch

from ..circuit import QumodeCircuit
from ..state import BargmannState
from .bosonic import _JointInput


def _bargmann_input(state: _JointInput | BargmannState, last_wire: int) -> BargmannState | None:
    """Materialize a spatial preparation once, leaving Bosonic inputs to their native checks."""
    if isinstance(state, QumodeCircuit) and state.backend == 'bargmann':
        if state._with_delay or state._uses_submodes:
            raise NotImplementedError('GKP correction requires a spatial circuit without delays or submodes')
        if last_wire >= state.nmode:
            raise ValueError('GKP wire outside the input circuit')
        state = state()
    if not isinstance(state, BargmannState):
        return None
    if last_wire >= state.nmode:
        raise ValueError('GKP wire outside the input state')
    if state.polyexp.batch_size != 1:
        raise ValueError('Expected a single Bargmann state (batch size one)')
    return state


def _measure(
    cir: QumodeCircuit, wires: list[int], samples: torch.Tensor | None, phi: float = 0.0
) -> tuple[BargmannState, torch.Tensor]:
    """Condition sampled and replayed records identically, retaining the unmeasured ports in order."""
    state = cir()
    samples = cir.measure_homodyne(shots=1, wires=wires, phi=phi) if samples is None else samples.to(state.mat_a.real)
    out, _ = cir.post_select_homodyne(wires, samples, phi=phi)
    return out, samples
