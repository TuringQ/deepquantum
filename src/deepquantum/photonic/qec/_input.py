"""Joint input handling shared by single-round GKP protocols."""

import math
from itertools import chain

import torch
from torch.utils.weak import WeakTensorKeyDictionary

import deepquantum.photonic as dqp

from .._bosonic import _check_grid_source, _check_product, _uses_tf32
from ..channel import _CalibratedLossChannel
from ..circuit import QumodeCircuit
from ..state import BosonicState, GKPStateBosonic, QunaughtStateBosonic

_MAX_AMP_CUTOFF = 1e-5
_JointInput = QumodeCircuit | BosonicState | list[torch.Tensor]


def _prepare_double(circuit: QumodeCircuit) -> list[torch.Tensor]:
    """Evaluate the preparation in FP64 without changing global TF32 settings."""
    overrides, promoted = {}, {}
    seen = set()
    for path, module in circuit.named_modules():
        # add(..., wires=...) shallow-copies gates. Swapping a shared registry
        # twice would restore the temporary tensor instead of the original one.
        for fields in (module._parameters, module._buffers):
            if id(fields) in seen:
                continue
            seen.add(id(fields))
            for name, t in fields.items():
                if t is not None and t.dtype in (torch.float32, torch.complex64):
                    if t not in promoted:
                        promoted[t] = t.cdouble() if t.is_complex() else t.double()
                    if name == 'loss_theta' and isinstance(module, _CalibratedLossChannel):
                        module._restore_full_loss(promoted[t], t == torch.pi)
                    overrides[f'{path}.{name}' if path else name] = promoted[t]
    return torch.func.functional_call(circuit, overrides, (), tie_weights=False)


def _joint_input(
    state: _JointInput,
    last_wire: int,
    max_bytes: int | None,
    units_seen: WeakTensorKeyDictionary,
    *,
    sampling: bool = True,
    protect_tf32: bool = False,
) -> tuple[BosonicState, torch.Tensor, torch.dtype, torch.dtype]:
    """Return the prepared state, original covariance, working dtype and supplied covariance precision."""
    if isinstance(state, QumodeCircuit):
        if state.backend != 'bosonic' or state._with_delay or state._uses_submodes:
            raise NotImplementedError('Single-round GKP correction requires a spatial Bosonic circuit without delays')
        if last_wire >= state.nmode:
            raise ValueError('GKP wire outside the input circuit')
        input_cov = state.init_state.cov
    elif isinstance(state, BosonicState):
        input_cov = state.cov
    elif isinstance(state, list) and len(state) == 3 and all(isinstance(x, torch.Tensor) for x in state):
        input_cov, mean, weight = state
        if input_cov.ndim not in (2, 3, 4) or weight.ndim not in (1, 2):
            raise ValueError('Invalid Bosonic covariance or weight rank')
        dim = input_cov.shape[-1]
        valid_cov = input_cov.shape[-2] == dim and dim > 0 and dim % 2 == 0
        valid_m = (mean.ndim in (2, 3, 4) and mean.shape[-2:] == (dim, 1)) or (
            mean.ndim in (2, 3) and mean.shape[-2:] == (weight.shape[-1], dim)
        )
        if not (valid_cov and weight.shape[-1] > 0 and valid_m):
            raise ValueError('Invalid Bosonic [cov, mean, weight] shape')
        try:
            state = BosonicState(state)
        except (AssertionError, RuntimeError) as exc:
            raise ValueError('Invalid Bosonic input shape') from exc
    else:
        raise TypeError('Expected a Bosonic circuit, BosonicState or [cov, mean, weight]')
    units = (dqp.hbar, dqp.kappa)
    previous = units_seen.get(input_cov, units)
    if not all(math.isclose(a, b, rel_tol=1e-14) for a, b in zip(previous, units, strict=True)):
        raise ValueError('Photonic units changed. Restore hbar and kappa before reusing this state')
    promoted_fp32 = False
    if isinstance(state, QumodeCircuit):
        sources = [s for s in state.sources.values() if isinstance(s, BosonicState)]
        for source in sources:
            if isinstance(source, (GKPStateBosonic, QunaughtStateBosonic)):
                _check_grid_source(source, _MAX_AMP_CUTOFF)
        device = input_cov.device
        tf32 = protect_tf32 and _uses_tf32(device)
        controls = chain(state.operators.parameters(), state.operators.buffers())
        double_gate = (tf32 or max_bytes is not None) and any(
            x.dtype in (torch.double, torch.cdouble) for x in controls
        )
        inputs = [state.init_state, *sources]
        _check_product(inputs, max_bytes, sampling=sampling, promote=tf32 or double_gate)
        # Preserve known FP32 precision only when QEC itself promotes the entire preparation.
        promoted_fp32 = tf32 and not double_gate and all(s.cov.dtype == torch.float32 for s in inputs)
        # Always run the declared preparation. Correction gates only ever run on separate circuits.
        with torch.autocast(device.type, enabled=False):
            prepared = _prepare_double(state) if tf32 else state()
            state = BosonicState(prepared, cutoff=state.cutoff)
    if last_wire >= state.nmode:
        raise ValueError('GKP wire outside the input state')
    dtype = _check_product([state], max_bytes, sampling=sampling, promote=protect_tf32 and _uses_tf32(state.cov.device))
    return state, input_cov, dtype, torch.float32 if promoted_fp32 else state.cov.dtype
