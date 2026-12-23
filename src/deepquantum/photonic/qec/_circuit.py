"""Carry a native circuit's optical state into QEC readouts or another circuit."""

from ..circuit import QumodeCircuit
from ..state import BargmannState, BosonicState
from ._calibration import check_units, readout_for, remember_readout
from ._state import QECBargmannState, QECBosonicState, _collect_loss_fields, _min_memory
from .bridge import _copy_calibration
from .resource import GKPResource


def circuit_output(
    circuit: QumodeCircuit,
    *,
    source: GKPResource | BargmannState | BosonicState | None = None,
    input_state: BargmannState | BosonicState | None = None,
) -> QECBargmannState | QECBosonicState:
    """Wrap the last Bosonic or Bargmann circuit output for further QEC operations.

    Call this after each forward pass and before reusing the circuit. The new
    wrapper shares the output tensors and their autograd graph. It keeps the
    source frequencies as reference observables, even after an optical gate.
    Pass explicit frequencies to ``gkp_quality`` to change the measurement basis.

    Args:
        circuit: A circuit just run in state mode (without probability or submode output).
        source: Optional override for the readout frequencies and cutoff. QEC resources
            carry their calibration through native circuits. For unlabelled tensors, use
            this argument to identify the grid explicitly.
        input_state: Actual native ``state=`` override when it carries information that the
            circuit does not return. Its unit and memory guards also apply with ``source``.

    Returns:
        A QEC state accepted by native circuits and QEC readouts.
    """
    raw = circuit.state
    if isinstance(source, GKPResource):
        source = source.for_circuit()
    if source is not None and not isinstance(source, (BargmannState, BosonicState)):
        raise TypeError('source must be a finite GKP resource or a Bosonic or Bargmann state')
    if circuit.backend == 'bosonic' and isinstance(raw, list) and len(raw) == 3:
        if input_state is not None and not isinstance(input_state, BosonicState):
            raise TypeError('input_state must be a BosonicState for a Bosonic circuit')
        if input_state is not None and raw[2] is not input_state.weight:
            raise ValueError('input_state must be the actual state used in this forward pass')
        actual = circuit.init_state if raw[2] is getattr(circuit.init_state, 'weight', None) else readout_for(raw[2])
        reference = source or input_state or actual
        # The public return value has per-tensor readout gradients. Use the
        # original graph so the final observable receives the curvature once.
        hbar, kappa = circuit._state_units
        for item in (actual, input_state, source):
            check_units(item, 2 * kappa**2 / hbar)
        result = QECBosonicState(raw, cutoff=getattr(reference, 'cutoff', circuit.cutoff))
    elif isinstance(raw, BargmannState):
        if input_state is not None and not isinstance(input_state, BargmannState):
            raise TypeError('input_state must be a BargmannState for a Bargmann circuit')
        actual = raw
        reference = source or input_state or raw
        # Optical evolution can invalidate the prepared grid and Bell kernels.
        # Share only the evolved polynomial, even for an identity operation.
        result = QECBargmannState(raw.polyexp, den_mat=raw.den_mat, cutoff=raw.cutoff)
    else:
        raise ValueError('Run a Bosonic or Bargmann circuit in state mode before calling circuit_output')
    _copy_calibration(reference, result)
    # An explicit readout reference cannot relax the input or evolved state's safeguards.
    guards = (actual, input_state, source)
    result._max_memory = _min_memory(*(getattr(item, '_max_memory', None) for item in guards))
    result._gkp_finite = any(getattr(item, '_gkp_finite', False) for item in guards)
    if fields := _collect_loss_fields((*guards, circuit)):
        result._loss_fields = fields
    if isinstance(result, QECBosonicState):
        remember_readout(result)
    return result
