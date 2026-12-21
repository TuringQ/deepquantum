"""Carry a native circuit's optical state into QEC readouts or another circuit."""

from ..circuit import QumodeCircuit
from ..state import BargmannState, BosonicState
from ._state import QECBargmannState, QECBosonicState, _collect_loss_fields, _min_memory
from .bridge import _check_units, _copy_calibration
from .resource import GKPResource


def circuit_output(
    circuit: QumodeCircuit, *, source: GKPResource | BargmannState | BosonicState | None = None
) -> QECBargmannState | QECBosonicState:
    """Wrap the last Bosonic or Bargmann circuit output for further QEC operations.

    Call this after each forward pass and before reusing the circuit. The new
    wrapper shares the output tensors and their autograd graph. It keeps the
    source frequencies as reference observables, even after an optical gate.
    Pass explicit frequencies to ``gkp_quality`` to change the measurement basis.

    Args:
        circuit: A circuit just run in state mode (without probability or submode output).
        source: The input state or resource for this run. Defaults to ``circuit.init_state``.
            For a forward call with a ``state=`` override, supply that input here.

    Returns:
        A QEC state accepted by native circuits and QEC readouts.
    """
    raw = circuit.state
    reference = circuit.init_state if source is None else source
    if isinstance(reference, GKPResource):
        reference = reference.for_circuit()
    if source is not None and not isinstance(reference, (BargmannState, BosonicState)):
        raise TypeError('source must be a finite GKP resource or a Bosonic or Bargmann state')
    if circuit.backend == 'bosonic' and isinstance(raw, list) and len(raw) == 3:
        # The public return value has per-tensor readout gradients. Use the
        # original graph so the final observable receives the curvature once.
        hbar, kappa = circuit._state_units
        _check_units(reference, 2 * kappa**2 / hbar)
        result = QECBosonicState(raw, cutoff=reference.cutoff)
    elif isinstance(raw, BargmannState):
        # Optical evolution can invalidate the prepared grid and Bell kernels.
        # Share only the evolved polynomial, even for an identity operation.
        result = QECBargmannState(raw.polyexp, den_mat=raw.den_mat, cutoff=raw.cutoff)
    else:
        raise ValueError('Run a Bosonic or Bargmann circuit in state mode before calling circuit_output')
    _copy_calibration(reference, result)
    # A kernel promoted for a lossy circuit may carry a stricter budget than its source.
    result._max_memory = _min_memory(result._max_memory, getattr(raw, '_max_memory', None))
    result._gkp_finite = result._gkp_finite or getattr(raw, '_gkp_finite', False)
    if fields := _collect_loss_fields((reference, circuit, raw)):
        result._loss_fields = fields
    return result
