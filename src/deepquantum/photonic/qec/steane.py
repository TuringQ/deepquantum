"""Single-shot Steane correction of one square GKP oscillator."""

import math

import torch
from torch import nn
from torch.utils.weak import WeakTensorKeyDictionary

import deepquantum.photonic as dqp

from ..circuit import QumodeCircuit
from ..state import BosonicState
from .gkp import DecodeResult, _check_calibration, gkp_decode


class SteaneGKP(nn.Module):
    r"""Correct both quadratures of a data mode using two supplied ancillas.

    Prepare the joint Bosonic state and any input loss in the caller's circuit.
    The q step uses a SUM of gain +1 from data to the plus ancilla. The p step
    uses a SUM of gain -1 from the zero ancilla to data. Each measurement is
    conditioned and corrected before the next step. Wires refer to the original
    joint state, starting at zero. Save the constructor settings separately
    when using ``state_dict()``. Gradients through the conditional state hold
    the sampled readings fixed and do not include the sampling distribution.

    Args:
        data_wire: Data mode receiving the two ideal displacements.
        q_ancilla_wire: Logical plus ancilla for the q measurement.
        p_ancilla_wire: Logical zero ancilla for the p measurement.
        spacing: Logical grid spacing in the circuit's quadrature units.
            Defaults to :math:`\sqrt{\pi\hbar/2}/\kappa` at the time of correction.
        gain: Dimensionless feedback gain for both quadratures.
    """

    def __init__(
        self,
        data_wire: int,
        q_ancilla_wire: int,
        p_ancilla_wire: int,
        *,
        spacing: float | None = None,
        gain: float = 1.0,
    ) -> None:
        super().__init__()
        wires = (data_wire, q_ancilla_wire, p_ancilla_wire)
        if any(not isinstance(w, int) or isinstance(w, bool) or w < 0 for w in wires) or len(set(wires)) != 3:
            raise ValueError('Steane wires must be three distinct nonnegative integers')
        self.data_wire = data_wire
        self.q_ancilla_wire = q_ancilla_wire
        self.p_ancilla_wire = p_ancilla_wire
        self._spacing = spacing
        _check_calibration(self.spacing, gain)
        self.gain = gain
        # A native state has no preparation units. Guard reuse of the same covariance
        # without retaining tensors or writing metadata to the caller's circuit.
        self._covariance_units = WeakTensorKeyDictionary()

    @property
    def spacing(self) -> float:
        """Return the explicit grid spacing or the current photonic default."""
        if any(not math.isfinite(x) or x <= 0 for x in (dqp.hbar, dqp.kappa)):
            raise ValueError('Photonic hbar and kappa must be finite and positive')
        if self._spacing is not None:
            return self._spacing
        return math.sqrt(math.pi) * (math.sqrt(dqp.hbar / 2) / dqp.kappa)

    def __getstate__(self) -> dict:
        # Live tensor identities are local to this process.
        state = super().__getstate__()
        state.pop('_covariance_units', None)
        return state

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        self._covariance_units = WeakTensorKeyDictionary()

    def forward(self, state: BosonicState | list[torch.Tensor]) -> tuple[BosonicState, DecodeResult]:
        """Sample and correct one round on a single joint state.

        Args:
            state: A ``BosonicState`` or the ``[cov, mean, weight]`` output of a
                Bosonic circuit, in ``xxpp`` order with batch size one. Keep the
                photonic units fixed from preparation through optical readout.
                To retain a custom cutoff, supply a ``BosonicState`` with that cutoff.
                A list of tensors uses the native default. Mixed single and double
                precision inputs are promoted locally to double precision.

        Returns:
            The remaining joint ``BosonicState`` in native units and original relative
            wire order. The record contains ``(q, p)`` samples, syndrome and displacement
            of shape ``(2,)`` in the same units. Both displacements have already been applied.
        """
        units = (dqp.hbar, dqp.kappa)
        spacing = self.spacing
        if isinstance(state, BosonicState):
            input_cov = state.cov
        elif isinstance(state, list) and len(state) == 3 and all(isinstance(t, torch.Tensor) for t in state):
            # Wrapping a 2D or 3D covariance creates a fresh view on each call.
            input_cov = state[0]
            state = BosonicState(state)
        else:
            raise TypeError('Expected a BosonicState or [cov, mean, weight]')
        previous = self._covariance_units.get(input_cov, units)
        if not all(math.isclose(a, b, rel_tol=1e-14) for a, b in zip(previous, units, strict=True)):
            raise ValueError('Photonic units changed. Restore hbar and kappa before reusing this state')
        n = state.nmode
        data, aq, ap = self.data_wire, self.q_ancilla_wire, self.p_ancilla_wire
        if max(data, aq, ap) >= n:
            raise ValueError('Steane wire outside the input state')
        if any(t.shape[0] != 1 for t in (state.cov, state.mean, state.weight)):
            raise ValueError('SteaneGKP expects a single joint state (batch size one)')
        # Homodyne solves with the covariance and the imaginary part of the mean.
        # Match their precision locally, including the weights and gate parameters.
        dtype = torch.promote_types(state.cov.dtype, torch.promote_types(state.mean.dtype, state.weight.dtype))
        complex_dtype = torch.promote_types(dtype, torch.complex64)
        mean = state.mean.to(complex_dtype)
        cov = state.cov.to(mean.real.dtype)
        joint = [cov, mean, state.weight.to(complex_dtype)]
        records = []
        # Registered homodynes condition the state. Separate circuits keep
        # the q correction before the second SUM and isolate repeated calls.
        for wires, strength, ancilla, angle, index in (
            ([data, aq], 1.0, aq, 0.0, data),
            ([ap, data], -1.0, ap, math.pi / 2, n + data),
        ):
            cir = QumodeCircuit(n, 'vac', backend='bosonic')
            cir.cx(wires, inputs=cov.new_tensor(strength))
            cir.homodyne(ancilla, phi=cov.new_tensor(angle))
            cir(state=joint)
            sample = cir.measure_homodyne(shots=1)
            record = gkp_decode(sample, spacing, self.gain)
            records.append(record)
            cov, mean, weight = cir.state_measured
            # An ideal displacement translates every Gaussian term equally.
            shift = mean.new_zeros(2 * n, 1)
            shift[index, 0] = record.displacement
            joint = [cov, mean + shift, weight]

        # Conditional homodyne resets the measured wires to vacuum. Remove
        # only those wires, retaining correlations with all spectator modes.
        keep = [w for w in range(n) if w not in (aq, ap)]
        idx = keep + [n + w for w in keep]
        cov, mean, weight = joint
        # Homodyne expands a shared covariance across terms. Its conditional
        # update is independent of each term's mean and weight.
        if state.cov.shape[1] == 1:
            cov = cov[:, :1]
        output = BosonicState([cov[..., idx, :][..., idx], mean[..., idx, :], weight], cutoff=state.cutoff)
        self._covariance_units[input_cov] = self._covariance_units[output.cov] = units
        q, p = records
        result = DecodeResult(
            torch.stack([q.samples, p.samples]),
            torch.stack([q.syndrome, p.syndrome]),
            torch.stack([q.displacement, p.displacement]),
            spacing,
            self.gain,
            feedback_applied=True,
        )
        return output, result
