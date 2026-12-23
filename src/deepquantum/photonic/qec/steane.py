"""Single-shot Steane correction of one square GKP oscillator."""

import math

import torch
from torch import nn

import deepquantum.photonic as dqp

from ..circuit import QumodeCircuit
from ..state import BosonicState
from ._calibration import check_joint_input, remember_readout
from ._state import QECBosonicState
from .gkp import GKPRecord, _check_calibration, _quadrature_unit, gkp_decode


class SteaneGKP(nn.Module):
    r"""Correct both quadratures of a data mode using two supplied ancillas.

    Prepare the joint Bosonic state and any input loss in the caller's circuit.
    The q step uses a SUM of gain +1 from data to the plus ancilla. The p step
    uses a SUM of gain -1 from the zero ancilla to data. Each measurement is
    conditioned and corrected before the next step. Wires refer to the original
    joint state, starting at zero.

    Args:
        data_wire: Data mode receiving the two ideal displacements.
        q_ancilla_wire: Logical plus ancilla for the q measurement.
        p_ancilla_wire: Logical zero ancilla for the p measurement.
        spacing: Logical grid spacing in QEC units (vacuum variance 1/2).
            Defaults to :math:`\sqrt{\pi}`, independent of the photonic backend units.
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
        spacing = math.sqrt(math.pi) if spacing is None else spacing
        _check_calibration(spacing, gain)
        self.data_wire = data_wire
        self.q_ancilla_wire = q_ancilla_wire
        self.p_ancilla_wire = p_ancilla_wire
        self.spacing = spacing
        self.gain = gain

    def forward(self, state: BosonicState | list[torch.Tensor]) -> tuple[BosonicState, GKPRecord]:
        """Sample and correct one round on a single joint state.

        Args:
            state: A ``BosonicState`` or the ``[cov, mean, weight]`` output of a
                Bosonic circuit, in ``xxpp`` order with batch size one. Keep the
                photonic units fixed from preparation through optical readout.

        Returns:
            The remaining joint ``BosonicState`` in native units and original relative
            wire order. The record contains ``(q, p)`` samples, syndrome and displacement
            of shape ``(2,)`` in QEC units, plus the original readings and source units.
        """
        hbar, kappa = dqp.hbar, dqp.kappa
        _quadrature_unit(hbar, kappa)
        state = check_joint_input(state)
        n = state.nmode
        data, aq, ap = self.data_wire, self.q_ancilla_wire, self.p_ancilla_wire
        if max(data, aq, ap) >= n:
            raise ValueError('Steane wire outside the input state')
        if any(t.shape[0] != 1 for t in (state.cov, state.mean, state.weight)):
            raise ValueError('SteaneGKP expects a single joint state (batch size one)')
        joint = [state.cov, state.mean, state.weight]
        records = []
        # Registered homodynes condition the state. Separate circuits keep
        # the q correction before the second SUM and isolate repeated calls.
        for wires, strength, ancilla, angle, index in (
            ([data, aq], 1.0, aq, 0.0, data),
            ([ap, data], -1.0, ap, math.pi / 2, n + data),
        ):
            cir = QumodeCircuit(n, 'vac', backend='bosonic')
            cir.cx(wires, inputs=state.cov.new_tensor(strength))
            cir.homodyne(ancilla, phi=state.cov.new_tensor(angle))
            cir(state=joint)
            sample = cir.measure_homodyne(shots=1)
            record = gkp_decode(sample, self.spacing, self.gain, source_hbar=hbar, source_kappa=kappa)
            records.append(record)
            cov, mean, weight = cir.state_measured
            # An ideal displacement translates every Gaussian term equally.
            shift = mean.new_zeros(2 * n, 1)
            shift[index, 0] = record.native_displacement
            joint = [cov, mean + shift, weight]

        # Conditional homodyne resets the measured wires to vacuum. Remove
        # only those wires, retaining correlations with all spectator modes.
        keep = [w for w in range(n) if w not in (aq, ap)]
        idx = keep + [n + w for w in keep]
        cov, mean, weight = joint
        output = QECBosonicState([cov[..., idx, :][..., idx], mean[..., idx, :], weight], cutoff=state.cutoff)
        output._max_memory = getattr(state, '_max_memory', None)
        output._gkp_finite = getattr(state, '_gkp_finite', False)
        remember_readout(output)
        q, p = records
        result = GKPRecord(
            torch.stack([q.samples, p.samples]),
            torch.stack([q.syndrome, p.syndrome]),
            torch.stack([q.displacement, p.displacement]),
            self.spacing,
            self.gain,
            raw_samples=torch.stack([q.raw_samples, p.raw_samples]),
            source_hbar=hbar,
            source_kappa=kappa,
        )
        return output, result
