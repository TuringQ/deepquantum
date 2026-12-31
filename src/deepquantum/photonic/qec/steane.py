"""Single-shot Steane correction of one square GKP oscillator."""

import math
from dataclasses import replace

import torch
from torch import nn
from torch.utils.weak import WeakTensorKeyDictionary

import deepquantum.photonic as dqp

from ..circuit import QumodeCircuit
from ..measurement import Generaldyne
from ..qmath import align_shape
from ..state import BargmannState, BosonicState
from ..utils import _validate_budget
from .bargmann import _bargmann_input, _measure
from .bosonic import _JointInput, _check_density, _check_wires, _joint_input, _prepare_terms
from .gkp import DecodeResult, _Decoder, _Samples, _check_calibration, _check_decoder, _readings, gkp_decode


class SteaneGKP(nn.Module):
    r"""Correct both quadratures of a data mode using two supplied ancillas.

    Prepare the joint Bosonic or Bargmann state and any input loss in the caller's circuit.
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
        decoder: ``'nearest'`` or a GaussianShiftDecoder in the units of the readings.
        max_bytes: Optional bound on one expanded Bosonic input triple before preparation
            and measurement. Excludes temporaries and autograd storage.
    """

    def __init__(
        self,
        data_wire: int,
        q_ancilla_wire: int,
        p_ancilla_wire: int,
        *,
        spacing: float | None = None,
        gain: float = 1.0,
        max_bytes: int | None = None,
        decoder: _Decoder = 'nearest',
    ) -> None:
        super().__init__()
        self.data_wire, self.q_ancilla_wire, self.p_ancilla_wire = _check_wires(
            data_wire, q_ancilla_wire, p_ancilla_wire
        )
        self._spacing = spacing
        _check_calibration(self.spacing, gain)
        self.gain = gain
        _check_decoder(decoder)
        self.decoder = decoder
        _validate_budget(max_bytes)
        self.max_bytes = max_bytes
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
        self.max_bytes = getattr(self, 'max_bytes', None)
        self.decoder = getattr(self, 'decoder', 'nearest')

    def decode(self, samples: _Samples) -> DecodeResult:
        """Decode an optical (x, p) pair without evolving a state or applying feedback."""
        record = gkp_decode(samples, self.spacing, self.gain, decoder=self.decoder)
        if record.samples.shape != (2,):
            raise ValueError('Expected two samples in (x, p) order')
        return record

    def forward(
        self, state: _JointInput | BargmannState, *, samples: _Samples | None = None
    ) -> tuple[BosonicState | BargmannState, DecodeResult]:
        """Sample or replay one round on a single joint state.

        Args:
            state: A Bosonic or Bargmann circuit or joint state, or a Bosonic
                ``[cov, mean, weight]`` triple in xxpp order with batch size one. Keep the
                photonic units fixed from preparation through optical readout.
                Circuits run afresh and registered Bosonic grids require amp_cutoff <= 1e-5.
                To retain a custom cutoff, supply a ``BosonicState`` with that cutoff.
                A list of tensors uses the native default. Mixed single and double
                precision inputs are promoted locally to double precision.
            samples: Optional optical (x, p) readings, e.g. ``record.samples``.
                Replay uses the measurement dtype. Preserve it for offline decoding near a grid tie.

        Returns:
            The remaining state in the input representation and original relative
            wire order. The record contains ``(q, p)`` samples, syndrome and displacement
            of shape ``(2,)`` in the same units. Both displacements have already been applied.
        """
        units = (dqp.hbar, dqp.kappa)
        spacing = self.spacing
        data, aq, ap = _check_wires(self.data_wire, self.q_ancilla_wire, self.p_ancilla_wire)
        _check_decoder(self.decoder)
        if samples is not None:
            samples = _readings(samples, pair=True)
        joint = _bargmann_input(state, max(data, aq, ap))
        if joint is not None:
            ref = joint.mat_a.real
            cir = QumodeCircuit(joint.nmode, joint, backend='bargmann')
            cir.cx([data, aq], inputs=ref.new_tensor(1.0))
            joint, q = _measure(cir, [aq], None if samples is None else samples[0])

            # The measured port was removed. Correct q before coupling the p ancilla.
            data, ap = data - int(aq < data), ap - int(aq < ap)
            cir = QumodeCircuit(joint.nmode, joint, backend='bargmann')
            cir.x(data, gkp_decode(q, spacing, self.gain).displacement)
            cir.cx([ap, data], inputs=ref.new_tensor(-1.0))
            joint, p = _measure(cir, [ap], None if samples is None else samples[1], math.pi / 2)
            record = self.decode(torch.stack([q, p]))
            cir = QumodeCircuit(joint.nmode, joint, backend='bargmann')
            cir.z(data - int(ap < data), record.displacement[1])
            return cir(), replace(record, feedback_applied=True)

        state, input_cov, dtype, _ = _joint_input(
            state, max(data, aq, ap), self.max_bytes, self._covariance_units, sampling=samples is None
        )
        n = state.nmode
        joint = _prepare_terms(state, dtype)
        cov = joint[0]
        readings = []
        for wires, strength, ancilla, angle, index in (
            ([data, aq], 1.0, aq, 0.0, data),
            ([ap, data], -1.0, ap, math.pi / 2, n + data),
        ):
            cir = QumodeCircuit(n, 'vac', backend='bosonic')
            cir.cx(wires, inputs=cov.new_tensor(strength))
            if angle:
                cir.ps(ancilla, inputs=cov.new_tensor(-angle))
            measured = align_shape(*cir(state=joint))
            homodyne = Generaldyne(nmode=n, wires=ancilla)
            sample = None if samples is None else samples[len(readings)]
            cov, mean, weight = homodyne(measured, samples=sample)
            _check_density(measured, ancilla, homodyne.samples)
            readings.append(homodyne.samples.squeeze())
            if len(readings) == 1:
                displacement = gkp_decode(readings[0], spacing, self.gain).displacement
            else:
                record = self.decode(torch.stack(readings))
                displacement = record.displacement[1]
            # An ideal displacement translates every Gaussian term equally.
            shift = mean.new_zeros(2 * n, 1)
            shift[index, 0] = displacement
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
        self._covariance_units[input_cov] = self._covariance_units[state.cov] = units
        self._covariance_units[output.cov] = units
        return output, replace(record, feedback_applied=True)
