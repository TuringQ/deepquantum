"""Single-round square GKP teleportation with a supplied Bell pair."""

import math
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.utils.weak import WeakTensorKeyDictionary

import deepquantum.photonic as dqp

from ..circuit import QumodeCircuit
from ..measurement import Generaldyne
from ..moments import gaussian_marginal
from ..state import BargmannState, BosonicState
from ..utils import _check_bosonic_size, _validate_budget
from .bargmann import _bargmann_input, _measure
from .bosonic import (
    _BLOCK_SIZE,
    _JointInput,
    _MAX_AMP_CUTOFF,
    _check_conditional_moments,
    _check_marginals,
    _check_wires,
    _joint_input,
    _prepare_terms,
    _weight_roundoff,
)
from .gkp import _Decoder, _Samples, _check_calibration, _check_decoder, _readings, gkp_decode


class KnillMeasurementError(ValueError):
    """A failed Knill round with the Bell readings obtained before the failure.

    A failed numerical check can indicate insufficient precision during preparation or measurement.

    Attributes:
        raw_samples: Detached snapshot of the unscaled readings, either ``[q]`` or ``[q, p]``.
    """

    raw_samples: torch.Tensor

    @classmethod
    def _from_readings(cls, cause: Exception, readings: list[torch.Tensor]) -> 'KnillMeasurementError':
        error = cls(str(cause) or 'Invalid Bell measurement')
        error.raw_samples = torch.stack(readings).detach()
        return error


@dataclass(frozen=True)
class KnillRecord:
    """Snapshot of a Bell measurement and the single recovery decision.

    Two-axis tensors have shape ``(2,)`` in ``(q, p)`` order. Readings and
    displacements use the circuit's quadrature units.

    Attributes:
        raw_samples: Measured ``(q_D - q_A1, p_D + p_A1) / sqrt(2)`` outcomes.
        scaled_samples: Lattice-scaled readings ``sqrt(2) * raw_samples``. If either reading
            is large relative to the spacing, both axes use double precision for decoding.
        spacing: Logical grid spacing used for this decision.
        syndrome: Centered residuals in ``[-spacing / 2, spacing / 2)``.
        peak_index: Signed nearest lattice indices, with half ties to the right.
        parity: ``X`` and ``Z`` byproduct bits ``peak_index % 2``.
        recovery: ``'frame'`` or ``'active'``.
        feedback_applied: True when ``recovery == 'active'``.
        displacement: Applied physical shift on the output arm, zero in frame mode.
        frame_delta: Pending ``(X, Z)`` bits, zero in active mode.
        output_wire: Index of the second Bell arm in the returned state.
        p_error: Conditional probability of an incorrect parity on each axis, if requested.
        llr: Log odds of a correct parity on each axis, if requested.
    """

    raw_samples: torch.Tensor
    scaled_samples: torch.Tensor
    spacing: float
    syndrome: torch.Tensor
    peak_index: torch.Tensor
    recovery: str
    displacement: torch.Tensor
    output_wire: int
    p_error: torch.Tensor | None = None
    llr: torch.Tensor | None = None

    @property
    def samples(self) -> torch.Tensor:
        """Return the unscaled optical readings for replay or offline decoding."""
        return self.raw_samples

    @property
    def parity(self) -> torch.Tensor:
        """Return X and Z byproduct bits in measurement order."""
        return self.peak_index.remainder(2)

    @property
    def feedback_applied(self) -> bool:
        """Whether active recovery has already been applied."""
        return self.recovery == 'active'

    @property
    def frame_delta(self) -> torch.Tensor:
        """Return only the outstanding frame updates."""
        return torch.zeros_like(self.peak_index) if self.feedback_applied else self.parity


def _default_spacing() -> float:
    return math.sqrt(math.pi) * (math.sqrt(dqp.hbar / 2) / dqp.kappa)


@torch.no_grad()
def _check_bell_density(state: list[torch.Tensor], axis: int, sample: torch.Tensor) -> torch.Tensor:
    """Check the signed density and return it relative to the highest Gaussian peak."""
    cov, mean, weight = state
    variance = cov[..., axis, axis]
    delta = sample - mean[..., axis, 0]
    weight = weight * torch.exp(-0.5 * (delta.square() / variance + variance.log()))
    total = weight.sum()
    tol = _weight_roundoff(weight.abs().sum())
    if not (torch.isfinite(total) & (total.real > tol) & (total.imag.abs() <= tol)):
        raise ValueError('Invalid or unresolved conditional Bell density. Reduce amp_cutoff or increase precision')
    return total.real * variance.amin().sqrt()


@torch.no_grad()
def _check_logical_output(
    state: BosonicState, wire: int, spacing: float, moments: tuple[torch.Tensor, torch.Tensor], high_risk: bool
) -> None:
    """Check logical characteristics and, when needed, real quadrature probabilities."""
    axes = slice(wire, None, state.nmode)
    cov = state.cov[0, :, axes, axes]
    mean = state.mean[0, :, axes, 0]
    weight = state.weight[0]
    grid = _default_spacing()
    # Allow only roundoff in an explicitly supplied physical grid spacing.
    physical_grid = math.isclose(spacing, grid, rel_tol=4 * math.ulp(1.0))
    k = math.pi / (grid if physical_grid else spacing)
    # Bound temporary storage and leave a shared covariance unexpanded.
    partials = []
    for start in range(0, len(weight), _BLOCK_SIZE):
        block = slice(start, start + _BLOCK_SIZE)
        q, p = mean[block].unbind(-1)
        v = cov if len(cov) == 1 else cov[block]
        qq, pp = v[:, 0, 0], v[:, 1, 1]
        cross = v[:, 0, 1] + v[:, 1, 0]
        mu = torch.stack([q, -p, q - p, q + p])
        var = torch.stack([qq, pp, qq + pp - cross, qq + pp + cross])
        w = weight[block]
        exponent = 1j * k * mu - 0.5 * k**2 * var
        exponent.masked_fill_(w == 0, 0)  # Avoid 0 * inf for discarded components.
        partials.append((w * exponent.exp()).sum(-1))
    chi2 = torch.stack(partials).sum(0).abs().square()
    # At the physical spacing, Z, X and either diagonal form a pairwise anticommuting triple.
    bound = chi2[:2].sum() + chi2[2:].amax() if physical_grid else chi2.amax()
    if not bound <= (1 + 64 * torch.finfo(weight.dtype).eps) ** 2:
        raise ValueError('Unphysical logical characteristic function. Reduce amp_cutoff')
    _check_marginals(cov, mean, weight, moments, high_risk)


def _bell_cancellation(cov: torch.Tensor, data: int, a1: int) -> bool:
    """Detect when a Bell variance loses at least half the FP32 significant bits."""
    n = cov.shape[-1] // 2

    def cancels(i: int, j: int, sign: int) -> torch.Tensor:
        diagonal = 0.5 * cov[..., i, i].float() + 0.5 * cov[..., j, j].float()
        cross = 0.5 * cov[..., i, j].float() + 0.5 * cov[..., j, i].float()
        return diagonal + sign * cross < diagonal * math.sqrt(torch.finfo(torch.float32).eps)

    return bool((cancels(data, a1, -1) | cancels(n + data, n + a1, 1)).any())


def _bell_splitter(cir: QumodeCircuit, data: int, a1: int, reference: torch.Tensor) -> None:
    # The exact -i phase keeps anti-squeezed q out of the p readout.
    splitter = reference.new_tensor([[1, -1], [-1j, -1j]]) * math.sqrt(0.5)
    cir.any(splitter, wires=[data, a1])


def _condition_bell(
    joint: list[torch.Tensor], data: int, a1: int, readings: list[torch.Tensor], *, samples: torch.Tensor | None = None
) -> tuple[list[torch.Tensor], torch.Tensor]:
    n = joint[0].shape[-1] // 2
    cir = QumodeCircuit(n, joint, backend='bosonic')
    _bell_splitter(cir, data, a1, joint[1])
    cir()
    # Only the measured marginal needs one covariance per component for sampling.
    cir.state[1] = cir.state[1].expand(-1, joint[2].shape[1], -1, -1)
    likelihood = joint[0].new_ones(())
    for i, wire in enumerate((data, a1)):
        sample = cir.measure_homodyne(shots=1, wires=wire, phi=0.0) if samples is None else samples[i].to(joint[0])
        readings.append(sample)
        homodyne = Generaldyne(nmode=n, wires=wire)
        conditioned = homodyne(cir.state, samples=sample)
        likelihood *= _check_bell_density(cir.state, wire, homodyne.samples)
        cir.state = conditioned
    return cir.state, likelihood


def _scale_pair(raw: torch.Tensor, spacing: float) -> torch.Tensor:
    # A broad distribution can produce a distant reading even at zero input mean.
    scale = raw.detach().abs().amax().item() * math.sqrt(2)
    eps = torch.finfo(raw.dtype).eps
    if scale * math.sqrt(eps) > spacing:
        if raw.dtype == torch.double or raw.device.type == 'mps' or scale * eps >= spacing / 2:
            raise ValueError('Bell peak parity cannot be resolved at this precision')
        raw = raw.double()
    return raw * math.sqrt(2)


class KnillGKP(nn.Module):
    r"""Teleport a square GKP mode through a supplied Bell pair in one round.

    Define the data, Bell resource and any loss on a Bosonic or Bargmann circuit, or pass
    an existing joint state. The circuit is evaluated afresh on each call.
    On a three-mode input ordered as data, first arm and second arm,
    the original wire 2 becomes wire 0 in the returned state.
    The data mode and first Bell arm interfere on a balanced beam splitter and
    are measured in ``q`` and ``p`` to determine one joint Pauli correction for
    the second Bell arm. Unmeasured modes retain their relative wire order and
    correlations. For Bargmann inputs, use ``env_cutoff`` to control the
    envelope truncation and ``den_mat=True`` when preparing a lossy state.

    Bosonic random readout supports up to ``2**24`` Gaussian terms.
    Use e.g. ``epsilon=0.32, amp_cutoff=1e-5`` explicitly for the three
    sources. Registered grids require ``amp_cutoff <= 1e-5``. For a vacuum
    circuit multiply the individual source component counts to estimate
    the joint size. At 10 dB (``epsilon=atanh(0.1)``), logical +i and
    two qunaughts at 1e-5 give 12,649,337 terms, about 2.36 GiB for one
    expanded float32 triple. At 10.5 dB the sampling limit is exceeded.
    Reduce squeezing if necessary. Loosening truncation can give negative
    probabilities. A preassembled state has no reliable cutoff history.

    For Bosonic inputs, large displacements or strong cancellation in either Bell variance
    can require double precision. CUDA inputs also
    use double precision for circuit execution and measurement when TF32
    matrix multiplication is enabled. Knill retains the input precision
    when it promotes an FP32 preparation internally. Near the uncertainty
    bound, insufficient precision during preparation or measurement can
    prevent reliable validation of a physical covariance. Keep the original
    covariance dtype or use double precision from preparation. Converting
    an already rounded covariance to double cannot recover lost precision.

    Coarse Bosonic truncation can yield unphysical conditional states. At the default
    physical spacing, the squared characteristic magnitudes along both axes
    and either diagonal must sum to at most one. Other spacings use individual
    bounds only. Signed grids with real centers are checked along q, p and
    both diagonals. When conditioning can amplify truncation, the check also
    probes the output covariance's principal axes and intermediate angles.
    It refines local minima and tests cumulative probability drops against
    1e-5 on the sampled intervals. These finite checks cannot certify positivity.
    Discarding failures and resampling biases the distribution of outcomes.

    Args:
        data_wire: Input data mode measured in ``q`` after interference.
        bell_wire: First Bell arm measured in ``p`` after interference.
        output_wire: Second Bell arm in the input joint state.
        spacing: Logical grid spacing. Defaults to :math:`\sqrt{\pi\hbar/2}/\kappa`.
        recovery: ``'frame'`` returns pending Pauli bits; ``'active'`` shifts the output arm.
        decoder: ``'nearest'`` or a GaussianShiftDecoder in lattice units after Bell scaling.
        max_bytes: Optional bound on one expanded Bosonic preparation or measurement triple,
            excluding temporaries and autograd storage.
    """

    def __init__(
        self,
        data_wire: int,
        bell_wire: int,
        output_wire: int,
        *,
        spacing: float | None = None,
        recovery: str = 'frame',
        max_bytes: int | None = None,
        decoder: _Decoder = 'nearest',
    ) -> None:
        super().__init__()
        self.data_wire, self.bell_wire, self.output_wire = data_wire, bell_wire, output_wire
        self.recovery = recovery
        _check_decoder(decoder)
        self.decoder = decoder
        self._configuration()
        if spacing is not None and (isinstance(spacing, bool) or not isinstance(spacing, (int, float))):
            raise ValueError('spacing must be a real number')
        _validate_budget(max_bytes)
        self.max_bytes = max_bytes
        self._spacing = float(spacing) if spacing is not None else None
        _check_calibration(self.spacing, 1.0)
        self._covariance_units = WeakTensorKeyDictionary()

    def _configuration(self) -> tuple[int, int, int, str]:
        wires = _check_wires(self.data_wire, self.bell_wire, self.output_wire)
        recovery = self.recovery
        if not isinstance(recovery, str) or recovery not in ('frame', 'active'):
            raise ValueError("recovery must be 'frame' or 'active'")
        return (*wires, recovery)

    @property
    def spacing(self) -> float:
        """Return the explicit spacing or the current photonic default."""
        if any(not math.isfinite(x) or x <= 0 for x in (dqp.hbar, dqp.kappa)):
            raise ValueError('Photonic hbar and kappa must be finite and positive')
        if self._spacing is not None:
            return self._spacing
        return _default_spacing()

    def __getstate__(self) -> dict:
        state = super().__getstate__()
        state.pop('_covariance_units', None)
        return state

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        self._covariance_units = WeakTensorKeyDictionary()
        self.decoder = getattr(self, 'decoder', 'nearest')

    def decode(self, samples: _Samples) -> KnillRecord:
        """Decode the optical (x, p) pair without evolving a state or applying recovery.

        The balanced Bell readings are scaled by sqrt(2) here. Both Pauli
        bits are pending, even if the protocol is configured for active recovery.
        """
        data, a1, a2, _ = self._configuration()
        raw = _readings(samples, pair=True)
        spacing = self.spacing
        result = gkp_decode(_scale_pair(raw, spacing), spacing, decoder=self.decoder)
        if result.peak_index is None:
            raise ValueError('Bell peak parity cannot be resolved at this precision')
        return KnillRecord(
            raw_samples=raw,
            scaled_samples=result.samples,
            spacing=spacing,
            syndrome=result.syndrome,
            peak_index=result.peak_index,
            recovery='frame',
            displacement=raw.new_zeros(2),
            output_wire=a2 - int(data < a2) - int(a1 < a2),
            p_error=result.p_error,
            llr=result.llr,
        )

    def forward(
        self, state: _JointInput | BargmannState, *, samples: _Samples | None = None
    ) -> tuple[BosonicState | BargmannState, KnillRecord]:
        """Sample or replay one Bell measurement and condition the surviving modes.

        Args:
            state: A Bosonic or Bargmann preparation circuit or joint state, or a
                Bosonic ``[cov, mean, weight]`` triple in xxpp order. Batch size must be one.
            samples: Optional unscaled optical (x, p) readings, e.g. ``record.samples``.
                Replay uses the measurement dtype. Preserve it for offline decoding near a grid tie.

        Returns:
            The surviving state in the input representation and its Knill record.

        Raises:
            KnillMeasurementError: A Bosonic numerical check failed after sampling began.
                ``raw_samples`` contains the unscaled Bell readings obtained so far.
        """
        data, a1, a2, recovery = self._configuration()
        units = (dqp.hbar, dqp.kappa)
        spacing = self.spacing
        _check_decoder(self.decoder)
        if samples is not None:
            samples = _readings(samples, pair=True)
        joint = _bargmann_input(state, max(data, a1, a2))
        if joint is not None:
            cir = QumodeCircuit(joint.nmode, joint, backend='bargmann')
            _bell_splitter(cir, data, a1, joint.mat_a)
            out, raw = _measure(cir, [data, a1], samples)
            record = self.decode(raw)
            if recovery == 'active':
                displacement = record.parity.to(raw) * spacing
                correction = QumodeCircuit(out.nmode, out, backend='bargmann')
                correction.x(record.output_wire, displacement[0])
                correction.z(record.output_wire, displacement[1])
                out = correction()
                record = replace(record, recovery=recovery, displacement=displacement)
            return out, record

        state, input_cov, dtype, cov_dtype = _joint_input(
            state,
            max(data, a1, a2),
            self.max_bytes,
            self._covariance_units,
            sampling=samples is None,
            protect_tf32=True,
        )
        if not state.cov.is_floating_point():
            raise ValueError('Knill correction requires a floating-point covariance')
        n = state.nmode
        # Bound both sums and differences before the beam splitter can lose low bits.
        mean = state.mean.detach().real[..., 0].unflatten(-1, (2, n))
        scale = 2 * torch.maximum(mean[..., data].abs().amax(), mean[..., a1].abs().amax()).item()
        if scale * math.sqrt(torch.finfo(torch.float64).eps) > spacing:
            raise ValueError('Common q displacement or other input shift exceeds the precision of the Bell readout')
        if dtype == torch.cfloat and (
            scale * math.sqrt(torch.finfo(torch.float32).eps) > spacing
            or _bell_cancellation(state.cov.detach(), data, a1)
        ):
            if state.cov.device.type == 'mps':
                raise ValueError('This Knill measurement requires a device with float64 support')
            dtype = torch.cdouble
            _check_bosonic_size(n, state.weight.shape[1], dtype, self.max_bytes, sampling=samples is None)
        joint = _prepare_terms(state, dtype)
        # Signed GKP components must give a resolvable positive trace before sampling.
        total = joint[2].detach().sum()
        abs_sum = joint[2].detach().abs().sum()
        tol = _weight_roundoff(abs_sum)
        if not (torch.isfinite(total) & (total.real > tol) & (total.imag.abs() <= tol)):
            raise ValueError('Invalid Bell input trace or unresolved weight cancellation')
        step = joint[0].new_tensor(spacing)
        if not (torch.isfinite(step) & (step / 2 > 0)):
            raise ValueError('spacing and half-spacing must be representable in the state dtype')
        readings = []
        try:
            # Keep the covariance and the real part of the complex mean at matching precision.
            with torch.autocast(state.cov.device.type, enabled=False):
                (cov, mean, weight), likelihood = _condition_bell(joint, data, a1, readings, samples=samples)
            record = self.decode(torch.stack(readings))

            keep = [w for w in range(n) if w not in (data, a1)]
            cov, mean = gaussian_marginal([cov, mean], keep)
            out = BosonicState([cov, mean, weight], cutoff=state.cutoff)
            moments = _check_conditional_moments(out, state.cov, keep, data, a1, cov_dtype)
            new_wire = record.output_wire
            # Use absolute input mass to account for cancellation as well as rare readings.
            high_risk = likelihood < math.sqrt(_MAX_AMP_CUTOFF) * abs_sum
            _check_logical_output(out, new_wire, spacing, moments[new_wire], bool(high_risk))
            if recovery == 'active':
                displacement = record.parity.to(out.cov) * spacing
                shift = out.mean.new_zeros(2 * out.nmode, 1)
                axes = slice(new_wire, None, out.nmode)
                shift[axes, 0] = displacement
                mean = out.mean + shift
                # Only components with nonzero posterior weight contribute to recovery.
                applied = mean[..., axes, 0].real - out.mean[..., axes, 0].real
                accurate = torch.isclose(applied, displacement, rtol=math.sqrt(torch.finfo(out.cov.dtype).eps), atol=0)
                if not (accurate | (out.weight[..., None] == 0)).all():
                    raise ValueError('Active displacement cannot be represented at this precision')
                out.mean = mean
                record = replace(record, recovery=recovery, displacement=displacement)
        except (ValueError, RuntimeError, ArithmeticError, AssertionError) as exc:
            if not readings or isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
            # The native sampler can assert on a non-real probability after the first reading.
            raise KnillMeasurementError._from_readings(exc, readings) from exc

        self._covariance_units[input_cov] = self._covariance_units[state.cov] = units
        self._covariance_units[out.cov] = units
        return out, record
