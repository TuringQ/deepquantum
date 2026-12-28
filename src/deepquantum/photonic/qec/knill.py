"""Single-round square GKP teleportation with a supplied Bell pair."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.weak import WeakTensorKeyDictionary

import deepquantum.photonic as dqp

from ..circuit import QumodeCircuit
from ..measurement import Homodyne
from ..moments import gaussian_marginal
from ..qmath import align_shape
from ..state import BosonicState
from .gkp import _check_calibration, _nearest_grid, gkp_decode
from .resources.product import (
    _check_size,
    _covariance_dtypes,
    _insufficient_precision,
    _prepare_terms,
    _set_covariance_dtypes,
    _state_dtype,
    _validate_budget,
)
from .resources.resource import _check_moments


@dataclass(frozen=True)
class KnillRecord:
    """Snapshot of a Bell measurement and the single recovery decision.

    Two-axis tensors have shape ``(2,)`` in ``(q, p)`` order. Readings and
    displacements use the circuit's quadrature units.

    Attributes:
        raw_samples: Measured ``(q_D - q_A1, p_D + p_A1) / sqrt(2)`` outcomes.
        samples: Lattice-scaled readings ``sqrt(2) * raw_samples``. If either reading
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
    """

    raw_samples: torch.Tensor
    samples: torch.Tensor
    spacing: float
    syndrome: torch.Tensor
    peak_index: torch.Tensor
    parity: torch.Tensor
    recovery: str
    feedback_applied: bool
    displacement: torch.Tensor
    frame_delta: torch.Tensor
    output_wire: int


def _weight_roundoff(weight: torch.Tensor) -> torch.Tensor:
    return 32 * torch.finfo(weight.dtype).eps * weight.detach().abs().sum()


@torch.no_grad()
def _check_bell_density(state: list[torch.Tensor], data: int, a1: int, raw: torch.Tensor) -> None:
    cov, mean, weight = state
    p = cov.shape[-1] // 2 + a1
    var_q = cov[..., data, data]
    gain = cov[..., p, data] / var_q
    var_p = cov[..., p, p] - gain * cov[..., data, p]
    dq = raw[0] - mean[..., data, 0]
    dp = raw[1] - mean[..., p, 0] - gain * dq
    for delta, variance in ((dq, var_q), (dp, var_p)):
        weight = weight * torch.exp(-0.5 * (delta.square() / variance + variance.log()))
        total = weight.sum()
        tol = _weight_roundoff(weight)
        if not (torch.isfinite(total) & (total.real > tol) & (total.imag.abs() <= tol)):
            raise ValueError('Invalid or unresolved conditional Bell density. Reduce amp_cutoff or increase precision')
        weight = weight / total


def _condition_bell(
    joint: list[torch.Tensor], data: int, a1: int, *, samples: torch.Tensor | None = None
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    cov = joint[0]
    n = cov.shape[-1] // 2
    cir = QumodeCircuit(n, 'vac', backend='bosonic')
    cir.bs([data, a1], inputs=cov.new_tensor([math.pi / 4, 0.0]))
    angles = (cov.new_tensor(0.0), cov.new_tensor(math.pi / 2))
    if samples is None:
        cir.homodyne(data, phi=angles[0])
        cir.homodyne(a1, phi=angles[1])
        state = cir(state=joint)
        raw = cir.measure_homodyne(shots=1)
        _check_bell_density(state, data, a1, raw)
        return raw.clone(), cir.state_measured
    if samples.shape != (2,) or samples.is_complex() or not torch.isfinite(samples).all():
        raise ValueError('Expected two finite real Bell samples')
    raw = samples.to(cov)
    state = cir(state=joint)
    _check_bell_density(state, data, a1, raw)
    after_q = Homodyne(angles[0], nmode=n, wires=data)(align_shape(*state), samples=raw[0])
    conditioned = Homodyne(angles[1], nmode=n, wires=a1)(after_q, samples=raw[1])
    return raw.clone(), conditioned


def _decode_pair(raw: torch.Tensor, spacing: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # A broad distribution can produce a distant reading even at zero input mean.
    scale = raw.detach().abs().amax().item() * math.sqrt(2)
    eps = torch.finfo(raw.dtype).eps
    if scale * math.sqrt(eps) > spacing:
        if raw.dtype == torch.double or raw.device.type == 'mps' or scale * eps >= spacing / 2:
            raise ValueError('Bell peak parity cannot be resolved at this precision')
        raw = raw.double()
    decoded = gkp_decode(raw * math.sqrt(2), spacing)
    peak, _, resolved = _nearest_grid(decoded.samples, decoded.samples.new_tensor(spacing))
    if not resolved.all():
        raise ValueError('Bell peak parity cannot be resolved at this precision')
    idx = peak.long()
    return decoded.samples, decoded.syndrome, idx, idx.remainder(2)


class KnillGKP(nn.Module):
    r"""Teleport a square GKP mode through a supplied Bell pair in one round.

    Prepare the joint Bosonic state and any input loss in the caller's circuit.
    The data mode and first Bell arm interfere on a balanced beam splitter and
    are measured in ``q`` and ``p`` to determine one joint Pauli correction for
    the second Bell arm. Unmeasured modes retain their relative wire order and
    correlations. Gradients hold the sampled readings fixed. Random readout
    supports up to ``2**24`` Gaussian terms. Large displacements, cancellation
    or complex interference can require double precision.

    Args:
        data_wire: Input data mode measured in ``q`` after interference.
        bell_wire: First Bell arm measured in ``p`` after interference.
        output_wire: Second Bell arm in the input joint state.
        spacing: Logical grid spacing. Defaults to :math:`\sqrt{\pi\hbar/2}/\kappa`.
        recovery: ``'frame'`` returns pending Pauli bits; ``'active'`` shifts the output arm.
        max_bytes: Optional bound on one expanded measurement input triple,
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
    ) -> None:
        super().__init__()
        self.data_wire, self.bell_wire, self.output_wire = data_wire, bell_wire, output_wire
        self.recovery = recovery
        self._configuration()
        if spacing is not None and (isinstance(spacing, bool) or not isinstance(spacing, (int, float))):
            raise ValueError('spacing must be a real number')
        _validate_budget(max_bytes)
        self.max_bytes = max_bytes
        self._spacing = float(spacing) if spacing is not None else None
        _check_calibration(self.spacing, 1.0)
        self._covariance_units = WeakTensorKeyDictionary()

    def _configuration(self) -> tuple[int, int, int, str]:
        # Public settings can change between calls. Validate before consuming a sample.
        wires = self.data_wire, self.bell_wire, self.output_wire
        if any(type(w) is not int or w < 0 for w in wires) or len(set(wires)) != 3:
            raise ValueError('Knill wires must be three distinct nonnegative integers')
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
        return math.sqrt(math.pi) * (math.sqrt(dqp.hbar / 2) / dqp.kappa)

    def __getstate__(self) -> dict:
        state = super().__getstate__()
        state.pop('_covariance_units', None)
        return state

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        self._covariance_units = WeakTensorKeyDictionary()

    def forward(
        self, state: BosonicState | list[torch.Tensor], *, covariance_dtypes: tuple[torch.dtype, ...] | None = None
    ) -> tuple[BosonicState, KnillRecord]:
        """Sample and condition one joint state.

        Args:
            state: A ``BosonicState`` or ``[cov, mean, weight]`` in ``xxpp`` order
                with batch size one.
            covariance_dtypes: Source precision per input wire for covariance checks only.
                Unmodified QEC states retain this through products and conditioning.
                Tensor lists and states restored via ``load_state_dict`` default to the
                current covariance dtype. After promotion, mode mixing or manual edits,
                pass the least precise contributing dtype (``torch.float32`` or
                ``torch.float64``) for each wire in the resulting order.

        Returns:
            The surviving ``BosonicState`` and ``KnillRecord`` (importable from
            ``deepquantum.photonic.qec.knill``).
        """
        return self._run(state, covariance_dtypes=covariance_dtypes)

    def _run(
        self,
        state: BosonicState | list[torch.Tensor],
        *,
        samples: torch.Tensor | None = None,
        covariance_dtypes: tuple[torch.dtype, ...] | None = None,
    ) -> tuple[BosonicState, KnillRecord]:
        data, a1, a2, recovery = self._configuration()
        units = (dqp.hbar, dqp.kappa)
        spacing = self.spacing
        if isinstance(state, BosonicState):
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
            raise TypeError('Expected a BosonicState or [cov, mean, weight]')
        previous = self._covariance_units.get(input_cov, units)
        if not all(math.isclose(a, b, rel_tol=1e-14) for a, b in zip(previous, units, strict=True)):
            raise ValueError('Photonic units changed. Restore hbar and kappa before reusing this state')
        n = state.nmode
        if max(data, a1, a2) >= n:
            raise ValueError('Knill wire outside the input state')
        dtype = _state_dtype(state)
        source_dtypes = _covariance_dtypes(state, covariance_dtypes)
        nterms = state.weight.shape[1]
        if samples is None and nterms > 2**24:
            raise ValueError(f'Knill sampling received {nterms} terms, exceeding the native limit of {2**24}')
        _check_size(n, nterms, dtype, self.max_bytes, stage='measurement')
        # Bound both sums and differences before the beam splitter can lose low bits.
        mean = state.mean.detach().real[..., 0].unflatten(-1, (2, n))
        scale = 2 * torch.maximum(mean[..., data].abs().amax(), mean[..., a1].abs().amax()).item()
        if scale * math.sqrt(torch.finfo(torch.float64).eps) > spacing:
            raise ValueError('Common q displacement or other input shift exceeds the precision of the Bell readout')
        if dtype == torch.cfloat and (
            scale * math.sqrt(torch.finfo(torch.float32).eps) > spacing
            or _insufficient_precision(state.weight)
            or any(t.is_complex() and t.imag.any() for t in (state.mean, state.weight))
        ):
            if state.cov.device.type == 'mps':
                raise ValueError('This Knill measurement requires a device with float64 support')
            dtype = torch.cdouble
            _check_size(n, nterms, dtype, self.max_bytes, stage='measurement')
        joint = _prepare_terms(state, dtype)
        if joint[2].detach().sum().real <= _weight_roundoff(joint[2]):
            raise ValueError('Bosonic weight cancellation exceeds the available precision for Bell measurement')
        step = joint[0].new_tensor(spacing)
        if not (torch.isfinite(step) & (step / 2 > 0)):
            raise ValueError('spacing and half-spacing must be representable in the state dtype')
        raw, conditioned = _condition_bell(joint, data, a1, samples=samples)
        y, residual, peak, parity = _decode_pair(raw, spacing)

        keep = [w for w in range(n) if w not in (data, a1)]
        cov, mean, weight = conditioned
        if state.cov.shape[1] == 1:
            cov = cov[:, :1]
        cov, mean = gaussian_marginal([cov, mean], keep)
        out = BosonicState([cov, mean, weight], cutoff=state.cutoff)
        variances = state.cov.detach().diagonal(dim1=-2, dim2=-1).unflatten(-1, (2, n))
        input_scales = variances.amax((0, 1, 2)).tolist()
        for wire, original in enumerate(keep):
            _check_moments(out, wire, source_dtypes[original], input_scales[original])
        new_wire = keep.index(a2)
        active = recovery == 'active'
        if active:
            displacement = parity.to(out.cov) * spacing
            shift = out.mean.new_zeros(2 * out.nmode, 1)
            axes = slice(new_wire, None, out.nmode)
            shift[axes, 0] = displacement
            mean = out.mean + shift
            # Check the realized q and p shifts on every component of the output arm.
            applied = mean[..., axes, 0].real - out.mean[..., axes, 0].real
            if not torch.allclose(applied, displacement, rtol=math.sqrt(torch.finfo(out.cov.dtype).eps), atol=0):
                raise ValueError('Active displacement cannot be represented at this precision')
            out = BosonicState([out.cov, mean, out.weight], cutoff=out.cutoff)
            delta = torch.zeros_like(parity)
        else:
            displacement = out.cov.new_zeros(2)
            delta = parity.clone()
        _set_covariance_dtypes(out, tuple(source_dtypes[i] for i in keep))
        self._covariance_units[input_cov] = self._covariance_units[out.cov] = units
        return out, KnillRecord(
            raw_samples=raw,
            samples=y,
            spacing=spacing,
            syndrome=residual,
            peak_index=peak,
            parity=parity,
            recovery=recovery,
            feedback_applied=active,
            displacement=displacement,
            frame_delta=delta,
            output_wire=new_wire,
        )
