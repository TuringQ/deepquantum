"""Single-mode resources for photonic GKP error correction."""

import math
import warnings
from typing import Any

import torch
from torch import nn

import deepquantum.photonic as dqp

from ..gradient import _loss_readout
from ..state import BargmannState, BosonicState
from ._bell import gkp_bell as gkp_bell
from ._calibration import check_units, remember_readout, unit_scale
from ._checkpoint import check_buffers, prepare_buffers
from ._diagnostics import bosonic_moments, displaced_trace, fock_moments
from ._grid import damping, grid_moments, logical_batch, logical_ket
from ._prepare import prepare_grid
from ._state import QECBargmannState, QECBosonicState, _memory_bytes, _min_memory, as_qec
from .bridge import _bosonic_dm_bytes, bargmann_to_bosonic, bosonic_to_bargmann
from .capacity import QECMemoryError
from .ideal import IdealGKPState
from .tomography import TomographyRecord, _aligned_square, _restore_tomography, _tomography_record

_SQUARE = (2 * math.sqrt(math.pi),) * 2
_QUNAUGHT = (math.sqrt(2 * math.pi),) * 2


def _frequencies(values, ref: torch.Tensor) -> torch.Tensor:
    """Resolve fixed grid frequencies without synchronizing a GPU for constant inputs."""
    if isinstance(values, tuple) and len(values) == 2 and all(isinstance(x, (int, float)) for x in values):
        if all(math.isfinite(x) and x > 0 for x in values):
            return torch.tensor(values, dtype=ref.real.dtype, device=ref.device)
    else:
        if isinstance(values, (tuple, list)) and any(torch.is_tensor(x) for x in values):
            values = torch.stack([torch.as_tensor(x, device=ref.device) for x in values])
        freq = torch.as_tensor(values, device=ref.device)
        if not freq.is_complex() and freq.shape == (2,):
            freq = torch.as_tensor(values, device=ref.device, dtype=ref.real.dtype)
            if (torch.isfinite(freq) & (freq > 0)).all():
                return freq
    raise ValueError('Specify two finite positive stabilizer frequencies')


def _kernel_moments(state: BargmannState, freq: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """General path for evolved, mixed and polynomial Bargmann kernels."""
    if state._is_gkp_grid():
        return grid_moments(state, freq)
    if state.polyexp.naux:
        direct = fock_moments(state, freq)
        if direct is not None:
            return direct
    # Cartesian axes keep the orthogonal field exactly zero at complete loss.
    return displaced_trace(state, freq.diag()), *state.photon_number_mean_var()


def gkp_quality(
    state: BargmannState | BosonicState, *, frequencies: tuple[float, float] | torch.Tensor | None = None
) -> dict:
    r"""Measure grid stabilizers and energy without introducing a Fock cutoff.

    Args:
        state: Normalized single-mode resource, optionally batched.
        frequencies: Frequencies of q and p modular observables in canonical units
            (vacuum variance 1/2). Defaults to the prepared grid or the square
            qubit value :math:`2\sqrt{\pi}` for unlabelled external inputs. Explicit
            frequencies are required for unaligned tomography.

    Returns:
        Complex expectations of exp(i k q) and exp(i k p), equivalent Gaussian
        peak standard deviations and squeezing in dB in (batch, 2) order, plus
        photon-number mean and variance in (batch, 1) order. Peak widths use
        the original axes. Squeezing uses the equivalent square grid for rectangular
        inputs. Vanishing contrast gives infinite effective width.
    """
    if not isinstance(state, (BosonicState, BargmannState)) or state.nmode != 1:
        raise ValueError('Grid diagnostics require one mode')
    if frequencies is None:
        saved = getattr(state, '_tomography', None)
        if saved is not None and not _aligned_square(saved[1]):
            raise ValueError('Specify calibrated frequencies for diagnostics of an unaligned reconstruction')
        frequencies = getattr(state, '_gkp_frequencies', _SQUARE)
    return _quality(as_qec(state), frequencies)


@_loss_readout
def _quality(state, frequencies) -> dict:
    """Differentiate the complete diagnostic, including the final contrast."""
    if isinstance(state, BosonicState):
        check_units(state)
        freq = _frequencies(frequencies, state.cov)
        stabilizers, mean, var = bosonic_moments(state, freq)
    else:
        freq = _frequencies(frequencies, state.vec_b)
        stabilizers, mean, var = _kernel_moments(state, freq)
    contrast = stabilizers.abs()
    # Only the final moments must be physical. Individual coherent cross terms
    # may carry signed or complex weights. Keep a single device synchronization.
    tol = 100 * torch.finfo(freq.dtype).eps
    valid = (torch.isfinite(contrast) & (contrast <= 1 + tol)).all()
    physical = torch.isfinite(mean) & torch.isfinite(var) & (mean >= -tol) & (var >= -tol * (1 + mean.square()))
    if not (valid & physical.all()):
        if not valid:
            raise ValueError('Invalid stabilizer magnitude. Check normalization and numerical precision')
        raise ValueError('Invalid photon number mean or variance. Check state positivity and numerical precision')
    log_width = -2 * contrast.clamp_max(1).log()
    return {
        'stabilizers': stabilizers,
        'peak_std': log_width.sqrt() / freq,
        'squeezing_db': -10 * torch.log10(2 * log_width / freq.prod()),
        'photon_mean': mean,
        'photon_var': var,
    }


def _check_bosonic(state: BosonicState) -> torch.Tensor:
    """Validate an external one-mode Gaussian sum without materializing a Bargmann kernel."""
    cov, mean, weight = state.cov, state.mean, state.weight
    if cov.device != mean.device or cov.device != weight.device:
        raise ValueError('Bosonic inputs must share a device')
    if cov.is_complex() or not cov.is_floating_point() or not torch.allclose(cov, cov.mT):
        raise ValueError('Expected real symmetric covariance matrices')
    if not torch.isfinite(mean).all() or not torch.isfinite(cov).all() or torch.linalg.cholesky_ex(cov).info.any():
        raise ValueError('Expected finite means and positive definite covariance matrices')
    if cov.shape[1] not in (1, weight.shape[1]) or mean.shape[1] not in (1, weight.shape[1]):
        raise ValueError('Gaussian sum has incompatible component counts')
    batch = torch.broadcast_shapes(mean.shape[:1], weight.shape[:1])[0]
    return weight.to(torch.promote_types(weight.dtype, cov.dtype)).sum(-1).expand(batch)


def _conversion_failure(error: Exception) -> dict:
    """Keep diagnostics without retaining an exception traceback or its tensor graph."""
    info = {'status': 'failed', 'error_type': type(error).__name__, 'error': str(error)}
    if isinstance(error, QECMemoryError):
        info.update(vars(error))
    return info


class GKPResource(nn.Module):
    r"""Prepare a single-mode GKP resource, retaining its state and preparation record.

    Pass 'resource.state' to 'QumodeCircuit' for finite-energy inputs. Use
    'resource.for_circuit(loss=True)' when a channel needs a density kernel.
    Damped combs use double precision. Set 'dqp.set_hbar(1)' and
    'dqp.set_kappa(2**-0.5)' for canonical q and p readouts.

    Args:
        state: Logical label ('0', '1', '+', '-', '+i', '-i'), 'qunaught', or a Bloch
            pair (theta, phi) with amplitudes (cos(theta/2), exp(-i phi) sin(theta/2)).
            Also accepts a list of qubit probes, a real floating-point tensor of Bloch
            angles of shape (batch, 2), a normalized native state or aligned tomography.
        squeezing_db: Nominal peak squeezing S, with tanh(epsilon) = 10**(-S/10).
        epsilon: Finite energy damping. Omit both energy parameters for an ideal grid.
        amp_cutoff: Wave amplitude threshold. Bosonic lattice weights use its square.
        cutoff: Default Fock readout dimension for generated states.
        orthonormalize: Use symmetric orthonormalization of the damped logical basis.
        force_bargmann: Require a Bargmann state, including for external inputs.
        epsilon_reg: Explicit positive damping when regularizing an ideal input.
        probability: Preparation probability returned by post_select, or None if unknown.
        event: Photon-count pattern or other source-side record for an external state.
        backend: 'auto', 'bargmann' or 'bosonic'. Omitting this option preserves M1's
            Bargmann output, unless a task or accuracy target requests automatic selection.
        task: 'state' for native state access, 'gaussian' for Gaussian gates and loss,
            'characteristic' for direct displacement readouts, or 'fock' for subsequent
            Fock readout. Used for automatic selection.
        target_accuracy: Optional absolute tolerance on changes to both complex stabilizers,
            photon mean and variance against a finer position comb. A numerical convergence
            check for generated grids, not a bound on future circuit outputs.
        max_memory: Optional dense state size limit in bytes or e.g. '8GiB'. Does not
            include temporary tensors or autograd. Propagates through QEC tensor products.
        frequencies: Optional pair of fixed, calibrated diagnostic frequencies for
            an external resource. Direct queries can override them.
        strict_precision: Reject precision-induced support truncation when preparing
            a finite grid. With backend='auto', try a compatible representation first.
            This does not change the amplitude cutoff or certify subsequent casts.

    Example:
        >>> resource = GKPResource('+i', squeezing_db=10, orthonormalize=True)
        >>> resource.state.to_fock(20).shape
        torch.Size([1, 20])
    """

    def __init__(
        self,
        state: str | tuple | list | torch.Tensor | BargmannState | BosonicState | TomographyRecord = '0',
        *,
        squeezing_db: float | torch.Tensor | None = None,
        epsilon: float | torch.Tensor | None = None,
        amp_cutoff: float = 1e-4,
        cutoff: int | None = None,
        orthonormalize: bool = False,
        force_bargmann: bool = False,
        epsilon_reg: float | torch.Tensor | None = None,
        probability: float | torch.Tensor | None = None,
        event: Any = None,
        backend: str | None = None,
        task: str = 'state',
        target_accuracy: float | None = None,
        max_memory: int | str | None = None,
        frequencies: tuple[float, float] | None = None,
        strict_precision: bool = False,
    ) -> None:
        super().__init__()
        if backend not in (None, 'auto', 'bargmann', 'bosonic') or task not in (
            'state',
            'gaussian',
            'characteristic',
            'fock',
        ):
            raise ValueError('Invalid GKP backend or task')
        if backend == 'bosonic' and (force_bargmann or task == 'fock'):
            raise ValueError('The requested Fock or Bargmann output conflicts with the Bosonic backend')
        self.metadata: dict[str, Any] = {'hbar': dqp.hbar, 'kappa': dqp.kappa, 'task': task}
        self._unit_scale = None
        self.conversions = []
        self.last_conversion: dict | None = None
        self.max_memory = _memory_bytes(max_memory)
        if force_bargmann:
            backend = 'bargmann'
        if backend is None and (target_accuracy is not None or task != 'state'):
            backend = 'auto'
        self.metadata['requested_backend'] = backend
        if strict_precision and all(v is None for v in (squeezing_db, epsilon, epsilon_reg)):
            raise ValueError('strict_precision requires a generated finite-energy grid')
        if isinstance(state, (str, tuple, list, torch.Tensor)):
            if cutoff is not None and (not isinstance(cutoff, int) or cutoff < 1):
                raise ValueError('cutoff must be a positive integer')
            if probability is not None or event is not None or frequencies is not None:
                raise ValueError('Preparation records and frequency overrides require an external state')
            if epsilon_reg is not None:
                if epsilon is not None or squeezing_db is not None:
                    raise ValueError('epsilon_reg is only for ideal inputs')
                epsilon = epsilon_reg
            self._generate(
                state,
                squeezing_db,
                epsilon,
                amp_cutoff,
                cutoff,
                orthonormalize,
                backend,
                target_accuracy,
                strict_precision,
            )
            self.metadata['regularized'] = epsilon_reg is not None
        else:
            if (
                any(x is not None for x in (squeezing_db, epsilon, epsilon_reg, cutoff, target_accuracy))
                or orthonormalize
            ):
                raise ValueError('Cannot change damping, cutoff, accuracy or encoding of an external input')
            if (record := _tomography_record(state)) is not None:
                if probability is not None or event is not None:
                    raise ValueError('Use the preparation record supplied by tomography')
                state = record.for_qec()
                self.metadata.update(record.metadata)
                probability = record.probability
            else:
                self.metadata.update(event=event)
            probability = self._external(state, backend, probability, frequencies)
        self.metadata['backend'] = self.backend
        if isinstance(self.state, BosonicState):
            self._unit_scale = unit_scale()
            # Keep calibration on the wrapper when retaining a caller's native object.
            if self.state is not state:
                self.state._gkp_scale = self._unit_scale
            if isinstance(self.state, QECBosonicState):
                remember_readout(self.state)
        self.register_buffer('probability', probability)
        if isinstance(self.state, BargmannState) and self.state.den_mat:
            self.register_load_state_dict_post_hook(_restore_tomography)

    @classmethod
    def batch(cls, states: list[str | tuple] | tuple | torch.Tensor, **kwargs) -> 'GKPResource':
        """Prepare normalized probes on a shared grid from labels or (batch, 2) Bloch angles in radians."""
        if isinstance(states, torch.Tensor):
            return cls(states, **kwargs)
        if not isinstance(states, (list, tuple)) or not states:
            raise ValueError('Expected a nonempty sequence of qubit probes')
        return cls(list(states), **kwargs)

    @property
    def backend(self) -> str:
        """The actual representation, including the analytic ideal tracker."""
        if isinstance(self.state, IdealGKPState):
            return 'ideal'
        return 'bosonic' if isinstance(self.state, BosonicState) else 'bargmann'

    def _generate(self, label, db, epsilon, threshold, cutoff, ortho, backend, target, strict_precision):
        batch = isinstance(label, (list, torch.Tensor))
        labels = label if isinstance(label, list) else [label]
        params = [db, epsilon, label]
        params.extend(x for item in labels if isinstance(item, tuple) for x in item)
        devices = {x.device for x in params if isinstance(x, torch.Tensor)}
        if len(devices) > 1:
            raise ValueError('Resource parameters must share a device')
        device = next(iter(devices), None)
        ket = logical_batch(label, device) if batch else logical_ket(label, device)
        # Keep calibration independent of live optimization parameters and their graphs.
        if isinstance(label, torch.Tensor):
            saved = label.detach().clone()
        else:
            saved = [
                tuple(x.detach().clone() if torch.is_tensor(x) else x for x in v) if isinstance(v, tuple) else v
                for v in labels
            ]
            if not batch:
                saved = saved[0]
        self.metadata.update(label=saved, frequencies=_QUNAUGHT if ket is None else _SQUARE)
        if epsilon is None and db is None:
            if (
                backend in ('bargmann', 'bosonic')
                or ortho
                or batch
                or target is not None
                or self.metadata['task'] != 'state'
            ):
                raise ValueError('An ideal grid requires explicit epsilon_reg for finite-energy calculations')
            self.state = IdealGKPState(ket)
            return
        if ket is None and ortho:
            raise ValueError('A qunaught has no logical qubit basis')
        eps = damping(db, epsilon, device)
        self.state = prepare_grid(
            ket,
            eps,
            backend=backend or 'bargmann',
            task=self.metadata['task'],
            amp_cutoff=threshold,
            cutoff=cutoff,
            orthonormalize=ortho,
            target_accuracy=target,
            max_memory=self.max_memory,
            metadata=self.metadata,
            strict_precision=strict_precision,
        )
        self.state._gkp_frequencies = self.metadata['frequencies']
        self.state._gkp_finite = True
        self.state._max_memory = self.max_memory
        damping_value = eps.detach().item()
        self.metadata.update(
            epsilon=damping_value,
            squeezing_db=-10 * math.log10(math.tanh(damping_value)),
            orthonormalize=ortho,
            requested_amp_cutoff=threshold,
            preparation_dtype=eps.dtype,
        )

    def _external(self, state, backend, probability, frequencies):
        if not isinstance(state, (BargmannState, BosonicState)) or state.nmode != 1:
            raise ValueError('Expected a single-mode Bargmann or Bosonic resource')
        if frequencies is None:
            frequencies = getattr(state, '_gkp_frequencies', _SQUARE)
        if (
            not isinstance(frequencies, (tuple, list))
            or len(frequencies) != 2
            or not all(isinstance(x, (float, int)) and math.isfinite(x) and x > 0 for x in frequencies)
        ):
            raise ValueError('Specify two finite positive stabilizer frequencies')
        self.metadata['frequencies'] = tuple(float(x) for x in frequencies)
        bosonic = isinstance(state, BosonicState)
        inherited = getattr(state, '_max_memory', None)
        self.max_memory = _min_memory(self.max_memory, inherited)
        if bosonic:
            check_units(state)
            norm = _check_bosonic(state)
        else:
            native = as_qec(state)
            if (
                self.max_memory is not None
                and not state.den_mat
                and (backend == 'bosonic' or (not native._is_gkp_grid() and native._fock_input() is None))
            ):
                native._check_product(True, self.max_memory)
            norm = native.norm()
        tol = max(1e-6 if bosonic else 1e-9, 100 * torch.finfo(norm.dtype).eps)
        if not torch.allclose(norm, torch.ones_like(norm), atol=tol, rtol=0):
            raise ValueError('External resources must be normalized')
        self.metadata['normalization_error'] = (norm - 1).abs().max().item()
        self.metadata['aux_shape'] = () if bosonic else state.polyexp.aux_shape
        self.state = state
        if bosonic and (backend in (None, 'bargmann') or self.metadata['task'] == 'fock'):
            self.state = self.to_dm('import')
        elif not bosonic and backend == 'bosonic':
            self.state = bargmann_to_bosonic(state, max_memory=self.max_memory)
            self.conversions.append(
                ('dm' if state.den_mat else 'ket', 'bosonic', 'import', state.polyexp.nlin, self.state.weight.shape[1])
            )
        calibrated = self.metadata['frequencies']
        if self.state is state and (
            calibrated != getattr(state, '_gkp_frequencies', _SQUARE) or self.max_memory != inherited
        ):
            # Attach per-resource options to a wrapper, never to another caller's state.
            if bosonic:
                self.state = QECBosonicState([state.cov, state.mean, state.weight], cutoff=state.cutoff)
                self.state._gkp_finite = getattr(state, '_gkp_finite', False)
                if fields := getattr(state, '_loss_fields', None):
                    self.state._loss_fields = fields
            else:
                self.state = native._reindexed(state.polyexp)
        if self.state is not state:
            self.state._gkp_frequencies = calibrated
            self.state._max_memory = self.max_memory
        if probability is not None:
            if torch.as_tensor(probability).is_complex():
                raise ValueError('Preparation probability must be real')
            probability = torch.as_tensor(probability, dtype=norm.real.dtype, device=norm.device)
            if probability.ndim == 0:
                probability = probability.expand_as(norm).clone()
            if probability.shape != norm.shape or not ((probability > 0) & (probability <= 1)).all():
                raise ValueError('Expected one preparation probability per batch element in (0, 1]')
        return probability

    def estimate_dm_bytes(self) -> int:
        """Return the size of a dense equivalent Bargmann density kernel without constructing it."""
        if isinstance(self.state, IdealGKPState):
            raise ValueError('Prepare the ideal grid with epsilon_reg first')
        if isinstance(self.state, BosonicState):
            return _bosonic_dm_bytes(self.state)
        return as_qec(self.state).estimate_dm_bytes()

    def to_dm(self, reason: str = 'explicit', *, max_memory: int | str | None = None) -> BargmannState:
        """Get a Bargmann density without replacing the source.

        Successful promotions append to ``conversions``. The transient
        ``last_conversion`` also reports failed attempts and unchanged inputs.
        """
        state = self.state
        bosonic = isinstance(state, BosonicState)
        if isinstance(state, IdealGKPState):
            source, terms = 'ideal', None
        elif bosonic:
            source, terms = 'bosonic', state.weight.shape[-1]
        else:
            source, terms = 'dm' if state.den_mat else 'ket', state.polyexp.nlin
        report = dict(stage='resource.to_dm', source=source, target='dm', reason=reason, input_components=terms)
        self.last_conversion = report
        try:
            if source == 'ideal':
                raise ValueError('An ideal resource has no density kernel. Prepare it with epsilon_reg')
            budget = _min_memory(self.max_memory, _memory_bytes(max_memory))
            if bosonic:
                check_units(state, self._unit_scale)
                dm = bosonic_to_bargmann(state, max_memory=budget)
            else:
                dm = state if state.den_mat else as_qec(state).to_dm(max_memory=budget)
        except (MemoryError, ValueError, RuntimeError) as exc:
            report.update(_conversion_failure(exc))
            raise
        report.update(status='unchanged' if dm is state else 'success', output_components=dm.polyexp.nlin)
        if dm is not state:
            self.conversions.append((source, 'dm', reason, terms, dm.polyexp.nlin))
        return dm

    def for_circuit(self, *, loss: bool = False) -> BargmannState | BosonicState:
        """Return a native circuit input, promoting only a Bargmann ket for a lossy circuit."""
        if isinstance(self.state, IdealGKPState):
            raise ValueError('A native circuit requires explicit epsilon_reg for an ideal grid')
        saved = getattr(self.state, '_tomography', None)
        if saved is not None and not _aligned_square(saved[1]):
            raise ValueError('QEC requires an aligned square lattice')
        if loss and isinstance(self.state, BargmannState):
            return self.to_dm('loss')
        if isinstance(self.state, BosonicState):
            check_units(self.state, self._unit_scale)
        return self.state

    def precision_status(self) -> dict:
        """Report the preparation and current real dtypes of a generated grid.

        A reduced dtype can invalidate the preparation error even without underflow.
        Rebuilding in double precision is required to recover lost digits. This check
        observes the current native buffers and casts made through the wrapper.
        External inputs and older records can have an unknown preparation dtype.

        Example:
            >>> source = GKPResource('0', squeezing_db=20, backend='auto', strict_precision=True)
            >>> source.precision_status()['precision_limited']
            False
            >>> source.float().double().precision_status()['requires_recheck']
            True
        """
        source = self.metadata.get('preparation_dtype')
        current = None if self.backend == 'ideal' else next(self.state.buffers()).real.dtype
        limited = self.metadata.get('precision_limited', False)
        reduced = self.metadata.get('precision_reduced', False) or (source is not None and current != source)
        return {
            'preparation_dtype': source,
            'current_dtype': current,
            'precision_limited': limited,
            'precision_reduced': reduced,
            'requires_recheck': limited or reduced,
        }

    def quality(self, *, frequencies: tuple[float, float] | torch.Tensor | None = None) -> dict:
        """Return diagnostics using the prepared lattice or explicit calibrated frequencies."""
        if isinstance(self.state, IdealGKPState):
            return dict.fromkeys(('stabilizers', 'peak_std', 'squeezing_db', 'photon_mean', 'photon_var'))
        return gkp_quality(
            self.for_circuit(), frequencies=self.metadata['frequencies'] if frequencies is None else frequencies
        )

    def get_extra_state(self) -> dict:
        """Persist the preparation and lattice data alongside the optical tensors."""
        metadata = self.metadata.copy()
        if self.precision_status()['precision_reduced']:
            metadata['precision_reduced'] = True
        return {
            'version': 1,
            'has_probability': self.probability is not None,
            'metadata': metadata,
            'conversions': list(self.conversions),
            'max_memory': self.max_memory,
            'cutoff': getattr(self.state, 'cutoff', None),
            'grid': isinstance(self.state, QECBargmannState) and self.state._is_gkp_grid(),
            'finite': getattr(self.state, '_gkp_finite', False),
            'den_mat': getattr(self.state, 'den_mat', None),
            'unit_scale': self._unit_scale,
        }

    def _check_record(self, record: dict) -> None:
        if record.get('version') != 1 or record['metadata']['backend'] != self.backend:
            raise ValueError('Incompatible GKP checkpoint version or backend')
        if record['den_mat'] != getattr(self.state, 'den_mat', None):
            raise ValueError('GKP checkpoint ket/density mismatch')

    def set_extra_state(self, record: dict) -> None:
        """Restore a record into a compatible native representation."""
        self._check_record(record)
        self.metadata = record['metadata'].copy()
        self.conversions = list(record['conversions'])
        self.last_conversion = None
        self.max_memory = _min_memory(self.max_memory, record['max_memory'])
        if not isinstance(self.state, IdealGKPState):
            self.state.cutoff = record['cutoff']
            self.state._gkp_frequencies = self.metadata['frequencies']
            self.state._gkp_finite = record['finite']
            self.state._max_memory = self.max_memory
        if isinstance(self.state, BargmannState):
            self.state._gkp_grid = record['grid']
            # The incoming record supersedes the receiving kernel's provenance.
            self.state.__dict__.pop('_tomography', None)
        if isinstance(self.state, BosonicState):
            self._unit_scale = record['unit_scale']
            if hasattr(self.state, '_gkp_scale'):
                self.state._gkp_scale = self._unit_scale

    @staticmethod
    def _check_probability(probability: torch.Tensor, dtype: torch.dtype, prefix: str = '') -> None:
        if not probability.is_floating_point() or not dtype.is_floating_point:
            raise ValueError(f'{prefix}probability must be a real floating-point tensor')
        if not ((probability > 0) & (probability <= 1) & (probability.to(dtype) > 0)).all():
            raise ValueError(f'{prefix}probability must stay in (0, 1] at {dtype} precision')

    def _check_probability_cast(self, fn):
        p = self.probability
        if p is not None:
            dtype = fn(p.new_empty(0)).dtype
            if dtype != p.dtype:
                self._check_probability(p, dtype)

    def _apply(self, fn):
        self._check_probability_cast(fn)
        # A plain receiving module may have loaded a protected QEC checkpoint.
        if isinstance(self.state, BosonicState) and not (
            isinstance(self.state, QECBosonicState) and self.state._gkp_finite
        ):
            as_qec(self.state)._check_cast(fn)
        elif (
            isinstance(self.state, BargmannState)
            and not isinstance(self.state, QECBargmannState)
            and getattr(self.state, '_gkp_finite', False)
        ):
            c = self.state.coeff_c
            as_qec(self.state)._check_comb_precision(c, fn(c.real.new_empty(0)).real.dtype)
        reduced = self.precision_status()['precision_reduced']
        result = super()._apply(fn)
        if reduced or self.precision_status()['precision_reduced']:
            self.metadata['precision_reduced'] = True
            if not reduced and 'target_accuracy' in self.metadata:
                warnings.warn(
                    'Precision reduced. estimated_error describes preparation only. Recheck the current diagnostics.',
                    RuntimeWarning,
                    stacklevel=3,
                )
        return result

    def _check_checkpoint(self, state_dict, prefix, assign):
        record = state_dict.get(prefix + '_extra_state')
        if record is not None:
            self._check_record(record)
        finite = record['finite'] if record is not None else getattr(self.state, '_gkp_finite', False)
        check_buffers(self.state, state_dict, prefix + 'state.', assign, finite)
        check_buffers(self, state_dict, prefix, assign)
        probability = state_dict.get(prefix + 'probability')
        if probability is not None:
            # A missing optional buffer is allocated in the receiving state's precision.
            target = self.probability if self.probability is not None else next(self.state.buffers()).real
            self._check_probability(probability, probability.dtype if assign else target.dtype, prefix)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, *args):
        assign = local_metadata.get('assign_to_params_buffers', False)
        self._check_checkpoint(state_dict, prefix, assign)
        prepare_buffers(self.state, state_dict, prefix + 'state.', assign)
        prepare_buffers(self, state_dict, prefix, assign)
        complete = all(prefix + 'state.' + name in state_dict for name, _ in self.state.named_buffers(recurse=False))
        record = state_dict.get(prefix + '_extra_state')
        if complete and record is None:
            warnings.warn('Legacy GKP checkpoint lacks calibration. Keeping the receiving metadata.', stacklevel=3)
            state_dict[prefix + '_extra_state'] = self.get_extra_state()
        # Only a complete snapshot can reset the rate to unknown. PyTorch also
        # visits omitted factors, whose existing rates must remain untouched.
        key = prefix + 'probability'
        if key in state_dict and self.probability is None:
            ref = next(self.state.buffers())
            self.probability = ref.real.new_empty(state_dict[key].shape)
        elif key not in state_dict:
            if record is not None and record.get('has_probability'):
                if self.probability is None and strict:
                    missing_keys.append(key)
            elif complete:
                self.probability = None
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, *args)
