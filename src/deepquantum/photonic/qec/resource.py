"""Single-mode resources for photonic GKP error correction."""

import math
import warnings
from typing import Any

import torch
from torch import nn

import deepquantum.photonic as dqp

from ..bargmann import BargmannPolyExp
from ..gate import Displacement
from ..state import BargmannState, BosonicState
from ._grid import damped_comb, damping, logical_ket
from .bridge import bosonic_to_bargmann
from .ideal import IdealGKPState
from .tomography import TomographyRecord


def gkp_quality(state: BargmannState, *, frequencies: tuple[float, float] = (2 * math.sqrt(math.pi),) * 2) -> dict:
    r"""Measure grid stabilizers and energy without a Fock readout cutoff.

    Args:
        state: Normalized single-mode resource, optionally batched.
        frequencies: Frequencies of the q and p modular observables in canonical units
            (vacuum variance 1/2). For square qubits both are :math:`2\sqrt{\pi}`.
            Use the appropriate calibrated pair for other lattices.

    Returns:
        Complex expectations of exp(i k q) and exp(i k p), equivalent Gaussian
        peak standard deviations and squeezing in dB, all in (batch, 2) order,
        plus photon-number moments. Widths refer to the original axes. Squeezing
        uses the equivalent square grid (geometric mean frequency) for rectangular
        inputs. Vanishing contrast gives infinite effective width.
    """
    if state.nmode != 1:
        raise ValueError('Grid diagnostics require one mode')
    dm = state.to_dm()
    freq = dm.vec_b.real.new_tensor(frequencies)
    if freq.shape != (2,) or not torch.isfinite(freq).all() or (freq <= 0).any():
        raise ValueError('Specify two finite positive stabilizer frequencies')
    values = []
    # Trace rho D(alpha), contracting only one displacement, not D rho D†.
    for k, phase in zip(freq, (math.pi / 2, math.pi), strict=True):
        kernel = Displacement([k / math.sqrt(2), k.new_tensor(phase)]).get_bargmann()
        joint = dm.polyexp.tensor_product(kernel)
        values.append(joint.contract([(0, 3), (1, 2)]).evaluate())
    stabilizers = torch.stack(values, -1)
    contrast = stabilizers.abs()
    if not torch.isfinite(contrast).all() or (contrast > 1 + 100 * torch.finfo(freq.dtype).eps).any():
        raise ValueError('Invalid stabilizer magnitude. Check normalization and numerical precision')
    log_width = -2 * contrast.clamp_max(1).log()
    mean, var = dm.photon_number_mean_var()
    return {
        'stabilizers': stabilizers,
        'peak_std': log_width.sqrt() / freq,
        'squeezing_db': -10 * torch.log10(2 * log_width / freq.prod()),
        'photon_mean': mean,
        'photon_var': var,
    }


class GKPResource(nn.Module):
    r"""Prepare a single GKP resource, retaining the native state and preparation record.

    Pass ``resource.state`` to ``QumodeCircuit`` for finite-energy inputs. An ideal grid
    can only be used for analytic tracking. Use ``epsilon_reg`` to explicitly regularize
    it at preparation. The factory does not change global photonic units. Set
    ``dqp.set_hbar(1)`` and ``dqp.set_kappa(2**-0.5)`` for canonical q and p readouts.

    Damped combs use complex128. Move these resources to the desired device
    without downcasting. The resource rejects unsafe conversions before mutation.

    Args:
        state: Logical label ('0', '1', '+', '-', '+i', '-i'), 'qunaught', or a Bloch
            pair (theta, phi) with amplitudes (cos(theta/2), exp(-i phi) sin(theta/2)), as in GKPState.
            Also accepts normalized Bargmann or Bosonic states and aligned tomography records.
        squeezing_db: Nominal peak squeezing S, with tanh(epsilon) = 10**(-S/10).
        epsilon: Finite energy damping. Omit both energy parameters for an ideal grid.
        amp_cutoff: Minimum relative envelope amplitude for comb peaks.
        cutoff: Default finite Fock readout dimension for generated states.
        orthonormalize: Use symmetric orthonormalization of the damped logical basis.
        force_bargmann: Require an optical state instead of an ideal tracker.
        epsilon_reg: Explicit positive damping when regularizing an ideal input.
        probability: Preparation probability returned by ``post_select``, or None if unknown.
        event: Photon-count pattern or other source-side record for an external state.

    Example:
        >>> resource = GKPResource('+i', squeezing_db=10, orthonormalize=True)
        >>> resource.state.to_fock(20).shape
        torch.Size([1, 20])
    """

    def __init__(
        self,
        state: str | tuple | BargmannState | BosonicState | TomographyRecord = '0',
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
    ) -> None:
        super().__init__()
        self.metadata: dict[str, Any] = {'hbar': dqp.hbar, 'kappa': dqp.kappa}
        self.conversions = []
        if isinstance(state, (str, tuple)):
            if cutoff is not None and (not isinstance(cutoff, int) or cutoff < 1):
                raise ValueError('cutoff must be a positive integer')
            if probability is not None or event is not None:
                raise ValueError('Preparation records require an external state')
            if epsilon_reg is not None:
                if epsilon is not None or squeezing_db is not None:
                    raise ValueError('epsilon_reg is only for ideal inputs')
                epsilon = epsilon_reg
            self.metadata.update(label=state, regularized=epsilon_reg is not None)
            params = (squeezing_db, epsilon, *(state if isinstance(state, tuple) else ()))
            devices = {x.device for x in params if isinstance(x, torch.Tensor)}
            if len(devices) > 1:
                raise ValueError('Resource parameters must share a device')
            device = next(iter(devices), None)
            if epsilon is None and squeezing_db is None:
                if force_bargmann or orthonormalize:
                    raise ValueError('An ideal grid requires explicit epsilon_reg for finite-energy calculations')
                self.state = IdealGKPState(logical_ket(state, device))
            else:
                eps = damping(squeezing_db, epsilon, device)
                ket = logical_ket(state, eps.device)
                if ket is None and orthonormalize:
                    raise ValueError('A qunaught has no logical qubit basis')
                self.state, limited = damped_comb(ket, eps, amp_cutoff, cutoff, orthonormalize)
                self.metadata.update(
                    epsilon=eps.detach().item(),
                    squeezing_db=-10 * math.log10(eps.tanh().detach().item()),
                    amp_cutoff=amp_cutoff,
                    precision_limited=limited,
                    components=self.state.polyexp.nlin,
                    orthonormalize=orthonormalize,
                )
        else:
            if any(x is not None for x in (squeezing_db, epsilon, epsilon_reg, cutoff)) or orthonormalize:
                raise ValueError('Cannot change damping, cutoff or encoding of an external input')
            if isinstance(state, TomographyRecord):
                if probability is not None or event is not None:
                    raise ValueError('Use the preparation record supplied by tomography')
                self.metadata.update(state.metadata)
                probability = state.probability
                state = state.for_qec()
            else:
                self.metadata.update(event=event)
            from_bosonic = isinstance(state, BosonicState)
            if from_bosonic:
                self.conversions.append(('bosonic', 'dm', 'import', state.weight.shape[-1], state.weight.shape[-1]))
                state = bosonic_to_bargmann(state)
            if not isinstance(state, BargmannState) or state.nmode != 1:
                raise ValueError('Expected a single-mode Bargmann or Bosonic resource')
            # Validate the native kernel, including auxiliary derivatives, without re-expanding it.
            norm = state.norm()
            # GKPState weights can already have been normalized in single precision.
            tol = max(1e-6 if from_bosonic else 1e-9, 100 * torch.finfo(norm.dtype).eps)
            self.metadata.update(normalization_error=(norm - 1).abs().max().item(), aux_shape=state.polyexp.aux_shape)
            if not torch.allclose(norm, torch.ones_like(norm), atol=tol, rtol=0):
                raise ValueError('External resources must be normalized')
            self.state = state
            if probability is not None:
                if torch.as_tensor(probability).is_complex():
                    raise ValueError('Preparation probability must be real')
                probability = torch.as_tensor(probability, dtype=norm.dtype, device=norm.device)
                if probability.ndim == 0:
                    probability = probability.expand_as(norm)
                if probability.shape != norm.shape or not ((probability > 0) & (probability <= 1)).all():
                    raise ValueError('Expected one preparation probability per batch element in (0, 1]')
        self.register_buffer('probability', probability)

    def _apply(self, fn: Any) -> 'GKPResource':
        if 'components' in self.metadata and isinstance(self.state, BargmannState) and not self.state.den_mat:
            # A ket coefficient and its conjugate must survive the outer product.
            coeff = self.state.coeff_c
            target = fn(coeff.real.new_empty(0)).real.dtype
            tiny = torch.finfo(target).tiny
            if tiny > torch.finfo(coeff.real.dtype).tiny and ((coeff != 0) & (coeff.abs() < math.sqrt(tiny))).any():
                raise ValueError('Comb coefficients would underflow. Keep the resource in double precision')
        return super()._apply(fn)

    def to_dm(self, reason: str = 'explicit') -> BargmannState:
        """Get the density kernel for a channel, logging promotions without changing the input."""
        if isinstance(self.state, IdealGKPState):
            raise ValueError('An ideal resource has no density kernel. Prepare it with epsilon_reg')
        dm = self.state.to_dm()
        if not self.state.den_mat:
            self.conversions.append(('ket', 'dm', reason, self.state.polyexp.nlin, dm.polyexp.nlin))
        return dm

    def quality(self) -> dict:
        """Return measured diagnostics, or unavailable values for ideal infinite-energy grids."""
        if isinstance(self.state, IdealGKPState):
            return dict.fromkeys(('stabilizers', 'peak_std', 'squeezing_db', 'photon_mean', 'photon_var'))
        if self.metadata.get('label') == 'qunaught':
            return gkp_quality(self.state, frequencies=(math.sqrt(2 * math.pi),) * 2)
        return gkp_quality(self.state)


def gkp_bell(
    squeezing_db: float | torch.Tensor | tuple,
    *,
    method: str = 'qunaught_bs',
    amp_cutoff: float = 1e-4,
    cutoff: int | None = None,
) -> BargmannState:
    """Prepare a two-mode Bell resource using the native optical Bargmann gates.

    Args:
        squeezing_db: One nominal squeezing or a pair in input mode order.
        method: 'qunaught_bs' mixes two qunaughts on a balanced beam splitter.
            'controlled' prepares the plus state by a Fourier transform of zero
            and couples it to another zero with a unit-gain optical SUM.
        amp_cutoff: Relative peak threshold for each input comb. Joint peaks
            outside double precision are also removed with a warning.
        cutoff: Default Fock readout dimension per mode.

    Returns:
        A normalized two-mode Bargmann ket. The preparation circuits agree in
        the ideal limit but generally have different finite-energy envelopes.
    """
    if method not in ('qunaught_bs', 'controlled'):
        raise ValueError("Expected 'qunaught_bs' or 'controlled'")
    label = 'qunaught' if method == 'qunaught_bs' else '0'
    levels = squeezing_db if isinstance(squeezing_db, tuple) else (squeezing_db, squeezing_db)
    if len(levels) != 2 or any(db is None for db in levels):
        raise ValueError('Specify a squeezing level or a pair of squeezing levels')
    devices = {db.device for db in levels if isinstance(db, torch.Tensor)}
    if len(devices) > 1:
        raise ValueError('Bell inputs must share a device')
    device = next(iter(devices), None)
    left, right = [
        GKPResource(label, squeezing_db=db, amp_cutoff=amp_cutoff, cutoff=cutoff).to(device).state for db in levels
    ]
    pair = left.tensor_product(right)
    # The two individually representable combs may have unrepresentable corner
    # terms in their outer product. Both have real positive vacuum amplitudes.
    keep = pair.coeff_c[0].abs() > math.sqrt(torch.finfo(pair.vec_b.real.dtype).tiny) * 100
    if not keep.all():
        warnings.warn(
            f'Bell comb truncated by double precision. Kept {keep.sum().item()} of {keep.numel()} components',
            RuntimeWarning,
            stacklevel=2,
        )
        terms = BargmannPolyExp(pair.mat_a[:, keep], pair.vec_b[:, keep], pair.coeff_c[:, keep])
        pair = BargmannState(terms, cutoff=cutoff)
        pair = pair._normalize(pair.norm())
    circuit = dqp.QumodeCircuit(2, pair)
    zero = pair.vec_b.real.new_zeros(())
    if method == 'qunaught_bs':
        circuit.bs([0, 1], [zero + math.pi / 4, zero])
    else:
        # ControlledX's BS--squeezing--BS decomposition, retaining a pure ket.
        circuit.ps(0, zero + math.pi / 2)
        r = -torch.asinh(zero + 0.5)
        theta = torch.atan2(-1 / r.cosh(), -r.tanh()) / 2
        circuit.bs([0, 1], [theta, zero])
        circuit.s(0, r, zero)
        circuit.s(1, -r, zero)
        circuit.bs([0, 1], [theta + math.pi / 2, zero])
    return circuit()
