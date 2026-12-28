"""Hardware plugins for photonic circuits."""

from collections import defaultdict
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from torch import nn
from torch.func import functional_call

import deepquantum.photonic as dqp

from .channel import DisplacementChannel, OPA, PhotonLoss, _loss_to_theta, _vacuum_loss_coefficients
from .gate import (
    BeamSplitter,
    BeamSplitterPhi,
    BeamSplitterSingle,
    BeamSplitterTheta,
    ControlledX,
    ControlledZ,
    CrossKerr,
    CubicPhase,
    Displacement,
    DisplacementMomentum,
    DisplacementPosition,
    Kerr,
    MZI,
    PhaseShift,
    QuadraticPhase,
    Squeezing,
    Squeezing2,
)
from .measurement import Homodyne, _HomodyneSettings
from .operation import Delay, Operation
from .source import Submodes


def _register_scalar(module: nn.Module, name: str, value: float | torch.Tensor) -> None:
    if not isinstance(value, torch.Tensor):
        value = torch.tensor(value, dtype=torch.get_default_dtype())
    if isinstance(value, nn.Parameter):
        module.register_parameter(name, value)
    else:
        module.register_buffer(name, value)


def _check_scalar(value: torch.Tensor, name: str, low: float | None = None, high: float | None = None) -> None:
    if value.numel() != 1 or not value.is_floating_point() or not torch.isfinite(value).all():
        raise ValueError(f'{name} must be a finite real scalar.')
    if low is not None and (value < low).any():
        raise ValueError(f'{name} must be >= {low}.')
    if high is not None and (value > high).any():
        raise ValueError(f'{name} must be <= {high}.')


@dataclass(frozen=True)
class _HardwareRun:
    """Execution context with a cache of random samples."""

    backend: str
    generator: torch.Generator | None
    wires: tuple[int, ...]
    nmode: int
    basis: bool = False
    cache: dict = field(default_factory=dict)
    cache_key: tuple | None = None


class Loss(nn.Module):
    r"""Photon loss specified by power transmittance or loss in dB.

    Fixed loss uses the supplied power or dB coordinate. The optimizer uses the loss angle
    with power transmittance :math:`t=\cos^2(\theta/2)`.

    Args:
        t: The power transmittance. Specify exactly one of ``t`` and ``db``. Default: ``None``
        db: The power loss in dB. Default: ``None``
        requires_grad: Whether the parameter is ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        t: float | torch.Tensor | None = None,
        *,
        db: float | torch.Tensor | None = None,
        requires_grad: bool = False,
    ) -> None:
        super().__init__()
        if (t is None) == (db is None):
            raise ValueError('Specify exactly one of t and db.')
        value = t if db is None else db
        if not isinstance(value, torch.Tensor):
            value = torch.tensor(value, dtype=torch.get_default_dtype())
        convention = 't' if db is None else 'db'
        _check_scalar(value, convention, 0, 1 if db is None else None)
        self.convention = 'theta' if requires_grad else convention
        if requires_grad:
            self.theta = nn.Parameter(_loss_to_theta(value, convention))
        else:
            self.register_buffer('calibration', value)

    def __getattr__(self, name: str) -> Any:
        if name == 'theta' and self.convention != 'theta':
            return _loss_to_theta(self.calibration, self.convention)
        return super().__getattr__(name)

    @property
    def t(self) -> torch.Tensor:
        """Transmittance."""
        if self.convention != 'theta':
            return self.calibration if self.convention == 't' else 10 ** (-self.calibration / 10)
        return torch.cos(self.theta / 2) ** 2

    @property
    def db(self) -> torch.Tensor:
        """Photon loss in dB."""
        return -10 * torch.log10(self.t)

    def forward(self, state: Any, run: _HardwareRun) -> Any:
        """Apply loss to the bound modes."""
        control = self.theta if self.convention == 'theta' else self.calibration
        if run.backend in ('gaussian', 'bosonic'):
            nmode, cutoff = state[0].shape[-1] // 2, 2
            control = control.to(state[0])
        elif run.backend == 'bargmann':
            nmode, cutoff = state.nmode, state.cutoff
            control = control.to(state.mat_a.real)
        elif run.backend == 'fock':
            nmode, cutoff = run.nmode, 2
            if not run.basis:
                if not isinstance(state, torch.Tensor) or state.ndim != 2 * nmode + 1:
                    raise NotImplementedError('Fock state tensor loss requires a density matrix (den_mat=True).')
                cutoff = state.shape[-1]
            if state is not None:
                control = control.to(state.real)
        else:
            raise NotImplementedError(f'Loss does not support backend {run.backend}.')
        channel = PhotonLoss(control, nmode=nmode, cutoff=cutoff, convention=self.convention)
        if run.basis:
            return PhotonLoss._apply_unitary(state, channel.gate.update_matrix(), run.wires, nmode)
        for wire in run.wires:
            channel.wires = [wire]
            state = channel(state)
        return state


class _Quantize(nn.Module):
    """Round a control on an unbounded step grid or the codes of a linear DAC."""

    step: torch.Tensor
    full_scale: torch.Tensor | None
    last_code: torch.Tensor

    def __init__(
        self, step: float | torch.Tensor | None, bits: int | None, full_scale: tuple[float, float] | None
    ) -> None:
        super().__init__()
        if step is not None and bits is None and full_scale is None:
            # Keep the calibration at full precision until the control dtype is known.
            if not isinstance(step, torch.Tensor):
                step = torch.tensor(step, dtype=torch.float64)
            _register_scalar(self, 'step', step)
            _check_scalar(self.step, 'step')
            if self.step <= 0:
                raise ValueError('step must be positive.')
            self.register_buffer('full_scale', None)
            return
        if step is not None or bits is None or full_scale is None:
            raise ValueError('Specify step alone or bits together with full_scale.')
        if isinstance(bits, bool) or not isinstance(bits, int) or not 1 <= bits <= 53:
            raise ValueError('bits must be an integer from 1 to 53 (the float64 code precision).')
        bounds = torch.as_tensor(full_scale, dtype=torch.float64)
        if bounds.shape != (2,):
            raise ValueError('full_scale must be a pair of lower and upper references.')
        spacing = (bounds[1] - bounds[0]) / (1 << bits)
        if not torch.isfinite(spacing) or spacing <= 0:
            raise ValueError('full_scale must give a finite positive DAC step.')
        self.register_buffer('full_scale', bounds)
        self.register_buffer('last_code', torch.tensor((1 << bits) - 1, dtype=torch.long))

    def forward(self, value: torch.Tensor, run: _HardwareRun) -> torch.Tensor:
        """Load the nearest grid value in the control's dtype and device."""
        if value.is_complex():
            raise TypeError('Parameter quantization requires a real control.')
        if not value.is_floating_point():
            value = value.to(torch.get_default_dtype())
        if self.full_scale is None:
            step = self.step.to(value).reshape(())
            return (value / step).round() * step
        # Compute the spacing after promotion so that small steps survive half-precision module casts.
        work = value.to(torch.float32 if value.device.type == 'mps' else torch.float64)
        low, high = self.full_scale.to(work).unbind()
        last_code = self.last_code.to(work)
        step = (high - low) / (last_code + 1)
        code = ((work.clamp(low, high) - low) / step).round().clamp_max(last_code)
        return (low + code * step).to(value)


class GaussianNoise(nn.Module):
    """Gaussian control noise with mean mu and standard deviation sigma.

    Each execution draws one sample per bound operation and parameter.
    Numeric ``sigma=0`` disables sampling. Tensor sigma supports gradients at zero.

    Args:
        mu: The mean offset. Default: 0
        sigma: The standard deviation. Default: 0.1
    """

    def __init__(self, mu: float | torch.Tensor = 0, sigma: float | torch.Tensor = 0.1) -> None:
        super().__init__()
        _register_scalar(self, 'mu', mu)
        _check_scalar(self.mu, 'mu')
        if not isinstance(sigma, torch.Tensor) and sigma == 0:
            self.register_buffer('sigma', None)
        else:
            _register_scalar(self, 'sigma', sigma)
            _check_scalar(self.sigma, 'sigma', 0)

    def forward(self, value: torch.Tensor, run: _HardwareRun) -> torch.Tensor:
        """Perturb a parameter without modifying its nominal value."""
        if value.is_complex():
            raise TypeError('Gaussian parameter noise requires a real control.')
        if not value.is_floating_point():
            value = value.to(torch.get_default_dtype())
        value = value + self.mu.to(value).reshape(())
        if self.sigma is None:
            return value
        key = (run.cache_key, self)
        if key not in run.cache:
            device = value.device if run.generator is None else run.generator.device
            run.cache[key] = torch.randn((), dtype=value.dtype, device=device, generator=run.generator).to(value.device)
        return value + self.sigma.to(value).reshape(()) * run.cache[key]


class _HomodyneReadout(nn.Module):
    """Calibrated affine readout with independent Gaussian electronic noise."""

    def __init__(
        self, gain: float | torch.Tensor = 1.0, bias: float | torch.Tensor = 0.0, noise_var: float | torch.Tensor = 0.0
    ) -> None:
        super().__init__()
        for name, value in [('gain', gain), ('bias', bias), ('noise_var', noise_var)]:
            _register_scalar(self, name, value)
            _check_scalar(getattr(self, name), name, 0 if name == 'noise_var' else None)
        if (self.gain == 0).any():
            raise ValueError('gain must be nonzero.')
        self._no_noise = not self.noise_var.requires_grad and bool((self.noise_var == 0).all())

    def forward(self, samples: torch.Tensor, run: _HardwareRun) -> torch.Tensor:
        """Convert quadrature samples to output units, drawing electronic noise per shot."""
        output = self.gain.to(samples).reshape(()) * samples + self.bias.to(samples).reshape(())
        if not self._no_noise:
            device = samples.device if run.generator is None else run.generator.device
            noise = torch.randn(samples.shape, dtype=samples.dtype, device=device, generator=run.generator)
            output = output + self.noise_var.to(samples).reshape(()).sqrt() * noise.to(samples.device)
        return output

    def condition(
        self, state: torch.Tensor | list[torch.Tensor], op: Homodyne, overrides: dict[str, torch.Tensor]
    ) -> torch.Tensor | list[torch.Tensor]:
        """Condition on the noisy record itself, integrating out the unknown ideal outcome."""
        reference = state.real if isinstance(state, torch.Tensor) else state[0]
        gain, bias = self.gain.to(reference).reshape(()), self.bias.to(reference).reshape(())
        noise_var = None if self._no_noise else self.noise_var.to(reference).reshape(()) / gain.square()
        state = functional_call(op, overrides, (state,), {'noise_var': noise_var})
        op.samples = gain * op.samples + bias
        return state


class _PluginBinding(nn.Module):
    """Associate a plugin with a selection rule or specific operation objects."""

    def __init__(
        self,
        plugin: nn.Module,
        op_type: type[Operation] | tuple[type[Operation], ...] | None,
        wires: int | list[int] | None,
        where: str | None = None,
        parameter: str | dict[type[Operation], str | tuple[str, ...]] | None = None,
        bound_ops: frozenset[Operation] | None = None,
        delay: tuple[int | None, int | None] | None = None,
        index: int | None = None,
        required: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(plugin, nn.Module):
            raise TypeError('A hardware plugin must be an nn.Module.')
        if index is not None and (type(index) is not int or index < 0):
            raise ValueError('index must be a nonnegative integer or None.')
        if isinstance(wires, int):
            wires = [wires]
        if wires is not None:
            if not wires or any(type(w) is not int or w < 0 for w in wires) or len(set(wires)) != len(wires):
                raise ValueError('wires must contain distinct nonnegative integers.')
            wires = tuple(wires) if op_type is None else tuple(sorted(wires))
        self.plugin = plugin
        self.op_types = () if op_type is None else op_type if isinstance(op_type, tuple) else (op_type,)
        self.wires = wires
        self.where, self.parameter = where, parameter
        self.bound_ops = bound_ops  # Identity references; do not register the circuit's operations again.
        self.delay = delay  # (spatial wire, zero-based delay occurrence)
        self.index = index  # Occurrence among matches at the top level or within each selected delay.
        self.required = required

    def matches(self, op: Operation) -> bool:
        """Match operation identity when bound, otherwise exact type and unordered wires."""
        return (
            (self.bound_ops is None or op in self.bound_ops)
            and type(op) in self.op_types
            and (self.wires is None or set(self.wires) == set(op.wires))
        )

    def same_rule(self, other: '_PluginBinding') -> bool:
        """Compare selection, application point and plugin type."""
        return (
            type(self.plugin) is type(other.plugin)
            and set(self.op_types) == set(other.op_types)
            and self.wires == other.wires
            and self.where == other.where
            and self.parameter == other.parameter
            and self.bound_ops == other.bound_ops
            and self.delay == other.delay
            and self.index == other.index
            and self.required == other.required
        )

    def resolve(self, operators: Sequence[Operation]) -> list[tuple[int, ...]]:
        """Find operation locations (operator,) or (delay, inner gate) in the template."""
        if self.bound_ops is not None:
            locations = []
            for i, op in enumerate(operators):
                if isinstance(op, Delay):
                    locations.extend((i, j) for j, gate in enumerate(op.gates) if self.matches(gate))
                elif self.matches(op):
                    locations.append((i,))
            return locations
        if self.delay is None:
            locations = [(i,) for i, op in enumerate(operators) if self.matches(op)]
            return locations if self.index is None else locations[self.index : self.index + 1]
        wire, index = self.delay
        delays = [
            (i, op) for i, op in enumerate(operators) if isinstance(op, Delay) and (wire is None or wire in op.wires)
        ]
        if index is not None:
            delays = delays[index : index + 1]
        if self.where == 'loop_return':
            return [(i, len(op.gates) - 1) for i, op in delays if len(op.gates)]
        locations = []
        for i, op in delays:
            gates = [j for j, gate in enumerate(op.gates) if self.matches(gate)]
            if self.index is not None:
                gates = gates[self.index : self.index + 1]
            locations.extend((i, j) for j in gates)
        return locations

    def execution_wires(self, op: Operation, source: Operation) -> tuple[int, ...]:
        """Select the return port or all ports, including their mapped orthogonal basis modes."""
        wires = op.wires
        if self.where == 'loop_return':
            # The first physical port returns to the loop. Each port's basis wires are contiguous.
            wires = wires[: len(wires) // len(source.wires)]
        return tuple(wires)

    def forward(
        self,
        value: Any,
        run: _HardwareRun,
        op: Operation,
        parameter: str | None = None,
        source: Operation | None = None,
    ) -> Any:
        source = op if source is None else source
        run = replace(run, wires=self.execution_wires(op, source), cache_key=(self, source, parameter))
        return self.plugin(value, run)


@dataclass
class _ParameterConfig:
    model: 'HardwareModel'
    op_type: type[Operation] | tuple[type[Operation], ...]
    wires: int | list[int] | None
    parameter: str | dict[type[Operation], str]
    delay: tuple[int | None, int | None] | None = None
    index: int | None = None
    bound_ops: frozenset[Operation] | None = None

    def use(self, plugin: nn.Module, *, name: str | None = None) -> 'HardwareModel':
        """Bind a plugin implementing forward(parameter, run)."""
        return self.model._register(
            _PluginBinding(
                plugin,
                self.op_type,
                self.wires,
                parameter=self.parameter,
                delay=self.delay,
                index=self.index,
                bound_ops=self.bound_ops,
            ),
            name,
        )

    def gaussian(
        self, mu: float | torch.Tensor = 0, sigma: float | torch.Tensor = 0.1, *, name: str | None = None
    ) -> 'HardwareModel':
        """Add Gaussian parameter noise."""
        return self.use(GaussianNoise(mu, sigma), name=name)

    def quantize(
        self,
        step: float | torch.Tensor | None = None,
        *,
        bits: int | None = None,
        full_scale: tuple[float, float] | None = None,
        name: str | None = None,
    ) -> 'HardwareModel':
        """Set this control's loading grid in its native units. See ``HardwareModel.quantize``."""
        return self.use(_Quantize(step, bits, full_scale), name=name)


@dataclass
class _StateConfig:
    model: 'HardwareModel'
    where: str
    op_type: type[Operation] | None
    wires: int | list[int] | None
    delay: tuple[int | None, int | None] | None = None
    index: int | None = None
    bound_ops: frozenset[Operation] | None = None

    def use(self, plugin: nn.Module, *, name: str | None = None) -> 'HardwareModel':
        """Bind a plugin implementing forward(state, run)."""
        return self.model._register(
            _PluginBinding(
                plugin,
                self.op_type,
                self.wires,
                where=self.where,
                delay=self.delay,
                index=self.index,
                bound_ops=self.bound_ops,
            ),
            name,
        )

    def loss(
        self,
        t: float | torch.Tensor | None = None,
        *,
        db: float | torch.Tensor | None = None,
        requires_grad: bool = False,
        name: str | None = None,
    ) -> 'HardwareModel':
        """Add photon loss initialized by t or db, optionally training its internal theta."""
        return self.use(Loss(t, db=db, requires_grad=requires_grad), name=name)

    def submodes(self, coefficients: Any = None, *, name: str | None = None) -> 'HardwareModel':
        """Set normalized orthogonal-basis coefficients for each selected, already prepared spatial input."""
        if self.where != 'input' or self.op_type is not None:
            raise ValueError('Use input().submodes() for input states or s().submodes() for squeezing.')
        modes = coefficients if isinstance(coefficients, Submodes) else Submodes(coefficients)
        return self.use(modes, name=name)


@dataclass
class _OperationConfig:
    model: 'HardwareModel'
    op_type: type[Operation]
    wires: int | list[int] | None
    delay: tuple[int | None, int | None] | None = None
    index: int | None = None
    bound_ops: frozenset[Operation] | None = None

    def _parameter(self, name: str) -> _ParameterConfig:
        return _ParameterConfig(self.model, self.op_type, self.wires, name, self.delay, self.index, self.bound_ops)

    def gaussian(self, mu: float | torch.Tensor = 0, sigma: float | torch.Tensor = 0.1) -> 'HardwareModel':
        """Perturb all scalar controls of the selected gate type independently."""
        for parameter in _PARAMETERS[self.op_type]:
            self._parameter(parameter).gaussian(mu, sigma)
        return self.model

    @property
    def before(self) -> _StateConfig:
        """Before each selected gate."""
        return _StateConfig(self.model, 'before', self.op_type, self.wires, self.delay, self.index, self.bound_ops)

    @property
    def after(self) -> _StateConfig:
        """After each selected gate."""
        return _StateConfig(self.model, 'after', self.op_type, self.wires, self.delay, self.index, self.bound_ops)


class _PhaseConfig(_OperationConfig):
    @property
    def theta(self) -> _ParameterConfig:
        """Select theta."""
        return self._parameter('theta')


class _PhiConfig(_OperationConfig):
    @property
    def phi(self) -> _ParameterConfig:
        """Select phi."""
        return self._parameter('phi')


class _BeamSplitterConfig(_PhaseConfig, _PhiConfig):
    pass


class _CubicConfig(_OperationConfig):
    @property
    def gamma(self) -> _ParameterConfig:
        """Select the cubic phase strength."""
        return self._parameter('gamma')


class _KerrConfig(_OperationConfig):
    @property
    def kappa(self) -> _ParameterConfig:
        """Select the Kerr or cross-Kerr strength."""
        return self._parameter('kappa')


class _ModeConfig(_OperationConfig):
    def submodes(self, coefficients: Any, *, name: str | None = None) -> 'HardwareModel':
        """Set the addressed mode coefficients. See :class:`~deepquantum.photonic.source.Submodes`."""
        return self.model._register(
            _PluginBinding(
                coefficients if isinstance(coefficients, Submodes) else Submodes(coefficients),
                self.op_type,
                self.wires,
                where='modes',
                delay=self.delay,
                index=self.index,
                bound_ops=self.bound_ops,
            ),
            name,
        )


class _StrengthConfig(_ModeConfig):
    @property
    def s(self) -> _ParameterConfig:
        """Select the quadratic phase or controlled gate strength."""
        return self._parameter('s')


class _MagnitudeConfig(_OperationConfig):
    @property
    def r(self) -> _ParameterConfig:
        """Select squeezing or displacement magnitude."""
        return self._parameter('r')


class _AmplitudePhaseConfig(_MagnitudeConfig, _PhaseConfig, _ModeConfig):
    pass


class _SqueezingConfig(_AmplitudePhaseConfig):
    def submodes(
        self,
        coefficients: Any = None,
        *,
        relative_r: Any = None,
        relative_nbar: Any = None,
        name: str | None = None,
    ) -> 'HardwareModel':
        """Set mode coefficients and relative squeezing.

        Args:
            coefficients: Mode coefficients or a ``Submodes`` object. Default: ``None`` (the common orthogonal basis)
            relative_r: Squeezing ratios normalized by the first entry. Default: ``None``
            relative_nbar: Absolute vacuum-seeded photon numbers, corrected for loss, used to infer squeezing ratios.
                Cannot be combined with ``relative_r``. Default: ``None``
            name: The binding name. Default: ``None``
        """
        if relative_r is not None and relative_nbar is not None:
            raise ValueError('Specify either relative_r or relative_nbar, not both.')
        if isinstance(coefficients, Submodes):
            if relative_r is not None or relative_nbar is not None:
                raise ValueError('A Submodes object already specifies the squeezing ratios.')
            modes = coefficients
        elif relative_nbar is not None:
            modes = Submodes.from_nbar(relative_nbar, coefficients)
        else:
            modes = Submodes(coefficients, relative_r=relative_r)
        return super().submodes(modes, name=name)


class _OPAConfig(_SqueezingConfig):
    def submodes(self, coefficients: Any = None, *, relative_r: Any = None, name: str | None = None) -> 'HardwareModel':
        """Set fixed orthogonal gain modes with :math:`r_k=r q_k`, where :math:`q_k` is ``relative_r[k]``.

        Ratios are normalized by the first entry. All basis modes experience the
        same distributed loss, including modes with zero gain. This assumes
        mode-independent attenuation along the device. Output photon numbers
        alone do not calibrate these ratios in a lossy amplifier.
        """
        return super().submodes(coefficients, relative_r=relative_r, name=name)

    @property
    def loss_theta(self) -> _ParameterConfig:
        """Select the internal loss angle."""
        return self._parameter('loss_theta')


class _DisplacementChannelConfig(_ModeConfig):
    @property
    def amplitude(self) -> _ParameterConfig:
        """Select the auxiliary amplitude."""
        return self._parameter('amplitude')

    @property
    def phase(self) -> _ParameterConfig:
        """Select the auxiliary phase."""
        return self._parameter('phase')

    @property
    def loss_theta(self) -> _ParameterConfig:
        """Select the internal loss angle."""
        return self._parameter('loss_theta')


class _HomodyneConfig(_PhiConfig):
    def efficiency(
        self, eta: float | torch.Tensor, *, requires_grad: bool = False, name: str | None = None
    ) -> 'HardwareModel':
        """Set detection efficiency as loss before measurement.

        Args:
            eta: The photon detection efficiency in [0, 1].
            requires_grad: Whether the parameter is ``nn.Parameter`` or ``buffer``.
                Default: ``False`` (which means ``buffer``)
            name: The binding name. Default: ``None``
        """
        return self.before.loss(t=eta, requires_grad=requires_grad, name=name)

    def readout(
        self,
        gain: float | torch.Tensor = 1.0,
        bias: float | torch.Tensor = 0.0,
        noise_var: float | torch.Tensor = 0.0,
        *,
        name: str | None = None,
    ) -> 'HardwareModel':
        """Set the readout y = gain*q + bias + Gaussian noise.

        Args:
            gain: The nonzero gain in output units per quadrature unit. Default: 1.0
            bias: The offset in output units. Default: 0.0
            noise_var: The nonnegative electronic-noise variance in output units squared. Default: 0.0
            name: The binding name. Default: ``None``
        """
        return self.model._register(
            _PluginBinding(
                _HomodyneReadout(gain, bias, noise_var),
                self.op_type,
                self.wires,
                where='readout',
                bound_ops=self.bound_ops,
            ),
            name,
        )


_CONTROLS = {
    PhaseShift: (_PhaseConfig, ('theta',)),
    BeamSplitter: (_BeamSplitterConfig, ('theta', 'phi')),
    MZI: (_BeamSplitterConfig, ('theta', 'phi')),
    BeamSplitterTheta: (_PhaseConfig, ('theta',)),
    BeamSplitterPhi: (_PhiConfig, ('phi',)),
    BeamSplitterSingle: (_PhaseConfig, ('theta',)),
    Squeezing: (_SqueezingConfig, ('r', 'theta')),
    OPA: (_OPAConfig, ('r', 'theta', 'loss_theta')),
    Squeezing2: (_SqueezingConfig, ('r', 'theta')),
    Displacement: (_AmplitudePhaseConfig, ('r', 'theta')),
    DisplacementChannel: (_DisplacementChannelConfig, ('amplitude', 'phase', 'loss_theta')),
    DisplacementPosition: (_MagnitudeConfig, ('r',)),
    DisplacementMomentum: (_MagnitudeConfig, ('r',)),
    QuadraticPhase: (_StrengthConfig, ('s',)),
    ControlledX: (_StrengthConfig, ('s',)),
    ControlledZ: (_StrengthConfig, ('s',)),
    CubicPhase: (_CubicConfig, ('gamma',)),
    Kerr: (_KerrConfig, ('kappa',)),
    CrossKerr: (_KerrConfig, ('kappa',)),
    Homodyne: (_HomodyneConfig, ('phi',)),
}
_PARAMETERS = {gate: names for gate, (_, names) in _CONTROLS.items()}


@dataclass
class _DelayConfig:
    """Configure internal gates by their zero-based occurrence within the selected gate type."""

    model: 'HardwareModel'
    wires: int | None
    index: int | None

    def __post_init__(self) -> None:
        for name, value in [('wires', self.wires), ('index', self.index)]:
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f'{name} must be a nonnegative integer or None.')

    @property
    def theta(self) -> _ParameterConfig:
        """Select the delay coupler's theta."""
        return _ParameterConfig(self.model, (BeamSplitterTheta, MZI), None, 'theta', (self.wires, self.index), 0)

    @property
    def phi(self) -> _ParameterConfig:
        """Select the internal phase: PS.theta for DelayBS, MZI.phi for DelayMZI."""
        return _ParameterConfig(
            self.model, (PhaseShift, MZI), None, {PhaseShift: 'theta', MZI: 'phi'}, (self.wires, self.index), 0
        )

    def loop_loss(
        self,
        t: float | torch.Tensor | None = None,
        *,
        db: float | torch.Tensor | None = None,
        requires_grad: bool = False,
        name: str | None = None,
    ) -> 'HardwareModel':
        """Apply loss to the returning light after all gates in each selected delay.

        Each pass attenuates the return port once, across all its orthogonal basis modes.
        The through port leaves the coupler before this loss. The calibration belongs to
        the hardware model and consumes no encoded data.

        Args:
            t: Round-trip power transmittance. Specify exactly one of ``t`` and ``db``. Default: ``None``
            db: Round-trip power loss in dB. Default: ``None``
            requires_grad: Whether to train the loss angle. Default: ``False``
            name: Optional hardware binding name. Default: ``None``
        """
        return _StateConfig(self.model, 'loop_return', Delay, None, (self.wires, self.index)).loss(
            t, db=db, requires_grad=requires_grad, name=name
        )

    def ps(self, index: int | None = None) -> _PhaseConfig:
        """Select internal phase shifters, including the built-in one."""
        return _PhaseConfig(self.model, PhaseShift, None, (self.wires, self.index), index)

    def bs_theta(self, index: int | None = None) -> _PhaseConfig:
        """Select internal theta-only beam splitters."""
        return _PhaseConfig(self.model, BeamSplitterTheta, None, (self.wires, self.index), index)

    def mzi(self, index: int | None = None) -> _BeamSplitterConfig:
        """Select internal MZIs."""
        return _BeamSplitterConfig(self.model, MZI, None, (self.wires, self.index), index)

    def s(self, index: int | None = None) -> _SqueezingConfig:
        """Select internal single-mode squeezers."""
        return _SqueezingConfig(self.model, Squeezing, None, (self.wires, self.index), index)

    def opa(self, index: int | None = None) -> _OPAConfig:
        """Select internal OPA channels for control noise or before/after plugins."""
        return _OPAConfig(self.model, OPA, None, (self.wires, self.index), index)

    def d_channel(self, index: int | None = None) -> _DisplacementChannelConfig:
        """Select internal coherent-injection channels."""
        return _DisplacementChannelConfig(self.model, DisplacementChannel, None, (self.wires, self.index), index)

    def d(self, index: int | None = None) -> _AmplitudePhaseConfig:
        """Select internal displacements."""
        return _AmplitudePhaseConfig(self.model, Displacement, None, (self.wires, self.index), index)


class HardwareModel(nn.Module):
    """Hardware configuration for photonic circuits.

    Selectors bind control quantization, noise, loss and mode profiles to circuit operations.
    Later bindings of the same type replace earlier ones at the same location.
    Gate selectors match the exact type and unordered wires at the top level.
    An optional zero-based ``index`` selects one occurrence among those matches
    in the current circuit. Use ``delay()`` for gates inside loops, or ``on(op)``
    to follow a specific object across position changes.
    Unrolled circuits retain bindings to their operation objects.

    Args:
        seed: The random seed for hardware sampling. Default: ``None`` (the global PyTorch RNG)
    """

    def __init__(self, *, seed: int | None = None) -> None:
        super().__init__()
        self.bindings = nn.ModuleDict()
        self.manual_seed(seed)

    def manual_seed(self, seed: int | None) -> 'HardwareModel':
        """Reset the hardware RNG, using the global PyTorch RNG when ``seed`` is ``None``."""
        self._generator = None if seed is None else torch.Generator().manual_seed(seed)
        return self

    def gaussian(self, mu: float | torch.Tensor = 0, sigma: float | torch.Tensor = 0.1) -> 'HardwareModel':
        """Perturb all supported controls, including delay gates and homodyne phases."""
        return self._register_global_controls(GaussianNoise(mu, sigma))

    def quantize(
        self,
        step: float | torch.Tensor | None = None,
        *,
        bits: int | None = None,
        full_scale: tuple[float, float] | None = None,
    ) -> 'HardwareModel':
        """Round all supported gate and homodyne controls, including gates inside delays.

        Specify either a step or the bit depth and full-scale range of a linear DAC.
        For ``full_scale=(low, high)``, code ``k`` loads ``low + k * (high - low) / 2**bits``.
        Requests saturate at the first and last code. Half steps round to the even code.
        Each control uses its own units. Override the range on individual electrodes with different calibrations.
        Loaded values have the control dtype and zero gradient with respect to the requested value.
        Rules apply in registration order to the same fixed and encoded controls as ``gaussian()``.
        Later quantization rules replace earlier ones on the same control.

        Args:
            step: Positive spacing on an unbounded zero-origin grid. Default: ``None``
            bits: DAC resolution in bits, from 1 to 53. Default: ``None``
            full_scale: Lower reference and nominal upper reference in control units (radians for angles).
                The last code loads one step below the upper reference. Default: ``None``
        """
        return self._register_global_controls(_Quantize(step, bits, full_scale))

    def _register_global_controls(self, plugin: nn.Module) -> 'HardwareModel':
        """Apply one parameter plugin to supported standalone controls and delay components."""
        for delay in (None, (None, None)):
            self._register(
                _PluginBinding(
                    plugin,
                    tuple(_PARAMETERS),
                    None,
                    parameter=_PARAMETERS,
                    delay=delay,
                    required=False,
                ),
                None,
            )
        return self

    def on(self, op: Operation) -> _OperationConfig:
        """Select one operation by identity, including a gate inside a delay.

        The available controls depend on the operation type. For example,
        ``model.on(mzi).theta.quantize(step=0.1)`` leaves its ``phi`` unchanged.
        """
        if isinstance(op, Delay):
            raise TypeError('Select an inner gate with on(), or select the delay with delay().')
        config = _CONTROLS.get(type(op), (_OperationConfig, ()))[0]
        return config(self, type(op), None, bound_ops=frozenset([op]))

    def ps(self, wires: int | None = None, *, index: int | None = None) -> _PhaseConfig:
        """Select phase shifters."""
        return _PhaseConfig(self, PhaseShift, wires, index=index)

    def homodyne(self, wires: int | None = None) -> _HomodyneConfig:
        """Select homodyne measurements by spatial mode."""
        if wires is not None and type(wires) is not int:
            raise ValueError('Select one homodyne spatial port or use wires=None for all ports.')
        return _HomodyneConfig(self, Homodyne, wires)

    def bs(self, wires: list[int] | None = None, *, index: int | None = None) -> _BeamSplitterConfig:
        """Select beam splitters."""
        return _BeamSplitterConfig(self, BeamSplitter, wires, index=index)

    def bs_theta(self, wires: list[int] | None = None, *, index: int | None = None) -> _PhaseConfig:
        """Select theta-only beam splitters with fixed phi."""
        return _PhaseConfig(self, BeamSplitterTheta, wires, index=index)

    def bs_phi(self, wires: list[int] | None = None, *, index: int | None = None) -> _PhiConfig:
        """Select phi-only beam splitters with fixed theta."""
        return _PhiConfig(self, BeamSplitterPhi, wires, index=index)

    def bs_single(self, wires: list[int] | None = None, *, index: int | None = None) -> _PhaseConfig:
        """Select single-parameter Rx, Ry and H beam splitters in circuit order."""
        return _PhaseConfig(self, BeamSplitterSingle, wires, index=index)

    def mzi(self, wires: list[int] | None = None, *, index: int | None = None) -> _BeamSplitterConfig:
        """Select MZIs."""
        return _BeamSplitterConfig(self, MZI, wires, index=index)

    def s(self, wires: int | None = None, *, index: int | None = None) -> _SqueezingConfig:
        """Select single-mode squeezers."""
        return _SqueezingConfig(self, Squeezing, wires, index=index)

    def opa(self, wires: int | None = None, *, index: int | None = None) -> _OPAConfig:
        """Select OPA channels."""
        return _OPAConfig(self, OPA, wires, index=index)

    def s2(self, wires: list[int] | None = None, *, index: int | None = None) -> _SqueezingConfig:
        """Select two-mode squeezers."""
        return _SqueezingConfig(self, Squeezing2, wires, index=index)

    def d_channel(self, wires: int | None = None, *, index: int | None = None) -> _DisplacementChannelConfig:
        """Select displacement channels."""
        return _DisplacementChannelConfig(self, DisplacementChannel, wires, index=index)

    def d(self, wires: int | None = None, *, index: int | None = None) -> _AmplitudePhaseConfig:
        """Select displacements."""
        return _AmplitudePhaseConfig(self, Displacement, wires, index=index)

    def delay(self, wires: int | None = None, index: int | None = None) -> _DelayConfig:
        """Select delay loops by their zero-based occurrence on the selected wire."""
        return _DelayConfig(self, wires, index)

    def input(self, wires: int | list[int] | None = None) -> _StateConfig:
        """Select input modes, with ``None`` selecting all modes."""
        return _StateConfig(self, 'input', None, wires)

    def output(self, wires: int | list[int] | None = None) -> _StateConfig:
        """Select output modes, with ``None`` selecting all modes."""
        return _StateConfig(self, 'output', None, wires)

    @property
    def nsubmode(self) -> int:
        """Number of common orthogonal basis modes per spatial mode."""
        return max((b.plugin.nsubmode for b in self.bindings.values() if isinstance(b.plugin, Submodes)), default=1)

    @property
    def _has_submodes(self) -> bool:
        return any(isinstance(b.plugin, Submodes) for b in self.bindings.values())

    @property
    def _has_custom_plugins(self) -> bool:
        builtin = (Loss, GaussianNoise, _Quantize, Submodes, _HomodyneReadout)
        return any(type(binding.plugin) not in builtin for binding in self.bindings.values())

    @property
    def _has_terminal_homodyne(self) -> bool:
        return any(Homodyne in b.op_types and b.bound_ops is None and b.delay is None for b in self.bindings.values())

    def _register(self, binding: _PluginBinding, name: str | None) -> 'HardwareModel':
        previous_name = next((key for key, current in self.bindings.items() if current.same_rule(binding)), None)
        if name is None:
            name = previous_name
            if name is None:
                index = len(self.bindings)
                while f'binding_{index}' in self.bindings:
                    index += 1
                name = f'binding_{index}'
        if name in self.bindings and name != previous_name:
            raise ValueError(f'Duplicate binding name: {name}.')
        if previous_name is not None:
            del self.bindings[previous_name]
        self.bindings[name] = binding
        return self

    def _validate(self, operators: Sequence[Operation], nmode: int) -> None:
        operations = [gate for op in operators for gate in (op.gates if isinstance(op, Delay) else [op])]
        if len(set(operations)) != len(operations):
            raise ValueError('Use distinct operation objects for separate circuit positions; parameters may be shared.')
        operations = set(operations)
        for name, binding in self.bindings.items():
            if isinstance(binding.plugin, Submodes):
                if not binding.op_types:
                    if binding.where != 'input' or len(binding.plugin.relative_r) != 1:
                        raise ValueError('Input coefficients must specify one prepared mode per spatial input.')
                elif binding.where != 'modes' or any(
                    not issubclass(_CONTROLS.get(kind, (_OperationConfig, ()))[0], _ModeConfig)
                    for kind in binding.op_types
                ):
                    raise ValueError('Orthogonal-basis coefficients require a mode-selective gate or channel.')
                elif len(binding.plugin.relative_r) > 1 and any(
                    kind not in (Squeezing, Squeezing2, OPA) for kind in binding.op_types
                ):
                    raise ValueError('Multiple coefficient rows require squeezing, two-mode squeezing or OPA.')

            if binding.bound_ops is not None and not binding.bound_ops <= operations:
                raise ValueError(f'{name}: a bound operation was removed or replaced; rebuild the hardware binding.')
            if binding.wires is not None and max(binding.wires) >= nmode:
                raise ValueError('Hardware binding wire index is outside the circuit.')
            if binding.delay is not None and binding.delay[0] is not None and binding.delay[0] >= nmode:
                raise ValueError('Hardware binding wire index is outside the circuit.')
            terminal = binding.op_types == (Homodyne,) and binding.bound_ops is None and binding.delay is None
            if binding.required and binding.op_types and not terminal and not binding.resolve(operators):
                raise ValueError(f'{name}: binding matches no operations in this circuit.')

    def _unroll(
        self,
        operators: Sequence[Operation],
        operation_map: dict[tuple[int, ...], list[Operation]],
        wire_map: list[list[int]],
        use_deepcopy: bool = False,
    ) -> 'HardwareModel':
        """Remap bindings, optionally copying plugins once while sharing them across time steps."""
        model = HardwareModel()
        if self._generator is not None:
            model._generator = torch.Generator().set_state(self._generator.get_state())
        plugins = [binding.plugin for binding in self.bindings.values()]
        if use_deepcopy:
            plugins = deepcopy(plugins)  # Copy shared plugin parameters once, not the referenced circuit gates.
        for (name, binding), plugin in zip(self.bindings.items(), plugins, strict=True):
            terminal = []
            if Homodyne in binding.op_types and binding.bound_ops is None and binding.delay is None:
                # Terminal rules follow spatial output ports even without stored measurements.
                wires = range(len(wire_map[0])) if binding.wires is None else binding.wires
                for i, step in enumerate(wire_map):
                    for wire in wires:
                        mapped = _PluginBinding(
                            plugin, Homodyne, step[wire], binding.where, binding.parameter, required=False
                        )
                        terminal.append((mapped, f'{name}_homodyne_{i}_{wire}'))
            if not binding.op_types:
                wires = range(len(wire_map[0])) if binding.wires is None else binding.wires
                wires = [step[wire] for step in wire_map for wire in wires]
                mapped = _PluginBinding(plugin, None, wires, where=binding.where)
            else:
                gates = frozenset(
                    target for op_location in binding.resolve(operators) for target in operation_map[op_location]
                )
                mapped = _PluginBinding(
                    plugin,
                    tuple({type(op) for op in gates}) if binding.where == 'loop_return' else binding.op_types,
                    None,
                    binding.where,
                    binding.parameter,
                    bound_ops=gates,
                    required=binding.required,
                )
            if binding.op_types != (Homodyne,) or not terminal:
                model._register(mapped, name)
            for mapped, mapped_name in terminal:
                model._register(mapped, mapped_name)
        return model

    def _bind(self, operators: Sequence[Operation]) -> dict[Operation, list[tuple[_PluginBinding, str | None]]]:
        """Resolve overrides in the registration order of the surviving plugins."""
        matches = defaultdict(dict)
        for binding in self.bindings.values():
            for op_location in binding.resolve(operators):
                gate = operators[op_location[0]]
                if len(op_location) == 2:
                    gate = gate.gates[op_location[1]]
                parameters = binding.parameter
                if isinstance(parameters, dict):
                    parameters = parameters[type(gate)]
                if parameters is None or isinstance(parameters, str):
                    parameters = (parameters,)
                for parameter in parameters:
                    key = (binding.where, parameter, type(binding.plugin))
                    # Keep the replacement at its own position relative to other plugin types.
                    matches[gate].pop(key, None)
                    matches[gate][key] = (binding, parameter)
        return {gate: list(bindings.values()) for gate, bindings in matches.items()}

    def _homodyne_settings(
        self, sources: Sequence[Homodyne], run: _HardwareRun, reference: torch.Tensor
    ) -> _HomodyneSettings:
        """Resolve one phase realization and the additive noise in record units, without drawing outcomes."""
        bindings = self._bind(sources)
        angles, scales, offsets, variances = [], [], [], []
        zero, one = reference.new_zeros(()), reference.new_ones(())
        vacuum = dqp.hbar / (4 * dqp.kappa**2)
        for source in sources:
            rules = bindings.get(source, ())
            phi = self._parameter_overrides(source, run, rules).get('phi', source.phi)
            field, loss = one, zero
            gain, bias, noise = one, zero, zero
            for binding, _ in rules:
                plugin = binding.plugin
                if binding.where == 'before':
                    if type(plugin) is not Loss:
                        raise NotImplementedError(
                            'Analytic homodyne readout supports detection loss before measurement.'
                        )
                    is_power = plugin.convention != 'theta'
                    control = plugin.t if is_power else plugin.theta
                    field, loss = _vacuum_loss_coefficients(
                        control.to(reference).reshape(()), is_power=is_power, detector=control
                    )
                elif binding.where == 'readout':
                    gain, bias, noise = (
                        x.to(reference).reshape(()) for x in (plugin.gain, plugin.bias, plugin.noise_var)
                    )
                elif binding.where == 'after':
                    raise ValueError('Analytic homodyne readout does not apply after plugins.')
            angles.append(phi.to(reference).reshape(()))
            scales.append(gain * field)
            offsets.append(bias)
            variances.append(noise + gain.square() * loss * vacuum)
        return _HomodyneSettings(torch.stack(angles), torch.stack(scales), torch.stack(offsets), torch.stack(variances))

    def _new_run(self, backend: str, wires: Sequence[int], basis: bool = False) -> _HardwareRun:
        return _HardwareRun(backend, self._generator, tuple(wires), len(wires), basis)

    def _io_bindings(self, wires: Sequence[int], where: str) -> list[tuple[_PluginBinding, tuple[int, ...]]]:
        """Resolve the last plugin of each type on each input or output mode."""
        covered = defaultdict(set)
        selected = []
        for binding in reversed(list(self.bindings.values())):
            if binding.where == where and not binding.op_types:
                selected_wires = tuple(wires) if binding.wires is None else tuple(wires[w] for w in binding.wires)
                covered_wires = covered[type(binding.plugin)]
                active_wires = tuple(wire for wire in selected_wires if wire not in covered_wires)
                covered_wires.update(selected_wires)
                if active_wires:
                    selected.append((binding, active_wires))
        return list(reversed(selected))

    def _loss_count(self, operators: Sequence[Operation], wires: Sequence[int]) -> int:
        """Count vacuum environment modes needed by Fock basis loss."""
        count = sum(
            len(binding.execution_wires(op, op))
            for op, bindings in self._bind(operators).items()
            for binding, _ in bindings
            if binding.where is not None and isinstance(binding.plugin, Loss)
        )
        return count + sum(
            len(selected)
            for where in ('input', 'output')
            for binding, selected in self._io_bindings(wires, where)
            if isinstance(binding.plugin, Loss)
        )

    def _apply_io_plugins(self, state: Any, run: _HardwareRun, where: str) -> Any:
        for binding, wires in self._io_bindings(run.wires, where):
            state = binding.plugin(state, replace(run, wires=wires, cache_key=(binding, None, None)))
        return state

    def _apply_state_plugins(
        self,
        state: Any,
        op: nn.Module,
        run: _HardwareRun,
        bindings: Sequence[tuple[_PluginBinding, str | None]],
        where: str,
        source: Operation | None = None,
    ) -> Any:
        """Apply state plugins at one gate boundary."""
        loop_loss = None
        for binding, _ in bindings:
            if binding.where == where:
                state = binding(state, run, op, source=source)
            elif where == 'after' and binding.where == 'loop_return':
                loop_loss = binding
        if loop_loss is not None:
            state = loop_loss(state, run, op, source=source)
        return state

    def _apply_operation(
        self,
        state: Any,
        op: nn.Module,
        run: _HardwareRun,
        bindings: Sequence[tuple[_PluginBinding, str | None]],
        source: Operation | None = None,
    ) -> Any:
        """Execute one operation with one coherent realization of its controls."""
        state = self._apply_state_plugins(state, op, run, bindings, 'before', source)
        overrides = self._parameter_overrides(op, run, bindings, source)
        readout = next((b.plugin for b, _ in bindings if b.where == 'readout'), None)
        if readout is None:
            state = functional_call(op, overrides, (state,)) if overrides else op(state)
        else:
            state = readout.condition(state, op, overrides)
        return self._apply_state_plugins(state, op, run, bindings, 'after', source)

    def _parameter_overrides(
        self,
        op: nn.Module,
        run: _HardwareRun,
        bindings: Sequence[tuple[_PluginBinding, str | None]],
        source: Operation | None = None,
    ) -> dict[str, torch.Tensor]:
        """Resolve control plugins for both explicit operations and terminal measurements."""
        overrides = {}
        for binding, parameter in bindings:
            if parameter is None:
                continue
            if parameter in overrides:
                value = overrides[parameter]
            else:
                value = getattr(op, parameter)
                if value is None and source is not None:
                    value = getattr(source, parameter)
                if (
                    parameter == 'loss_theta'
                    and (raw_loss := getattr(op, 'loss_control', None)) is not None
                    and any(p == parameter and isinstance(b.plugin, _Quantize) for b, p in bindings)
                ):
                    # The grid has zero input gradient. Connect it to T or dB before the singular acos.
                    value = value.detach() + raw_loss * 0
            overrides[parameter] = binding(value, run, op, parameter, source)
        return overrides

    def forward(
        self,
        state: Any,
        operators: Operation | Sequence[Operation],
        backend: str,
        wires: Sequence[int] | None = None,
        sources: Sequence[Operation] | None = None,
        *,
        _run: _HardwareRun | None = None,
    ) -> Any:
        """Execute a single operation or a sequence of operations."""
        if isinstance(operators, Operation):
            self._validate([operators], operators.nmode)
            wires = range(operators.nmode) if wires is None else wires
            operators = [operators]
        if wires is None:
            raise ValueError('Specify circuit wires when executing a sequence of operations.')
        sources = operators if sources is None else sources
        bindings = self._bind(sources)
        source_gates = [gate for op in sources for gate in (op.gates if isinstance(op, Delay) else [op])]
        run = self._new_run(backend, wires) if _run is None else _run
        state = self._apply_io_plugins(state, run, 'input')
        for op, source in zip(operators, source_gates, strict=True):
            state = self._apply_operation(state, op, run, bindings.get(source, ()), source)
        return self._apply_io_plugins(state, run, 'output')
