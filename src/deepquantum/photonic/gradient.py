"""Derivatives with respect to optical power at zero transmitted or reflected field.

For p=s² and f'(0)=0, the one-sided slope is f''(0)/2. For a final scalar
objective built with a shared coupling angle, transmittance_grad evaluates
that limit directly. For native power inputs, _Field and _Readout pass the
curvature of a built-in readout through the ordinary backward call.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import wraps
from typing import Any

import torch
from torch.autograd.function import FunctionCtx

# Each zero field maps to its curvature input and the control that produced it.
_Fields = dict[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]


@dataclass
class _Recording:
    """Reuse field values only during one call. Later calls may have different calibration values."""

    fields: _Fields
    detectors: dict[torch.Tensor, torch.Tensor] = field(default_factory=dict)


_recording: ContextVar[_Recording | None] = ContextVar('loss_fields', default=None)
_in_curvature: ContextVar[bool] = ContextVar('in_field_curvature', default=False)


def _merge_fields(*states: Any) -> _Fields:
    """Deduplicate shared graph nodes when combining states or resuming a trajectory."""
    return {root: pair for state in states for root, pair in getattr(state, '_loss_fields', {}).items()}


def _coupling_fields(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cos(theta/2) and sin(theta/2), with the exact field zero and angle derivatives at pi."""
    full_loss = theta == torch.pi
    half = torch.where(full_loss, torch.pi - theta, theta) / 2
    cos, sin = half.cos(), half.sin()
    return torch.where(full_loss, sin, cos), torch.where(full_loss, cos, sin)


def _field_power_slope(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Right derivative in p=s² from the first two derivatives in the signed field s."""
    singular = torch.copysign(torch.full_like(first, torch.inf), first)
    # Projection at finite Fock cutoff can leave a genuine linear term at
    # roundoff. Its sign cannot be inferred from the quadratic coefficient.
    unresolved = (first != 0) & (first.abs() <= 16 * torch.finfo(first.dtype).eps * second.abs())
    return torch.where(first == 0, second / 2, torch.where(unresolved | first.isnan(), torch.nan, singular))


def transmittance_grad(observable: torch.Tensor, loss_theta: torch.Tensor) -> torch.Tensor:
    r"""Differentiate a real scalar observable with respect to the power of a signed loss coupler.

    Build the observable with the same differentiable coupling angle at every use of the
    shared control, using ``loss`` or ``d_channel(..., convention='loss_theta')``.
    The physical branch is :math:`T=\cos^2(\theta/2)` with :math:`0\leq\theta\leq\pi`.
    For a smooth function of the angle with zero first derivative, the one-sided power
    slope is twice its angle curvature at complete loss and minus twice at unit transmission.
    A resolved linear field term gives a signed infinity. A term at roundoff gives NaN.
    Distributed OPA noise at nonzero pump has a logarithmic full-loss limit; differentiate
    its native power input instead.

    Args:
        observable: Real scalar objective, including any operations applied after the circuit readout
        loss_theta: Real scalar coupling angle in radians, with ``requires_grad=True``

    Returns:
        The derivative with respect to power, on the dtype and device of the angle.

    Examples:
        >>> import deepquantum.photonic as dqp
        >>> angle = torch.tensor(torch.pi, dtype=torch.double, requires_grad=True)
        >>> circuit = dqp.QumodeCircuit(1, 'vac', backend='gaussian')
        >>> circuit.d(0, 0.5, 0.0)
        >>> circuit.loss(0, encode=True)
        >>> circuit.loss(0, encode=True)
        >>> _ = circuit.double()(angle.expand(2))
        >>> dqp.transmittance_grad(circuit.quadrature_mean(0).sum(), angle).item()
        1.0
    """
    if observable.numel() != 1 or not observable.is_floating_point():
        raise ValueError('observable must be a real floating-point scalar')
    if loss_theta.numel() != 1 or not loss_theta.is_floating_point() or not loss_theta.requires_grad:
        raise ValueError('loss_theta must be a real floating-point scalar with requires_grad=True')
    if not bool((loss_theta >= 0) & (loss_theta <= torch.pi)):
        raise ValueError('loss_theta must be in [0, pi]')
    zero = torch.zeros_like(loss_theta)
    if not observable.requires_grad:
        return zero
    endpoint = bool((loss_theta == 0) | (loss_theta == torch.pi))
    (first,) = torch.autograd.grad(observable, loss_theta, create_graph=endpoint, retain_graph=True, allow_unused=True)
    if first is None:
        return zero
    if not endpoint:
        return -2 * first / loss_theta.detach().sin()
    second = None
    if first.requires_grad:
        (second,) = torch.autograd.grad(first, loss_theta, retain_graph=True, allow_unused=True)
    # The vanishing signed field is cos(theta/2) at pi and sin(theta/2) at zero.
    sign = 1 if bool(loss_theta == torch.pi) else -1
    return sign * _field_power_slope(-sign * 2 * first.detach(), 4 * (zero if second is None else second))


class _Field(torch.autograd.Function):
    """Use s=sqrt(p) inside the simulation and collect the curvature of the final readout at s=0."""

    @staticmethod
    def forward(power: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return power.sqrt(), torch.zeros_like(power)

    @staticmethod
    def setup_context(ctx: FunctionCtx, inputs: tuple, output: tuple) -> None:
        (power,) = inputs
        field, curvature = output
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(field)
        ctx.save_for_forward(field)
        recording = _recording.get()
        if recording is not None and power.requires_grad and bool((power == 0).any()):
            recording.fields[field] = (curvature, field)

    @staticmethod
    def vmap(info: Any, in_dims: tuple, power: torch.Tensor) -> tuple:
        return _Field.apply(power), (in_dims[0], in_dims[0])

    @staticmethod
    def jvp(ctx: FunctionCtx, tangent: torch.Tensor) -> tuple:
        (field,) = ctx.saved_tensors
        return tangent / (2 * field), torch.zeros_like(tangent)

    @staticmethod
    def backward(ctx: FunctionCtx, first: torch.Tensor | None, second: torch.Tensor | None) -> torch.Tensor:
        (field,) = ctx.saved_tensors
        first = torch.zeros_like(field) if first is None else first
        zero = field == 0
        if second is None and torch.is_grad_enabled() and first.requires_grad and bool(zero.any()):
            # create_graph=True also retains the curvature of a user's objective
            # composed *after* a public readout, e.g. the square of a field mean.
            indices = zero.flatten().nonzero().flatten()
            diagonal = []
            for i in indices.unbind():
                (row,) = torch.autograd.grad(
                    first.flatten()[i], field, create_graph=True, retain_graph=True, allow_unused=True
                )
                diagonal.append(first.new_zeros(()) if row is None else row.flatten()[i])
            second = torch.zeros_like(field).flatten().index_copy(0, indices, torch.stack(diagonal)).view_as(field)
        if second is None:
            second = torch.zeros_like(field)
        regular = first / (2 * torch.where(zero, 1.0, field))
        return torch.where(zero, _field_power_slope(first, second), regular)


def _loss_field(power: torch.Tensor, *, detector: torch.Tensor | None = None) -> torch.Tensor:
    if not torch.is_grad_enabled():
        return power.sqrt()
    if detector is not None and power.requires_grad and (recording := _recording.get()) is not None:
        # The curvature includes products of the same field at different times and ports.
        if detector not in recording.detectors:
            root, curvature = _Field.apply(power)
            recording.detectors[detector] = root
            if root in recording.fields:
                recording.fields[root] = (curvature, detector)
        return recording.detectors[detector]
    return _Field.apply(power)[0]


@contextmanager
def _field_curvature() -> Iterator[None]:
    """Differentiate through nested readouts as identities while computing the outer curvature."""
    token = _in_curvature.set(True)
    try:
        with torch.enable_grad():
            yield
    finally:
        _in_curvature.reset(token)


class _Readout(torch.autograd.Function):
    """Supply the signed-field curvature of the contracted observable in its own backward pass."""

    @staticmethod
    def forward(value: torch.Tensor, fields: _Fields, *curvatures: torch.Tensor) -> torch.Tensor:
        return value.view_as(value)

    @staticmethod
    def setup_context(ctx: FunctionCtx, inputs: tuple, output: torch.Tensor) -> None:
        value, fields, *_ = inputs
        ctx.save_for_backward(value, *fields)
        ctx._loss_fields = fields
        groups = {}
        for i, (_, control) in enumerate(fields.values()):
            groups.setdefault(control, []).append(i)
        ctx.groups = tuple(groups.values())

    @staticmethod
    def jvp(ctx: FunctionCtx, tangent: torch.Tensor, *unused: Any) -> torch.Tensor:
        return tangent.view_as(tangent)

    @staticmethod
    def backward(ctx: FunctionCtx, cotangent: torch.Tensor) -> tuple:
        value, *fields = ctx.saved_tensors
        create_graph = torch.is_grad_enabled()
        # With create_graph=True the cotangent of a nonlinear loss can itself
        # depend on this readout. Only the outer pass supplies curvature.
        if _in_curvature.get():
            return cotangent, None, *(None for _ in fields)
        with _field_curvature():
            firsts = torch.autograd.grad(
                value, fields, cotangent, create_graph=True, retain_graph=True, allow_unused=True
            )
            seconds = [None] * len(fields)
            for group in ctx.groups:
                # A batched power input needs the elementwise diagonal in _Field.
                if create_graph and fields[group[0]].numel() > 1:
                    continue
                # Separate calls can create several roots for one detector. Along the shared
                # field direction the second derivative is the sum of the entire Hessian block.
                terms = [firsts[i].sum() for i in group if firsts[i] is not None and firsts[i].requires_grad]
                if terms:
                    roots = [fields[i] for i in group]
                    total = sum((x.to(terms[0].device) for x in terms[1:]), terms[0])
                    rows = torch.autograd.grad(
                        total, roots, retain_graph=True, create_graph=create_graph, allow_unused=True
                    )
                    for i, row in zip(group, rows, strict=True):
                        seconds[i] = row
        return cotangent, None, *seconds


class _ResumeMoment(torch.autograd.Function):
    """Cancel the inner readout curvature when feedback depends on an exposed moment."""

    @staticmethod
    def forward(value: torch.Tensor, *curvatures: torch.Tensor) -> torch.Tensor:
        return value.view_as(value)

    @staticmethod
    def setup_context(ctx: FunctionCtx, inputs: tuple, output: torch.Tensor) -> None:
        ctx.save_for_backward(*inputs)

    @staticmethod
    def jvp(ctx: FunctionCtx, tangent: torch.Tensor, *unused: Any) -> torch.Tensor:
        return tangent.view_as(tangent)

    @staticmethod
    def backward(ctx: FunctionCtx, grad: torch.Tensor) -> tuple:
        value, *curvatures = ctx.saved_tensors
        if _in_curvature.get():
            return grad, *(None for _ in curvatures)
        previous = torch.autograd.grad(
            value, curvatures, grad, create_graph=torch.is_grad_enabled(), retain_graph=True, allow_unused=True
        )
        return grad, *(None if x is None else -x for x in previous)


def _resume_moments(moments: list | tuple, *, feedback: bool = False) -> tuple[list, _Fields]:
    """Recover endpoint fields from Gaussian tensors, including replaced or repacked entries."""
    fields = {}
    raw = []
    for value in moments:
        node = getattr(value, 'grad_fn', None) if torch.is_grad_enabled() else None
        if hasattr(node, '_loss_fields') and hasattr(value, '_loss_input'):
            fields.update(node._loss_fields)
            raw.append(value._loss_input)
            continue
        # A user operation such as clone() or added noise can sit between the
        # readout and this input. Stop at the first readouts on each path.
        pending = [node] if feedback and node is not None else []
        seen = set()
        previous = {}
        while pending:
            fn = pending.pop()
            if fn in seen:
                continue
            seen.add(fn)
            if hasattr(fn, '_loss_fields'):
                previous.update(fn._loss_fields)
            elif not fn.metadata.get('dq_tdm_memory'):
                pending.extend(child for child, _ in fn.next_functions if child is not None)
        if previous:
            fields.update(previous)
            value = _ResumeMoment.apply(value, *(curve for curve, _ in previous.values()))
        raw.append(value)
    return raw, fields


def _resume(state: Any, default: Any = None, *, moments: bool = False) -> Any:
    """Continue from the raw state so only the final readout supplies the field curvature."""
    recording = _recording.get()
    if recording is not None and torch.is_grad_enabled():
        if moments and isinstance(state, (list, tuple)):
            state, fields = _resume_moments(state, feedback=True)
        else:
            fields = getattr(default if state is None else state, '_loss_fields', {})
        recording.fields.update(fields)
    return state


def _attach(value: Any, fields: _Fields | None) -> Any:
    if not fields or not torch.is_grad_enabled():
        return value
    from .submode import SubmodeResult

    if isinstance(value, torch.Tensor) and value.requires_grad:
        result = _Readout.apply(value, fields, *(curve for curve, _ in fields.values()))
        # A Gaussian memory can be read again after backward has freed the
        # node's saved tensors. Keep the input only while its public view lives.
        result._loss_input = value
        return result
    if isinstance(value, torch.nn.Module):
        from .state import BargmannState, BosonicState

        # Keep the field nodes until the next observable, including across representation changes.
        if isinstance(value, (BargmannState, BosonicState)):
            value._loss_fields = fields
    if isinstance(value, tuple):
        return tuple(_attach(item, fields) for item in value)
    if isinstance(value, list):
        return [_attach(item, fields) for item in value]
    if isinstance(value, dict):
        # Probability tables are also stored as circuit.state.
        for key, probability in value.items():
            value[key] = _attach(probability, fields)
    if isinstance(value, SubmodeResult):
        return replace(value, data=_attach(value.data, fields))
    return value


@contextmanager
def _record_fields(fields: _Fields) -> Iterator[None]:
    """Collect loss fields for one call and restore the enclosing recording on exit."""
    token = _recording.set(_Recording(fields))
    try:
        yield
    finally:
        _recording.reset(token)


def _record_loss_fields(forward: Callable) -> Callable:
    @wraps(forward)
    def run(circuit: Any, *args: Any, **kwargs: Any) -> Any:
        from .state import BargmannState

        parent = _recording.get()
        fields = {}
        with _record_fields(fields):
            value = forward(circuit, *args, **kwargs)
        if isinstance(value, BargmannState):
            value._loss_fields = fields
        circuit._loss_fields = fields
        if parent is not None:
            parent.fields.update(fields)
            return value
        return _attach(value, fields)

    return run


def _loss_readout(readout: Callable, *, detector: bool = False) -> Callable:
    @wraps(readout)
    def read(owner: Any, *args: Any, **kwargs: Any) -> Any:
        fields = getattr(owner, '_loss_fields', None)
        if (not fields and not detector) or _recording.get() is not None or not torch.is_grad_enabled():
            return readout(owner, *args, **kwargs)
        # A detector can introduce its own zero field after the optical forward pass.
        # Collect it on this call only, without changing the saved circuit.
        fields = dict(fields or {})
        with _record_fields(fields):
            value = readout(owner, *args, **kwargs)
        return _attach(value, fields)

    return read


def _physical_probability(value: torch.Tensor) -> torch.Tensor:
    """Clamp negative roundoff in a probability, retaining the derivative of the analytic expression."""
    probability = value.real
    return probability - probability.detach().clamp_max(0)


class _OPAFullLossNoise(torch.autograd.Function):
    """Vacuum noise and its one-sided power derivative at complete distributed loss."""

    generate_vmap_rule = True

    @staticmethod
    def forward(power: torch.Tensor, pump: torch.Tensor, contrast: torch.Tensor) -> torch.Tensor:
        vacuum = torch.eye(2, dtype=power.dtype, device=power.device)
        return vacuum + torch.zeros_like(power) + torch.zeros_like(pump) + torch.zeros_like(contrast)

    @staticmethod
    def setup_context(ctx: FunctionCtx, inputs: tuple, output: torch.Tensor) -> None:
        _, pump, contrast = inputs
        ctx.save_for_backward(pump, contrast)
        ctx.save_for_forward(pump, contrast)

    @staticmethod
    def jvp(ctx: FunctionCtx, d_power: torch.Tensor, d_pump: torch.Tensor, d_contrast: torch.Tensor) -> torch.Tensor:
        pump, contrast = ctx.saved_tensors
        identity = torch.eye(2, dtype=contrast.dtype, device=contrast.device)
        leading = torch.where(contrast == 0, identity, pump.sign() * contrast) * d_power
        vertical = torch.where(leading == 0, 0.0, torch.copysign(torch.full_like(leading, torch.inf), leading))
        return torch.where(pump == 0, -identity * d_power, vertical)

    @staticmethod
    def backward(ctx: FunctionCtx, grad: torch.Tensor) -> tuple:
        pump, contrast = ctx.saved_tensors
        trace = grad.diagonal().sum()
        components = grad * contrast
        axis = components.sum()
        # With a=-log(T), Y=I+2r(Pa-Ps)/a+(2r)²I/a²+... .
        # Either inverse-log term dominates every positive power of T. For
        # zero pump the exact noise is (1-T)I.
        resolved = axis.abs() > 4 * torch.finfo(grad.dtype).eps * components.abs().sum()
        leading = torch.where(resolved, pump.sign() * axis, trace)
        vertical = torch.where(leading == 0, 0.0, torch.copysign(torch.full_like(leading, torch.inf), leading))
        return torch.where(pump == 0, -trace, vertical), None, None
