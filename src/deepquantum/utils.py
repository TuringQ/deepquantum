"""Utilities"""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
from typing import Any, ParamSpec, TypeVar

import torch
from torch.utils._pytree import tree_iter

_P = ParamSpec('_P')
_R = TypeVar('_R')
_Circuit = TypeVar('_Circuit', bound=torch.nn.Module)

dtype_map = {torch.float: torch.cfloat, torch.double: torch.cdouble}


def record_time(func: Callable[_P, _R]) -> Callable[_P, _R]:
    """A decorator that records the running time of a function."""

    @wraps(func)
    def wrapped_function(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        t1 = time.time()
        rst = func(*args, **kwargs)
        t2 = time.time()
        print(f'running time of "{func.__name__}": {t2 - t1}')
        return rst

    return wrapped_function


class Time:
    """A decorator that records the running time of a function."""

    def __init__(self) -> None:
        pass

    def __call__(self, func: Callable[_P, _R]) -> Callable[_P, _R]:
        @wraps(func)
        def wrapped_function(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            t1 = time.time()
            rst = func(*args, **kwargs)
            t2 = time.time()
            print(f'running time of "{func.__name__}": {t2 - t1}')
            return rst

        return wrapped_function


def apply_complex_fix(fn: Any, tensors_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Apply the function to the tensors in the dictionary and convert the result to complex dtype."""
    # A device-only move must preserve each buffer's precision, even in a mixed-precision module.
    targets = {}
    result = {}
    for name, tensor in tensors_dict.items():
        key = tensor.device, tensor.real.dtype
        if key not in targets:
            probe = fn(torch.empty(0, device=key[0], dtype=key[1]))
            targets[key] = probe.device, dtype_map.get(probe.dtype, probe.dtype)
        result[name] = tensor.to(*targets[key])
    return result


def _tensor_from_values(value: Any, dtype: torch.dtype) -> torch.Tensor:
    """Convert Python values without detaching tensor entries in a sequence."""
    device = None
    if isinstance(value, (list, tuple)):
        for entry in tree_iter(value):
            if isinstance(entry, torch.Tensor):
                device = entry.device
                dtype = torch.promote_types(dtype, entry.dtype)
    if device is None:
        return torch.tensor(value, dtype=dtype)

    def stack(item: Any) -> torch.Tensor:
        if isinstance(item, (list, tuple)):
            return torch.stack([stack(entry) for entry in item])
        if isinstance(item, torch.Tensor):
            return item
        return torch.tensor(item, dtype=dtype, device=device)

    tensor = stack(value)
    return tensor + 0j if dtype.is_complex and not tensor.is_complex() else tensor


def _as_real_tensor(value: Any) -> torch.Tensor:
    """Keep tensor inputs intact and construct real controls at the current default precision."""
    return value if isinstance(value, torch.Tensor) else _tensor_from_values(value, torch.get_default_dtype())


def _default_complex_dtype() -> torch.dtype:
    """Return the complex precision corresponding to the current default floating-point dtype."""
    return dtype_map.get(torch.get_default_dtype(), torch.cfloat)


def _promote_pair(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Match the precision of two matrix operands without changing their stored inputs."""
    if a.dtype == b.dtype:
        return a, b
    dtype = torch.promote_types(a.dtype, b.dtype)
    return a.to(dtype), b.to(dtype)


def _matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply matrices at their common precision."""
    a, b = _promote_pair(a, b)
    return a @ b


def _snapshot_tensor(tensor: torch.Tensor, memo: dict[int, Any], *, keep_grad: bool = False) -> None:
    """Let deepcopy reuse one independent leaf for every alias of a non-leaf tensor."""
    if not tensor.is_leaf and id(tensor) not in memo:
        memo[id(tensor)] = tensor.detach().clone().requires_grad_(keep_grad and tensor.requires_grad)


def _copy_circuit(circuit: _Circuit, memo: dict[int, Any], *nested: Any) -> _Circuit:
    """Copy circuit bindings and saved values without carrying over the original autograd graph."""
    other = type(circuit).__new__(type(circuit))
    memo[id(circuit)] = other
    # Encoded controls can be views of input data. Keep them differentiable as independent leaves.
    for buffer in circuit.buffers():
        _snapshot_tensor(buffer, memo, keep_grad=True)
    for module in circuit.modules():
        for value in vars(module).values():
            if isinstance(value, torch.Tensor):
                _snapshot_tensor(value, memo)
    # Only traverse known containers. User metadata may contain circular references.
    for value in tree_iter(nested):
        if isinstance(value, torch.Tensor):
            _snapshot_tensor(value, memo)
        elif isinstance(value, torch.nn.Module):
            for buffer in value.buffers():
                _snapshot_tensor(buffer, memo)
    other.__setstate__(deepcopy(circuit.__getstate__(), memo))
    return other


def _wire_indices(indices: int | list[int], nwire: int) -> list[int]:
    """Return distinct wire indices in the supplied order, allowing an empty list of controls."""
    if isinstance(indices, int):
        indices = [indices]
    assert isinstance(indices, list) and all(isinstance(i, int) for i in indices), 'Invalid input type'
    assert all(0 <= i < nwire for i in indices), 'Invalid input'
    assert len(set(indices)) == len(indices), 'Invalid input'
    return indices


def _check_wire_range(minmax: list[int], nwire: int) -> None:
    """Check the inclusive bounds of a contiguous range of wires."""
    assert isinstance(minmax, list) and len(minmax) == 2
    assert all(isinstance(i, int) for i in minmax)
    assert 0 <= minmax[0] <= minmax[1] < nwire


@contextmanager
def _validation_values(tensor: torch.Tensor) -> Iterator[tuple[torch.Tensor, bool]]:
    """Yield detached values with batch axes first and a flag indicating whether vmap is active."""
    with torch._C._DisableFuncTorch():
        functorch = torch._C._functorch
        batch_dims = []
        while functorch.is_functorch_wrapped_tensor(tensor):
            if functorch.is_batchedtensor(tensor):
                batch_dims.append(functorch.maybe_get_bdim(tensor))
            tensor = functorch.get_unwrapped(tensor)
        # Each vmap dimension is relative to the axes left by the outer maps.
        for i, dim in enumerate(reversed(batch_dims)):
            tensor = tensor.movedim(i + dim, i)
        yield tensor.detach(), bool(batch_dims)
