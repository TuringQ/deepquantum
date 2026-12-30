"""Utilities"""

import gzip
import pickle
import sys
from bisect import bisect_left
from collections.abc import Sequence
from functools import cache
from operator import index
from typing import Any

import numpy as np
import psutil
import torch
from numpy.typing import ArrayLike

import deepquantum.photonic as dqp

_DEFAULT_CHUNK_BYTES = 8 * 1024**2
_chunk_budgets: dict[torch.device, int] = {}


def _register_scalar(module: torch.nn.Module, name: str, value: float | torch.Tensor) -> None:
    """Keep supplied parameters trainable and register other controls as buffers."""
    if isinstance(value, torch.nn.Parameter):
        module.register_parameter(name, value)
    else:
        if not isinstance(value, torch.Tensor):
            value = torch.tensor(value, dtype=torch.get_default_dtype())
        module.register_buffer(name, value)


def _basis_wires(spatial: Sequence[int], size: int, basis: Sequence[int] | None = None) -> list[int]:
    """Map ports to joint mode indices in spatial-then-basis order."""
    basis = range(size) if basis is None else basis
    return [w * size + k for w in spatial for k in basis]


def set_hbar(hbar: float) -> None:
    """Set the global reduced Planck constant."""
    dqp.hbar = hbar


def set_kappa(kappa: float) -> None:
    """Set the global kappa."""
    dqp.kappa = kappa


def load_sample(filename: str) -> Any:
    """Load the sample data with the given filename"""
    with gzip.open('./data/' + filename + '.pkl.gz', 'rb') as f:
        sample = pickle.load(f)
    return sample


def save_sample(filename: str, data: Any) -> None:
    """Save the sample data with the given filename"""
    with gzip.open('./data/' + filename + '.pkl.gz', 'wb') as f:
        pickle.dump(data, f)
    return


def load_adj(filename: str) -> np.ndarray:
    """Load the adjacent matrix with the given filename"""
    mat = np.load('./data/' + filename + '.npy')
    return mat


def save_adj(filename: str, data: ArrayLike | torch.Tensor) -> None:
    """Save the adjacent matrix with the given filename"""
    np.save('./data/' + filename + '.npy', data)
    return


def _uses_tf32(device: torch.device) -> bool:
    """Autocast and CUDA's float32 matmul precision are independent."""
    if device.type != 'cuda':
        return False
    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, 'fp32_precision'):
        return matmul.fp32_precision == 'tf32'
    return matmul.allow_tf32


def _validate_budget(max_bytes: int | None) -> None:
    if max_bytes is not None and (type(max_bytes) is not int or max_bytes <= 0):
        raise ValueError('max_bytes must be a positive integer or None')


def _check_bosonic_size(
    nmode: int, nterms: int, dtype: torch.dtype, max_bytes: int | None, *, sampling: bool = True
) -> None:
    """Bound one expanded [real cov, complex mean, complex weight] triple before allocation."""
    if sampling and nterms > 2**24:
        raise ValueError(f'Bosonic sampling received {nterms} terms, exceeding the native limit of {2**24}')
    _validate_budget(max_bytes)
    dim = 2 * nmode
    size = nterms * (dim**2 + 2 * dim + 2) * (torch.finfo(dtype).bits // 8)
    limit = sys.maxsize if max_bytes is None else min(max_bytes, sys.maxsize)
    if size > limit:
        raise MemoryError(f'Bosonic measurement requires {size} bytes for expanded tensors, limit is {limit} bytes')


def set_chunk_budget(device: torch.device | str, nbytes: int | None) -> None:
    """Set the target size for automatic photonic readout chunks on a device.

    Ryser permanents size their subsets and Gaussian ``get_prob`` queries size their input
    batches from the estimated bytes in an intermediate tensor. An explicit ``set_perm_chunksize``
    takes precedence for permanents of that device and dtype.

    Bargmann Fock and total-count recurrences split batches and superposition terms.
    Each chunk targets 8 MiB by default and can always contain at least one term, subject
    to the separate :func:`deepquantum.photonic.set_bargmann_memory_limit` safety check.

    Args:
        device: Target device. An unindexed accelerator sets the default for that device type.
        nbytes: Positive number of bytes. Pass ``None`` to restore the inherited budget or default chunk size.
    """
    _set_device_budget(_chunk_budgets, device, nbytes)


def _set_device_budget(budgets: dict[torch.device, int], device: torch.device | str, nbytes: int | None) -> None:
    """Set or clear a device override, treating all CPU indices as one device."""
    device = torch.device(device)
    if device.type == 'cpu':
        device = torch.device('cpu')
    if nbytes is None:
        budgets.pop(device, None)
        return
    if isinstance(nbytes, bool) or nbytes <= 0:
        raise ValueError('nbytes must be a positive integer')
    budgets[device] = index(nbytes)


def _device_budget(budgets: dict[torch.device, int], device: torch.device, default: int) -> int:
    """Resolve a device-specific budget before falling back to the device type and algorithm default."""
    budget = budgets.get(device)
    if budget is None and device.index is not None:
        budget = budgets.get(torch.device(device.type))
    return budget or default


def _chunk_capacity(device: torch.device, bytes_per_item: int) -> int:
    """Return the number of work items that fit the device budget, with a minimum of one."""
    return max(1, _device_budget(_chunk_budgets, device, _DEFAULT_CHUNK_BYTES) // bytes_per_item)


@cache
def _default_perm_chunksize(device: torch.device, dtype: torch.dtype) -> int | None:
    """Return the calibrated Ryser subset limit for the device and precision."""
    if device.type == 'cpu':
        mem_free_gb = psutil.virtual_memory().free / 1024**3
    elif device.type == 'cuda':
        mem_free_gb = torch.cuda.mem_get_info(device=device)[0] / 1024**3
    elif device.type == 'mps':
        mem_free_gb = torch.mps.recommended_max_memory() / 1024**3
    else:
        raise ValueError(f'Unknown device type: {device.type}')
    tier = bisect_left((5, 8, 20, 60, 80), mem_free_gb)
    if dtype == torch.cfloat:
        return (20_000, 125_000, 200_000, 600_000, 2_000_000, 5_000_000)[tier]
    if dtype == torch.cdouble:
        return (10_000, 60_000, 100_000, 300_000, 1_000_000, 2_000_000)[tier]
    return None


def mem_to_chunksize(device: torch.device, dtype: torch.dtype, *, elements_per_subset: int | None = None) -> int | None:
    """Return the Ryser subset limit for a device and dtype.

    Supplying the number of gathered matrix elements per subset also applies the byte budget
    to automatic chunks. A manual subset limit, including ``None``, takes precedence.
    """
    if elements_per_subset is not None:
        elements_per_subset = index(elements_per_subset)
        if elements_per_subset <= 0:
            raise ValueError('elements_per_subset must be positive')
    if (device, dtype) in dqp.perm_chunksize_dict:
        return dqp.perm_chunksize_dict[device, dtype]
    limit = _default_perm_chunksize(device, dtype)
    if elements_per_subset is None:
        return limit
    capacity = _chunk_capacity(device, dtype.itemsize * elements_per_subset)
    return capacity if limit is None else min(capacity, limit)


def set_perm_chunksize(device: torch.device, dtype: torch.dtype, chunksize: int | None) -> None:
    """Override automatic chunk sizing for Ryser permanents. ``None`` evaluates all subsets of each size together."""
    dqp.perm_chunksize_dict[device, dtype] = chunksize
