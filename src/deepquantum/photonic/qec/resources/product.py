"""Combine independent Bosonic sources without losing correlations within a source."""

import math
import sys

import torch

from ...qmath import align_shape
from ...state import BosonicState, combine_bosonic_states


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


def _check_size(nmode: int, nterms: int, dtype: torch.dtype, max_bytes: int | None, *, stage: str = 'joint') -> None:
    """Bound one expanded ``[real cov, complex mean, complex weight]`` triple."""
    _validate_budget(max_bytes)
    dim = 2 * nmode
    size = nterms * (dim**2 + 2 * dim + 2) * (torch.finfo(dtype).bits // 8)
    limit = sys.maxsize if max_bytes is None else min(max_bytes, sys.maxsize)
    if size > limit:
        raise MemoryError(f'{stage} requires {size} bytes for expanded Bosonic tensors, limit is {limit} bytes')


def _state_dtype(state: BosonicState) -> torch.dtype:
    if not isinstance(state, BosonicState):
        raise TypeError('Expected a BosonicState')
    cov, mean, weight = state.cov, state.mean, state.weight
    if cov.ndim != 4 or mean.ndim != 4 or weight.ndim != 2 or not weight.shape[1]:
        raise ValueError('Expected nonempty Bosonic cov, mean and weight tensors')
    if any(x.shape[0] != 1 for x in (cov, mean, weight)):
        raise ValueError('Expected a single Bosonic state (batch size one)')
    dim = 2 * state.nmode
    if not dim or cov.shape[-2:] != (dim, dim) or mean.shape[-2:] != (dim, 1):
        raise ValueError('Invalid xxpp shape for Bosonic covariance or mean')
    if any(x.shape[1] not in (1, weight.shape[1]) for x in (cov, mean)):
        raise ValueError('Bosonic component counts must match the weights or be shared')
    if cov.device != mean.device or cov.device != weight.device:
        raise ValueError('All Bosonic tensors must be on the same device')
    if not cov.is_floating_point() or any(not (x.is_floating_point() or x.is_complex()) for x in (mean, weight)):
        raise ValueError('Expected a real floating covariance and floating or complex mean and weight')
    dtype = torch.promote_types(cov.dtype, torch.promote_types(mean.dtype, weight.dtype))
    return torch.promote_types(dtype, torch.complex64)


def _prepare_terms(state: BosonicState, dtype: torch.dtype) -> list[torch.Tensor]:
    mean = state.mean.to(dtype)
    cov = state.cov.to(mean.real.dtype)
    weight = state.weight.to(dtype)
    if not (torch.isfinite(cov).all() & torch.isfinite(mean).all() & torch.isfinite(weight).all()):
        raise ValueError('Bosonic inputs must be finite')
    return [cov, mean, weight]


def _covariance_dtypes(state: BosonicState, dtypes: tuple[torch.dtype, ...] | None = None) -> tuple[torch.dtype, ...]:
    """Resolve the precision of each input wire before promoting the covariance."""
    if dtypes is None:
        dtypes = getattr(state, '_qec_covariance_dtypes', None)
    elif (
        not isinstance(dtypes, tuple)
        or len(dtypes) != state.nmode
        or any(dt not in (torch.float32, torch.float64) for dt in dtypes)
    ):
        raise ValueError('Expected one float32 or float64 covariance dtype per input wire')
    if dtypes is not None and state.cov.dtype == torch.float64:
        return dtypes
    # Half precision would allow percent-level violations of the uncertainty bound.
    return (torch.promote_types(state.cov.dtype, torch.float32),) * state.nmode


def _clear_covariance_dtypes(state: BosonicState, state_dict: dict, prefix: str, *_) -> None:
    if prefix + 'cov' in state_dict:
        state._qec_covariance_dtypes = None


def _set_covariance_dtypes(state: BosonicState, dtypes: tuple[torch.dtype, ...]) -> None:
    if any(dtype != torch.float64 for dtype in dtypes):
        state._qec_covariance_dtypes = dtypes
        state.register_load_state_dict_pre_hook(_clear_covariance_dtypes)


def join_modes(*states: BosonicState, max_bytes: int | None = None) -> BosonicState:
    """Combine independent GKP data and resource states in input wire order.

    Before joining data with a Bell pair, estimate the number of components
    as ``data.weight.numel() * bell.weight.numel()`` for the actual input label,
    Bell preparation method and truncation. Knill random readout
    supports at most ``2**24`` components. For three modes, ``max_bytes`` counts
    200 bytes per component in float32 or 400 in float64. Readout can promote
    to float64 and peak memory includes additional temporary tensors.
    If the product is too large, reduce squeezing. Pruning signed components
    to save memory can produce negative measurement probabilities.

    Args:
        *states: One or more single-batch Bosonic states sharing units and device.
        max_bytes: Optional bound on the expanded result tensors.

    Returns:
        A joint ``BosonicState`` in ``xxpp`` order with the first input's cutoff.
        Correlations between modes of each source are preserved.
    """
    if not states:
        raise ValueError('Expected at least one Bosonic state')
    dtype = torch.complex64
    for state in states:
        dtype = torch.promote_types(dtype, _state_dtype(state))
        if state.cov.device != states[0].cov.device:
            raise ValueError('All sources must be on the same device')
    nmode = sum(s.nmode for s in states)
    nterms = math.prod(s.weight.shape[1] for s in states)
    _check_size(nmode, nterms, dtype, max_bytes)
    # Native products combine covariances and means independently. Align their
    # components unless every source shares one covariance across its grid.
    shared = all(s.cov.shape[1] == 1 for s in states)
    factors = []
    for state in states:
        terms = _prepare_terms(state, dtype)
        cov, mean, weight = align_shape(*terms)
        factors.append(BosonicState([terms[0] if shared else cov, mean, weight]))
    out = combine_bosonic_states(factors, cutoff=states[0].cutoff)
    if len(states) == 1:
        out.weight = out.weight.clone()
    _set_covariance_dtypes(out, tuple(dt for state in states for dt in _covariance_dtypes(state)))
    return out
