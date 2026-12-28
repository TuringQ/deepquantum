"""Combine independent Bosonic sources without losing correlations within a source."""

import math
import sys

import torch

from ...qmath import align_shape
from ...state import BosonicState, combine_bosonic_states

_PRODUCT_RTOL = 1e-5
_FP32_LIMIT = _PRODUCT_RTOL / torch.finfo(torch.float32).eps
_FP64_LIMIT = _PRODUCT_RTOL / torch.finfo(torch.float64).eps


def _uses_tf32(device: torch.device) -> bool:
    """Autocast and CUDA's float32 matmul precision are independent."""
    if device.type != 'cuda':
        return False
    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, 'fp32_precision'):
        return matmul.fp32_precision == 'tf32'
    return matmul.allow_tf32


@torch.no_grad()
def _weight_stats(*weights: torch.Tensor, dtype: torch.dtype = torch.cfloat) -> tuple[float, list[torch.Tensor]]:
    """Return the product condition estimate and individual traces before expansion."""
    # The ratio of absolute to signed weight sums multiplies across independent sources.
    terms = [w.to(dtype) for w in weights]
    totals = [w.sum() for w in terms]
    condition = math.prod(w.abs().sum() / t.abs() for w, t in zip(terms, totals, strict=True))
    return condition.item(), totals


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


def _weight_eps(weight: torch.Tensor) -> float:
    return torch.finfo(torch.promote_types(weight.dtype, torch.float32)).eps


def _prepare_terms(state: BosonicState, dtype: torch.dtype, total: torch.Tensor) -> list[torch.Tensor]:
    mean = state.mean.to(dtype)
    cov = state.cov.to(mean.real.dtype)
    weight = state.weight.to(dtype)
    if not (torch.isfinite(cov).all() & torch.isfinite(mean).all() & torch.isfinite(weight).all()):
        raise ValueError('Bosonic inputs must be finite')
    tol = 64 * _weight_eps(state.weight) * total.real
    if not (torch.isfinite(total) & (total.real > 0) & (total.imag.abs() <= tol)):
        raise ValueError('Expected finite positive real total Bosonic weight')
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


def join_modes(*states: BosonicState, max_bytes: int | None = None, use_prepared: bool | None = None) -> BosonicState:
    """Take the ordered tensor product of independent, single-batch Bosonic states.

    Weights retain their original scale. The prepared-state optimization lets native
    photon moments treat the trace as a constant, even when signed terms cancel.

    Args:
        *states: One or more sources in input wire order, sharing units and device.
        max_bytes: Optional bound on the expanded result tensors.
        use_prepared: Pass ``False`` after editing weights to differentiate the actual
            trace. ``True`` requires prepared inputs of fixed unit trace. By default,
            trainable products use their actual trace except for strongly cancelling
            preparations, where differentiating the sum can lose the gradient.

    Returns:
        A combined ``BosonicState`` in ``xxpp`` order with the first input's cutoff.
        Products prone to weight cancellation use double precision or raise
        ``ValueError`` if the product or its trace gradient is unreliable.
    """
    if not states:
        raise ValueError('Expected at least one Bosonic state')
    if use_prepared is not None and type(use_prepared) is not bool:
        raise TypeError('use_prepared must be a boolean or None')
    dtype = torch.complex64
    for state in states:
        dtype = torch.promote_types(dtype, _state_dtype(state))
        if state.cov.device != states[0].cov.device:
            raise ValueError('All sources must be on the same device')
    nmode = sum(s.nmode for s in states)
    nterms = math.prod(s.weight.shape[1] for s in states)
    _check_size(nmode, nterms, dtype, max_bytes)
    shared = all(s.cov.shape[1] == 1 for s in states)
    weights = [s.weight for s in states]
    condition, totals = _weight_stats(*weights, dtype=dtype)
    # Promoting an already prepared source cannot recover a cancelled derivative.
    sensitive = condition > _FP32_LIMIT
    trainable = any(w.requires_grad for w in weights)
    trust = (not trainable or sensitive or nterms == 1) if use_prepared is None else use_prepared
    prepared = (
        trust
        and shared
        and all(
            getattr(s, '_normalized_source', False) and (total - 1).abs() <= 16 * _weight_eps(s.weight)
            for s, total in zip(states, totals, strict=True)
        )
    )
    if use_prepared and not prepared:
        raise ValueError('use_prepared=True requires prepared unit-trace sources with shared covariance')
    if sensitive and trainable and not prepared:
        raise ValueError('Bosonic weight cancellation prevents reliable gradients for a variable trace')
    # A single prepared source times unit factors retains its original coefficients.
    if sensitive and not (prepared and sum(w.numel() > 1 for w in weights) == 1):
        if states[0].cov.device.type == 'mps':
            raise ValueError('This Bosonic product requires a device with float64 support')
        if dtype != torch.cdouble:
            dtype = torch.cdouble
            _check_size(nmode, nterms, dtype, max_bytes)
            condition, totals = _weight_stats(*weights, dtype=dtype)
        if condition > _FP64_LIMIT:
            raise ValueError('Bosonic weight cancellation exceeds double precision for this product')
    factors = []
    expected = states[0].weight.new_ones((), dtype=dtype)
    for state, total in zip(states, totals, strict=True):
        terms = _prepare_terms(state, dtype, total)
        cov, mean, weight = align_shape(*terms)
        factor = BosonicState([terms[0] if shared else cov, mean, weight], cutoff=state.cutoff)
        expected = expected * total.real
        factor._normalized_source = prepared
        factors.append(factor)
    out = combine_bosonic_states(factors)
    if len(states) == 1:
        out.weight = out.weight.clone()
    _set_covariance_dtypes(out, tuple(dt for state in states for dt in _covariance_dtypes(state)))
    actual = out.weight.detach().sum()
    if not (torch.isfinite(actual) & (actual.real > 0) & torch.isclose(actual, expected, rtol=_PRODUCT_RTOL, atol=0)):
        raise ValueError('Unreliable total Bosonic weight after tensor product. Check precision and cancellation')
    return out
