"""Photon-number and quadrature moments of photonic states.

The ``photon_number_moments_*`` functions return the covariance and mean by
default. With explicit ``powers``, each row specifies one exponent per selected
wire in readout order and yields one column of the result.
"""

import itertools
import math
from collections.abc import Callable, Sequence
from functools import lru_cache, partial
from operator import index as operator_index
from typing import Any

import torch

import deepquantum.photonic as dqp

from ..communication import _share_with_shards, _sum_shards
from ..qmath import decimal_to_list, partial_trace
from ..utils import _validation_values


def _fock_shard(state: 'torch.Tensor | dqp.DistributedFockState') -> tuple[torch.Tensor, list[int]]:
    """Keep a singleton axis for each leading mode whose occupation is fixed by the rank."""
    if isinstance(state, torch.Tensor):
        return state, []
    digits = decimal_to_list(state.rank, state.cutoff, state.nmode_global)
    return state.amps.reshape([1] * (1 + len(digits)) + list(state.amps.shape)), digits


def _fock_levels(num: torch.Tensor, wires: list[int], digits: list[int]) -> list[torch.Tensor]:
    """Return the photon numbers represented on each selected axis, in readout order."""
    return [num[digits[i] : digits[i] + 1] if i < len(digits) else num for i in wires]


def photon_number_mean_var_fock(
    state: 'torch.Tensor | dqp.DistributedFockState', nmode: int, cutoff: int, wires: list[int], den_mat: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the photon-number mean and variance for each selected Fock mode.

    Each result has shape ``(batch, len(wires))``. Moments retain the state weight,
    and variance is computed as the second moment minus the squared first moment.
    """
    state, digits = _fock_shard(state)
    if den_mat:
        rho = state.reshape(-1, cutoff**nmode, cutoff**nmode)
        prob = torch.diagonal(rho, dim1=1, dim2=2).reshape([-1] + [cutoff] * nmode).real
    else:
        if state.ndim == nmode:
            state = state.unsqueeze(0)
        prob = abs(state) ** 2
    levels = _fock_levels(torch.arange(cutoff, device=state.device), wires, digits)
    first = []
    second = []
    for i, num in zip(wires, levels, strict=True):
        traced = [j + 1 for j in range(nmode) if j != i]
        p_i = prob.sum(traced) if traced else prob
        first.append((num * p_i).sum(dim=-1))
        second.append((num.square() * p_i).sum(dim=-1))
    mean, raw = torch.stack(first, -1), torch.stack(second, -1)
    if digits:
        mean, raw = _sum_shards(torch.stack([mean, raw])).unbind()
    return mean, raw - mean.square()


def photon_number_mean_var_cv(
    cov: torch.Tensor, mean: torch.Tensor, weight: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the photon-number mean and variance of single-mode Gaussian or Bosonic states.

    With ``weight``, the second axis indexes the Gaussian components of each state.
    """
    if _needs_wide_moments(cov, mean, None, weight, quadratures=True):
        if cov.dtype == torch.double:
            if weight is None:
                second, first = photon_number_moments_gaussian(cov, mean, [0])
                return first.flatten(), second.flatten()
            second, first = photon_number_moments_bosonic(cov, mean, weight, [0], normalize=False)
            # This legacy readout subtracts the square of the unnormalized mean.
            mass = weight.real.sum(-1)
            adjustment = (1 - mass) / torch.where(mass == 0, 1, mass)
            return first.flatten(), second.flatten() + first.flatten() * adjustment * first.flatten()
        result = photon_number_mean_var_cv(
            *_wide_quadratures(cov, mean), None if weight is None else _wide_tensor(weight)
        )
        return _cast_photon_moments(result, cov)
    variance, _, first = gaussian_photon_second_moments(cov, mean)
    first = first[..., 0]
    variance = variance[..., 0, 0]
    if weight is None:
        return first.reshape(-1), variance.reshape(-1)
    exp = (weight * first).sum(-1)
    var = (weight * variance).sum(-1) + ((weight * first.square()).sum(-1) - exp.square())
    if exp.is_complex():
        zeros = exp.real.new_zeros(1)
        assert torch.allclose(exp.imag, zeros, atol=1e-6)
        assert torch.allclose(var.imag, zeros, atol=1e-6)
    return exp.real, var.real


def photon_number_moments_fock(
    state: 'torch.Tensor | dqp.DistributedFockState',
    nmode: int,
    cutoff: int,
    wires: list[int],
    den_mat: bool = False,
    *,
    powers: list[tuple[int, ...]] | None = None,
    normal_ordered: bool = False,
    centered: bool | None = None,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    """Compute photon-number moments from Fock probabilities, tracing out unselected modes."""
    resolved_centered = resolve_photon_centering(powers, normal_ordered, centered)
    state, digits = _fock_shard(state)
    if den_mat:
        rho = state.reshape(-1, cutoff**nmode, cutoff**nmode)
        prob = torch.diagonal(rho, dim1=1, dim2=2).reshape([-1] + [cutoff] * nmode).real
    else:
        if state.ndim == nmode:
            state = state.unsqueeze(0)
        prob = state.real.square() + state.imag.square() if state.is_complex() else state.square()
    unselected = [i + 1 for i in range(nmode) if i not in wires]
    if unselected:
        prob = prob.sum(dim=unselected)
    kept = [i for i in range(nmode) if i in wires]
    perm = [0] + [kept.index(w) + 1 for w in wires]
    prob = prob.permute(perm)
    nwire = len(wires)
    out_dtype = prob.dtype
    acc_dtype = torch.float64 if prob.device.type != 'mps' else out_dtype
    weight = prob.flatten(1).sum(-1)
    if digits:
        # Use the same reduction precision for the denominator and the zeroth moment.
        weight = _sum_shards(weight if powers is None else weight.to(acc_dtype))
    check_moment_weight(weight, normalize)

    def marginal(p: torch.Tensor, active: list[int]) -> torch.Tensor:
        traced = [axis + 1 for axis in range(nwire) if axis not in active]
        return p.sum(dim=traced) if traced else p

    def first_moments(p: torch.Tensor, levels: list[torch.Tensor]) -> torch.Tensor:
        first = torch.stack([(marginal(p, [i]) * num).sum(-1) for i, num in enumerate(levels)], dim=-1)
        return _sum_shards(first) if digits else first

    def centers(first: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # Every shard centers about the same global mean. Its derivative includes
        # the dependence of every shard's centered powers on that mean.
        mean = first / torch.where(w <= 0, torch.ones_like(w), w)[:, None]
        return _share_with_shards(mean) if digits else mean

    if powers is None:
        levels = _fock_levels(torch.arange(cutoff, dtype=out_dtype, device=prob.device), wires, digits)

        def second_moments(p: torch.Tensor, w: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
            if resolved_centered:
                means = centers(first, w)
                factors = [num - means[:, i : i + 1] for i, num in enumerate(levels)]
            else:
                factors = levels
            out = p.new_zeros(p.shape[0], nwire, nwire)
            for i, x in enumerate(factors):
                diagonal = x * (x - 1) if normal_ordered else x.square()
                out[:, i, i] = (marginal(p, [i]) * diagonal).sum(-1)
                for j in range(i + 1, nwire):
                    product = x.unsqueeze(-1) * factors[j].unsqueeze(-2)
                    value = (marginal(p, [i, j]) * product).sum(dim=(-2, -1))
                    out[:, i, j] = value
                    out[:, j, i] = value
            return _sum_shards(out) if digits else out

        first = first_moments(prob, levels)
        second = second_moments(prob, weight, first)
        if resolved_centered and not normalize and bool((weight == 0).any()):

            def jvp_fock_cov(dw: torch.Tensor, dprob: torch.Tensor) -> torch.Tensor:
                directional = second_moments(dprob, dw, first_moments(dprob, levels))
                return _zero_dir_finalize(directional, dw, dprob)

            second = _ZeroWeightCentered.apply(second, weight == 0, jvp_fock_cov, weight, prob)
        if normalize:
            second = second / weight[:, None, None]
            first = first / weight[:, None]
        return second, first

    levels_acc = _fock_levels(torch.arange(cutoff, dtype=acc_dtype, device=prob.device), wires, digits)

    def eval_fock_powers(w_in: torch.Tensor, p_in: torch.Tensor, target_rows: list[tuple[int, ...]]) -> torch.Tensor:
        p_acc = p_in.to(acc_dtype)
        # Check the accumulated gradient just before it flows back to the probability dtype.
        # Upstream scaling can make even a very large joint factor representable.
        if p_acc.requires_grad:
            p_acc = _ReverseGradMask.apply(p_acc, torch.finfo(out_dtype).max)
        means_acc = centers(first_moments(p_acc, levels_acc), w_in.to(acc_dtype)) if resolved_centered else None
        cols = []
        for row in target_rows:
            active = [i for i, k in enumerate(row) if k > 0]
            if not active:
                # The final reduction sums the weight exactly once across ranks.
                cols.append((p_in.flatten(1).sum(-1) if digits else w_in).to(acc_dtype))
                continue
            if resolved_centered and sum(row) == 1:
                # Keep the zero connected to the state even when no other order is requested.
                cols.append(torch.fill(w_in.to(acc_dtype), 0))
                continue
            # Reduce one wire at a time from the last axis. Every Fock level takes part, so terms
            # whose current value is zero (or whose partial sums cancel) still carry gradients.
            p_act = marginal(p_acc, active)
            for wire in reversed(active):
                num = levels_acc[wire]
                shape = [1] * (p_act.ndim - 1) + [len(num)]
                if resolved_centered:
                    assert means_acc is not None
                    shape[0] = p_act.shape[0]
                    base = (num[None, :] - means_acc[:, wire : wire + 1]).reshape(shape)
                else:
                    base = num.reshape(shape)
                # |n - mean| <= cutoff - 1 for physical probabilities, as for raw and factorial moments.
                terms = _fock_level_terms(p_act, base, row[wire], falling=normal_ordered, max_base=cutoff - 1)
                p_act = terms.sum(dim=-1)
            cols.append(p_act)
        result = torch.stack(cols, dim=-1)
        return _sum_shards(result) if digits else result

    zero_mask = weight == 0
    if resolved_centered and not normalize and bool(zero_mask.any()):
        high_indices = [idx for idx, row in enumerate(powers) if sum(row) >= 2]
        high_rows = [powers[idx] for idx in high_indices]
        high_result: torch.Tensor | None = None
        if high_rows:
            high_raw = eval_fock_powers(weight, prob, high_rows)

            def jvp_fock_high(dw: torch.Tensor, dprob: torch.Tensor) -> torch.Tensor:
                return _zero_dir_finalize(eval_fock_powers(dw, dprob, high_rows), dw, dprob)

            high_result = _ZeroWeightCentered.apply(high_raw, zero_mask, jvp_fock_high, weight, prob)
        cols_out = []
        high_pos = 0
        for row in powers:
            deg = sum(row)
            if deg == 0:
                cols_out.append(weight.to(acc_dtype))
            elif deg == 1:
                cols_out.append(torch.fill(weight.to(acc_dtype), 0))
            else:
                assert high_result is not None
                cols_out.append(high_result[:, high_pos])
                high_pos += 1
        return torch.stack(cols_out, dim=-1).to(out_dtype)

    result = eval_fock_powers(weight, prob, powers)
    if normalize:
        result = result / weight.to(acc_dtype)[:, None]
    return result.to(out_dtype)


@lru_cache(maxsize=64)
def _raw_moment_limit(order: int, marginal: bool) -> float:
    """Return a log2 bound for the size of a single Wick variable in float32."""
    row = stirling_second(order)[order]
    if max(row) > torch.finfo(torch.float32).max:
        return -math.inf
    # For j pairs of ladder operators, each choice of 2p operators to
    # contract admits (2p-1)!! <= (2j-1)!! matchings. Thus the factorial
    # moment is at most (2j-1)!! * (max|b| + sqrt(max|A|))**(2j).
    # Allow extra room for the weight, normalization and their adjoints.
    bits = 106 if marginal else 112
    pairings = 1
    limit = math.inf
    for j in range(1, order + 1):
        if marginal:
            pairings *= 2 * j - 1
        limit = min(limit, (bits - math.log2(order * row[j] * pairings)) / (2 * j))
    return limit


def _needs_wide_moments(
    mat_a: torch.Tensor,
    vec_b: torch.Tensor,
    powers: list[tuple[int, ...]] | None,
    weight: torch.Tensor | None = None,
    *,
    normal_ordered: bool = False,
    quadratures: bool = False,
    raw_marginal: bool = False,
) -> bool:
    """Check the range before constructing a photon-count kernel.

    A Wick step takes one singleton or one of at most 2k-1 pairs. With B as
    below, an unweighted jth factorial moment is bounded by B**(2j). Reserve
    room for sums and adjoints, including the Stirling coefficients for raw
    moments. A finite forward result alone does not imply a finite backward.
    """
    double = mat_a.real.dtype == torch.float64
    if (double and powers is not None) or not vec_b.numel():
        return False
    order = 2 if powers is None else max(map(sum, powers))
    if double:
        # Explicit orders use scaled recurrences, including for a second moment
        # that overflows the direct unweighted matrix formula.
        limit = 160
    elif not order:
        return False
    elif normal_ordered:
        limit = 112 / (2 * order)
    else:
        limit = _raw_moment_limit(order, False)
        # Pay for a tighter bound only once the coarse estimate would send
        # even vacuum (V = I, b = 0) to CPU double.
        raw_marginal = raw_marginal and 2.0**limit < math.sqrt(2 * (2 * order - 1))
        if raw_marginal:
            limit = _raw_moment_limit(order, True)
        if limit == -math.inf or (raw_marginal and limit < 0):
            return True
    pairs = mat_a.detach()
    single = vec_b.detach().abs().amax()
    if quadratures:
        # Bound the normally ordered kernel directly from the selected quadratures.
        vacuum = dqp.hbar / (4 * dqp.kappa**2)
        if raw_marginal:
            # Each entry of A is a sum of four entries of (V/vacuum - I)/4.
            pair = (pairs / vacuum - torch.eye(2, dtype=pairs.dtype, device=pairs.device)).abs().amax()
        else:
            pair = pairs.abs().amax() / vacuum + 1
        single = single / math.sqrt(vacuum)
    else:
        pair = pairs.abs().amax()
    bound = single + (1 if raw_marginal else math.sqrt(2 * order - 1)) * pair.sqrt()
    risk = bound > 2.0**limit
    if weight is not None:
        # Both a large seed and a small normalization divisor can consume the headroom.
        w = weight.detach()
        bits = 256 if double else (4 if raw_marginal else 8)
        mass = w.real.sum(-1).abs()
        magnitude = w.abs()
        risk = risk | (magnitude.sum(-1).amax() > 2.0**bits) | ((mass > 0) & (mass < 2.0**-bits)).any()
        if raw_marginal:
            # Keep signed mixtures and tiny seeds in double. A component can
            # underflow before the Stirling coefficient amplifies its moment.
            risk = risk | (w.real.amin() < 2.0**-16)
            if vec_b.is_complex():
                risk = risk | (vec_b.detach().imag != 0).any()
    with _validation_values(risk) as (values, _):
        return bool(values.any())


def _wide_tensor(value: torch.Tensor) -> torch.Tensor:
    """Move before promoting since MPS cannot materialize double precision, even during backward."""
    if value.device.type == 'mps':
        value = value.cpu()
    return value.to(torch.cdouble if value.is_complex() else torch.double)


def _wide_quadratures(cov: torch.Tensor, mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Preserve the input vacuum exactly when promoting the quadratures."""
    vacuum = dqp.hbar / (4 * dqp.kappa**2)
    ratio = vacuum / torch.tensor(vacuum, dtype=cov.dtype, device='cpu').item()
    return _wide_tensor(cov) * ratio, _wide_tensor(mean) * math.sqrt(ratio)


def _cast_photon_moments(
    values: torch.Tensor | tuple[torch.Tensor, torch.Tensor], like: torch.Tensor
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Round the final observables before returning them to the source device."""
    if isinstance(values, tuple):
        return values[0].to(like.dtype).to(like.device), values[1].to(like.dtype).to(like.device)
    return values.to(like.dtype).to(like.device)


def _second_from_powers(
    read: Callable, nwire: int, normal_ordered: bool, centered: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the scaled explicit-order path for extreme double-precision second moments."""
    units = [tuple(int(i == j) for j in range(nwire)) for i in range(nwire)]
    rows = [tuple(x + y for x, y in zip(a, b, strict=True)) for a in units for b in units]
    first = read(powers=units, normal_ordered=False, centered=False)
    second = read(powers=rows, normal_ordered=normal_ordered, centered=centered)
    return second.reshape(-1, nwire, nwire), first


# Exponent budgets for one side of a paired Wick moment and for its seed.
_WICK_BITS = 320
_WEIGHT_BITS = 256
_ADJOINT_BITS = 1000


def _moment_shifts(
    mat_a: torch.Tensor,
    vec_b: torch.Tensor,
    order: int,
    batch: int,
    weight: torch.Tensor | None = None,
    *,
    balance: bool = False,
    centered: bool = False,
    ladder_shift: int = 0,
) -> torch.Tensor | None:
    """Choose a power of two per mode when even a double precision recurrence could overflow.

    Scaling both ladder operators of mode i by 2**(-s_i/2) scales a factorial
    moment of order r by 2**(-r @ s). Components sharing a reference must
    use the same shifts. Leave room for coefficients and reverse derivatives.
    """
    if mat_a.real.dtype != torch.float64 or not order or not batch:
        return None
    pair = mat_a.detach().abs().amax(-1).sqrt() * math.sqrt(2 * order - 1)
    bound = vec_b.detach().abs() + pair
    limit = _WICK_BITS / order
    risk = bound.amax() > 2.0 ** (limit - ladder_shift)
    if weight is not None:
        risk = risk | (weight.detach().abs().amax() > 2.0**_WEIGHT_BITS)
    with _validation_values(risk) as (values, _):
        if not values.any():
            return None
    per_mode = bound.reshape(batch, -1, vec_b.shape[-1] // 2).amax(1)
    # In a joint factorial moment one mode can compensate another. Bound
    # growth and attenuation separately before forming their product.
    logs = per_mode.masked_fill(per_mode == 0, 1).log2()
    if ladder_shift:
        logs = (logs + ladder_shift).masked_fill(per_mode == 0, 0)
    if centered:
        # A connected cumulant contains at most two displacement factors.
        # For a coherent state the variance grows as |alpha|**2, not |alpha|**4.
        # Keep the first cumulant in range even if the unscaled mean overflows.
        pairs = pair.reshape(batch, -1, vec_b.shape[-1] // 2).amax(1).clamp_min(1).log2()
        return 2 * torch.maximum((logs + pairs) / 2 - limit, logs - 505).ceil().clamp_min(0)
    if not balance:
        logs = logs.clamp_min(0)
    return 2 * logs.sign() * (logs.abs() - limit).ceil().clamp_min(0)


def _restore_moments(
    values: torch.Tensor,
    shifts: torch.Tensor,
    powers: list[tuple[int, ...]],
    weight: torch.Tensor | None = None,
    normalizer: torch.Tensor | None = None,
) -> torch.Tensor:
    """Restore each order with finite multipliers so unused adjoints stay zero."""
    exponents = shifts @ shifts.new_tensor(powers).mT
    if weight is None:
        return _apply_moment_scale(values, exponents)

    return _restore_weighted(values, exponents, weight, normalizer)


def _restore_weighted(
    values: torch.Tensor, exponents: torch.Tensor, weight: torch.Tensor, normalizer: torch.Tensor | None
) -> torch.Tensor:
    """Combine weight and normalizer exponents before restoring a moment or a difference."""

    def split(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Detach only the choice of units. Include the exponent of a very small
        # weight or a large normalizer before restoring the scale of the moment.
        power = torch.frexp(x.detach().abs()).exponent.to(exponents.dtype).clamp(-1022, 1022)
        return x * torch.exp2(-power), power

    w, shift = split(weight.unsqueeze(-1).to(values.dtype))
    exponents = exponents + shift
    if normalizer is not None:
        divisor, shift = split(normalizer.unsqueeze(-1))
        values = values / divisor
        exponents = exponents - shift
    # At zero weight scale the weight itself. Its derivative can overflow, but
    # the derivative of the weighted moment w.r.t. the kernel is exactly zero.
    zero = w == 0
    scaled = _apply_moment_scale(torch.where(zero, w, values * w), exponents)
    return torch.where(zero, scaled.masked_fill(~zero, 0) * values, scaled)


def _apply_moment_scale(values: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    """Apply binary exponents without forming an infinite multiplier."""
    # Three steps span the binary64 range from the smallest subnormal to overflow.
    # Treat complex parts separately so a real overflow cannot enter the imaginary part.
    complex_values = values.is_complex()
    if complex_values:
        values = torch.view_as_real(values)
        exponents = exponents.unsqueeze(-1)
    for start in (0, 800, 1600):
        chunk = exponents.sign() * (exponents.abs() - start).clamp(0, 800)
        values = values * torch.exp2(chunk)
    return torch.view_as_complex(values) if complex_values else values


class _LargeMomentGrad(torch.autograd.Function):
    """Rescale only large active outputs during the reverse pass of a scaled recurrence.

    A moment can exceed binary64 while its derivative still fits. For example,
    2*n**2 has slope 4*n. Compute the affected vector-Jacobian product with a
    smaller seed, then undo the scale at the kernel inputs. Keep other columns
    on the original graph to preserve tiny gradients.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(result: torch.Tensor, adjoint_bits: torch.Tensor | None, *inputs: torch.Tensor) -> torch.Tensor:
        return result.view_as(result)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[torch.Tensor, ...], _output: torch.Tensor) -> None:
        ctx.save_for_backward(*inputs)

    @staticmethod
    def jvp(ctx: Any, tangent: torch.Tensor, *args: torch.Tensor) -> torch.Tensor:
        return tangent.view_as(tangent)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        result, adjoint_bits, *inputs = ctx.saved_tensors
        magnitude = result.detach().abs()
        # Two intermediate factors of this size can already exceed binary64.
        large = magnitude > 2.0**512
        active = grad.masked_fill(~large, 0)
        with _validation_values(active) as (values, _):
            if not values.any():
                return (grad, None) + (None,) * len(inputs)
        # Batches are independent. Sharing a scale across rows can underflow
        # the gradient of a weak component in a different batch entry.
        if adjoint_bits is None:
            bits = magnitude.masked_fill(active == 0, 1).amax(1, keepdim=True).log2().clamp_max(_ADJOINT_BITS)
        else:
            bits = adjoint_bits.masked_fill(active == 0, 0).amax(1, keepdim=True)
        seed = active.detach().abs().amax(1, keepdim=True)
        scale = torch.exp2((seed.log2() + bits).floor().clamp(0, _ADJOINT_BITS))
        derivatives = torch.autograd.grad(
            result, inputs, active / scale, retain_graph=True, create_graph=torch.is_grad_enabled(), allow_unused=True
        )
        # Components may be folded into the leading axis of the kernel.
        # Keep a second reverse pass in range if the first derivative is large.
        restored = []
        for d in derivatives:
            if d is not None:
                flat = d.reshape(grad.shape[0], -1) * scale
                d = _large_moment_grad(flat, *inputs).reshape_as(d)
            restored.append(d)
        return grad.masked_fill(large, 0), None, *restored


def _large_moment_grad(
    result: torch.Tensor, *inputs: torch.Tensor | None, adjoint_bits: torch.Tensor | None = None
) -> torch.Tensor:
    if not result.requires_grad or result.real.dtype != torch.float64:
        return result
    sources = [x for x in inputs if x is not None and x.requires_grad]
    return _LargeMomentGrad.apply(result.flatten(1), adjoint_bits, *sources).reshape_as(result) if sources else result


def photon_number_moments_gaussian(
    cov: torch.Tensor,
    mean: torch.Tensor,
    wires: list[int],
    *,
    powers: list[tuple[int, ...]] | None = None,
    normal_ordered: bool = False,
    centered: bool | None = None,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    """Compute photon-number moments from a Gaussian covariance and mean in ``xxpp`` order.

    Gaussian states have unit weight, so ``normalize`` has no effect.
    """
    resolved_centered = resolve_photon_centering(powers, normal_ordered, centered)
    if cov.ndim == 2:
        cov = cov.unsqueeze(0)
    if mean.ndim == 2:
        mean = mean.unsqueeze(0)
    batch = max(cov.shape[0], mean.shape[0])
    cov = cov.expand(batch, -1, -1)
    mean = mean.expand(batch, -1, -1)
    if powers is not None and not normal_ordered and not mean.is_complex():
        active = [i for i in range(len(wires)) if any(row[i] for row in powers)]
        if len(active) == 1:
            i = active[0]
            wires, powers = [wires[i]], [(row[i],) for row in powers]
    cov, mean = gaussian_marginal([cov, mean], wires)
    if _needs_wide_moments(cov, mean, powers, normal_ordered=normal_ordered, quadratures=True):
        if cov.dtype == torch.double:
            read = partial(photon_number_moments_gaussian, cov, mean, list(range(len(wires))))
            return _second_from_powers(read, len(wires), normal_ordered, resolved_centered)
        result = photon_number_moments_gaussian(
            *_wide_quadratures(cov, mean),
            list(range(len(wires))),
            powers=powers,
            normal_ordered=normal_ordered,
            centered=resolved_centered,
        )
        return _cast_photon_moments(result, cov)
    if len(wires) == 1 and powers is not None and not normal_ordered and not mean.is_complex():
        return _single_mode_photon_moments(cov, mean, powers, centered=resolved_centered)
    if powers is None:
        cov_n, g2_num, first = gaussian_photon_second_moments(cov, mean)
        if normal_ordered:
            return g2_num, first
        if resolved_centered:
            return cov_n, first
        return g2_num + first.diag_embed(), first
    mat_a, vec_b = gaussian_normal_ordered_kernel(cov, mean)
    if not normal_ordered:
        return _gaussian_cumulant_photon_moments(mat_a, vec_b, powers, centered=resolved_centered, out_dtype=cov.dtype)
    paired = [row + row for row in powers]
    return weighted_photon_wick(mat_a, vec_b, paired, None).real.to(cov.dtype)


def photon_number_moments_bosonic(
    cov: torch.Tensor,
    mean: torch.Tensor,
    weight: torch.Tensor,
    wires: list[int],
    *,
    powers: list[tuple[int, ...]] | None = None,
    normal_ordered: bool = False,
    centered: bool | None = None,
    normalize: bool = True,
    prepared: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    """Compute photon-number moments of a weighted sum of Gaussian components.

    The component axis follows the optional batch axis. Central moments use the full
    state's mean. Signed or complex weights can cancel, especially at low total weight.
    Set ``prepared`` only for normalized sources with a common covariance.
    """
    resolved_centered = resolve_photon_centering(powers, normal_ordered, centered)
    if cov.ndim == 3:
        cov = cov.unsqueeze(0)
    if mean.ndim == 3:
        mean = mean.unsqueeze(0)
    if weight.ndim == 1:
        weight = weight.unsqueeze(0)
    batch = max(cov.shape[0], mean.shape[0], weight.shape[0])
    ncomb = weight.shape[1]
    cov = cov.expand(batch, ncomb, -1, -1)
    mean = mean.expand(batch, ncomb, -1, -1)
    weight = weight.expand(batch, ncomb)
    cov, mean = gaussian_marginal([cov, mean], wires)
    # Resolve the conservative bound more tightly only where the MPS batch
    # amortizes the extra kernels. Small high-order tables are faster in CPU double.
    raw_marginal = (
        cov.device.type == 'mps'
        and weight.numel() >= 4096
        and powers is not None
        and len(wires) == 1
        and ncomb > 1
        # Differentiating a normalized weight subtracts nearly equal moments.
        and not (normalize and weight.requires_grad)
        and not (normal_ordered or resolved_centered or prepared)
    )
    if _needs_wide_moments(
        cov, mean, powers, weight, normal_ordered=normal_ordered, quadratures=True, raw_marginal=raw_marginal
    ):
        if cov.dtype == torch.double:
            read = partial(
                photon_number_moments_bosonic,
                cov,
                mean,
                weight,
                list(range(len(wires))),
                normalize=normalize,
                prepared=prepared,
            )
            return _second_from_powers(read, len(wires), normal_ordered, resolved_centered)
        result = photon_number_moments_bosonic(
            *_wide_quadratures(cov[:, :1] if prepared else cov, mean),
            _wide_tensor(weight),
            list(range(len(wires))),
            powers=powers,
            normal_ordered=normal_ordered,
            centered=resolved_centered,
            normalize=normalize,
            prepared=prepared,
        )
        return _cast_photon_moments(result, cov)
    # Differentiating a sum of large signed coefficients can swamp the displacement gradient.
    total_weight = 1 + 0 * weight[:, 0].real if prepared else weight.sum(-1).real
    if powers is None:
        check_moment_weight(total_weight, normalize)
        if prepared:
            # Preparations of vacuum, cat and GKP modes share a single covariance.
            if cov.device.type != 'mps':
                mean = mean.cdouble()
            second, g2, first = gaussian_photon_second_moments(cov[:, :1], mean, coeff=weight)
            if normal_ordered:
                second = g2
            elif not resolved_centered:
                second = g2 + first.diag_embed()
            return second.to(cov.dtype), first.to(cov.dtype)
        return component_second_moments(
            *gaussian_photon_second_moments(cov, mean),
            weight,
            total_weight,
            normal_ordered=normal_ordered,
            centered=resolved_centered,
            normalize=normalize,
        )
    out_dtype = cov.dtype
    if (
        ncomb == 1
        and not (weight.is_complex() and bool(weight.imag.any()))
        and not (mean.is_complex() and bool(mean.imag.any()))
    ):
        check_moment_weight(total_weight, normalize)
        mat_a, vec_b = gaussian_normal_ordered_kernel(cov[:, 0], mean[:, 0].real)
        return single_gaussian_moments(
            mat_a,
            vec_b,
            total_weight,
            powers,
            centered=resolved_centered,
            normal_ordered=normal_ordered,
            normalize=normalize,
            out_dtype=out_dtype,
        )
    mat_a, vec_b = gaussian_normal_ordered_kernel(cov[:, :1] if prepared else cov, mean)
    if prepared:
        # The last column carries the reference displacement and the exact trace.
        # The other columns carry displacement differences and component weights.
        ref = reference_component(vec_b, weight)
        vec_b = torch.cat([vec_b - ref, ref], 1)
        weight = torch.cat([weight, total_weight[:, None].to(weight.dtype)], 1)
    if resolved_centered:
        return component_centered_moments(
            mat_a, vec_b, weight, powers, normalize=normalize, out_dtype=out_dtype, with_reference=prepared
        )
    acc_real = torch.float64 if cov.device.type != 'mps' else out_dtype
    weight_e = (
        weight.to(acc_real)
        if not weight.is_complex()
        else weight.to(torch.complex128 if acc_real == torch.float64 else torch.complex64)
    )
    return component_wick_moments(
        mat_a,
        vec_b,
        weight_e,
        total_weight if prepared else weight_e.sum(-1).real,
        powers,
        normal_ordered=normal_ordered,
        normalize=normalize,
        with_reference=prepared,
        # A native MPS recurrence already passed the float32 Stirling bound.
        range_checked=cov.device.type == 'mps' and cov.dtype == torch.float32 and not prepared,
    ).to(out_dtype)


@lru_cache(maxsize=32)
def _stirling_rows(degrees: tuple[int, ...]) -> tuple[tuple[tuple[int, ...], ...], bool, int]:
    """Cache the integer rows, whether they need scaling, and the largest unscaled row sum."""
    order = max(degrees)
    table = stirling_second(order)
    # A large coefficient and a large Wick adjoint may overflow together.
    if max(table[order]) > 2**512:
        return tuple(tuple(table[k]) for k in degrees), True, 0
    if not min(degrees):
        return (), False, 0
    rows = tuple(tuple(table[k][1:]) + (0,) * (order - k) for k in degrees)
    return rows, False, sum(table[order])


def _use_stirling_matmul(factors: torch.Tensor, rows: tuple[tuple[int, ...], ...], range_checked: bool) -> bool:
    """Use dense rows only when the unused triangle cannot multiply an infinity by zero."""
    # For four or five outputs, GEMM pays off consistently only when
    # more than half as many rows as factorial orders are requested.
    min_rows = 4 if 2 * len(rows) > factors.shape[-1] else 6
    if not range_checked or len(rows) < min_rows or not factors.numel():
        return False
    # Autocast can narrow the accumulator. A finite primal does not bound
    # its JVP, including the weight derivative of a dark component.
    if torch.is_autocast_enabled(factors.device.type) or torch._C._functorch.is_functorch_wrapped_tensor(factors):
        return False
    return torch.autograd.forward_ad.unpack_dual(factors).tangent is None


def _trainable_trace(weight: torch.Tensor | None) -> bool:
    """Check both reverse and forward differentiation of the normalization divisor."""
    return weight is not None and (
        weight.requires_grad or torch.autograd.forward_ad.unpack_dual(weight).tangent is not None
    )


def _scaled_stirling_marginal(
    mat_a: torch.Tensor,
    vec_b: torch.Tensor,
    coeff: torch.Tensor,
    normalizer: torch.Tensor | None,
    rows: tuple[tuple[int, ...], ...],
    with_reference: bool,
) -> torch.Tensor:
    """Move excess bits of a Stirling coefficient into the corresponding Wick factors."""
    # F_j(s² A, s b) = s**(2j) F_j(A, b). Split before converting the
    # integer to double, which would overflow starting at order 220.
    groups = {}
    for i, row in enumerate(rows):
        for j, c in enumerate(row):
            if c:
                # Reserve 24 exponent bits for accumulation and derivatives.
                excess = max(0, c.bit_length() - 1000)
                shift = math.ceil(excess / (2 * j)) if excess else 0
                factor = c / (1 << (2 * j * shift))
                groups.setdefault(shift, {}).setdefault(j, []).append((i, factor))
    # Keep the coefficient independent of the normalizer in the local VJP.
    coeff = coeff.view_as(coeff)
    terms = [[] for _ in rows]
    for shift, columns in groups.items():
        values, _ = _weighted_wick_table(
            mat_a,
            vec_b,
            [(j, j) for j in columns],
            coeff,
            normal_ordered=False,
            with_reference=with_reference,
            normalizer=normalizer,
            ladder_shift=shift,
            normalized_sum=not with_reference and _trainable_trace(normalizer),
        )
        factors = values[:, -1] if with_reference else values.sum(1)
        for value, entries in zip(factors.real.unbind(-1), columns.values(), strict=True):
            for i, factor in entries:
                terms[i].append(value * factor)
    result = torch.stack([torch.stack(row, -1).sum(-1) for row in terms], -1)
    return _large_moment_grad(result, mat_a, vec_b, coeff, normalizer)


def component_wick_moments(
    mat_a: torch.Tensor,
    vec_b: torch.Tensor,
    coeff: torch.Tensor,
    weight: torch.Tensor,
    powers: list[tuple[int, ...]],
    *,
    normal_ordered: bool,
    normalize: bool,
    with_reference: bool = False,
    range_checked: bool = False,
) -> torch.Tensor:
    """Sum weighted Gaussian components for raw or factorial photon-number moments."""
    # Sum only the orders required by each product. In particular, an order k
    # never multiplies a higher, possibly overflowing, factorial moment by zero.
    rows = ()
    raw_marginal = not normal_ordered and len(powers[0]) == 1
    if raw_marginal:
        degrees = tuple(row[0] for row in powers)
        # For a handful of terms the transfer to MPS costs more than the scalar sums.
        if mat_a.device.type != 'mps' or sum(degrees) > 5:
            rows, scaled, row_sum = _stirling_rows(degrees)
            if scaled:
                check_moment_weight(weight, normalize)
                return _scaled_stirling_marginal(
                    mat_a, vec_b, coeff, weight if normalize else None, rows, with_reference
                ).to(weight.real.dtype)
    if rows:
        orders = [(j,) for j in range(1, len(rows[0]) + 1)]
    else:
        orders = required_factorial_orders(powers, normal_ordered=normal_ordered, centered=False)
    divisor = check_moment_weight(weight, normalize) if normalize or rows else 1.0
    # Changing the reduction order can amplify cancellation between the
    # numerator and the trace in a normalized weight derivative.
    trainable_trace = normalize and _trainable_trace(weight)
    normalized_sum = trainable_trace and not with_reference and (raw_marginal or mat_a.device.type != 'mps')
    if normalize and mat_a.device.type == 'mps' and not normalized_sum:
        # Normalize the seed before the single-precision recurrence.
        coeff = coeff / weight[:, None]
        normalize = False
    weighted, unscaled = _weighted_wick_table(
        mat_a,
        vec_b,
        [row + row for row in orders],
        coeff,
        normal_ordered=normal_ordered,
        with_reference=with_reference,
        normalizer=weight if normalize else None,
        normalized_sum=normalized_sum,
    )
    weighted = weighted[:, -1] if with_reference else weighted.sum(1)
    if rows:
        factors = weighted.real.contiguous()
        table = factors.new_tensor(rows)
        if unscaled and not with_reference:
            # Reuse the double-precision bounds from _moment_shifts. Allow
            # for both ladders, the seed and eight spare exponent bits.
            spare = 1024 - 2 * _WICK_BITS - _WEIGHT_BITS - 8
            range_checked = math.ldexp(coeff.shape[1] * row_sum, -spare) <= divisor
        if _use_stirling_matmul(factors, rows, range_checked and not trainable_trace):
            return (factors @ table.mT).to(weight.real.dtype)
        # Limit each row to its nonzero prefix, including in forward AD.
        values = [(factors[:, :k] * table[i, :k]).sum(-1) for i, (k,) in enumerate(powers)]
        return torch.stack(values, -1).to(weight.real.dtype)
    fmap = dict(zip(orders, weighted.unbind(-1), strict=True))
    return combine_factorial_moments(
        fmap, powers, weight, normal_ordered=normal_ordered, centered=False, normalize=False
    )


def quadrature_mean_fock(
    state: torch.Tensor,
    nmode: int,
    cutoff: int,
    wires: list[int],
    den_mat: bool = False,
    *,
    phi: Any = None,
    normalize: bool = False,
) -> torch.Tensor:
    """Return the rotated quadrature mean of a Fock state tensor.

    ``phi`` is shared or gives one angle per selected mode, with zero as the default.
    Only adjacent Fock coherences contribute, so no state rotation is needed.
    The result has shape ``(batch, len(wires), 1)``. Set ``normalize=True`` to divide by the state weight.
    """
    state = state.reshape([-1] + [cutoff] * nmode * (2 if den_mat else 1))
    first = quadrature_mean_ladder(fock_annihilation_means(state, nmode, cutoff, wires, den_mat), phi)
    if normalize:
        first = first / quadrature_weight(fock_state_weight(state, nmode, cutoff, den_mat), normalize=True)
    return first


def quadrature_moments_fock(
    state: torch.Tensor,
    nmode: int,
    cutoff: int,
    wires: list[int],
    den_mat: bool = False,
    *,
    centered: bool = True,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the quadrature second moments and mean of a Fock state tensor in ``xxpp`` order.

    Normally ordered ladder moments retain the vacuum commutator at the cutoff
    boundary. Pure inputs are evaluated without constructing a density matrix.
    ``centered`` selects covariance or uncentered second moments.
    ``normalize`` divides both returned tensors by the state weight.
    """
    state = state.reshape([-1] + [cutoff] * nmode * (2 if den_mat else 1))
    factors = torch.arange(1, cutoff, dtype=state.real.dtype, device=state.device).sqrt()

    def lower(tensor: torch.Tensor, axis: int) -> torch.Tensor:
        shape = [1] * tensor.ndim
        shape[axis] = cutoff - 1
        value = tensor.narrow(axis, 1, cutoff - 1) * factors.reshape(shape)
        return torch.cat([value, torch.zeros_like(tensor.narrow(axis, 0, 1))], dim=axis)

    def expectation(tensor: torch.Tensor) -> torch.Tensor:
        if den_mat:
            return tensor.reshape(-1, cutoff**nmode, cutoff**nmode).diagonal(dim1=-2, dim2=-1).sum(-1)
        return (state.conj() * tensor).flatten(1).sum(-1)

    weight = expectation(state).real
    lowered = [lower(state, wire + 1) for wire in wires]
    alpha = torch.stack([expectation(value) for value in lowered], dim=-1)
    normal, anomalous = [], []
    for i, wire in enumerate(wires):
        row = []
        for value in lowered:
            if den_mat:
                row.append(expectation(lower(value, wire + nmode + 1)))
            else:
                row.append((lowered[i].conj() * value).flatten(1).sum(-1))
        normal.append(torch.stack(row, dim=-1))
        anomalous.append(torch.stack([expectation(lower(value, wire + 1)) for value in lowered], dim=-1))
    normal = torch.stack(normal, dim=-2)
    anomalous = torch.stack(anomalous, dim=-2)
    return quadrature_moments_ladder(alpha, normal, anomalous, weight, centered=centered, normalize=normalize)


# Moment requests and state weights


def moment_wires(wires: int | list[int] | None, nmode: int) -> list[int]:
    """Validate distinct mode indices, preserving their readout order."""
    if wires is None:
        wires = list(range(nmode))
    elif not isinstance(wires, (list, tuple)):
        wires = [wires]
    try:
        wires = [_moment_index(wire) for wire in wires]
    except TypeError as exc:
        raise ValueError('wires must contain integer mode indices') from exc
    if not wires or any(wire < 0 or wire >= nmode for wire in wires) or len(set(wires)) != len(wires):
        raise ValueError('wires must contain distinct valid mode indices (one entry per mode in a joint readout)')
    return wires


def moment_powers(powers: Sequence[Sequence[int]] | torch.Tensor, nwire: int) -> list[tuple[int, ...]]:
    """Validate one nonnegative integer exponent per selected mode and preserve row order."""
    if isinstance(powers, torch.Tensor):
        powers = powers.tolist()
    terms = []
    try:
        for row in powers:
            term = tuple(map(_moment_index, row))
            if len(term) != nwire or min(term) < 0:
                raise ValueError('powers requires one nonnegative integer per selected wire in each row')
            terms.append(term)
    except TypeError as exc:
        raise ValueError('powers must be rows of nonnegative integers') from exc
    if not terms:
        raise ValueError('powers must contain at least one row')
    return terms


def _moment_index(value: Any) -> int:
    """Read an integer wire index or exponent, rejecting booleans."""
    if isinstance(value, bool) or (isinstance(value, torch.Tensor) and value.dtype == torch.bool):
        raise TypeError('Expected an integer, got a boolean')
    return operator_index(value)


def first_order_indices(powers: list[tuple[int, ...]]) -> list[int] | None:
    """Return the requested mean columns in order if every product has degree one."""
    if all(sum(row) == 1 for row in powers):
        return [row.index(1) for row in powers]
    return None


def resolve_photon_centering(
    powers: Sequence[Sequence[int]] | torch.Tensor | None,
    normal_ordered: bool,
    centered: bool | None,
) -> bool:
    """Default to centering only for the ordinary second-moment matrix."""
    if normal_ordered and centered:
        raise ValueError('normal_ordered and centered cannot both be True')
    if centered is None:
        return powers is None and not normal_ordered
    return centered


def check_moment_weight(weight: torch.Tensor, normalize: bool) -> float:
    """Validate weights and return the smallest normalization divisor."""
    with _validation_values(weight) as (values, _):
        if not torch.isfinite(values).all():
            raise ValueError('Moments require a finite state weight')
        divisor = values.real.amin().item() if normalize and values.numel() else 1.0
        if divisor <= 0:
            raise ValueError('Normalized moments require a positive state weight')
        return divisor


def quadrature_weight(weight: torch.Tensor, normalize: bool) -> torch.Tensor:
    """Broadcast the validated state weight over quadrature coordinates."""
    check_moment_weight(weight, normalize)
    return weight.real[..., None, None]


# Quadrature projections and ladder operators


def gaussian_marginal(state: list[torch.Tensor], wires: list[int]) -> list[torch.Tensor]:
    """Select the joint covariance and mean on the requested wires in ``xxpp`` order."""
    cov, mean = state
    nmode = cov.shape[-1] // 2
    if wires == list(range(nmode)):
        return state
    idx = torch.tensor(wires + [w + nmode for w in wires], dtype=torch.long, device=cov.device)
    return [cov[..., idx[:, None], idx], mean[..., idx, :]]


def quadrature_angles(phi: Any, nwire: int, like: torch.Tensor, *, flatten: bool = False) -> torch.Tensor:
    """Get one angle per selected mode, optionally flattening legacy mean-readout inputs."""
    options = {'dtype': like.real.dtype, 'device': like.device}
    if isinstance(phi, (list, tuple)) and len(phi):
        values = [torch.as_tensor(angle, **options) for angle in phi]
        angles = torch.stack([value.squeeze() for value in values] if flatten else values)
    else:
        angles = torch.as_tensor(0.0 if phi is None else phi, **options)
    if flatten and angles.ndim > 1:
        angles = angles.flatten()
    if angles.ndim > 1 or angles.numel() not in (1, nwire):
        raise ValueError('phi must be a shared angle or one angle per selected wire')
    return angles.expand(nwire)


def project_quadrature_mean(first: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Project ``xxpp`` means onto one quadrature per mode without building a projection matrix."""
    x, p = first.chunk(2, dim=-2)
    return x * angles.cos()[:, None] + p * angles.sin()[:, None]


def project_quadrature_moments(
    second: torch.Tensor, first: torch.Tensor, phi: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project ``xxpp`` first and second moments onto one quadrature per selected mode."""
    angles = quadrature_angles(phi, first.shape[-2] // 2, first)
    projection = torch.cat([angles.cos().diag(), angles.sin().diag()], dim=-1)
    return projection @ second @ projection.mT, projection @ first


def quadrature_mean_ladder(alpha: torch.Tensor, phi: Any) -> torch.Tensor:
    """Rotate annihilation means into quadrature units, retaining their state weight."""
    angles = quadrature_angles(phi, alpha.shape[-1], alpha, flatten=True)
    mean = (alpha * torch.exp(-1j * angles)).real
    return (dqp.hbar**0.5 / dqp.kappa * mean).unsqueeze(-1)


def quadrature_moments_ladder(
    alpha: torch.Tensor,
    normal: torch.Tensor,
    anomalous: torch.Tensor,
    weight: torch.Tensor,
    *,
    centered: bool = True,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Convert unnormalized ladder moments to ``xxpp`` quadrature moments.

    ``alpha`` stores :math:`\operatorname{Tr}(\rho a_i)`, ``normal`` stores
    :math:`\operatorname{Tr}(\rho a_i^\dagger a_j)` and ``anomalous`` stores
    :math:`\operatorname{Tr}(\rho a_i a_j)`. The last two axes of the latter tensors
    follow the mode order of ``alpha``. A leading batch axis is preserved.

    See https://arxiv.org/pdf/2209.06069v5 Eqs.(4), (11) and (12).
    Here :math:`\hbar_{\mathrm{paper}}=\hbar/(2\kappa^2)`.
    """
    scale = dqp.hbar / (4 * dqp.kappa**2)
    eye = torch.eye(alpha.shape[-1], dtype=alpha.real.dtype, device=alpha.device) * weight[..., None, None]
    xx = scale * (2 * (anomalous.real + normal.real) + eye)
    pp = scale * (2 * (normal.real - anomalous.real) + eye)
    xp = 2 * scale * (anomalous.imag + normal.imag)
    second = torch.cat([torch.cat([xx, xp], dim=-1), torch.cat([xp.mT, pp], dim=-1)], dim=-2)
    mean = 2 * scale**0.5 * torch.cat([alpha.real, alpha.imag], dim=-1).unsqueeze(-1)
    return quadrature_moments_from_raw(second, mean, weight, centered=centered, normalize=normalize)


def quadrature_moments_from_raw(
    second: torch.Tensor,
    first: torch.Tensor,
    weight: torch.Tensor,
    *,
    centered: bool = True,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Center and normalize weighted quadrature moments independently."""
    weight = quadrature_weight(weight, normalize)
    if centered:
        # A zero-probability event contributes zero to unnormalized centered moments.
        denominator = torch.where(weight == 0, torch.ones_like(weight), weight)
        # Divide before multiplying to avoid underflow for small event weights.
        second = second - first @ (first / denominator).mT
    if normalize:
        second, first = second / weight, first / weight
    return second, first


def fock_annihilation_means(
    state: torch.Tensor, nmode: int, cutoff: int, wires: list[int], den_mat: bool
) -> torch.Tensor:
    """Read the unnormalized annihilation mean from adjacent number coherences on each wire."""
    factor = torch.arange(1, cutoff, device=state.device, dtype=state.real.dtype).sqrt()
    mean = []
    if den_mat:
        state = state.reshape(-1, cutoff**nmode, cutoff**nmode)
        for wire in wires:
            trace_lst = [i for i in range(nmode) if i != wire]
            reduced_dm = partial_trace(state, nmode, trace_lst, cutoff)  # (batch, cutoff, cutoff)
            reduced_dm = reduced_dm.reshape(-1, cutoff, cutoff)
            off_diag = reduced_dm.diagonal(offset=-1, dim1=1, dim2=2)  # rho_{n+1, n}
            term = factor * off_diag
            mean.append(term.sum(dim=1))
    else:
        factor = factor.view([1, -1] + [1] * (nmode - 1))
        for wire in wires:
            pm_shape = list(range(1, nmode + 1))
            pm_shape.remove(wire + 1)
            pm_shape = [0] + [wire + 1] + pm_shape
            state_i = state.permute(pm_shape)
            cn = state_i[:, :-1, ...]  # n
            cn1 = state_i[:, 1:, ...]  # n+1
            term = factor * (cn.conj() * cn1)
            mean.append(term.sum(dim=tuple(range(1, nmode + 1))))
    return torch.stack(mean, dim=-1)


def fock_state_weight(state: torch.Tensor, nmode: int, cutoff: int, den_mat: bool) -> torch.Tensor:
    """Return the retained trace or squared norm in each Fock batch entry."""
    if den_mat:
        return state.reshape(-1, cutoff**nmode, cutoff**nmode).diagonal(dim1=-2, dim2=-1).sum(-1).real
    return state.reshape(-1, cutoff**nmode).abs().square().sum(-1)


# Gaussian photon counts


def gaussian_photon_second_moments(
    cov: torch.Tensor, mean: torch.Tensor, *, coeff: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute photon covariance, factorial second moments and means.

    With coefficients, components must share a covariance and have unit total weight.
    """
    nwire = cov.shape[-1] // 2
    scale = cov.new_full((), dqp.hbar / (4 * dqp.kappa**2))
    v = (cov / scale).to(mean.dtype)
    delta = v - torch.eye(2 * nwire, dtype=v.dtype, device=v.device)
    mu = mean.squeeze(-1) / scale.sqrt()
    dx = delta[..., :nwire, :nwire]
    dp = delta[..., nwire:, nwire:]
    dxp = delta[..., :nwire, nwire:]
    dpx = delta[..., nwire:, :nwire]

    def displacement(left: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return bilinear displacement terms of the mean and excess correlation."""
        x, p = left.chunk(2, dim=-1)
        y, q = right.chunk(2, dim=-1)
        local = 0.25 * (x * y + p * q)
        extra = 0.25 * (
            x.unsqueeze(-1) * dx * y.unsqueeze(-2)
            + x.unsqueeze(-1) * dxp * q.unsqueeze(-2)
            + p.unsqueeze(-1) * dpx * y.unsqueeze(-2)
            + p.unsqueeze(-1) * dp * q.unsqueeze(-2)
        )
        return local, extra

    reference = mu if coeff is None else reference_component(mu.real, coeff)
    first, excess = displacement(reference, reference)
    first = first + 0.25 * (dx.diagonal(dim1=-2, dim2=-1) + dp.diagonal(dim1=-2, dim2=-1))
    excess = excess + 0.125 * (dx.square() + dp.square() + dxp.square() + dpx.square())
    if coeff is not None:
        # Factor the difference of quadratic terms before adding the common background.
        offset, corr = displacement(mu - reference, mu + reference)
        shift = (coeff[..., None] * offset).sum(1).real
        corr = (corr + corr.mT) * 0.5 + offset.unsqueeze(-1) * offset.unsqueeze(-2)
        spread = (coeff[..., None, None] * corr).sum(1).real
        first = first[:, 0].real
        excess = excess[:, 0].real + spread
        cross = first.unsqueeze(-1) * shift.unsqueeze(-2)
        g2_num = excess + first.unsqueeze(-1) * first.unsqueeze(-2) + (cross + cross.mT)
        excess = excess - shift.unsqueeze(-1) * shift.unsqueeze(-2)
        first = first + shift
    else:
        g2_num = excess + first.unsqueeze(-1) * first.unsqueeze(-2)
    cov_n = excess + first.diag_embed()
    return cov_n, g2_num, first


def ladder_photon_second_moments(
    mat_a: torch.Tensor, vec_b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Return covariance, factorial second moments and means from the :math:`(\hat a^\dagger,\hat a)` kernel."""
    nwire = vec_b.shape[-1] // 2
    a_ss = mat_a[..., :nwire, :nwire]
    a_st = mat_a[..., :nwire, nwire:]
    a_ts = mat_a[..., nwire:, :nwire]
    a_tt = mat_a[..., nwire:, nwire:]
    b_s = vec_b[..., :nwire]
    b_t = vec_b[..., nwire:]
    first = a_st.diagonal(dim1=-2, dim2=-1) + b_s * b_t
    excess_corr = (
        a_ss * a_tt
        + a_st * a_ts
        + a_ss * (b_t.unsqueeze(-1) * b_t.unsqueeze(-2))
        + a_tt * (b_s.unsqueeze(-1) * b_s.unsqueeze(-2))
        + a_st * (b_t.unsqueeze(-1) * b_s.unsqueeze(-2))
        + a_ts * (b_s.unsqueeze(-1) * b_t.unsqueeze(-2))
    )
    cov_n = excess_corr + first.diag_embed()
    g2_num = excess_corr + first.unsqueeze(-1) * first.unsqueeze(-2)
    return cov_n, g2_num, first


def gaussian_normal_ordered_kernel(cov: torch.Tensor, mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Build the normally ordered Gaussian kernel in :math:`(\hat a^\dagger,\hat a)` order."""
    nwire = cov.shape[-1] // 2
    scale = cov.new_full((), dqp.hbar / (4 * dqp.kappa**2))
    delta = 0.25 * (cov / scale - torch.eye(2 * nwire, dtype=cov.dtype, device=cov.device))
    dx = delta[..., :nwire, :nwire]
    dp = delta[..., nwire:, nwire:]
    dxp = delta[..., :nwire, nwire:]
    dpx = delta[..., nwire:, :nwire]
    # Direct block expansion of (1/4) * Omega @ delta @ Omega^H avoids complex matmul on MPS.
    sum_xp = dx + dp
    diff_xp = dx - dp
    anti_xp = dpx - dxp
    sym_xp = dpx + dxp
    # Reorder from (a, a^\dagger) to (a^\dagger, a):
    #   mat_a = [[(a^\dagger, a^\dagger), (a^\dagger, a)], [(a, a^\dagger), (a, a)]].
    a_ss = torch.complex(diff_xp, -sym_xp)
    a_st = torch.complex(sum_xp, -anti_xp)
    a_ts = torch.complex(sum_xp, anti_xp)
    a_tt = torch.complex(diff_xp, sym_xp)
    mat_a = torch.cat([torch.cat([a_ss, a_st], dim=-1), torch.cat([a_ts, a_tt], dim=-1)], dim=-2)
    mu = mean.squeeze(-1) * (0.5 / scale.sqrt())
    mux = mu[..., :nwire]
    mup = mu[..., nwire:]
    # Holomorphic continuation: a^\dagger -> (mux - i mup) / 2sqrt(c), a -> (mux + i mup) / 2sqrt(c).
    if mu.is_complex():
        b_s = mux - 1j * mup
        b_t = mux + 1j * mup
    else:
        b_s = torch.complex(mux, -mup)
        b_t = torch.complex(mux, mup)
    vec_b = torch.cat([b_s, b_t], dim=-1)
    return mat_a, vec_b


def component_second_moments(
    cov: torch.Tensor,
    g2: torch.Tensor,
    first: torch.Tensor,
    coeff: torch.Tensor,
    weight: torch.Tensor,
    *,
    normal_ordered: bool,
    centered: bool,
    normalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine Gaussian photon counts over the component axis of a Bosonic or Bargmann state.

    Each component contributes its covariance plus the outer product of its mean offset from
    the common center. Keep complex terms until after the weighted sum.
    """
    if normal_ordered:
        second = g2
    elif centered:
        second = cov
    else:
        second = g2 + first.diag_embed()

    single = coeff.shape[1] == 1
    if normalize and single:
        # The coefficient cancels exactly. Retain its zero gradient without dividing by a tiny weight.
        zero = 0 * weight.to(first.real.dtype)
        return second[:, 0].real + zero[:, None, None], first[:, 0].real + zero[:, None]

    mean = (first * coeff[..., None]).sum(1).real
    if centered and not single:
        safe_weight = torch.where(weight == 0, torch.ones_like(weight), weight)
        offset = first - (mean / safe_weight[:, None])[:, None, :]
        second = cov + offset.unsqueeze(-1) * offset.unsqueeze(-2)
    second = (second * coeff[..., None, None]).sum(1).real
    if normalize:
        second = second / weight[:, None, None]
        mean = mean / weight[:, None]
    elif centered and not single and bool((weight == 0).any()):
        # A single component's unnormalized covariance is already linear in its weight.
        second = _zero_weight_component_covariance(second, weight, cov, first, coeff)
    return second, mean


def single_gaussian_moments(
    mat_a: torch.Tensor,
    vec_b: torch.Tensor,
    weight: torch.Tensor,
    powers: list[tuple[int, ...]],
    *,
    centered: bool,
    normal_ordered: bool,
    normalize: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Evaluate one Gaussian term, seeding the recurrence with its weight only for unnormalized moments."""
    seed = None if normalize else weight
    if normal_ordered:
        paired = [row + row for row in powers]
        result = weighted_photon_wick(mat_a, vec_b, paired, seed).real.to(out_dtype)
    else:
        result = _gaussian_cumulant_photon_moments(
            mat_a, vec_b, powers, centered=centered, out_dtype=out_dtype, weight=seed
        )
    if normalize:
        return result + 0 * weight.to(out_dtype).unsqueeze(-1)
    return result


def reference_component(values: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    """Select the displacement of the component with the largest absolute weight in each batch."""
    index = coeff.abs().argmax(1, keepdim=True)
    return values.gather(1, index[..., None].expand(-1, 1, values.shape[-1]))


def _component_product(terms: torch.Tensor, moments: torch.Tensor) -> torch.Tensor:
    """Update weighted Gaussian components and their sum in the last column.

    The last term is common to all components. The preceding terms are differences
    from it. Multiply the common term by the already summed moment just once.
    """
    product = terms * moments
    local = product[:, :-1] + terms[:, -1:] * moments[:, :-1]
    return torch.cat([local, product.sum(1, keepdim=True)], 1)


def component_centered_moments(
    mat_a: torch.Tensor,
    vec_b: torch.Tensor,
    coeff: torch.Tensor,
    powers: list[tuple[int, ...]],
    *,
    normalize: bool,
    out_dtype: torch.dtype,
    with_reference: bool = False,
) -> torch.Tensor:
    """Compute moments about the full state's mean, keeping any reference column separate."""
    return _gaussian_cumulant_photon_moments(
        mat_a if with_reference else mat_a.flatten(0, 1),
        vec_b if with_reference else vec_b.flatten(0, 1),
        powers,
        centered=True,
        out_dtype=out_dtype,
        component_weight=coeff,
        with_reference=with_reference,
        normalize=normalize,
    )


def _single_mode_photon_moments(
    cov: torch.Tensor, mean: torch.Tensor, powers: list[tuple[int, ...]], *, centered: bool
) -> torch.Tensor:
    r"""Compute factorial cumulants in the real quadratures of a single Gaussian mode.

    With vacuum variance :math:`v_0`, set :math:`B=(V/v_0-I)/2` and :math:`u=d/\sqrt{v_0}`.
    The kth derivative of :math:`(I-xB)^{-1}` at zero is :math:`P_k=k! B^k`.
    """
    dtype = cov.dtype if cov.device.type == 'mps' else torch.float64
    vacuum = dqp.hbar / (4 * dqp.kappa**2)
    power = torch.eye(2, dtype=dtype, device=cov.device).expand_as(cov)
    b = (cov / vacuum - power) * 0.5
    u = mean.to(dtype) / math.sqrt(vacuum)
    order = max(row[0] for row in powers)
    shifts = _moment_shifts(b, u.squeeze(-1), order, cov.shape[0], centered=centered)
    if shifts is not None:
        scale = torch.exp2(-0.5 * shifts.unsqueeze(-1))
        b, u = b * scale * scale, u * scale
    fac_cum = {}
    for k in range(1, order + 1):
        displacement = (u.mT @ power @ u).flatten() * (k / 4)
        power = k * (power @ b)
        fac_cum[(k,)] = power.diagonal(dim1=-2, dim2=-1).sum(-1) / (2 * k) + displacement
    base = power.new_ones(cov.shape[0])
    result = _moments_from_factorial_cumulants(
        fac_cum, powers, base, centered=centered, out_dtype=cov.dtype, shifts=shifts
    )
    return _large_moment_grad(result, cov, mean) if shifts is not None else result


def _gaussian_cumulant_photon_moments(
    mat_a: torch.Tensor,
    vec_b: torch.Tensor,
    powers: list[tuple[int, ...]],
    *,
    centered: bool,
    out_dtype: torch.dtype,
    weight: torch.Tensor | None = None,
    component_weight: torch.Tensor | None = None,
    with_reference: bool = False,
    normalize: bool = True,
) -> torch.Tensor:
    r"""Compute Gaussian photon-number moments from factorial cumulants.

    For ladder parameters :math:`A,b`, let :math:`X` have diagonal blocks zero and off-diagonal
    blocks :math:`\operatorname{diag}(x)`. The factorial cumulants are derivatives at zero of

    .. math::

        \log\left\langle\prod_i (1+x_i)^{n_i}\right\rangle
        = -\tfrac12\log\det(I-AX) + \tfrac12 b^{\mathsf T}X(I-AX)^{-1}b.

    Cache the derivatives of :math:`(I-AX)^{-1}` in ``p_mat``. Centering shifts only the
    first cumulants. For a mixture, use the common mean and sum the weighted moments.
    With ``with_reference``, compute cumulant differences against the last column
    and carry the summed moment in that column throughout the recurrence.
    """
    order = max(map(sum, powers))
    nwire = vec_b.shape[-1] // 2
    batch = mat_a.shape[0]
    acc_real = torch.float64 if mat_a.device.type != 'mps' else out_dtype
    acc_complex = torch.complex128 if acc_real == torch.float64 else torch.complex64
    grouped = component_weight is not None
    if component_weight is not None:
        base = component_weight.to(acc_complex)
    else:
        base = mat_a.real.new_ones(batch, dtype=acc_real) if weight is None else weight.to(acc_real).expand(batch)
    active = [i for i in range(nwire) if any(row[i] > 0 for row in powers)]
    if not active:
        if grouped:
            total = base[:, -1].real if with_reference else base.sum(1).real
            check_moment_weight(total, normalize)
            base = 1 + 0 * total if normalize else total
        return base.unsqueeze(-1).repeat(1, len(powers)).to(out_dtype)

    idx = active + [i + nwire for i in active]
    a_act = mat_a[..., idx, :][..., idx].to(acc_complex)
    b_act = vec_b[..., idx].to(acc_complex)
    nact = len(active)
    reduced_powers = [tuple(row[i] for i in active) for row in powers]

    needed: set[tuple[int, ...]] = set()
    for row in reduced_powers:
        for sub in itertools.product(*(range(c + 1) if c else (0,) for c in row)):
            needed.add(sub)
    ordered = sorted(needed, key=sum)
    zero = (0,) * nact

    # For a thermal mode P_k = k! nbar**k can exceed float32 before the weight enters.
    # Using A/4 and b/2 scales each order-k cumulant by 4**(-k).
    # The moment recurrence preserves this scaling because the degrees add.
    scaled = (weight is not None or grouped) and acc_real == torch.float32
    offset = 0
    shifts = _moment_shifts(a_act, b_act, order, a_act.shape[0], base, centered=centered)
    if shifts is not None:
        if grouped:
            # The first cumulant of each component also contains its intensity
            # offset from the mixture. Measure differences in common units so
            # equal bright intensities cancel before estimating their growth.
            units = shifts.reshape(base.shape[0], -1, nact).amax(1, keepdim=True)
            b = b_act.detach().reshape(*base.shape, -1) * torch.exp2(-0.5 * units).repeat(1, 1, 2)
            if with_reference:
                b = torch.cat([b[:, :-1] + b[:, -1:], b[:, -1:]], 1)
            intensity = b[..., :nact] * b[..., nact:]
            ref = intensity[:, -1:] if with_reference else reference_component(intensity.real, base.detach())
            growth = (intensity - ref).abs().log2() + units
            extra = 2 * (growth / 2 - _WICK_BITS / order).ceil()
            shifts = torch.maximum(shifts, extra.amax(1) if with_reference else extra.flatten(0, 1))
        if grouped and not with_reference:
            # Each component must also fit the common center. Bound its scale
            # using the relative weights, so an inactive or very faint bright
            # component cannot flush the other components to zero.
            local = shifts.reshape(*base.shape, nact)
            mass = base.detach().real.sum(1, keepdim=True).abs()
            relative = base.detach().abs().log2() - mass.masked_fill(mass == 0, 1).log2()
            common = (local + relative.unsqueeze(-1)).amax(1, keepdim=True) + math.log2(base.shape[1])
            shifts = torch.maximum(local, 2 * (common / 2).ceil()).flatten(0, 1)
        scale = torch.exp2(-0.5 * shifts).repeat(1, 2)
        if with_reference:
            scale = scale[:, None]
        a_act = a_act * scale.unsqueeze(-1) * scale.unsqueeze(-2)
        b_act = b_act * scale
    elif scaled:
        a_act = a_act * 0.25
        b_act = b_act * 0.5
        # Keep the highest requested moment near its natural scale to avoid amplifying
        # reverse gradients. Cap the seed boost to leave room for lower moments.
        offset = min(16, order)

    # For shared covariance, b^T Q b - r^T Q r = (b-r)^T Q (b+r) for symmetric Q.
    left = b_act
    if with_reference:
        ref = b_act[:, -1:]
        b_act = torch.cat([b_act[:, :-1] + 2 * ref, ref], 1)

    a_col_s = [a_act[..., :, i + nact] for i in range(nact)]
    a_col_t = [a_act[..., :, i] for i in range(nact)]
    be_s = [left[..., i + nact] for i in range(nact)]
    be_t = [left[..., i] for i in range(nact)]

    eye = torch.eye(2 * nact, dtype=acc_complex, device=a_act.device).expand_as(a_act)
    p_mat: dict[tuple[int, ...], torch.Tensor] = {zero: eye}
    fac_cum: dict[tuple[int, ...], torch.Tensor] = {}
    for r in ordered:
        deg = sum(r)
        if deg == 0:
            continue
        p_r = None
        disp_r = None
        for i, c in enumerate(r):
            if c:
                prev = r[:i] + (c - 1,) + r[i + 1 :]
                p_prev = p_mat[prev]
                # P_prev @ G_i has only columns i and i + nact nonzero; elementwise sum avoids complex matmul on MPS.
                col_i = (p_prev * a_col_s[i].unsqueeze(-2)).sum(-1)
                col_in = (p_prev * a_col_t[i].unsqueeze(-2)).sum(-1)
                # The initial identity can be shared across a vmap batch.
                term_p = col_i.new_zeros(p_prev.shape)
                term_p[..., :, i] = c * col_i
                term_p[..., :, i + nact] = c * col_in
                p_r = term_p if p_r is None else p_r + term_p
                pb_i = (p_prev[..., i, :] * b_act).sum(-1)
                pb_in = (p_prev[..., i + nact, :] * b_act).sum(-1)
                term_d = (0.5 * c) * (be_s[i] * pb_i + be_t[i] * pb_in)
                disp_r = term_d if disp_r is None else disp_r + term_d
        assert p_r is not None and disp_r is not None
        p_mat[r] = p_r
        tr_r = p_r.diagonal(dim1=-2, dim2=-1).sum(-1) / (2 * deg)
        if with_reference:
            fac_cum[r] = torch.cat([disp_r[:, :-1], tr_r + disp_r[:, -1:]], 1)
        else:
            fac_cum[r] = tr_r + disp_r if grouped else (tr_r + disp_r).real

    result = _moments_from_factorial_cumulants(
        fac_cum,
        reduced_powers,
        base,
        centered=centered,
        out_dtype=out_dtype,
        offset=offset,
        shifts=shifts,
        with_reference=with_reference,
        normalize=normalize,
    )
    return _large_moment_grad(result, mat_a, vec_b, base) if shifts is not None else result


def _moments_from_factorial_cumulants(
    fac_cum: dict[tuple[int, ...], torch.Tensor],
    reduced_powers: list[tuple[int, ...]],
    base: torch.Tensor,
    *,
    centered: bool,
    out_dtype: torch.dtype,
    offset: int = 0,
    shifts: torch.Tensor | None = None,
    with_reference: bool = False,
    normalize: bool = True,
) -> torch.Tensor:
    """Convert factorial cumulants in ascending degree order to raw or central moments.

    The seed is a vector of state weights or a matrix of component weights. With a
    nonzero offset, the input cumulants of degree k include a factor of 4**(-k).
    """
    zero = (0,) * len(reduced_powers[0])
    grouped = base.ndim == 2
    if with_reference:
        coeff, total = base[:, :-1], base[:, -1].real
    elif grouped:
        coeff = base
        anchor = coeff.abs().argmax(1, keepdim=True)
        total = coeff.sum(1).real
        check_moment_weight(total, normalize)
        zero_mass = total == 0
        divisor = torch.where(zero_mass, torch.ones_like(total), total)
        base = coeff.reshape(-1)
    if offset:
        base = base * 4.0**offset

    if shifts is not None:
        exponents = shifts @ shifts.new_tensor(list(fac_cum)).mT
        if with_reference:
            exponents = exponents[:, None]
        row_shifts = dict(zip(fac_cum, exponents.unbind(-1), strict=True))

    def component_units(row: tuple[int, ...]) -> torch.Tensor | int:
        if shifts is None:
            return 1
        scales = row_shifts[row].reshape_as(coeff)
        return torch.exp2(scales - scales.amin(1, keepdim=True))

    max_ord = max((max(row, default=0) for row in reduced_powers), default=0)
    stirling = stirling_second(max_ord)
    cum: dict[tuple[int, ...], torch.Tensor] = {}
    for r in fac_cum:
        deg = sum(r)
        if centered and deg == 1:
            if with_reference:
                residual = fac_cum[r][:, :-1]
                shift = (residual * coeff).sum(1, keepdim=True).real
                cum[r] = torch.cat([residual, -shift.to(base.dtype)], 1)
            elif grouped:
                # Only the first cumulant changes under translation. Use one real reference
                # so that equal component means cancel before multiplying by the weights.
                units = component_units(r)
                local = fac_cum[r].reshape_as(coeff) * units
                residual = local - local.real.gather(1, anchor)
                shift = (residual * coeff).sum(1).real / divisor
                cum[r] = ((residual - shift[:, None]) / units).reshape(-1)
            elif r in reduced_powers:
                # Keep both zero derivatives even if the raw mean overflows (0 * inf would give NaN).
                cum[r] = torch.fill(fac_cum[r] + base, 0)
            else:
                cum[r] = torch.zeros_like(base)
            continue
        ranges = [range(1, c + 1) if c else (0,) for c in r]
        acc = None
        for m in itertools.product(*ranges):
            coef = 1
            for c, j in zip(r, m, strict=True):
                if c:
                    coef *= stirling[c][j]
            # The factorial cumulant is scaled by its own degree, not the target degree.
            if shifts is not None:
                factor = torch.exp2((math.log2(coef) + (row_shifts[m] - row_shifts[r])) / 2)
                term = fac_cum[m] * factor * factor
            else:
                term = fac_cum[m] * (coef / 4 ** (deg - sum(m))) if offset else _scale_by_int(fac_cum[m], coef)
            acc = term if acc is None else acc + term
        assert acc is not None
        cum[r] = acc

    def evaluate(
        cumulants: dict[tuple[int, ...], torch.Tensor],
        dbase: torch.Tensor | None = None,
        dcum: dict[tuple[int, ...], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Apply the moment recurrence or its product rule at a fixed center."""
        defer_weight = shifts is not None and not with_reference and dcum is None
        mom = {zero: torch.ones_like(base) if defer_weight else base}
        dmom = {zero: dbase}
        for r in fac_cum:
            p = next(i for i, c in enumerate(r) if c)
            r_prime = r[:p] + (r[p] - 1,) + r[p + 1 :]
            ranges = [range(c + 1) if c else (0,) for c in r_prime]
            acc = None
            for q in itertools.product(*ranges):
                q_plus = q[:p] + (q[p] + 1,) + q[p + 1 :]
                if centered and not grouped and sum(q_plus) == 1:
                    continue
                rem = tuple(a - b for a, b in zip(r_prime, q, strict=True))
                coef = 1
                for a, b in zip(r_prime, q, strict=True):
                    if a:
                        coef *= math.comb(a, b)
                kappa = cumulants[q_plus]
                term = _component_product(kappa, mom[rem]) if with_reference else kappa * mom[rem]
                term = _scale_by_int(term, coef)
                acc = term if acc is None else acc + term
                if dcum is not None:
                    product = dcum[q_plus] * mom[rem] + cumulants[q_plus] * dmom[rem]
                    dterm = _scale_by_int(product, coef)
                    dmom[r] = dmom[r] + dterm if r in dmom else dterm
            # Only a single component's first central moment skips every term.
            mom[r] = cumulants[r] if acc is None else acc
        if with_reference:
            return torch.stack([mom[row][:, -1].real for row in reduced_powers], dim=-1)
        values = mom if dcum is None else dmom
        result = torch.stack([values[row] for row in reduced_powers], dim=-1)
        if shifts is not None:
            local = shifts
            normalizer = None
            if grouped:
                # Sum about the common center before undoing its scale. Opposite
                # contributions to odd moments must not become inf - inf.
                local = shifts.reshape(*coeff.shape, -1)
                common = local.amin(1)
                local = (local - common[:, None]).flatten(0, 1)
                if normalize:
                    normalizer = total.repeat_interleave(coeff.shape[1])
            result = _restore_moments(result, local, reduced_powers, base if defer_weight else None, normalizer)
        if grouped:
            result = result.reshape(*coeff.shape, len(reduced_powers)).sum(1).real
            if shifts is not None:
                result = _restore_moments(result, common, reduced_powers)
        return result

    result = evaluate(cum)
    if grouped:
        if not with_reference and normalize and shifts is None:
            result = result / total[:, None]
        elif (
            not with_reference and not normalize and bool(zero_mass.any()) and any(sum(r) >= 2 for r in reduced_powers)
        ):
            # At zero the incident direction determines the center. Re-evaluate with the
            # derivative of the weighted first moment divided by the derivative of the mass.
            def jvp_fn(dw: torch.Tensor, dbase: torch.Tensor, *dk: torch.Tensor) -> torch.Tensor:
                dcum = dict(zip(cum, dk, strict=True))
                translated = cum.copy()
                direction = dbase.reshape_as(coeff)
                dmass = direction.sum(1).real
                direction_anchor = direction.abs().argmax(1, keepdim=True)
                denom = torch.where(dmass > 0, dmass, torch.ones_like(dmass))
                first = []
                for r, value in cum.items():
                    if sum(r) == 1:
                        units = component_units(r)
                        local = value.reshape_as(coeff) * units
                        reference = local.real.gather(1, direction_anchor)
                        residual = local - reference
                        diff = direction * residual + (base * dcum[r]).reshape_as(coeff) * units
                        mean = diff.sum(1).real / denom
                        translated[r] = ((residual - mean[:, None]) / units).reshape(-1)
                        first.append(mean)
                tangent = evaluate(translated, dbase, dcum)
                return _zero_dir_finalize(tangent, dw, *first, tangent)

            high = _ZeroWeightCentered.apply(result, zero_mass, jvp_fn, total, base, *cum.values())
            columns = [high[:, i] if sum(r) >= 2 else result[:, i] for i, r in enumerate(reduced_powers)]
            result = torch.stack(columns, -1)
        if any(sum(r) == 1 for r in reduced_powers):
            # The centered first moment is identically zero. Preserve its zero gradient.
            columns = [
                torch.fill(result[:, i], 0) if sum(r) == 1 else result[:, i] for i, r in enumerate(reduced_powers)
            ]
            result = torch.stack(columns, -1)
    if shifts is not None and with_reference:
        result = _restore_moments(result, shifts, reduced_powers)
    elif offset:
        result = result * torch.tensor(
            [4.0 ** (sum(row) - offset) for row in reduced_powers], device=result.device, dtype=result.dtype
        )
    return result.to(out_dtype)


# Wick recursion and factorial moments


def wick_moments(
    cov: torch.Tensor,
    mean: torch.Tensor,
    powers: list[tuple[int, ...]],
    *,
    weight: torch.Tensor | None = None,
    with_reference: bool = False,
) -> torch.Tensor:
    """Evaluate raw Gaussian moments by Wick recursion.

    For ``mean`` of shape ``(..., K)`` and ``cov`` of shape ``(..., K, K)``, each row
    of ``powers`` has ``K`` exponents. The result has shape ``(..., len(powers))``.
    An optional ``weight`` sets the zeroth moment and scales all higher moments.
    With ``with_reference``, the last column on the component axis of ``mean`` holds
    the reference displacement and the same column of the result holds the weighted sum.
    """

    def lower(order: tuple[int, ...], wire: int) -> tuple[int, ...]:
        return order[:wire] + (order[wire] - 1,) + order[wire + 1 :]

    # Follow only the lower orders needed by these requests, then evaluate them from the identity up.
    zero = (0,) * mean.shape[-1]
    pending = list(powers)
    # The first-nonzero policy uses fewer entries up to (3, 3), then breaks even at (4, 4).
    balance_pair = weight is not None and len(zero) == 2 and max(map(sum, powers)) > 8
    dependencies = {}
    while pending:
        order = pending.pop()
        if order == zero or order in dependencies:
            continue
        # For a pair starting at (k, k), removing from the larger entry keeps abs(i - j) <= 2.
        # Only O(k) submoments are then needed, instead of a triangular O(k^2) table.
        i = int(order[1] > order[0]) if balance_pair else next(j for j, count in enumerate(order) if count)
        rest = lower(order, i)
        pairs = [(j, count, lower(rest, j)) for j, count in enumerate(rest) if count]
        dependencies[order] = i, rest, pairs
        pending.append(rest)
        pending.extend(other for _, _, other in pairs)

    # Wick recursion is linear in the lower moments. Seed it with the weight so a large
    # unweighted product never has to be formed before multiplying by a tiny or zero weight.
    moments = {zero: mean.new_ones(mean.shape[:-1]) if weight is None else weight.to(mean.dtype)}
    # Reuse each selected view so backward does not scatter an identical index at every order.
    singles = {}
    entries = {}
    for order in sorted(dependencies, key=sum):
        i, rest, pairs = dependencies[order]
        if i not in singles:
            singles[i] = mean[..., i]
        value = _component_product(singles[i], moments[rest]) if with_reference else singles[i] * moments[rest]
        for j, count, other in pairs:
            # Keep the original upper-triangular source even when removing the larger index first.
            key = (i, j) if i <= j else (j, i)
            if key not in entries:
                entries[key] = cov[..., key[0], key[1]]
            value = value + count * entries[key] * moments[other]
        moments[order] = value
    return torch.stack([moments[order] for order in powers], dim=-1)


def weighted_photon_wick(
    mat_a: torch.Tensor,
    vec_b: torch.Tensor,
    paired: list[tuple[int, ...]],
    weight: torch.Tensor | None,
    *,
    normal_ordered: bool = True,
    with_reference: bool = False,
    normalizer: torch.Tensor | None = None,
    ladder_shift: int = 0,
) -> torch.Tensor:
    """Compute weighted photon-number factorial moments by Wick recursion.

    Each row of ``paired`` repeats the same exponents for creation and annihilation
    operators. Set ``normal_ordered=False`` when preparing a table for ordinary moments.
    For a double-precision component table, apply ``normalizer`` before restoring the
    scale of each term. A late division can introduce a zero times an overflowing numerator
    in the derivative of the normalizer. For very large Stirling coefficients,
    ``ladder_shift`` moves a power of two into each ladder variable before the recurrence.
    """
    return _weighted_wick_table(
        mat_a,
        vec_b,
        paired,
        weight,
        normal_ordered=normal_ordered,
        with_reference=with_reference,
        normalizer=normalizer,
        ladder_shift=ladder_shift,
    )[0]


def _normalized_wick_sum(
    values: torch.Tensor, weight: torch.Tensor, exponents: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Evaluate R + sum(w * (F - R)) / sum(w).real for a real reference R.

    Taking the difference before weighting keeps the derivative of identical
    components exactly zero, even if their common moment overflows on output.
    """
    if not weight.is_complex():
        values = values.real
    reference = reference_component(values.real, weight)
    # Scale both sides of the quotient before differentiating a small trace.
    coeff = weight
    if weight.device.type != 'mps':
        shift = torch.frexp(weight.detach().abs().amax(1, keepdim=True)).exponent.clamp(-1022, 1022)
        coeff = weight * torch.exp2(-shift.to(values.real.dtype))
    mass = coeff.real.sum(1, keepdim=True)
    if exponents is None:
        correction = ((values - reference) * coeff.unsqueeze(-1)).sum(1, keepdim=True)
        return reference + correction / mass[..., None], None

    # Align each component with the reference without scaling either up.
    origin = reference_component(exponents, weight)
    common = torch.maximum(origin, exponents)
    delta = _apply_moment_scale(values, exponents - common) - _apply_moment_scale(reference, origin - common)
    # The reverse pass can remove one exponent budget from the seed. Leave
    # at most one more for the adjoint of the sum. Scale exact zeros first
    # so their weight gradients never multiply an overflowing seed by zero.
    restore = origin.clamp_max(2 * _ADJOINT_BITS)
    step = torch.where(delta == 0, common - restore, 0)
    terms = _restore_weighted(_apply_moment_scale(delta, step), common - restore - step, coeff, mass)
    total = _apply_moment_scale(reference, origin - restore) + terms.sum(1, keepdim=True)
    # A large trace has already reduced the weight derivative. Estimate its
    # size before restoring the moment, which can exceed double precision.
    bits = total.detach().abs().log2() + restore - shift.unsqueeze(-1).clamp(0, _ADJOINT_BITS)
    return _apply_moment_scale(total, restore), bits.flatten(1)


def _weighted_wick_table(
    mat_a: torch.Tensor,
    vec_b: torch.Tensor,
    paired: list[tuple[int, ...]],
    weight: torch.Tensor | None,
    *,
    normal_ordered: bool,
    with_reference: bool,
    normalizer: torch.Tensor | None,
    ladder_shift: int = 0,
    normalized_sum: bool = False,
) -> tuple[torch.Tensor, bool]:
    """Return factorial moments and whether double precision needed no rescaling.

    Use ``normalized_sum`` only when the caller sums components and the
    normalizer is the real trace of the supplied weights.
    """
    degree = max(map(sum, paired))
    if mat_a.device.type != 'mps' or normalized_sum:
        if mat_a.device.type != 'mps':
            mat_a, vec_b = mat_a.cdouble(), vec_b.cdouble()
        batch = vec_b.shape[0] if with_reference else math.prod(vec_b.shape[:-1])
        shifts = _moment_shifts(mat_a, vec_b, degree // 2, batch, weight, balance=True, ladder_shift=ladder_shift)
        if shifts is not None:
            # A shift chosen for a high order can put the second moment's
            # adjoint outside double even when its derivative is finite.
            if len(paired[0]) == 2 and degree > 4 and min(paired)[0] <= 2:
                with _validation_values(shifts) as (values, _):
                    separate = bool((values > 1000).any())
                if separate:
                    columns = {}
                    for low in (True, False):
                        orders = [row for row in paired if (row[0] <= 2) == low]
                        part, _ = _weighted_wick_table(
                            mat_a,
                            vec_b,
                            orders,
                            weight,
                            normal_ordered=normal_ordered,
                            with_reference=with_reference,
                            normalizer=normalizer,
                            ladder_shift=ladder_shift,
                            normalized_sum=normalized_sum,
                        )
                        columns.update(zip(orders, part.unbind(-1), strict=True))
                    return torch.stack([columns[row] for row in paired], -1), False
            # The normalizer may depend on the original weight. Give the local
            # derivative distinct inputs so this dependency is traversed once.
            if weight is not None:
                weight = weight.view_as(weight)
            sources = mat_a, vec_b, weight, normalizer
            shifts = shifts[:, None] if with_reference else shifts.reshape(*vec_b.shape[:-1], -1)
            # Combine the shifts before multiplication so even an extremely
            # bright component cannot overflow while rescaling the ladder variables.
            scale = torch.exp2(ladder_shift - 0.5 * shifts) if ladder_shift else torch.exp2(-0.5 * shifts)
            scale = torch.cat([scale, scale], -1)
            mat_a = mat_a * scale.unsqueeze(-1) * scale.unsqueeze(-2)
            vec_b = vec_b * scale
        elif ladder_shift:
            scale = 2.0**ladder_shift
            mat_a, vec_b = mat_a * scale * scale, vec_b * scale
        seed = weight
        if not with_reference and weight is not None and (shifts is not None or normalized_sum):
            # Restore the original weight later, but retain the balanced
            # single-mode recursion (linear rather than triangular storage).
            seed = vec_b.new_ones(vec_b.shape[:-1])
        values = wick_moments(mat_a, vec_b, paired, weight=seed, with_reference=with_reference)
        if shifts is not None:
            powers = [row[: len(row) // 2] for row in paired]
        if normalized_sum:
            exponents = None if shifts is None else shifts @ shifts.new_tensor(powers).mT
            result, bits = _normalized_wick_sum(values, weight, exponents)
            if shifts is None:
                return result, True
            return _large_moment_grad(result, *sources, adjoint_bits=bits), False
        if shifts is None:
            return (values if normalizer is None else values / normalizer[:, None, None]), True
        result = _restore_moments(
            values,
            shifts,
            powers,
            None if with_reference else weight,
            normalizer[:, None] if normalizer is not None else None,
        )
        return _large_moment_grad(result, *sources), False
    # Each active mode contributes two nonzero entries, one for each ladder operator.
    joint = any(sum(c > 0 for c in row) > 2 for row in paired)
    if not normal_ordered and not joint:
        return wick_moments(mat_a, vec_b, paired, weight=weight, with_reference=with_reference), False
    if len(paired) > 1 and len(paired[0]) > 2:
        # Single-mode factorial moments on different wires need independent seed boosts.
        # Keep the existing scale for the full tables used in the raw-moment transform.
        groups = {}
        for row in paired:
            active = tuple(i for i, count in enumerate(row[: len(row) // 2]) if count)
            if len(active) > 1:
                key = None
            elif normal_ordered and weight is not None:
                key = active
            else:
                key = ()
            groups.setdefault(key, []).append(row)
        if len(groups) > 1:
            columns = {}
            for group in groups.values():
                values = weighted_photon_wick(
                    mat_a, vec_b, group, weight, normal_ordered=normal_ordered, with_reference=with_reference
                )
                columns.update(zip(group, values.unbind(-1), strict=True))
            return torch.stack([columns[row] for row in paired], dim=-1), False
    if weight is None and not joint:
        return wick_moments(mat_a, vec_b, paired), False
    # A joint product can be finite even when the moment of one mode alone overflows.
    if not degree:
        return wick_moments(mat_a, vec_b, paired, weight=weight, with_reference=with_reference), False

    # A singleton costs one unit of degree, a covariance costs two. Estimate the growth
    # per variable, leaving 16 exponent bits of headroom in float32. Cap the seed boost at
    # 120 bits. These are range heuristics, not a guarantee for arbitrary orders.
    # The algebraic rescaling cancels identically, so only the shift estimator is detached.
    if joint and normal_ordered:
        # For a thermal mode, k pairs contribute k! nbar**k. Use the geometric mean
        # (k!)**(1/k) per pair. A cross-mode pair can occur at most min(ki, kj)
        # times in a row, even if (k, 1) and (1, k) are requested together.
        counts = mat_a.real.new_tensor([[math.exp(math.lgamma(k + 1) / k) if k else 0 for k in row] for row in paired])
        pairs = counts.new_zeros(mat_a.shape[-2:])
        for row in counts:
            pairs = torch.maximum(pairs, torch.minimum(row[:, None], row))
        pair_bound = (mat_a.detach().abs() * pairs).amax(-1).sqrt()
    else:
        pair_bound = ((degree - 1) * mat_a.detach().abs().amax(-1)).sqrt()
    bound = vec_b.detach().abs() + pair_bound
    if with_reference:
        # All terms entering the same sum must have the same scale.
        bound = bound.amax(1, keepdim=True)
    log_bound = bound.clamp_min(2.0**-60).log2()
    # For S_ii = 2**(-shift_i), W_r(S A S, S b) = 2**(-r @ shift) W_r(A, b).
    orders = torch.tensor(paired, device=log_bound.device, dtype=log_bound.dtype)
    if joint:
        # Estimate the whole product so that bright and dim modes can offset one
        # another even when either mode alone would exceed the float32 range.
        logs = torch.where(bound > 0, log_bound, 0.0)
        growth = (logs.unsqueeze(-2) * orders).sum(-1)
        # Limit the final exponent *after* boosting the seed. Capping it earlier
        # can leave the adjoint of the dim factor larger than float32 can hold.
        limit = 112.0
        if weight is not None:
            available = -weight.detach().abs().clamp(2.0**-120, 1.0).log2()
            if with_reference:
                available = available.amin(1, keepdim=True)
            room = (112.0 + growth.amin(-1)).clamp_min(0)
            boost = torch.minimum(growth.amax(-1).clamp_min(0), torch.minimum(available, room))
            limit = limit + boost.unsqueeze(-1)
        if normal_ordered:
            growth = growth.abs()
        shift = logs * (limit / growth.amax(-1, keepdim=True).clamp_min(112.0)).clamp_max(1)
    else:
        shift = (log_bound.abs() - 112.0 / degree).ceil().clamp(0, 120.0 / degree) * log_bound.sign()
        shift = torch.maximum(shift, -shift.amax(-1, keepdim=True).clamp_min(0))
    row_shift = (shift.unsqueeze(-2) * orders).sum(-1)
    if weight is not None:
        if not joint:
            # Keep the original seed when separate orders include a dim mode.
            boost = torch.where(row_shift.amin(-1) < 0, 0.0, row_shift.amax(-1))
        weight = weight * torch.exp2(boost)
        row_shift = row_shift - boost.unsqueeze(-1)
    s = torch.exp2(-shift)
    values = wick_moments(
        mat_a * s.unsqueeze(-1) * s.unsqueeze(-2), vec_b * s, paired, weight=weight, with_reference=with_reference
    )
    return values * torch.exp2(row_shift), False


def required_factorial_orders(
    powers: list[tuple[int, ...]],
    *,
    normal_ordered: bool,
    centered: bool,
) -> list[tuple[int, ...]]:
    """Collect the distinct factorial moments needed for the requested products."""
    if normal_ordered:
        return list(dict.fromkeys(powers))
    factorial_orders: dict[tuple[int, ...], None] = {}
    if centered:
        for row in powers:
            ranges = [range(c + 1) if c else (0,) for c in row]
            for sub in itertools.product(*ranges):
                factorial_orders[sub] = None
        return list(factorial_orders)
    for row in powers:
        ranges = [range(1, c + 1) if c else (0,) for c in row]
        for sub in itertools.product(*ranges):
            factorial_orders[sub] = None
    return list(factorial_orders)


def combine_factorial_moments(
    factorial_map: dict[tuple[int, ...], torch.Tensor],
    powers: list[tuple[int, ...]],
    weight: torch.Tensor,
    *,
    normal_ordered: bool,
    centered: bool,
    normalize: bool,
) -> torch.Tensor:
    """Convert unnormalized factorial moments to the requested products in input order."""
    check_moment_weight(weight, normalize)
    weight_real = weight.real
    out_dtype = weight_real.dtype
    if normal_ordered:
        result = torch.stack([factorial_map[row].real for row in powers], dim=-1)
        return result / weight_real[:, None] if normalize else result

    acc_dtype = torch.float64 if weight_real.device.type != 'mps' else out_dtype
    w_acc = weight_real.to(acc_dtype)
    if not centered:
        max_order = max((max(row, default=0) for row in powers), default=0)
        stirling = stirling_second(max_order)
        raw_values = []
        for row in powers:
            ranges = [range(1, c + 1) if c else (0,) for c in row]
            acc = None
            for sub in itertools.product(*ranges):
                coef = 1
                for c, j in zip(row, sub, strict=True):
                    if c:
                        coef *= stirling[c][j]
                term = _scale_by_int(factorial_map[sub].real.to(acc_dtype), coef)
                acc = term if acc is None else acc + term
            assert acc is not None
            raw_values.append(acc)
        result = torch.stack(raw_values, dim=-1)
        if normalize:
            result = result / w_acc[:, None]
        return result.to(out_dtype)

    nwire = len(powers[0])
    zero_mask = w_acc == 0

    def eval_centered_for_rows(
        w_in: torch.Tensor, f_vals: dict[tuple[int, ...], torch.Tensor], target_rows: list[tuple[int, ...]]
    ) -> torch.Tensor:
        safe_w = torch.where(w_in <= 0, torch.ones_like(w_in), w_in)
        tables: dict[int, list[list[torch.Tensor]]] = {}
        for i in range(nwire):
            max_i = max((row[i] for row in target_rows), default=0)
            if max_i > 0:
                unit = tuple(1 if j == i else 0 for j in range(nwire))
                mean_i = f_vals[unit] / safe_w
                tables[i] = shifted_stirling_table(max_i, mean_i)
        cols = []
        for row in target_rows:
            ranges = [range(c + 1) if c else (0,) for c in row]
            acc = None
            for sub in itertools.product(*ranges):
                term = f_vals[sub]
                for i, (c, j) in enumerate(zip(row, sub, strict=True)):
                    if c:
                        term = term * tables[i][c][j]
                acc = term if acc is None else acc + term
            assert acc is not None
            cols.append(acc)
        return torch.stack(cols, dim=-1)

    f_acc = {order: val.real.to(acc_dtype) for order, val in factorial_map.items()}
    high_indices = [idx for idx, row in enumerate(powers) if sum(row) >= 2]
    high_rows = [powers[idx] for idx in high_indices]
    high_result: torch.Tensor | None = None
    if high_rows:
        high_raw = eval_centered_for_rows(w_acc, f_acc, high_rows)
        if not normalize and bool(zero_mask.any()):
            f_keys = list(f_acc)
            f_tensors = [f_acc[k] for k in f_keys]

            def jvp_high(dw: torch.Tensor, *df_tensors: torch.Tensor) -> torch.Tensor:
                df_map = dict(zip(f_keys, df_tensors, strict=True))
                val_pos = eval_centered_for_rows(dw, df_map, high_rows)
                return _zero_dir_finalize(val_pos, dw, *df_tensors)

            high_result = _ZeroWeightCentered.apply(high_raw, zero_mask, jvp_high, w_acc, *f_tensors)
        else:
            high_result = high_raw

    centered_values = []
    high_pos = 0
    for row in powers:
        deg = sum(row)
        if deg == 0:
            centered_values.append(w_acc)
        elif deg == 1:
            centered_values.append(torch.fill(f_acc[row] + w_acc, 0))
        else:
            assert high_result is not None
            centered_values.append(high_result[:, high_pos])
            high_pos += 1
    result = torch.stack(centered_values, dim=-1)
    if normalize:
        result = result / w_acc[:, None]
    return result.to(out_dtype)


def stirling_second(max_order: int) -> list[list[int]]:
    """Tabulate the Stirling numbers of the second kind :math:`S(k,j)` up to ``max_order``."""
    table = [[0] * (k + 1) for k in range(max_order + 1)]
    table[0][0] = 1
    for k in range(1, max_order + 1):
        table[k][k] = 1
        for j in range(1, k):
            table[k][j] = j * table[k - 1][j] + table[k - 1][j - 1]
    return table


def shifted_stirling_table(max_order: int, mean: torch.Tensor) -> list[list[torch.Tensor]]:
    r"""Tabulate :math:`C_{kj}` in :math:`(n-\mu)^k=\sum_j C_{kj}\,n^{\underline{j}}` for mean :math:`\mu`."""
    table: list[list[torch.Tensor]] = [[torch.ones_like(mean)]]
    for k in range(1, max_order + 1):
        prev = table[k - 1]
        row: list[torch.Tensor] = []
        for j in range(k + 1):
            val = prev[j - 1] if j > 0 else None
            if j < k:
                term = (j - mean) * prev[j]
                val = term if val is None else val + term
            assert val is not None
            row.append(val)
        table.append(row)
    return table


def _scale_by_int(tensor: torch.Tensor, coef: int) -> torch.Tensor:
    """Apply a combinatorial coefficient without first casting it to a fixed-width integer."""
    if coef == 0:
        return torch.zeros_like(tensor)
    if coef == 1:
        return tensor
    if abs(coef) <= torch.finfo(tensor.dtype).max:
        return tensor * float(coef)
    if not bool((tensor != 0).any()):
        return torch.zeros_like(tensor)
    return tensor * tensor.new_tensor(float(coef))


# Fock level products


def _fock_level_terms(
    prob: torch.Tensor, base: torch.Tensor, k: int, *, falling: bool, max_base: float
) -> torch.Tensor:
    """Multiply each level probability by a power or falling factorial in bounded chunks.

    The power alone can overflow even when its product with the probability fits. For falling
    factorials, mask levels :math:`n<k` in every chunk. The same products propagate tangents
    at zero probability.
    """
    enough = base >= k if falling else None
    # Each chunk of ``step`` factors has magnitude at most ``max_base**step``, which fits the dtype. Chunks are
    # built on ``base`` alone and applied to ``prob`` one at a time; usually a single chunk suffices.
    log_max = math.log(torch.finfo(prob.dtype).max)
    step = k if max_base <= 1 else max(1, min(k, int(log_max / math.log(max_base))))
    if falling:
        # Levels n < k have a zero factor. Every chunk is zero there, computed from the base k instead of n so
        # that no chunk overflows, and the backward of these levels never multiplies an overflow by zero.
        safe_base = torch.where(enough, base, torch.full_like(base, float(k)))
        terms = prob
        for start in range(0, k, step):
            chunk = safe_base - start
            for m in range(start + 1, min(start + step, k)):
                chunk = chunk * (safe_base - m)
            terms = terms * torch.where(enough, chunk, torch.zeros_like(chunk))
    else:
        terms = prob
        for start in range(0, k, step):
            terms = terms * base ** min(step, k - start)
            # For centered powers the base also needs a gradient. An infinite incoming
            # gradient times a zero term would contaminate the mean of the entire batch row.
            if base.requires_grad and start + step < k:
                terms = _ReverseGradMask.apply(terms, torch.finfo(prob.dtype).max)
    return terms


class _ReverseGradMask(torch.autograd.Function):
    """Pass tangents through and drop only out-of-range reverse gradients at zero entries."""

    generate_vmap_rule = True

    @staticmethod
    def forward(prob: torch.Tensor, _limit: float) -> torch.Tensor:
        return prob.view_as(prob)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], _output: torch.Tensor) -> None:
        prob, limit = inputs
        ctx.limit = limit
        ctx.save_for_backward(prob == 0)

    @staticmethod
    def jvp(ctx: Any, dprob: torch.Tensor, _dlimit: Any) -> torch.Tensor:
        return dprob.view_as(dprob)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        (zero,) = ctx.saved_tensors
        return grad.masked_fill(zero & (grad.abs() > ctx.limit), 0), None


# Derivatives at zero state weight


def _zero_weight_centered_second(
    second: torch.Tensor, weight: torch.Tensor, raw: torch.Tensor, first: torch.Tensor
) -> torch.Tensor:
    r"""Differentiate the unnormalized covariance :math:`R-FF^{\mathsf T}/W` at zero weight.

    Use the full state's unnormalized first and second moments :math:`F,R`. Along a direction
    with :math:`dW>0`, the right derivative is :math:`dR-dF\,dF^{\mathsf T}/dW`.
    """
    zero_mask = weight == 0
    if not bool(zero_mask.any()):
        return second

    def jvp_fn(dw: torch.Tensor, d_raw: torch.Tensor, d_first: torch.Tensor) -> torch.Tensor:
        safe_dw = torch.where(dw <= 0, torch.ones_like(dw), dw)
        val_pos = d_raw - d_first.unsqueeze(-1) * (d_first / safe_dw[:, None]).unsqueeze(-2)
        return _zero_dir_finalize(val_pos, dw, d_raw, d_first)

    return _ZeroWeightCentered.apply(second, zero_mask, jvp_fn, weight, raw, first)


def _zero_weight_component_covariance(
    second: torch.Tensor, total: torch.Tensor, cov: torch.Tensor, mean: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Center each component at the incoming direction's mean :math:`dF/dW`.

    This avoids subtracting large squared means. The center's derivative drops out because
    the centered first moment vanishes.
    """

    def jvp_fn(dw: torch.Tensor, dcov: torch.Tensor, dmean: torch.Tensor, dweight: torch.Tensor) -> torch.Tensor:
        dfirst = (dweight[..., None] * mean + weight[..., None] * dmean).sum(1).real
        center = dfirst / torch.where(dw > 0, dw, torch.ones_like(dw))[:, None]
        diff = mean - center[:, None, :]
        shifted = cov + diff.unsqueeze(-1) * diff.unsqueeze(-2)
        cross = dmean.unsqueeze(-1) * diff.unsqueeze(-2)
        derivative = dweight[..., None, None] * shifted + weight[..., None, None] * (
            dcov + cross + cross.transpose(-1, -2)
        )
        value = derivative.sum(1).real
        return _zero_dir_finalize(value, dw, dfirst, value)

    return _ZeroWeightCentered.apply(second, total == 0, jvp_fn, total, cov, mean, weight)


def _zero_dir_finalize(val_pos: torch.Tensor, dw: torch.Tensor, *dargs: torch.Tensor) -> torch.Tensor:
    """Accept directions with :math:`dW>0` or a zero tangent. Return ``nan`` for other directions."""
    shape = [-1] + [1] * (val_pos.ndim - 1)
    dw_pos = (dw > 0).reshape(shape)
    zero_tangent = dw == 0
    for da in dargs:
        # Tangents may carry only the batch axis, e.g. aggregated factorial moments of shape (batch,).
        zero_tangent = zero_tangent & (da.reshape(da.shape[0], -1) == 0).all(dim=-1)
    zero_t = zero_tangent.reshape(shape)
    nan = torch.full_like(val_pos, float('nan'))
    return torch.where(dw_pos, val_pos, torch.where(zero_t, torch.zeros_like(val_pos), nan))


class _ZeroWeightCentered(torch.autograd.Function):
    """Handle unnormalized central moments at zero state weight.

    The value is zero. The one-sided directional derivative is generally nonlinear in the
    tangent, so backward returns ``nan`` for active zero-weight entries.
    """

    @staticmethod
    def forward(
        y_regular: torch.Tensor,
        zero_mask: torch.Tensor,
        _jvp_fn: Callable[..., torch.Tensor],
        _weight: torch.Tensor,
        *_args: torch.Tensor,
    ) -> torch.Tensor:
        # setup_context binds the derivative rule and jvp receives one tangent per input.
        mask = zero_mask.reshape([-1] + [1] * (y_regular.ndim - 1))
        return torch.where(mask, torch.zeros_like(y_regular), y_regular)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], _output: torch.Tensor) -> None:
        _, zero_mask, jvp_fn, weight, *args = inputs
        ctx.jvp_fn = jvp_fn
        ctx.nargs = len(args)
        ctx.save_for_backward(zero_mask, weight)
        ctx.save_for_forward(zero_mask)

    @staticmethod
    def jvp(
        ctx: Any,
        dy_regular: torch.Tensor,
        _dmask: Any,
        _dfn: Any,
        dw: torch.Tensor,
        *dargs: torch.Tensor,
    ) -> torch.Tensor:
        (zero_mask,) = ctx.saved_tensors
        dy_zero = ctx.jvp_fn(dw, *dargs)
        mask = zero_mask.reshape([-1] + [1] * (dy_regular.ndim - 1))
        return torch.where(mask, dy_zero.to(dy_regular.dtype), dy_regular)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        zero_mask, weight = ctx.saved_tensors
        mask = zero_mask.reshape([-1] + [1] * (grad_out.ndim - 1))
        active = mask & (grad_out != 0)
        nan = torch.full_like(grad_out, float('nan'))
        grad_y = torch.where(active, nan, grad_out)
        row_active = active.reshape(active.shape[0], -1).any(dim=-1)
        grad_w = torch.where(row_active, torch.full_like(weight, float('nan')), torch.zeros_like(weight))
        return (grad_y, None, None, grad_w, *([None] * ctx.nargs))
