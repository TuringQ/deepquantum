"""Distributed operations"""

from collections import Counter

import torch
import torch.distributed as dist
from torch.autograd.function import FunctionCtx

from ..communication import _needs_shard_grad, _share_with_shards, comm_exchange_arrays
from ..distributed import _promote_distributed, get_local_targets
from ..qmath import block_sample, decimal_to_list, evolve_state, inverse_permutation, list_to_decimal
from .state import DistributedFockState, FockState


class _SwapShards(torch.autograd.Function):
    """Exchange one local mode with a rank digit. The permutation is its own adjoint."""

    @staticmethod
    def forward(amps: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        result = torch.empty_like(amps, memory_format=torch.contiguous_format)
        dist.all_to_all_single(result, amps.contiguous(), sizes, sizes)
        return result

    @staticmethod
    def setup_context(ctx: FunctionCtx, inputs: tuple, output: torch.Tensor) -> None:
        ctx.sizes = inputs[1]

    @staticmethod
    def backward(ctx: FunctionCtx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        return _SwapShards.apply(grad, ctx.sizes), None

    @staticmethod
    def jvp(ctx: FunctionCtx, tangent: torch.Tensor, _sizes: None) -> torch.Tensor:
        return _SwapShards.apply(tangent, ctx.sizes)


# The 0-th mode is the rightmost for the `target`
def get_pair_rank(rank: int, target_rank: int, new_digit: int, cutoff: int, ndigit: int) -> int:
    """Get the pair rank for communication."""
    digits = decimal_to_list(rank, cutoff, ndigit)
    digits[-(target_rank + 1)] = new_digit
    return list_to_decimal(digits, cutoff)


def get_digit(decimal: int, target: int, cutoff: int) -> int:
    """Get the digit of a decimal number at a specific position."""
    digits = decimal_to_list(decimal, cutoff)
    if target >= len(digits):
        return 0
    else:
        return digits[-(target + 1)]


def local_gate(state: torch.Tensor, targets: list[int], matrix: torch.Tensor) -> torch.Tensor:
    """Apply a gate to a Fock state tensor locally."""
    shape = state.shape
    nmode = len(shape)
    cutoff = shape[0]
    wires = [nmode - target - 1 for target in targets]
    out = evolve_state(state.unsqueeze(0), matrix, nmode, wires, cutoff).squeeze(0)
    # Inference can write back directly unless the input belongs to an existing graph.
    if not state.requires_grad and not _needs_shard_grad(out):
        return state.copy_(out)
    return out.contiguous()


def local_swap_gate(state: torch.Tensor, target1: int, target2: int) -> torch.Tensor:
    """Apply a SWAP operation to a Fock state tensor locally."""
    nmode = len(state.shape)
    wire1 = nmode - target1 - 1
    wire2 = nmode - target2 - 1
    return state.transpose(wire1, wire2).contiguous()


def dist_swap_gate(state: DistributedFockState, target1: int, target2: int) -> DistributedFockState:
    """Apply a SWAP operation to a distributed Fock state tensor."""
    if target1 > target2:
        target1, target2 = target2, target1
    if target2 < state.nmode_local:
        state.amps = local_swap_gate(state.amps, target1, target2)
    elif target1 >= state.nmode_local:
        target1_rank = target1 - state.nmode_local
        target2_rank = target2 - state.nmode_local
        digit1 = get_digit(state.rank, target1_rank, state.cutoff)
        digit2 = get_digit(state.rank, target2_rank, state.cutoff)
        if digit1 != digit2:
            new_rank = get_pair_rank(state.rank, target1_rank, digit2, state.cutoff, state.nmode_global)
            pair_rank = get_pair_rank(new_rank, target2_rank, digit1, state.cutoff, state.nmode_global)
            # When every mode is a rank digit each shard is a scalar.
            comm_exchange_arrays(torch.atleast_1d(state.amps), torch.atleast_1d(state.buffer), pair_rank)
            state.amps = state.buffer.clone()
        else:
            # Unchanged ranks must still participate in the collective exchange.
            comm_exchange_arrays(state.amps, state.buffer, None)
    else:
        target2_rank = target2 - state.nmode_local
        wire1 = state.nmode_local - target1 - 1
        pm_shape = list(range(state.nmode_local))
        pm_shape.remove(wire1)
        pm_shape = [wire1] + pm_shape
        state.amps = state.amps.permute(pm_shape).contiguous()
        qudits = list(range(state.cutoff))
        io_sizes = [0] * state.world_size
        for i in qudits:
            pair_rank = get_pair_rank(state.rank, target2_rank, i, state.cutoff, state.nmode_global)
            io_sizes[pair_rank] = 1
        inverse = inverse_permutation(pm_shape)
        if _needs_shard_grad(state.amps):
            exchanged = _SwapShards.apply(state.amps, io_sizes)
            state.amps = exchanged.permute(inverse).contiguous()
        else:
            dist.all_to_all_single(state.buffer, state.amps, io_sizes, io_sizes)
            # contiguous() may alias the receive buffer and let the next exchange overwrite its own input.
            state.amps = state.buffer.permute(inverse).clone(memory_format=torch.contiguous_format)
    return state


def dist_gate(state: DistributedFockState, targets: list[int], matrix: torch.Tensor) -> DistributedFockState:
    """Apply a gate to a distributed Fock state tensor."""
    nt = len(targets)
    assert nt <= state.nmode_local
    matrix = _promote_distributed(state, matrix)
    if state.world_size > 1 and _needs_shard_grad(matrix):
        matrix = _share_with_shards(matrix)
    if max(targets) < state.nmode_local:
        state.amps = local_gate(state.amps, targets, matrix)
    else:
        targets_new = get_local_targets(targets, state.nmode_local)
        for i in range(nt):
            if targets_new[i] != targets[i]:
                dist_swap_gate(state, targets_new[i], targets[i])
        state.amps = local_gate(state.amps, targets_new, matrix)
        for i in range(nt):
            if targets_new[i] != targets[i]:
                dist_swap_gate(state, targets_new[i], targets[i])
    return state


def _local_marginal(amps: torch.Tensor, traced: list[int]) -> torch.Tensor:
    """Sum squared amplitudes over the unobserved local modes."""
    if len(traced) == amps.ndim and amps.is_contiguous() and not amps.is_conj() and amps.numel() >= 256:
        # For a rank-only measurement we need one number. Short reductions
        # avoid both a shard-sized probability tensor and the accumulation
        # error of a single very long float32 norm.
        flat = torch.view_as_real(amps).view(-1) if amps.is_complex() else amps.view(-1)
        end = flat.numel() // 256 * 256
        blocks = torch.linalg.vector_norm(flat[:end].view(-1, 256), dim=-1)
        mass = blocks.square_().sum()
        if end < flat.numel():
            mass += flat[end:].square().sum()
        return mass
    probs = amps.real.square()
    if amps.is_complex():
        probs.addcmul_(amps.imag, amps.imag)
    return probs.sum(traced) if traced else probs


def measure_dist(
    state: DistributedFockState,
    shots: int = 1024,
    with_prob: bool = False,
    wires: int | list[int] | None = None,
    block_size: int = 2**24,
) -> dict:
    """Sample a distributed Fock state without modifying its amplitudes or gradient graph."""
    if isinstance(wires, int):
        wires = [wires]
    wires = sorted(wires) if wires else list(range(state.nmode))
    # The leading digits of a Fock index are fixed by the rank. Project them
    # onto the requested wires and trace out only the unrequested local axes.
    cutoff = state.cutoff
    digits = decimal_to_list(state.rank, cutoff, state.nmode_global)
    prefix = [digits[i] for i in wires if i < state.nmode_global]
    traced = [i for i in range(state.nmode_local) if i + state.nmode_global not in wires]
    probs = _local_marginal(state.amps.detach(), traced).reshape(-1)
    offset = list_to_decimal(prefix, cutoff) * probs.numel()

    if len(wires) <= state.nmode_local or len(prefix) == len(wires):
        # The marginal fits in a single real shard or a table of rank weights.
        if prefix:
            table = probs.new_zeros(cutoff ** len(wires))
            table[offset : offset + probs.numel()] = probs
            probs = table
        dist.reduce(probs, dst=0)
        if state.rank != 0:
            return {}
        counts = Counter(block_sample(probs, shots, block_size))
        if with_prob:
            values = probs[list(counts)]
    else:
        # Sample the rank first, then its conditional distribution. Each shot
        # belongs to exactly one rank, so combining indices needs no full table.
        masses = probs.new_empty(state.world_size)
        dist.all_gather_into_tensor(masses, probs.sum().reshape(1))
        if state.rank == 0:
            ranks = torch.multinomial(masses, shots, replacement=True)
        else:
            ranks = masses.new_empty(shots, dtype=torch.long)
        dist.broadcast(ranks, src=0)
        mine = ranks == state.rank
        nshot = int(mine.sum())
        indices = ranks.zero_()
        if nshot:
            samples = block_sample(probs, nshot, block_size)
            indices[mine] = indices.new_tensor(samples) + offset
        dist.all_reduce(indices)
        counts = Counter(indices.tolist())
        if with_prob:
            # Different ranks can share a measured prefix. Sum their probabilities
            # for each distinct outcome, including ranks that drew no shots.
            keys = indices.new_tensor(list(counts)) - offset
            valid = (keys >= 0) & (keys < probs.numel())
            values = probs[keys.clamp(0, probs.numel() - 1)].masked_fill_(~valid, 0)
            dist.reduce(values, dst=0)
        if state.rank != 0:
            return {}

    results = {}
    for i, (key, count) in enumerate(counts.items()):
        pattern = FockState(decimal_to_list(key, cutoff, len(wires)))
        results[pattern] = (count, values[i]) if with_prob else count
    return results
