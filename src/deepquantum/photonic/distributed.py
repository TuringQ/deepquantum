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
            comm_exchange_arrays(state.amps, state.buffer, pair_rank)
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


def measure_dist(
    state: DistributedFockState,
    shots: int = 1024,
    with_prob: bool = False,
    wires: int | list[int] | None = None,
    block_size: int = 2**24,
) -> dict:
    """Measure a distributed Fock state tensor."""
    if isinstance(wires, int):
        wires = [wires]
    nwires = len(wires) if wires else state.nmode
    if wires is not None:
        wires = sorted(wires)
        targets = [state.nmode - wire - 1 for wire in wires]
        pm_shape = list(range(state.nmode_local))
        swaps = []
        if nwires <= state.nmode_local:  # All targets move to local modes
            if max(targets) >= state.nmode_local:
                targets_new = get_local_targets(targets, state.nmode_local)
                for i in range(nwires):
                    if targets_new[i] != targets[i]:
                        dist_swap_gate(state, targets_new[i], targets[i])
                        swaps.append((targets_new[i], targets[i]))
                wires_local = [state.nmode_local - target - 1 for target in targets_new]
            else:
                wires_local = [state.nmode_local - target - 1 for target in targets]
            for w in wires_local:
                pm_shape.remove(w)
            pm_shape = wires_local + pm_shape
            probs = torch.abs(state.amps) ** 2
            probs = probs.permute(pm_shape).reshape([state.cutoff] * nwires + [-1]).sum(-1).reshape(-1)
            # Sampling must leave the state's original mode ordering intact.
            for target1, target2 in reversed(swaps):
                dist_swap_gate(state, target1, target2)
            dist.all_reduce(probs, dist.ReduceOp.SUM)
            if state.rank == 0:
                samples = Counter(block_sample(probs, shots, block_size))
                results = {FockState(decimal_to_list(k, state.cutoff, nwires)): v for k, v in samples.items()}
                if with_prob:
                    for k in results:
                        index = list_to_decimal(k.state, state.cutoff)
                        results[k] = results[k], probs[index]
                return results
            return {}
        else:  # All targets are sorted, then move to global modes
            targets_sort = sorted(targets, reverse=True)
            wires_local = []
            for i, target in enumerate(targets_sort):
                if i < state.nmode_global:
                    target_new = state.nmode - i - 1
                    if target_new != target:
                        dist_swap_gate(state, target, target_new)
                        swaps.append((target, target_new))
                else:
                    wires_local.append(state.nmode_local - target - 1)
            for w in wires_local:
                pm_shape.remove(w)
            pm_shape = wires_local + pm_shape
            probs = torch.abs(state.amps) ** 2
            probs = probs.permute(pm_shape).reshape([state.cutoff] * len(wires_local) + [-1]).sum(-1).reshape(-1)
            for target1, target2 in reversed(swaps):
                dist_swap_gate(state, target1, target2)
    else:
        probs = (torch.abs(state.amps) ** 2).reshape(-1)
    probs_rank = probs.new_empty(state.world_size)
    dist.all_gather_into_tensor(probs_rank, probs.sum().unsqueeze(0))
    if nwires < state.nmode_global:
        # Unmeasured rank digits must be marginalized before sampling.
        probs_rank = probs_rank.reshape(state.cutoff**nwires, -1).sum(-1)
        if state.rank == 0:
            samples = Counter(block_sample(probs_rank, shots, block_size))
            results = {FockState(decimal_to_list(k, state.cutoff, nwires)): v for k, v in samples.items()}
            if with_prob:
                for k in results:
                    index = list_to_decimal(k.state, state.cutoff)
                    results[k] = results[k], probs_rank[index]
            return results
        return {}
    blocks = torch.multinomial(probs_rank, shots, replacement=True)
    dist.broadcast(blocks, src=0)
    block_dict = Counter(blocks.cpu().numpy())
    key_offset = state.rank * state.cutoff ** (nwires - state.nmode_global)
    if state.rank in block_dict:
        samples = Counter(block_sample(probs, block_dict[state.rank], block_size))
        results = {FockState(decimal_to_list(k + key_offset, state.cutoff, nwires)): v for k, v in samples.items()}
    else:
        results = {}
    if with_prob:
        for k in results:
            index = list_to_decimal(k.state, state.cutoff) - key_offset
            results[k] = results[k], probs[index]
    results_lst = [None] * state.world_size
    dist.all_gather_object(results_lst, results)
    if state.rank == 0:
        results = {}
        for r in results_lst:
            results.update(r)
        return results
    else:
        return {}
