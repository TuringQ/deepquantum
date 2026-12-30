"""Distributed operations"""

from collections import Counter
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from .bitmath import all_bits_are_one, flip_bit, flip_bits, get_bit, get_bit_mask, log_base2
from .communication import comm_exchange_arrays, comm_get_world_size
from .qmath import block_sample, decimal_to_list, evolve_state, list_to_decimal, measure
from .state import DistributedQubitState
from .utils import _matmul

if TYPE_CHECKING:
    from .photonic.state import DistributedFockState


def _promote_distributed(state: 'DistributedQubitState | DistributedFockState', matrix: torch.Tensor) -> torch.Tensor:
    """Match amplitudes, receive buffer and gate on every rank, including inactive controls."""
    if matrix.dtype != state.amps.dtype:
        dtype = torch.promote_types(state.amps.dtype, matrix.dtype)
        matrix = matrix.to(dtype)
        if state.amps.dtype != dtype:
            state.to(matrix.real.dtype)
    return matrix


# The 0-th qubit is the rightmost in a ket for the `target`
def local_gate(state: torch.Tensor, targets: list[int], matrix: torch.Tensor) -> torch.Tensor:
    """Apply a gate to a state vector locally."""
    nqubit = log_base2(len(state))
    wires = [nqubit - target - 1 for target in targets]
    state[:] = evolve_state(state.reshape([1] + [2] * nqubit), matrix, nqubit, wires, 2).reshape(-1)
    return state


def local_many_ctrl_one_targ_gate(
    state: torch.Tensor, controls: list[int], target: int, matrix: torch.Tensor, derivative: bool = False
) -> torch.Tensor:
    """Apply a multi-control single-qubit gate to a state vector locally.

    See https://arxiv.org/abs/2311.01512 Alg.3
    """
    indices = torch.arange(len(state), device=state.device)
    control_mask = torch.ones_like(indices, dtype=torch.bool)
    for control in controls:
        control_mask &= get_bit(indices, control) == 1
    mask = control_mask & (get_bit(indices, target) == 0)
    # Indices where controls are 1 AND target is 0
    indices_0 = indices[mask]
    # Indices where controls are 1 AND target is 1
    indices_1 = flip_bit(indices_0, target)
    amps_0 = state[indices_0]
    amps_1 = state[indices_1]
    if derivative:
        state.zero_()
    state[indices_0] = matrix[0, 0] * amps_0 + matrix[0, 1] * amps_1
    state[indices_1] = matrix[1, 0] * amps_0 + matrix[1, 1] * amps_1
    return state


def local_swap_gate(state: torch.Tensor, target1: int, target2: int) -> torch.Tensor:
    """Apply a SWAP gate to a state vector locally."""
    nqubit = log_base2(len(state))
    wire1 = nqubit - target1 - 1
    wire2 = nqubit - target2 - 1
    state[:] = state.reshape([2] * nqubit).transpose(wire1, wire2).reshape(-1)
    return state


def dist_one_targ_gate(state: DistributedQubitState, target: int, matrix: torch.Tensor) -> DistributedQubitState:
    """Apply a single-qubit gate to a distributed state vector.

    See https://arxiv.org/abs/2311.01512 Alg.6
    """
    matrix = _promote_distributed(state, matrix)
    nqubit_local = state.log_num_amps_per_node
    if target < nqubit_local:
        state.amps = local_gate(state.amps, [target], matrix)
    else:
        rank_target = target - nqubit_local
        pair_rank = flip_bit(state.rank, rank_target)
        comm_exchange_arrays(state.amps, state.buffer, pair_rank)
        bit = get_bit(state.rank, rank_target)
        state.amps = matrix[bit, bit] * state.amps + matrix[bit, 1 - bit] * state.buffer
    return state


def dist_many_ctrl_one_targ_gate(
    state: DistributedQubitState, controls: list[int], target: int, matrix: torch.Tensor, derivative: bool = False
) -> DistributedQubitState:
    """Apply a multi-control single-qubit gate or its derivative to a distributed state vector.

    See https://arxiv.org/abs/2311.01512 Alg.7
    """
    matrix = _promote_distributed(state, matrix)
    prefix_ctrls = []
    suffix_ctrls = []
    nqubit_local = state.log_num_amps_per_node
    for q in controls:
        if q >= nqubit_local:
            prefix_ctrls.append(q - nqubit_local)
        else:
            suffix_ctrls.append(q)
    if not all_bits_are_one(state.rank, prefix_ctrls):
        if derivative:
            state.amps.zero_()
        comm_exchange_arrays(state.amps, state.buffer, None)
        return state
    if target < nqubit_local:
        state.amps = local_many_ctrl_one_targ_gate(state.amps, suffix_ctrls, target, matrix, derivative)
        comm_exchange_arrays(state.amps, state.buffer, None)
    else:
        if not suffix_ctrls:
            state = dist_one_targ_gate(state, target, matrix)
        else:
            state = dist_ctrl_sub(state, suffix_ctrls, target, matrix, derivative)
    return state


def dist_ctrl_sub(
    state: DistributedQubitState, controls: list[int], target: int, matrix: torch.Tensor, derivative: bool = False
) -> DistributedQubitState:
    """A subroutine of `dist_many_ctrl_one_targ_gate`.

    See https://arxiv.org/abs/2311.01512 Alg.8
    """
    rank_target = target - state.log_num_amps_per_node
    pair_rank = flip_bit(state.rank, rank_target)
    indices = torch.arange(state.num_amps_per_node, device=state.amps.device)
    control_mask = torch.ones_like(indices, dtype=torch.bool)
    for control in controls:
        control_mask &= get_bit(indices, control) == 1
    # Indices where controls are 1
    indices = indices[control_mask]
    send = state.amps[indices].contiguous()
    recv = state.buffer[: len(send)]
    comm_exchange_arrays(send, recv, pair_rank)
    if derivative:
        state.amps.zero_()
    bit = get_bit(state.rank, rank_target)
    state.amps[indices] = matrix[bit, bit] * send + matrix[bit, 1 - bit] * recv
    return state


def dist_swap_gate(state: DistributedQubitState, qb1: int, qb2: int) -> DistributedQubitState:
    """Apply a SWAP gate to a distributed state vector.

    See https://arxiv.org/abs/2311.01512 Alg.9
    """
    if qb1 > qb2:
        qb1, qb2 = qb2, qb1
    nqubit_local = state.log_num_amps_per_node
    if qb2 < nqubit_local:
        state.amps = local_swap_gate(state.amps, qb1, qb2)
        # comm_exchange_arrays(state.amps, state.buffer, None)
    elif qb1 >= nqubit_local:
        qb1_rank = qb1 - nqubit_local
        qb2_rank = qb2 - nqubit_local
        if get_bit(state.rank, qb1_rank) != get_bit(state.rank, qb2_rank):
            pair_rank = flip_bits(state.rank, [qb1_rank, qb2_rank])
            comm_exchange_arrays(state.amps, state.buffer, pair_rank)
            state.amps = state.buffer.clone()
        else:
            # Unchanged ranks must still participate in the collective exchange.
            comm_exchange_arrays(state.amps, state.buffer, None)
    else:
        qb2_rank = qb2 - nqubit_local
        bit = 1 - get_bit(state.rank, qb2_rank)
        pair_rank = flip_bit(state.rank, qb2_rank)
        indices = torch.arange(state.num_amps_per_node, device=state.amps.device)
        mask = get_bit(indices, qb1) == bit
        indices = indices[mask]
        send = state.amps[indices].contiguous()
        recv = state.buffer[: len(send)]
        comm_exchange_arrays(send, recv, pair_rank)
        state.amps[indices] = recv
    return state


def get_local_targets(targets: list[int], nqubit_local: int) -> list[int]:
    """Map global target qubits to available local indices for distributed gates."""
    mask = get_bit_mask(targets)
    min_non_targ = 0
    while get_bit(mask, min_non_targ):
        min_non_targ += 1
    targets_new = []
    for target in targets:
        if target < nqubit_local:
            targets_new.append(target)
        else:
            targets_new.append(min_non_targ)
            min_non_targ += 1
            while get_bit(mask, min_non_targ):
                min_non_targ += 1
    return targets_new


def dist_many_targ_gate(
    state: DistributedQubitState, targets: list[int], matrix: torch.Tensor
) -> DistributedQubitState:
    """Apply a multi-qubit gate to a distributed state vector.

    See https://arxiv.org/abs/2311.01512 Alg.10
    """
    nqubit_local = state.log_num_amps_per_node
    nt = len(targets)
    assert nt <= nqubit_local
    matrix = _promote_distributed(state, matrix)
    if max(targets) < nqubit_local:
        state.amps = local_gate(state.amps, targets, matrix)
        # comm_exchange_arrays(state.amps, state.buffer, None)
    else:
        targets_new = get_local_targets(targets, nqubit_local)
        for i in range(nt):
            if targets_new[i] != targets[i]:
                dist_swap_gate(state, targets_new[i], targets[i])
        state.amps = local_gate(state.amps, targets_new, matrix)
        for i in range(nt):
            if targets_new[i] != targets[i]:
                dist_swap_gate(state, targets_new[i], targets[i])
    return state


def _local_marginal(amps: torch.Tensor, traced: list[int]) -> torch.Tensor:
    """Sum squared amplitudes over the unobserved local axes."""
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


def _sample_shards(
    state: 'DistributedQubitState | DistributedFockState',
    wires: list[int],
    shots: int,
    with_prob: bool,
    block_size: int,
    *,
    nglobal: int,
    nlocal: int,
    cutoff: int,
) -> tuple[Counter, torch.Tensor | None]:
    """Sample integer outcomes in sorted wire order without exchanging amplitudes.

    Only rank zero returns counts. Its optional probability vector follows the
    insertion order of the counts, including contributions from unsampled ranks.
    """
    # The leading digits of a basis index are fixed by the rank. Project them
    # onto the requested wires and trace out only the unrequested local axes.
    amps = state.amps.detach().reshape([cutoff] * nlocal)
    digits = decimal_to_list(state.rank, cutoff, nglobal)
    prefix = [digits[i] for i in wires if i < nglobal]
    traced = [i for i in range(nlocal) if i + nglobal not in wires]
    probs = _local_marginal(amps, traced).reshape(-1)
    offset = list_to_decimal(prefix, cutoff) * probs.numel()

    values = None
    if len(wires) <= nlocal or len(prefix) == len(wires):
        # The marginal fits in a single real shard or a table of rank weights.
        if prefix:
            table = probs.new_zeros(cutoff ** len(wires))
            table[offset : offset + probs.numel()] = probs
            probs = table
        dist.reduce(probs, dst=0)
        if state.rank != 0:
            return Counter(), None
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
        if not with_prob:
            dist.reduce(indices, dst=0)
            counts = Counter(indices.tolist()) if state.rank == 0 else Counter()
            return counts, None
        # Different ranks can share a measured prefix. Sum their probabilities
        # for each distinct outcome, including ranks that drew no shots.
        dist.all_reduce(indices)
        counts = Counter(indices.tolist())
        keys = indices.new_tensor(list(counts)) - offset
        valid = (keys >= 0) & (keys < probs.numel())
        values = probs[keys.clamp(0, probs.numel() - 1)].masked_fill_(~valid, 0)
        dist.reduce(values, dst=0)
        if state.rank != 0:
            return Counter(), None
    return counts, values


def measure_dist(
    state: DistributedQubitState,
    shots: int = 1024,
    with_prob: bool = False,
    wires: int | list[int] | None = None,
    block_size: int = 2**24,
) -> dict:
    """Measure a distributed state vector."""
    if state.world_size == 1:
        return measure(state.amps, shots, with_prob, wires, False, block_size)
    if isinstance(wires, int):
        wires = [wires]
    wires = sorted(wires) if wires else list(range(state.nqubit))
    counts, probs = _sample_shards(
        state,
        wires,
        shots,
        with_prob,
        block_size,
        nglobal=state.log_num_nodes,
        nlocal=state.log_num_amps_per_node,
        cutoff=2,
    )
    values = probs.tolist() if probs is not None else None
    return {
        bin(key)[2:].zfill(len(wires)): (count, values[i]) if values is not None else count
        for i, (key, count) in enumerate(counts.items())
    }


def inner_product_dist(bra: DistributedQubitState, ket: DistributedQubitState) -> torch.Tensor:
    """Get the inner product of two distributed state vectors."""
    world_size = comm_get_world_size()
    value = _matmul(bra.amps.conj(), ket.amps)
    if world_size > 1:
        dist.all_reduce(value, dist.ReduceOp.SUM)
    return value
