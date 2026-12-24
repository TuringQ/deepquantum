"""Plan bit layouts and shard-local cuStateVec operations."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Any

import torch

from .compiler import (
    CompiledCircuitPlan,
    GRAD_NONE,
    GRAD_PAULI_GENERATOR,
    OP_MATRIX,
    OP_PAULI_ROTATION,
    OP_PERMUTATION,
    OP_PHASE,
)


def _mixing_targets(plan: CompiledCircuitPlan, i: int) -> tuple[int, ...]:
    """Return the target bits whose basis values can change."""
    targets = plan.targets[i]
    code = plan.opcodes[i]
    if code == OP_PHASE:
        return ()
    if code == OP_PAULI_ROTATION:
        return tuple(bit for bit, p in zip(targets, plan.paulis[i], strict=True) if p != 3)
    if code == OP_PERMUTATION:
        changed = 0
        for row, column in enumerate(plan.permutations[i]):
            changed |= row ^ column
        return tuple(bit for j, bit in enumerate(targets) if changed & (1 << j))
    return targets


def _map_swaps(plan: CompiledCircuitPlan) -> tuple[CompiledCircuitPlan, tuple[int, ...]]:
    """Track unconditional SWAPs by relabeling subsequent gates and readout."""
    names = list(range(plan.nqubit))
    targets, controls = [], []
    permutations, diagonals = list(plan.permutations), list(plan.diagonals)
    for i, bits in enumerate(plan.targets):
        controls.append(tuple(names[b] for b in plan.controls[i]))
        if not controls[-1] and permutations[i] == (0, 2, 1, 3) and all(v == 1 for v in diagonals[i]):
            a, b = bits
            names[a], names[b] = names[b], names[a]
            # An identity preserves the indices of later parameter and matrix bindings.
            targets.append((0,))
            permutations[i], diagonals[i] = (0, 1), (1, 1)
        else:
            targets.append(tuple(names[b] for b in bits))
    return replace(
        plan,
        targets=tuple(targets),
        controls=tuple(controls),
        permutations=tuple(permutations),
        diagonals=tuple(diagonals),
    ), tuple(names)


def _initial_column(plan: CompiledCircuitPlan, local: int):
    """Seed each shard from the first column of a fixed gate on global bits.

    The seeded bits must remain global throughout the circuit.
    """
    if (
        plan.initial_state is not None
        or not len(plan.opcodes)
        or plan.opcodes[0] not in (OP_MATRIX, OP_PERMUTATION)
        or plan.controls[0]
        or min(plan.targets[0]) < local
    ):
        return plan, None
    bits = plan.targets[0]
    if any(b in bits for i in range(1, len(plan.opcodes)) for b in _mixing_targets(plan, i)):
        return plan, None
    values = [0j] * (1 << (plan.nqubit - local))
    if plan.opcodes[0] == OP_MATRIX:
        column = plan.matrices[0][:, 0].tolist()
    else:
        column = [v if c == 0 else 0j for v, c in zip(plan.diagonals[0], plan.permutations[0], strict=True)]
    for row, value in enumerate(column):
        rank = sum(((row >> k) & 1) << (b - local) for k, b in enumerate(bits))
        values[rank] = value
    return replace(
        plan,
        opcodes=plan.opcodes[1:],
        targets=plan.targets[1:],
        controls=plan.controls[1:],
        matrices=plan.matrices[1:],
        permutations=plan.permutations[1:],
        diagonals=plan.diagonals[1:],
        angles=plan.angles[1:],
        paulis=plan.paulis[1:],
        parameter_indices=plan.parameter_indices[1:],
        parameter_scales=plan.parameter_scales[1:],
        gradient_kinds=plan.gradient_kinds[1:],
        generator_coeffs=plan.generator_coeffs[1:],
    ), values


def _defer_rotations(plan: CompiledCircuitPlan) -> CompiledCircuitPlan:
    """Defer single-wire rotations until the next use of their wire."""
    pending = {}
    order = []
    for i, code in enumerate(plan.opcodes):
        targets, controls = plan.targets[i], plan.controls[i]
        if code == OP_PAULI_ROTATION and len(targets) == 1 and not controls:
            pending.setdefault(targets[0], []).append(i)
            continue
        # A control is a dependency even when it never mixes amplitudes.
        for bit in (*controls, *targets):
            order.extend(pending.pop(bit, ()))
        order.append(i)
    order.extend(sorted(i for group in pending.values() for i in group))
    if all(i == j for i, j in enumerate(order)):
        return plan
    # Only rotations move, so runtime matrices retain their binding order.
    return replace(
        plan,
        opcodes=plan.opcodes[order],
        targets=tuple(plan.targets[i] for i in order),
        controls=tuple(plan.controls[i] for i in order),
        matrices=tuple(plan.matrices[i] for i in order),
        permutations=tuple(plan.permutations[i] for i in order),
        diagonals=tuple(plan.diagonals[i] for i in order),
        angles=plan.angles[order],
        paulis=tuple(plan.paulis[i] for i in order),
        parameter_indices=plan.parameter_indices[order],
        parameter_scales=plan.parameter_scales[order],
        gradient_kinds=plan.gradient_kinds[order],
        generator_coeffs=plan.generator_coeffs[order],
    )


def _exchange_cost(swaps, ranks):
    # A k-pair exchange keeps 1 / 2**k of each shard in place.
    sizes = [len(pairs) for pairs in swaps if pairs]
    return sum(ranks - (ranks >> k) for k in sizes), len(sizes), sum(sizes)


def _schedule(plan: CompiledCircuitPlan, local: int):
    """Choose the lower-cost layout for the given gate order."""
    required = [_mixing_targets(plan, i) for i in range(len(plan.opcodes))]
    uses = [[] for _ in range(plan.nqubit)]
    for i in reversed(range(len(required))):
        if len(required[i]) > local:
            available = '1 local qubit' if local == 1 else f'{local} local qubits'
            raise ValueError(
                f'operation {i} requires {len(required[i])} mixing targets, but each GPU has only {available}. '
                'Reduce the number of GPUs.'
            )
        for bit in required[i]:
            uses[bit].append(i)

    def place(group):
        # Bit 0 is the least significant bit. Wire 0 maps to the most significant bit.
        physical = list(range(plan.nqubit))
        logical = physical.copy()
        pending = [positions.copy() for positions in uses]
        layouts, swaps = [], []

        def next_use(bit):
            return pending[bit][-1] if pending[bit] else len(required)

        for i, targets in enumerate(required):
            for bit in targets:
                pending[bit].pop()
            incoming = [b for b in targets if physical[b] >= local]
            if group and incoming:
                # Prefetch a bit only if its next use precedes that of the evicted bit.
                others = (b for b in logical[local:] if b not in targets)
                incoming.extend(sorted(others, key=next_use))
            pairs = []
            for bit in incoming:
                global_bit = physical[bit]
                candidates = (v for v in logical[:local] if v not in targets and v not in incoming)
                victim = max(candidates, key=lambda v: (next_use(v), v == global_bit, physical[v]), default=None)
                if victim is None or (bit not in targets and next_use(bit) >= next_use(victim)):
                    break
                local_bit = physical[victim]
                pairs.append((global_bit, local_bit))
                physical[bit], physical[victim] = local_bit, global_bit
                logical[local_bit], logical[global_bit] = bit, victim
            # The all-zero input is invariant under any initial bit permutation.
            swaps.append([] if i == 0 and plan.initial_state is None else pairs)
            layouts.append(tuple(physical))
        return layouts, swaps, tuple(physical)

    on_demand = place(False)
    if plan.nqubit - local == 1 or not any(on_demand[1]):
        return on_demand

    ranks = 1 << (plan.nqubit - local)
    return min(on_demand, place(True), key=lambda schedule: _exchange_cost(schedule[1], ranks))


def _local_permutation(columns, diagonal, targets, local, rank):
    """Restrict the permutation to rows with this shard's global bits."""
    local_axes = [j for j, bit in enumerate(targets) if bit < local]
    fixed = sum(((rank >> (bit - local)) & 1) << j for j, bit in enumerate(targets) if bit >= local)
    rows = [fixed + sum(((row >> k) & 1) << j for k, j in enumerate(local_axes)) for row in range(1 << len(local_axes))]
    remap = {row: i for i, row in enumerate(rows)}
    return tuple(remap[columns[row]] for row in rows), tuple(diagonal[row] for row in rows)


def _local_plan(plan, layouts, local, rank, active):
    codes = plan.opcodes.copy()
    targets, controls = [], []
    permutations, diagonals = list(plan.permutations), list(plan.diagonals)
    paulis, angles = list(plan.paulis), plan.angles.copy()
    scales, kinds, coeffs = plan.parameter_scales.copy(), plan.gradient_kinds.copy(), plan.generator_coeffs.copy()
    for i, layout in enumerate(layouts):
        t = [layout[b] for b in plan.targets[i]]
        c = [layout[b] for b in plan.controls[i]]
        if any(not (rank & (1 << (b - local))) for b in c if b >= local):
            active[i] &= ~(1 << rank)
        controls.append(tuple(b for b in c if b < local))
        targets.append(tuple(b for b in t if b < local))
        if len(targets[-1]) == len(t):
            continue
        if codes[i] == OP_PERMUTATION:
            permutations[i], diagonals[i] = _local_permutation(permutations[i], diagonals[i], t, local, rank)
            if not targets[-1] and controls[-1]:
                # A controlled scalar on this shard is a one-target diagonal.
                targets[-1], controls[-1] = controls[-1][-1:], controls[-1][:-1]
                permutations[i], diagonals[i] = (0, 1), (1 + 0j, diagonals[i][0])
        elif codes[i] == OP_PHASE:
            if not (rank & (1 << (t[0] - local))):
                active[i] &= ~(1 << rank)
            # Symmetry of the phase projector lets a local control serve as the target.
            if controls[-1]:
                targets[-1], controls[-1] = controls[-1][-1:], controls[-1][:-1]
                continue
            # With all bits global, the active shard acquires a scalar phase exp(i theta).
            codes[i] = OP_PAULI_ROTATION
            scales[i] *= -2
            if kinds[i] != GRAD_NONE:
                kinds[i] = GRAD_PAULI_GENERATOR
        elif codes[i] == OP_PAULI_ROTATION:
            sign = (-1) ** sum((rank >> (b - local)) & 1 for b in t if b >= local)
            paulis[i] = tuple(p for b, p in zip(t, paulis[i], strict=True) if b < local)
            angles[i] *= sign
            scales[i] *= sign
            coeffs[i] *= sign
    initial = plan.initial_state
    if initial is not None:
        initial = initial.view(-1, 1 << local)[rank]
    return replace(
        plan,
        nqubit=local,
        opcodes=codes,
        targets=tuple(targets),
        controls=tuple(controls),
        permutations=tuple(permutations),
        diagonals=tuple(diagonals),
        paulis=tuple(paulis),
        angles=angles,
        parameter_scales=scales,
        gradient_kinds=kinds,
        generator_coeffs=coeffs,
        initial_state=initial,
        observable_bits=(),
        observable_paulis=(),
    )


def compile_distributed(module, plan, devices):
    """Compile shard-local gates with a shared index exchange schedule."""
    plan, names = _map_swaps(plan)
    local = plan.nqubit - (len(devices).bit_length() - 1)
    plan, amplitudes = _initial_column(plan, local)
    layouts, swaps, final = _schedule(plan, local)
    if any(swaps):
        candidate = _defer_rotations(plan)
        if candidate is not plan:
            alternative = _schedule(candidate, local)
            if _exchange_cost(alternative[1], len(devices)) < _exchange_cost(swaps, len(devices)):
                plan = candidate
                layouts, swaps, final = alternative
    final = tuple(final[b] for b in names)
    active = [(1 << len(devices)) - 1] * len(layouts)
    plans = [_local_plan(plan, layouts, local, rank, active) for rank in range(len(devices))]
    obs = [[final[b] for b in word] for word in plan.observable_bits]
    executor = module.DistributedGPUCircuitExecutor(local, devices, swaps, active, plan.observable_paulis, obs)
    if amplitudes is not None:
        executor.set_initial_column(amplitudes)
    for rank, device in enumerate(devices):
        compile_native(executor.shard(rank), plans[rank], torch.device('cuda', device))
    return executor, final


class DistributedGPUState:
    """Borrowed statevector shards in physical index order.

    Use ``gather()`` for logical wire order. A new forward pass, backward pass or
    executor close invalidates the borrowed state.
    """

    def __init__(self, executor: Any, shards: tuple[torch.Tensor, ...], layout: tuple[int, ...]) -> None:
        self._executor = executor
        self._generation = executor.generation()
        self._shards = shards
        self.layout = layout
        self.ndim = shards[0].ndim + 1
        self.nbytes = sum(t.nbytes for t in shards)

    @property
    def shards(self) -> tuple[torch.Tensor, ...]:
        """Return one tensor per device in shard order, with a leading axis for batches."""
        if self._executor.generation() != self._generation:
            raise RuntimeError('distributed state is stale; execute forward again')
        self._executor.wait_for_state()
        return self._shards

    @property
    def _version(self):
        return tuple(None if t.is_inference() else t._version for t in self._shards)

    def gather(self) -> torch.Tensor:
        """Copy the logical statevector (or batch) to the first device."""
        shards = self.shards
        n = len(self.layout)
        shape = shards[0].shape[:-1]
        offset = len(shape)
        axes = [offset + n - 1 - self.layout[b] for b in reversed(range(n))]
        copies = [t if self._executor.peer_access() or i == 0 else t.cpu() for i, t in enumerate(shards)]
        state = torch.cat([t.to(shards[0].device) for t in copies], dim=-1)
        return state.view(*shape, *([2] * n)).permute(*range(offset), *axes).reshape(*shape, 1 << n, 1)

    def measure(self, shots: int, wires: list[int], with_prob: bool):
        """Sample physical bits in logical output order without collecting the full state."""
        bits = [self.layout[len(self.layout) - w - 1] for w in sorted(wires, reverse=True)]
        shards = self.shards
        rows = [shards] if self.ndim == 2 else zip(*shards, strict=True)
        results = []
        for row in rows:
            sampled = self._executor.sample(row, bits, torch.rand(shots, dtype=torch.float64, device='cpu'))
            counts = Counter(sampled.tolist())
            probs = _sample_probs(row, bits, list(counts), self._executor.peer_access()) if with_prob else None
            results.append(
                {
                    format(key, f'0{len(bits)}b'): count if probs is None else (count, probs[j])
                    for j, (key, count) in enumerate(counts.items())
                }
            )
        return results[0] if len(results) == 1 else results


def _sample_probs(shards, bits, outcomes, peer_access):
    """Compute only the requested marginal probabilities on the owning devices."""
    local = shards[0].numel().bit_length() - 1
    selected = sorted(b for b in bits if b < local)
    reduce_axes = tuple(local - 1 - b for b in range(local) if b not in selected)
    indices = [sum(((key >> bits.index(b)) & 1) << j for j, b in enumerate(selected)) for key in outcomes]
    result = shards[0].real.new_zeros(len(outcomes))
    for rank, state in enumerate(shards):
        matches = [
            j
            for j, key in enumerate(outcomes)
            if all(((key >> k) & 1) == ((rank >> (b - local)) & 1) for k, b in enumerate(bits) if b >= local)
        ]
        if matches:
            idx = [indices[j] for j in matches]
            if reduce_axes:
                probs = state.abs().square().view([2] * local).sum(reduce_axes).reshape(-1)[idx]
            else:
                probs = state[idx].abs().square()
            result[matches] += (probs if peer_access or rank == 0 else probs.cpu()).to(result.device)
    return result


def compile_native(executor, plan, device):
    """Upload a compiled plan to a single GPU or one shard."""
    executor.compile(
        plan.opcodes.tolist(),
        plan.targets,
        plan.controls,
        [None if m is None else m.to(device) for m in plan.matrices],
        plan.permutations,
        plan.diagonals,
        plan.angles.tolist(),
        plan.paulis,
        plan.parameter_indices.tolist(),
        plan.parameter_scales.tolist(),
        plan.gradient_kinds.tolist(),
        plan.generator_coeffs.tolist(),
        plan.observable_paulis,
        plan.observable_bits,
        None if plan.initial_state is None else plan.initial_state.to(device),
    )
