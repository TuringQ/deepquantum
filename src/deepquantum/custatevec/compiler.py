"""Compile DeepQuantum gates into shared cuStateVec execution plans."""

from __future__ import annotations

from collections import UserDict
from collections.abc import Iterator
from copy import copy, deepcopy
from dataclasses import dataclass
from itertools import chain
from typing import Any

import numpy as np
import torch

from ..circuit import QubitCircuit
from ..gate import (
    Barrier,
    CNOT,
    CombinedSingleGate,
    Fredkin,
    Identity,
    Move,
    PauliX,
    PauliY,
    PauliZ,
    PhaseShift,
    Reset,
    Rx,
    Rxx,
    Rxy,
    Ry,
    Ryy,
    Rz,
    Rzz,
    Toffoli,
    WireCut,
)
from ..layer import Observable
from ..operation import Gate
from ..state import QubitState
from ..utils import _default_complex_dtype, apply_complex_fix
from ._encoding import EncodingPlan

OP_MATRIX = 0
OP_PAULI_ROTATION = 1
OP_PHASE = 2
OP_PERMUTATION = 3
OP_DYNAMIC_MATRIX = 4
GRAD_NONE = 0
GRAD_PAULI_GENERATOR = 1
GRAD_PHASE = 2
# Pauli labels match custatevecPauli_t: X=1, Y=2, Z=3.
_PAULI = {
    Rx: (1,),
    Ry: (2,),
    Rz: (3,),
    Rxx: (1, 1),
    Ryy: (2, 2),
    Rzz: (3, 3),
}
_OBSERVABLE_GATES = {
    PauliX: ('x', ((0, 1), (1, 0))),
    PauliY: ('y', ((0, -1j), (1j, 0))),
    PauliZ: ('z', ((1, 0), (0, -1))),
}


class _ZeroStateBuffers(UserDict):
    """Materialize the state on the first buffer read."""

    def __init__(self, nqubit: int) -> None:
        super().__init__()
        self.nqubit = nqubit
        self.spec = torch.empty(0, dtype=_default_complex_dtype())

    def __getitem__(self, key: str) -> Any:
        value = self.data[key]
        if key == 'state' and value is None and self.spec is not None:
            # Keep the buffer mutable after inference mode exits.
            with torch.inference_mode(False):
                value = self.spec.new_zeros((2**self.nqubit, 1))
                value[0] = 1
            self.data[key] = value
            self.spec = None
        return value


class ZeroState(QubitState):
    """Represent the all-zero pure state without allocating its dense amplitudes.

    Pass this state as ``init_state`` to ``QubitCircuit`` so ``CircuitExecutor`` can initialize
    amplitudes directly on the selected devices. Running the circuit in PyTorch,
    reading ``state``, enumerating buffers or saving a checkpoint allocates the full
    ``(2**nqubit, 1)`` tensor on the state's current device.

    Args:
        nqubit: Number of qubits in the circuit.
    """

    def __init__(self, nqubit: int) -> None:
        # Skip the dense allocation in QubitState.__init__.
        torch.nn.Module.__init__(self)
        self.nqubit = nqubit
        self.den_mat = False
        self._buffers = _ZeroStateBuffers(nqubit)
        self.register_buffer('state', None)

    @property
    def _is_lazy_zero(self) -> bool:
        return self._buffers.spec is not None and self._buffers.data['state'] is None

    def _apply(self, fn: Any) -> ZeroState:
        if self._is_lazy_zero:
            self._buffers.spec = apply_complex_fix(fn, {'state': self._buffers.spec})['state']
            return self
        return super()._apply(fn)


@dataclass(frozen=True)
class CompiledCircuitPlan:
    """Host-side circuit plan consumed in one call by the native executor."""

    nqubit: int
    dtype: torch.dtype
    initial_state: torch.Tensor | None
    opcodes: np.ndarray
    targets: tuple[tuple[int, ...], ...]
    controls: tuple[tuple[int, ...], ...]
    matrices: tuple[torch.Tensor | None, ...]
    permutations: tuple[tuple[int, ...], ...]
    diagonals: tuple[tuple[complex, ...], ...]
    angles: np.ndarray
    paulis: tuple[tuple[int, ...], ...]
    parameter_indices: np.ndarray
    parameter_scales: np.ndarray
    gradient_kinds: np.ndarray
    generator_coeffs: np.ndarray
    parameter_sources: tuple[torch.Tensor, ...]
    encoding: EncodingPlan | None
    observable_paulis: tuple[tuple[int, ...], ...]
    observable_bits: tuple[tuple[int, ...], ...]


def _error(index: int, gate: Any, message: str) -> ValueError:
    return ValueError(f'CircuitExecutor rejected gate #{index} ({type(gate).__name__}): {message}')


def _static_matrix(gate: Any, index: int, dtype: torch.dtype) -> torch.Tensor:
    try:
        update = gate.update_matrix
        matrix = update() if getattr(update, '__func__', None) is Gate.update_matrix else deepcopy(gate).update_matrix()
    except Exception as exc:  # pragma: no cover - third-party gate subclasses.
        raise _error(index, gate, f'cannot materialize a fixed matrix: {exc}') from exc
    if not isinstance(matrix, torch.Tensor):
        raise _error(index, gate, 'matrix is not a torch.Tensor')
    if matrix.requires_grad:
        raise _error(index, gate, 'matrix requires grad')
    return matrix.detach().to(dtype=dtype, device='cpu').resolve_conj().resolve_neg().contiguous()


def _classify_fixed_matrix(
    matrix: torch.Tensor, embedded_controls: int
) -> tuple[int, torch.Tensor | None, tuple[int, ...], tuple[complex, ...]]:
    if embedded_controls:
        # Extract the controlled block only when it reproduces the actual gate matrix.
        dim = matrix.shape[0]
        block_size = dim >> embedded_controls
        block = matrix[-block_size:, -block_size:]
        controlled = torch.eye(dim, dtype=matrix.dtype, device=matrix.device)
        controlled[-block_size:, -block_size:] = block
        if torch.equal(matrix, controlled):
            matrix = block
        else:
            embedded_controls = 0

    nonzero = matrix != 0
    if (nonzero.sum(0) == 1).all() and (nonzero.sum(1) == 1).all():
        columns = nonzero.to(torch.int64).argmax(1)
        diagonal = matrix[torch.arange(len(columns), device=matrix.device), columns]
        return embedded_controls, None, tuple(columns.tolist()), tuple(diagonal.tolist())
    return embedded_controls, matrix.clone(memory_format=torch.contiguous_format), (), ()


def _custatevec_bits(nqubit: int, wires: tuple[int, ...]) -> tuple[int, ...]:
    # DQ wire 0 is tensor/MSB; custatevec bit 0 is LSB.  For a multi-target
    # matrix DQ's first wire is the matrix MSB axis, so reverse target axes too.
    return tuple(reversed([nqubit - wire - 1 for wire in wires]))


def _expand_gate(gate: Gate) -> Iterator[Gate]:
    if type(gate) is CombinedSingleGate:
        # The enclosing gate applies the ordered local product at its current
        # wires/controls, including after add(..., wires=...) remaps the composite.
        for child in gate.gates:
            local = copy(child)
            local.nqubit, local.wires, local.controls = gate.nqubit, gate.wires, gate.controls
            local.condition, local.den_mat = gate.condition, gate.den_mat
            yield from _expand_gate(local)
    else:
        yield gate


def compile_pauli_observables(
    nqubit: int, observables: list[Any] | tuple[Any, ...], *, require_circuit_register: bool = False
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Map Pauli strings to cuStateVec bits, with wire 0 as the most significant bit."""
    mapping = {'x': 1, 'y': 2, 'z': 3}
    paulis: list[tuple[int, ...]] = []
    bits: list[tuple[int, ...]] = []
    for index, observable in enumerate(observables):
        try:
            if isinstance(observable, Observable):
                if require_circuit_register and (
                    observable.nqubit != nqubit or any(gate.nqubit != nqubit for gate in observable.gates)
                ):
                    raise ValueError('observable qubit count must match the circuit')
                if (require_circuit_register and observable.den_mat) or any(
                    len(gate.wires) != 1
                    or gate.controls
                    or gate.condition
                    or (require_circuit_register and gate.den_mat)
                    for gate in observable.gates
                ):
                    raise ValueError('observable must contain single-wire Pauli gates')
                wires = tuple(gate.wires[0] for gate in observable.gates)
                basis = tuple(_OBSERVABLE_GATES[type(gate)][0] for gate in observable.gates)
                for gate in observable.gates:
                    entries = _OBSERVABLE_GATES[type(gate)][1]
                    matrix = gate.matrix
                    if (
                        not isinstance(matrix, torch.Tensor)
                        or matrix.requires_grad
                        or not torch.equal(matrix, torch.tensor(entries, dtype=torch.complex64, device=matrix.device))
                    ):
                        raise ValueError('Pauli observables require fixed standard Pauli matrices')
            else:
                wires = tuple(wire[0] if isinstance(wire, list) else wire for wire in observable.wires)
                basis = tuple(observable.basis)
            if len(wires) != len(basis) or not wires:
                raise ValueError('observable must contain one non-empty Pauli basis string')
            normalized_wires = tuple(int(wire) for wire in wires)
            if len(set(normalized_wires)) != len(normalized_wires) or any(
                wire < 0 or wire >= nqubit for wire in normalized_wires
            ):
                raise ValueError('observable wires must be unique circuit wires')
            paulis.append(tuple(mapping[item.lower()] for item in basis))
            bits.append(tuple(nqubit - wire - 1 for wire in normalized_wires))
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'CircuitExecutor rejected observable #{index}: Pauli strings only ({exc})') from exc
    if not paulis:
        raise ValueError('at least one Pauli observable is required')
    return tuple(paulis), tuple(bits)


def compile_circuit(circuit: QubitCircuit, *, dtype: torch.dtype | None = None) -> CompiledCircuitPlan:
    """Snapshot a pure-state circuit and bind its trainable parameters by tensor identity."""
    if circuit.den_mat or circuit.mps:
        raise ValueError('CircuitExecutor supports pure statevectors only (den_mat=False, mps=False)')
    init = circuit.init_state
    lazy_zero = isinstance(init, ZeroState) and init._is_lazy_zero
    if dtype is None:
        dtype = init._buffers.spec.dtype if lazy_zero else init.state.dtype
    if dtype not in (torch.complex64, torch.complex128):
        raise ValueError('dtype must be torch.complex64 or torch.complex128')
    encoding = EncodingPlan(circuit, dtype)
    initial_state = None
    if not lazy_zero:
        initial = init.state.reshape(-1)
        if initial.numel() != 1 << circuit.nqubit or initial.dtype not in (torch.complex64, torch.complex128):
            raise ValueError('CircuitExecutor initial state must be one pure complex statevector')
        if initial.requires_grad:
            raise ValueError('CircuitExecutor initial state must be non-differentiable')
        if initial[0] != 1 or initial[1:].count_nonzero() != 0:
            if not torch.isfinite(initial).all() or initial.norm() == 0:
                raise ValueError('CircuitExecutor initial state must be finite and nonzero')
            initial_state = initial.detach().to(
                dtype=dtype, device='cpu', copy=True, memory_format=torch.contiguous_format
            )

    opcodes: list[int] = []
    targets: list[tuple[int, ...]] = []
    controls: list[tuple[int, ...]] = []
    matrices: list[torch.Tensor | None] = []
    permutations: list[tuple[int, ...]] = []
    diagonals: list[tuple[complex, ...]] = []
    fixed_matrices = {}
    angles: list[float] = []
    paulis: list[tuple[int, ...]] = []
    parameter_indices: list[int] = []
    parameter_scales: list[float] = []
    gradient_kinds: list[int] = []
    generator_coeffs: list[float] = []

    def emit(
        opcode: int,
        target_bits: tuple[int, ...],
        control_bits: tuple[int, ...],
        *,
        matrix: torch.Tensor | None = None,
        permutation: tuple[int, ...] = (),
        diagonal: tuple[complex, ...] = (),
        angle: float = 0.0,
        pauli: tuple[int, ...] = (),
        slot: int = -1,
        scale: float = 1.0,
        gradient_kind: int = GRAD_NONE,
        generator_coeff: float = 0.0,
    ) -> None:
        """Append one complete instruction to the native executor's parallel arrays."""
        opcodes.append(opcode)
        targets.append(target_bits)
        controls.append(control_bits)
        matrices.append(matrix)
        permutations.append(permutation)
        diagonals.append(diagonal)
        angles.append(angle)
        paulis.append(pauli)
        parameter_indices.append(slot)
        parameter_scales.append(scale)
        gradient_kinds.append(gradient_kind)
        generator_coeffs.append(generator_coeff)

    expanded = ((index, gate) for index, op in enumerate(circuit.operators) for gate in _expand_gate(op))
    for index, gate in expanded:
        gate_type = type(gate)
        if gate_type in (Barrier, WireCut):
            continue
        if isinstance(gate, (Reset, Move)):
            raise _error(index, gate, 'nonunitary operations are unsupported')
        if not isinstance(gate, Gate):
            raise _error(index, gate, 'only quantum gates are supported')
        if gate.nqubit != circuit.nqubit:
            raise _error(index, gate, 'gate qubit count must match the circuit')
        if getattr(gate, 'den_mat', False) or getattr(gate, 'condition', False):
            raise _error(index, gate, 'density-matrix and conditional operations are unsupported')
        wires = tuple(int(wire) for wire in getattr(gate, 'wires', []))
        gate_controls = tuple(int(wire) for wire in getattr(gate, 'controls', []))
        if not wires or len(set(wires)) != len(wires) or any(wire < 0 or wire >= circuit.nqubit for wire in wires):
            raise _error(index, gate, 'targets must be non-empty, unique circuit wires')
        if len(set(gate_controls)) != len(gate_controls) or any(
            wire < 0 or wire >= circuit.nqubit for wire in gate_controls
        ):
            raise _error(index, gate, 'controls must be unique circuit wires')
        if set(wires) & set(gate_controls):
            raise _error(index, gate, 'targets and controls must be disjoint')
        target_bits = _custatevec_bits(circuit.nqubit, wires)
        control_bits = tuple(circuit.nqubit - wire - 1 for wire in gate_controls)
        if gate_type is PhaseShift:
            theta = gate.theta
            if not isinstance(theta, torch.Tensor) or theta.numel() != 1 or len(wires) != 1:
                raise _error(index, gate, 'phase shift requires one scalar tensor and one target')
            scale = -1.0 if gate.inv_mode else 1.0
            slot = encoding.scalar_slot(gate)
            emit(
                OP_PHASE,
                target_bits,
                control_bits,
                angle=0.0 if slot >= 0 else float(theta.detach().cpu()) * scale,
                slot=slot,
                scale=scale,
                gradient_kind=GRAD_PHASE if slot >= 0 else GRAD_NONE,
                generator_coeff=scale,
            )
            continue

        if gate_type in _PAULI or gate_type is Rxy:
            theta = getattr(gate, 'theta', None)
            if not isinstance(theta, torch.Tensor) or theta.numel() != 1:
                raise _error(index, gate, 'rotation angle must be one scalar tensor')
            labels = _PAULI.get(gate_type, (1, 1))
            if len(wires) != len(labels):
                raise _error(index, gate, f'{gate_type.__name__} has an invalid target count')
            scale = -1.0 if getattr(gate, 'inv_mode', False) else 1.0
            # DQ Rxy is an exchange rotation: Rxx(theta/2) Ryy(theta/2).
            # Both commuting rotations share the original scalar parameter.
            groups = ((1, 1), (2, 2)) if gate_type is Rxy else (labels,)
            if gate_type is Rxy:
                scale *= 0.5
            slot = encoding.scalar_slot(gate)
            for labels in groups:
                emit(
                    OP_PAULI_ROTATION,
                    target_bits,
                    control_bits,
                    angle=0.0 if slot >= 0 else float(-0.5 * scale * theta.detach().cpu()),
                    pauli=tuple(reversed(labels)),
                    slot=slot,
                    scale=scale,
                    gradient_kind=GRAD_PAULI_GENERATOR if slot >= 0 else GRAD_NONE,
                    generator_coeff=-0.5 * scale if slot >= 0 else 0.0,
                )
            continue

        if gate_type is Identity:
            continue
        dim = 1 << len(wires)
        dynamic = encoding.add_matrix(gate)
        if dynamic:
            matrix = torch.eye(dim, dtype=dtype)
        elif any(tensor.requires_grad for tensor in chain(gate.parameters(), gate.buffers())):
            raise _error(index, gate, 'trainable inputs are unsupported for generic matrix gates')
        else:
            matrix = _static_matrix(gate, index, dtype)
        if matrix.shape != (dim, dim):
            raise _error(index, gate, f'expected a {dim}x{dim} matrix, got {tuple(matrix.shape)}')
        permutation, diagonal = (), ()
        opcode = OP_DYNAMIC_MATRIX if dynamic else OP_MATRIX
        if not dynamic:
            control_count = {CNOT: 1, Toffoli: 2, Fredkin: 1}.get(gate_type, 0)
            if len(wires) <= 3:
                key = (control_count, matrix.shape, matrix.numpy().tobytes())
                if key not in fixed_matrices:
                    fixed_matrices[key] = _classify_fixed_matrix(matrix, control_count)
                control_count, matrix, permutation, diagonal = fixed_matrices[key]
            else:
                control_count, matrix, permutation, diagonal = _classify_fixed_matrix(matrix, control_count)
            if control_count:
                control_bits = (*control_bits, *(circuit.nqubit - w - 1 for w in wires[:control_count]))
                target_bits = _custatevec_bits(circuit.nqubit, wires[control_count:])
            if permutation:
                opcode = OP_PERMUTATION
        emit(opcode, target_bits, control_bits, matrix=matrix, permutation=permutation, diagonal=diagonal)

    observable_paulis, observable_bits = (
        compile_pauli_observables(circuit.nqubit, tuple(circuit.observables), require_circuit_register=True)
        if circuit.observables
        else ((), ())
    )
    return CompiledCircuitPlan(
        nqubit=circuit.nqubit,
        dtype=dtype,
        initial_state=initial_state,
        opcodes=np.asarray(opcodes, dtype=np.int32),
        targets=tuple(targets),
        controls=tuple(controls),
        matrices=tuple(matrices),
        permutations=tuple(permutations),
        diagonals=tuple(diagonals),
        angles=np.asarray(angles, dtype=np.float64),
        paulis=tuple(paulis),
        parameter_indices=np.asarray(parameter_indices, dtype=np.int32),
        parameter_scales=np.asarray(parameter_scales, dtype=np.float64),
        gradient_kinds=np.asarray(gradient_kinds, dtype=np.int32),
        generator_coeffs=np.asarray(generator_coeffs, dtype=np.float64),
        parameter_sources=tuple(encoding.parameter_sources),
        encoding=encoding if encoding.ndata or encoding.matrices else None,
        observable_paulis=observable_paulis,
        observable_bits=observable_bits,
    )
