"""Translate qubit operations directly, preserving controls, local ports and measurements."""

from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from .. import gate as g
from ..channel import GeneralizedAmplitudeDamping, Pauli
from ..operation import Channel, Gate, Operation
from .layout import Layout, Symbol, parameter_mode, parameters

if TYPE_CHECKING:
    from ..circuit import QubitCircuit

_LABELS = {
    g.Hadamard: 'H',
    g.Identity: 'I',
    g.PauliX: 'X',
    g.PauliY: 'Y',
    g.PauliZ: 'Z',
    g.SGate: 'S',
    g.SDaggerGate: 'S†',
    g.TGate: 'T',
    g.TDaggerGate: 'T†',
    g.PhaseShift: 'P',
    g.U3Gate: 'U3',
    g.ReconfigurableBeamSplitter: 'RBS',
    g.ImaginarySwap: 'iSWAP',
    g.WireCut: 'Cut',
}


def _parameters(op: Operation, mode: str) -> tuple[str, ...]:
    if mode == 'off':
        return ()
    if isinstance(op, Channel):
        prob = op.prob.flatten()
        if isinstance(op, Pauli):
            return parameters(mode, px=prob[1], py=prob[2], pz=prob[3])
        if isinstance(op, GeneralizedAmplitudeDamping):
            return parameters(mode, p=prob[0], rate=prob[1])
        return parameters(mode, p=prob[0])
    if isinstance(op, g.HamiltonianGate):
        return parameters(mode, t=-op.t if op.inv_mode else op.t)
    if isinstance(op, g.U3Gate):
        if op.inv_mode:
            return parameters(mode, θ=-op.theta, φ=-op.lambd, λ=-op.phi)
        return parameters(mode, θ=op.theta, φ=op.phi, λ=op.lambd)
    if isinstance(op, (g.ParametricSingleGate, g.ParametricDoubleGate)):
        return parameters(mode, θ=-op.theta if op.inv_mode else op.theta)
    return ()


def _symbols(op: Operation, mode: str, parent: Gate | None = None) -> Iterator[Symbol]:
    # Combined gates can be remapped as a whole without changing the child modules.
    source = parent if parent is not None else op
    wires = tuple(source.wires)
    controls = tuple(source.controls) if isinstance(source, Gate) else ()
    conditional = isinstance(source, Gate) and source.condition
    if isinstance(op, g.CombinedSingleGate):
        for child in op.gates:
            yield from _symbols(child, mode, source)
        return
    if isinstance(op, g.Reset):
        for wire in wires:
            yield Symbol('Reset', (wire,))
        return
    if isinstance(op, g.Barrier) and not isinstance(op, g.WireCut):
        yield Symbol('Barrier', wires, kind='barrier')
        return

    label = _LABELS.get(type(op), op.name or type(op).__name__)
    kind = 'gate'
    if isinstance(op, (g.CNOT, g.Toffoli)):
        controls += wires[:-1]
        wires = wires[-1:]
    if isinstance(op, (g.PauliX, g.CNOT, g.Toffoli)) and controls:
        label = {1: 'CNOT', 2: 'Toffoli'}.get(len(controls), 'MCX')
        kind = 'not'
    elif isinstance(op, (g.Swap, g.Fredkin)):
        if isinstance(op, g.Fredkin):
            controls += wires[:1]
            wires = wires[1:]
        label = 'CSWAP' if controls else 'SWAP'
        kind = 'swap'
    elif isinstance(op, g.ProjectionJ):
        label = 'J-' + op.plane.upper()
    elif isinstance(op, g.ArbitraryGate):
        if op.inv_mode:
            label = label.removesuffix('_dagger')
        label = {'uany': 'U', 'UAnyGate': 'U', 'HamiltonianGate': 'Ham', 'hamiltonian': 'Ham'}.get(label, label)
        if op.inv_mode and (not isinstance(op, g.HamiltonianGate) or mode == 'off'):
            label += '†'
    elif isinstance(op, GeneralizedAmplitudeDamping):
        label = 'GAD'
    yield Symbol(
        label,
        controls + wires,
        _parameters(op, mode),
        family='loss' if isinstance(op, Channel) else 'active',
        kind=kind,
        ncontrol=len(controls),
        condition=conditional,
        numbered=isinstance(op, (g.ArbitraryGate, g.Move, g.Rxy, g.ReconfigurableBeamSplitter)),
    )


@torch.no_grad()
def qubit_layout(
    circuit: 'QubitCircuit', show_params: bool | str, reverse_bits: bool, idle_wires: bool, plot_barriers: bool
) -> Layout:
    """Read the current gate buffers without running the circuit or exporting QASM."""
    mode = parameter_mode(show_params)
    gates = [symbol for op in circuit.operators for symbol in _symbols(op, mode)]
    order = list(range(circuit.nqubit))
    if not idle_wires:
        used = set(circuit.wires_measure)
        used.update(w for gate in gates if gate.kind != 'barrier' for w in gate.wires)
        order = sorted(used)
        gates = [
            replace(gate, wires=tuple(w for w in gate.wires if w in used)) if gate.kind == 'barrier' else gate
            for gate in gates
        ]
    if reverse_bits:
        order.reverse()
    meters = [Symbol('M', (w,), ('Z',), 'read', 'meter') for w in circuit.wires_measure]
    return Layout(order, 'q', gates, meters, plot_barriers=plot_barriers)
