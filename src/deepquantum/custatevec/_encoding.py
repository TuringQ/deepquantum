"""Bind DeepQuantum encoder data and trainable inputs to native operations."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import torch

from ..circuit import QubitCircuit
from ..gate import (
    HamiltonianGate,
    LatentGate,
    PhaseShift,
    ProjectionJ,
    ReconfigurableBeamSplitter,
    Rx,
    Rxx,
    Rxy,
    Ry,
    Ryy,
    Rz,
    Rzz,
    U3Gate,
)
from ..operation import Gate, Layer, Operation

_INPUTS = {
    **dict.fromkeys((PhaseShift, ProjectionJ, ReconfigurableBeamSplitter, Rx, Rxx, Rxy, Ry, Ryy, Rz, Rzz), ('theta',)),
    U3Gate: ('theta', 'phi', 'lambd'),
    LatentGate: ('latent',),
    HamiltonianGate: ('t',),
}


def _real_angle(value: torch.Tensor) -> torch.Tensor:
    if value.is_complex():
        if value.imag.count_nonzero():
            raise ValueError('GPU rotation angles must be real')
        value = value.real
    return value


@dataclass
class _MatrixBinding:
    gate: Gate
    fields: dict[str, tuple[slice | torch.Tensor, torch.Size]]

    def bind(self, values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # DeepQuantum's update_matrix implements each gate's exact inverse and
        # phase convention. Give it private buffers and a per-call matrix cache.
        gate = copy(self.gate)
        gate._buffers = {}
        for name, (source, shape) in self.fields.items():
            value = values[source].reshape(shape) if isinstance(source, slice) else source.to(values.device)
            if dtype == torch.complex128:
                value = value.to(torch.complex128 if value.is_complex() else torch.float64)
            gate._buffers[name] = value if name in ('latent', 'ham_tsr') else _real_angle(value)
        return gate.update_matrix().to(dtype).contiguous()


class EncodingPlan:
    """Compile encoder assignments in registration order and bind their current values."""

    def __init__(self, circuit: QubitCircuit, dtype: torch.dtype = torch.complex64) -> None:
        self.dtype = dtype
        self.ndata = circuit.ndata
        self.reupload = circuit.reupload
        self._data_error = None
        self._offsets = {}
        defaults = []
        offset = 0
        for encoder in circuit.encoders:
            gates = encoder.gates if isinstance(encoder, Layer) else (encoder,)
            for gate in gates:
                if type(gate).init_para is Operation.init_para:
                    self._data_error = f'{type(gate).__name__}.init_para does not accept encoder data'
                    offset += gate.npara
                    defaults.append(torch.zeros(gate.npara))
                    continue
                names = _INPUTS.get(type(gate))
                if names is None:
                    raise ValueError(f'CircuitExecutor does not support data encoding for {type(gate).__name__}')
                if isinstance(gate, HamiltonianGate):
                    self._data_error = 'HamiltonianGate expects [Hamiltonian, time] and cannot encode flat data'
                # add(..., wires=...) and inverse() make shallow gate copies.
                # init_para replaces entries in their shared buffer dictionary.
                for name in names:
                    value = getattr(gate, name)
                    self._offsets[id(gate._buffers), name] = slice(offset, offset + value.numel())
                    defaults.append(value)
                    offset += value.numel()
        if offset > self.ndata:
            raise ValueError('CircuitExecutor encoder parameters exceed the declared data width')
        # inverse(encode=True) can retain the width of a layer without
        # registering its flattened operators as encoders, matching DQ forward.
        if offset < self.ndata:
            defaults.append(torch.zeros(self.ndata - offset))
        # Copy values privately while retaining any graph from a prior circuit.encode(data).
        with torch.inference_mode(False), torch.enable_grad():
            rows = [value.reshape(-1).cpu() for value in defaults]
            self.default_data = torch.cat(rows) if rows else torch.empty(0)
        self.parameter_sources: list[torch.Tensor] = []
        self.n_parameters = 0
        self._parameter_ranges: dict[int, slice] = {}
        self._native_slots: dict[int, int] = {}
        self._ordered_slots = True
        self.matrices: list[_MatrixBinding] = []

    def validate_data(self, data: torch.Tensor) -> None:
        """Check that the encoders accept the supplied feature vector or batch."""
        if self._data_error:
            raise ValueError(self._data_error)
        if not isinstance(data, torch.Tensor) or data.ndim not in (1, 2):
            raise ValueError('data must be a 1D sample or a 2D batch of samples')
        if data.numel() == 0:
            raise ValueError('encoder data cannot be empty')
        if data.shape[-1] < self.ndata and not self.reupload:
            raise ValueError(f'the circuit needs at least {self.ndata} input values per sample')

    def _source(self, gate: Gate, name: str) -> slice | None:
        offset = self._offsets.get((id(gate._buffers), name))
        if offset is not None:
            return offset
        tensor = getattr(gate, name)
        if not tensor.requires_grad:
            return None
        if tensor.is_complex():
            raise ValueError(f'CircuitExecutor requires real trainable parameters for {type(gate).__name__}.{name}')
        key = id(tensor)
        if key not in self._parameter_ranges:
            # Ranges address the combined [data_row, packed_parameters] vector in bind().
            start = self.ndata + self.n_parameters
            self.parameter_sources.append(tensor)
            self.n_parameters += tensor.numel()
            self._parameter_ranges[key] = slice(start, self.ndata + self.n_parameters)
        return self._parameter_ranges[key]

    def scalar_slot(self, gate: Gate) -> int:
        source = self._source(gate, 'theta')
        if source is None:
            return -1
        slot = self._native_slots.setdefault(source.start, len(self._native_slots))
        self._ordered_slots &= slot == source.start
        return slot

    def add_matrix(self, gate: Gate) -> bool:
        names = _INPUTS.get(type(gate), ())
        sources = {name: self._source(gate, name) for name in names}
        if not any(source is not None for source in sources.values()):
            return False
        if isinstance(gate, HamiltonianGate):
            if gate.ham_tsr.requires_grad:
                raise ValueError('CircuitExecutor does not support trainable Hamiltonian matrices')
            sources['ham_tsr'] = None
        fields = {}
        for name, source in sources.items():
            tensor = getattr(gate, name)
            if source is None:
                source = tensor.detach().to('cpu', copy=True)
            fields[name] = (source, tensor.shape)
        snapshot = copy(gate)
        snapshot._parameters = {}
        snapshot._buffers = {}
        snapshot.matrix = None
        snapshot.wires = list(gate.wires)
        self.matrices.append(_MatrixBinding(snapshot, fields))
        return True

    def bind(self, data_row: torch.Tensor, parameters: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Map one feature row and packed parameters to native angles and matrices without mutating the circuit."""
        if data_row.shape != (self.ndata,) or parameters.shape != (self.n_parameters,):
            raise ValueError('GPU encoder binding needs one normalized data row and one packed parameter vector')
        values = torch.cat((data_row.to(parameters.device), parameters))
        native = values[: len(self._native_slots)] if self._ordered_slots else values[list(self._native_slots)]
        real_dtype = torch.float64 if self.dtype == torch.complex128 else torch.float32
        angles = _real_angle(native).to(real_dtype).contiguous()
        return angles, [matrix.bind(values, self.dtype) for matrix in self.matrices]
