"""Quantum circuit"""

import warnings
from collections import defaultdict
from collections.abc import Hashable, Sequence
from copy import copy, deepcopy
from itertools import product
from os import PathLike
from typing import Any, TYPE_CHECKING

import numpy as np
import torch
from torch import nn, vmap

from .adjoint import AdjointExpectation
from .channel import (
    AmplitudeDamping,
    BitFlip,
    Depolarizing,
    GeneralizedAmplitudeDamping,
    Pauli,
    PhaseDamping,
    PhaseFlip,
)
from .cutting import partition_problem, transform_cut2move
from .distributed import measure_dist
from .gate import (
    Barrier,
    CNOT,
    CombinedSingleGate,
    Fredkin,
    Hadamard,
    HamiltonianGate,
    ImaginarySwap,
    LatentGate,
    Move,
    ParametricSingleGate,
    PauliX,
    PauliY,
    PauliZ,
    PhaseShift,
    ProjectionJ,
    ReconfigurableBeamSplitter,
    Reset,
    Rx,
    Rxx,
    Rxy,
    Ry,
    Ryy,
    Rz,
    Rzz,
    SDaggerGate,
    SGate,
    Swap,
    TDaggerGate,
    TGate,
    Toffoli,
    U3Gate,
    UAnyGate,
    WireCut,
)
from .layer import CnotLayer, CnotRing, HLayer, Observable, RxLayer, RyLayer, RzLayer, U3Layer, XLayer, YLayer, ZLayer
from .operation import Channel, Gate, Layer, MeasureQPD, Operation
from .qmath import (
    amplitude_encoding,
    expectation,
    get_prob_mps,
    inner_product_mps,
    measure,
    sample2expval,
    sample_sc_mcmc,
    slice_state_vector,
)
from .qpd import SingleGateQPD
from .state import DistributedQubitState, MatrixProductState, QubitState
from .utils import _copy_circuit, _matmul, dtype_map

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from svgwrite import Drawing

    from .mbqc import Pattern


class QubitCircuit(Operation):
    """Quantum circuit for qubits.

    This class inherits from the ``Operation`` class and implements methods for creating, manipulating,
    and measuring quantum states.

    Args:
        nqubit: The number of qubits in the circuit.
        init_state: The initial state of the circuit. Default: ``'zeros'``
        name: The name of the circuit. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        reupload: Whether to use data re-uploading. Default: ``False``
        mps: Whether to use matrix product state representation. Default: ``False``
        chi: The bond dimension for matrix product state representation. Default: ``None``
        shots: The number of shots for the measurement. Default: 1024

    Raises:
        AssertionError: If the type or dimension of ``init_state`` does not match ``nqubit`` or ``den_mat``.

    Note:
        Set ``torch.set_default_dtype(torch.float64)`` before constructing the circuit and its gates
        to use double precision for Python inputs. An explicit tensor retains its own precision.

        ``copy.deepcopy(cir)`` preserves the latest output as an independent snapshot.
        Run the copy again to differentiate its output with respect to new data or its own parameters.
    """

    def __init__(
        self,
        nqubit: int,
        init_state: Any = 'zeros',
        name: str | None = None,
        den_mat: bool = False,
        reupload: bool = False,
        mps: bool = False,
        chi: int | None = None,
        shots: int = 1024,
    ) -> None:
        super().__init__(name=name, nqubit=nqubit, wires=None, den_mat=den_mat)
        self.reupload = reupload
        self.mps = mps
        self.chi = chi
        self.shots = shots
        self.set_init_state(init_state)
        self.operators = nn.Sequential()
        self.encoders = []
        self.observables = nn.ModuleList()
        self.state = None
        self.ndata = 0
        self.depth = np.array([0] * nqubit)
        self._cut_lst = []  # [(index of cutting, wire of cutting), ...]
        self.wires_measure = []
        self.wires_condition = []
        # MBQC
        self.wire2node_dict = defaultdict(lambda: None)

    def set_init_state(self, init_state: Any) -> None:
        """Set the initial state of the circuit."""
        if isinstance(init_state, (QubitState, MatrixProductState)):
            if isinstance(init_state, MatrixProductState):
                assert self.nqubit == init_state.nsite
                assert not self.den_mat, 'Currently, MPS for density matrix is NOT supported'
                self.mps = True
                self.chi = init_state.chi
            else:
                assert self.nqubit == init_state.nqubit
                self.mps = False
                self.den_mat = init_state.den_mat
            self.init_state = init_state
        else:
            if self.mps:
                self.init_state = MatrixProductState(nsite=self.nqubit, state=init_state, chi=self.chi)
                self.chi = self.init_state.chi
            else:
                self.init_state = QubitState(nqubit=self.nqubit, state=init_state, den_mat=self.den_mat)

    def __deepcopy__(self, memo: dict[int, Any]) -> 'QubitCircuit':
        """Copy the circuit, including MPS sites and tensor-valued Hamiltonian coefficients."""
        terms = [gate.ham_lst for gate in self.operators if isinstance(gate, HamiltonianGate)]
        return _copy_circuit(self, memo, self.state, terms)

    def __add__(self, rhs: 'QubitCircuit') -> 'QubitCircuit':
        """Addition of the ``QubitCircuit``.

        The initial state is the same as the first ``QubitCircuit``.
        The information of observables and measurements is the same as the second ``QubitCircuit``.
        """
        assert self.nqubit == rhs.nqubit
        cir = QubitCircuit(
            nqubit=self.nqubit,
            init_state=self.init_state,
            name=self.name,
            den_mat=self.den_mat,
            reupload=self.reupload,
            mps=self.mps,
            chi=self.chi,
        )
        shift = len(self.operators)
        cir.operators = self.operators + rhs.operators
        cir.encoders = self.encoders + rhs.encoders
        cir.observables = rhs.observables
        cir.npara = self.npara + rhs.npara
        cir.ndata = self.ndata + rhs.ndata
        cir.depth = self.depth + rhs.depth
        for idx, wire in rhs._cut_lst:
            cir._cut_lst.append((idx + shift, wire))
        cir.wires_measure = rhs.wires_measure
        cir.wires_condition += rhs.wires_condition
        cir.wires_condition = list(set(cir.wires_condition))
        return cir

    def forward(
        self,
        data: torch.Tensor | None = None,
        state: torch.Tensor | QubitState | list[torch.Tensor] | MatrixProductState | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Perform a forward pass of the quantum circuit and return the final state.

        This method applies the ``operators`` of the quantum circuit to the initial state or the given state
        and returns the resulting state. If ``data`` is given, it is used as the input for the ``encoders``.
        The ``state`` can be either a ``MatrixProductState`` or a ``QubitState`` object, or a tensor
        representation of them. The ``data`` must be a 1D or 2D tensor.

        Args:
            data: The input data for the ``encoders``. Default: ``None``
            state: The initial state for the quantum circuit. Default: ``None``

        Returns:
            The final state of the quantum circuit after applying the ``operators``.
        """
        if state is None:
            state = self.init_state
        if isinstance(state, MatrixProductState):
            state = state.tensors
        elif isinstance(state, QubitState):
            state = state.state
        if isinstance(state, torch.Tensor) and state.device.type == 'mps':
            max_mps_dim = 16
            mps_dim = 2 * self.nqubit + 1 if self.den_mat else self.nqubit + 1
            if mps_dim > max_mps_dim:
                warnings.warn(
                    f'Apple Silicon MPS limit ({max_mps_dim} dims) exceeded. Auto-falling back to CPU.',
                    UserWarning,
                    stacklevel=4,
                )
                self.cpu()
                state = state.cpu()
                if isinstance(data, torch.Tensor):
                    data = data.cpu()
        if self.ndata == 0:
            data = None
        if data is None or data.ndim == 1:
            self.state = self._forward_helper(data, state)
            if not self.mps:
                if self.state.ndim == 2:
                    self.state = self.state.unsqueeze(0)
                if state.ndim == 2:
                    self.state = self.state.squeeze(0)
        else:
            assert data.ndim == 2
            if self.mps:
                assert state[0].ndim in (3, 4)
                if state[0].ndim == 3:
                    self.state = vmap(self._forward_helper, in_dims=(0, None))(data, state)
                elif state[0].ndim == 4:
                    self.state = vmap(self._forward_helper)(data, state)
            else:
                assert state.ndim in (2, 3)
                if state.ndim == 2:
                    self.state = vmap(self._forward_helper, in_dims=(0, None))(data, state)
                elif state.ndim == 3:
                    self.state = vmap(self._forward_helper)(data, state)
            self.encode(data[-1])
        return self.state

    def _forward_helper(
        self,
        data: torch.Tensor | None = None,
        state: torch.Tensor | QubitState | list[torch.Tensor] | MatrixProductState | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Perform a forward pass for one sample."""
        self.encode(data)
        if state is None:
            state = self.init_state
        if self.mps:
            if not isinstance(state, MatrixProductState):
                state = MatrixProductState(
                    nsite=self.nqubit, state=state, chi=self.chi, normalize=self.init_state.normalize
                )
            return self.operators(state).tensors
        if isinstance(state, QubitState):
            state = state.state
        x = self.operators(self.tensor_rep(state))
        x = self.matrix_rep(x) if self.den_mat else self.vector_rep(x)
        return x.squeeze(0)

    def encode(self, data: torch.Tensor | None) -> None:
        """Encode the input data into the quantum circuit parameters.

        This method iterates over the ``encoders`` of the quantum circuit and initializes their parameters
        with the input data. If ``reupload`` is ``False``, the input data must be at least as long as the number
        of parameters in the ``encoders``. If ``reupload`` is ``True``, the input data can be repeated to fill up
        the parameters.

        Args:
            data: The input data for the ``encoders``, must be a 1D tensor.

        Raises:
            AssertionError: If ``reupload`` is ``False`` and the input data is shorter than the number of
                parameters in the ``encoders``.
        """
        if data is None:
            return
        if not self.reupload:
            assert len(data) >= self.ndata, 'The circuit needs more data, or consider data re-uploading'
        count = 0
        for op in self.encoders:
            count_up = count + op.npara
            if self.reupload and count_up > len(data):
                n = int(np.ceil(count_up / len(data)))
                data_tmp = torch.cat([data] * n)[count:count_up]
                op.init_para(data_tmp)
            else:
                op.init_para(data[count:count_up])
            count = count_up % len(data)

    def init_para(self) -> None:
        """Initialize the parameters of the ``operators``."""
        for op in self.operators:
            op.init_para()

    def init_encoder(self) -> None:  # deal with the problem of state_dict() with vmap
        """Initialize the parameters of the ``encoders``."""
        for op in self.encoders:
            op.init_para()

    def reset_circuit(self, init_state: Any = 'zeros') -> None:
        """Reset the ``QubitCircuit`` according to ``init_state``."""
        self.set_init_state(init_state)
        self.operators = nn.Sequential()
        self.encoders = []
        self.observables = nn.ModuleList()
        self.state = None
        self.npara = 0
        self.ndata = 0
        self.depth = np.array([0] * self.nqubit)
        self._cut_lst = []
        self.wires_measure = []
        self.wires_condition = []

    def amplitude_encoding(self, data: Any) -> torch.Tensor:
        """Encode data into quantum states using amplitude encoding."""
        return amplitude_encoding(data, self.nqubit)

    def observable(self, wires: int | list[int] | None = None, basis: str = 'z') -> None:
        """Add an ``Observable``.

        Args:
            wires: The wires to measure. Default: ``None`` (which means all wires are measured)
            basis: The measurement basis for each wire. It can be ``'x'``, ``'y'``, or ``'z'``.
                If only one character is given, it is repeated for all wires. Default: ``'z'``
        """
        observable = Observable(nqubit=self.nqubit, wires=wires, basis=basis, den_mat=self.den_mat, tsr_mode=False)
        self.observables.append(observable)

    def reset_observable(self) -> None:
        """Reset the ``observables``."""
        self.observables = nn.ModuleList()

    def measure(
        self,
        shots: int | None = None,
        with_prob: bool = False,
        wires: int | list[int] | None = None,
        block_size: int = 2**24,
    ) -> dict | list[dict] | None:
        """Measure the final state.

        Args:
            shots: The number of shots for the measurement. Default: ``None`` (which means ``self.shots``)
            with_prob: Whether to show the true probability of the measurement. Default: ``False``
            wires: The wires to measure. Default: ``None`` (which means all wires)
            block_size: The block size for sampling. Default: 2**24
        """
        if shots is None:
            shots = self.shots
        else:
            self.shots = shots
        if wires is None:
            wires = list(range(self.nqubit))
        self.wires_measure = self._convert_indices(wires)
        if self.mps:
            samples = sample_sc_mcmc(
                prob_func=self._get_prob, proposal_sampler=self._proposal_sampler, shots=shots, num_chain=5
            )
            result = dict(samples)
            if with_prob:
                for k in result:
                    result[k] = result[k], self._get_prob(k)
            return result
        if self.state is None:
            return
        else:
            return measure(
                self.state,
                shots=shots,
                with_prob=with_prob,
                wires=self.wires_measure,
                den_mat=self.den_mat,
                block_size=block_size,
            )

    def expectation(self, shots: int | None = None) -> torch.Tensor:
        """Get the expectation value according to the final state and ``observables``.

        Args:
            shots: The number of shots for the expectation value. Default: ``None``
                (which means the exact and differentiable expectation value)
        """
        assert len(self.observables) > 0, 'There is no observable'
        if isinstance(self.state, list):
            assert all(isinstance(i, torch.Tensor) for i in self.state), 'Invalid final state'
            assert len(self.state) == self.nqubit, 'Invalid final state'
        else:
            assert isinstance(self.state, torch.Tensor), 'There is no final state'
        assert self.wires_condition == [], 'Expectation with conditional measurement is NOT supported'
        out = []
        if shots is None:
            for observable in self.observables:
                expval = expectation(self.state, observable=observable, den_mat=self.den_mat, chi=self.chi)
                out.append(expval)
        else:
            self.shots = shots
            dtype = self.state[0].real.dtype  # in order to be compatible with MPS
            device = self.state[0].device
            for observable in self.observables:
                cir_basis = QubitCircuit(nqubit=self.nqubit, den_mat=self.den_mat, mps=self.mps, chi=self.chi)
                for wire, basis in zip(observable.wires, observable.basis, strict=True):
                    if basis == 'x':
                        cir_basis.h(wire)
                    elif basis == 'y':
                        cir_basis.sdg(wire)
                        cir_basis.h(wire)
                cir_basis.to(device, dtype)
                cir_basis(state=self.state)
                wires = sum(observable.wires, [])
                samples = cir_basis.measure(shots=shots, wires=wires)
                if isinstance(samples, list):
                    expval = []
                    for sample in samples:
                        expval_i = sample2expval(sample=sample).to(device, dtype)
                        expval.append(expval_i)
                    expval = torch.cat(expval)
                elif isinstance(samples, dict):
                    expval = sample2expval(sample=samples).to(device, dtype)
                    if (not self.mps and self.state.ndim == 2) or (self.mps and self.state[0].ndim == 3):
                        expval = expval.squeeze(0)
                out.append(expval)
        out = torch.stack(out, dim=-1)
        return out

    def defer_measure(self, with_prob: bool = False) -> torch.Tensor | tuple[torch.Tensor, list, list]:
        """Get the state vectors and the measurement results after deferred measurement."""
        assert not self.den_mat
        assert not self.mps
        rst = self.measure(shots=1, with_prob=with_prob, wires=self.wires_condition)
        if self.state.ndim == 2:
            key = [*rst][0]
            state = self._slice_state_vector(state=self.state, wires=self.wires_condition, bits=key)
            if with_prob:
                prob = rst[key][1]
                print(f'The probability of deferred measurement to get "{key}" is {prob}.')
                return state, key, prob
            else:
                return state
        elif self.state.ndim == 3:
            state = []
            keys = []
            probs = []
            for i, d in enumerate(rst):
                key = [*d][0]
                state.append(self._slice_state_vector(state=self.state[i], wires=self.wires_condition, bits=key))
                if with_prob:
                    prob = d[key][1]
                    print(f'The probability of deferred measurement to get "{key}" for sample {i} is {prob}.')
                    keys.append(key)
                    probs.append(prob)
            if with_prob:
                return torch.stack(state), keys, probs
            else:
                return torch.stack(state)

    def post_select(self, bits: str) -> torch.Tensor:
        """Get the state vectors after post selection."""
        assert not self.den_mat
        assert not self.mps
        return self._slice_state_vector(state=self.state, wires=self.wires_condition, bits=bits)

    def get_unitary(self) -> torch.Tensor:
        """Get the unitary matrix of the quantum circuit."""
        u = None
        for op in self.operators:
            if isinstance(op, Barrier):
                continue
            u = op.get_unitary() if u is None else _matmul(op.get_unitary(), u)
        if u is None:
            initial = next(self.init_state.buffers())
            dtype = dtype_map.get(initial.dtype, initial.dtype)
            return torch.eye(2**self.nqubit, dtype=dtype, device=initial.device)
        return u

    def get_amplitude(self, bits: str) -> torch.Tensor:
        """Get the amplitude for the given bit string.

        Args:
            bits: A bit string.
        """
        assert not self.den_mat
        assert len(bits) == self.nqubit
        if self.mps:
            state = [self.state[i][..., [int(bits[i])], :] for i in range(self.nqubit)]
            amp = MatrixProductState(nsite=self.nqubit, state=state, qudit=1).full_tensor()
        else:
            state = self.state.reshape([-1] + [2] * self.nqubit)
            for i in range(self.nqubit):
                state = state[:, int(bits[i])]
            amp = state.squeeze()
        return amp

    def get_prob(self, bits: str, wires: int | list[int] | None = None) -> torch.Tensor:
        """Get the probability for the given bit string.

        Args:
            bits: A bit string.
            wires: The wires to measure. It can be an integer or a list of integers specifying
                the indices of the wires.
        """
        if wires is not None:
            wires = self._convert_indices(wires)
            if len(wires) != self.nqubit:
                if self.mps:
                    assert len(bits) == len(wires)
                    state = copy(self.state)
                    for i, wire in enumerate(wires):
                        state[wire] = state[wire][:, [int(bits[i])], :]
                    return inner_product_mps(state, state).real
                else:
                    state = self.state.reshape(-1)
                    state = slice_state_vector(state, self.nqubit, wires, bits, False)
                    return (torch.abs(state) ** 2).sum()
        amp = self.get_amplitude(bits)
        prob = torch.abs(amp) ** 2
        return prob

    def _get_prob(self, bits: str) -> torch.Tensor:
        """During MCMC measurement, Get the probability for the given bit string.

        Args:
            bits: A bit string.
        """
        return self.get_prob(bits, self.wires_measure)

    def inverse(self, encode: bool = False) -> 'QubitCircuit':
        """Get the inversed circuit.

        Note:
            The inversed circuit shares the parameters with the original circuit.
            You should ONLY encode data onto the original circuit.
            If you want to encode data onto the inversed circuit, set ``encode`` to be ``True``.
        """
        name = self.name + '_inverse' if isinstance(self.name, str) else self.name
        cir = QubitCircuit(
            nqubit=self.nqubit, name=name, den_mat=self.den_mat, reupload=self.reupload, mps=self.mps, chi=self.chi
        )
        for op in reversed(self.operators):
            op_inv = op if isinstance(op, Channel) else op.inverse()
            cir.add(op_inv)
            if encode and op in self.encoders:
                cir.encoders.append(op_inv)
        cir.wires_condition = self.wires_condition
        if encode:
            cir.npara = self.npara
            cir.ndata = self.ndata
        else:
            cir.npara = self.npara + self.ndata
            cir.ndata = 0
        return cir

    @property
    def max_depth(self) -> int:
        """Get the max number of gates on the wires."""
        return max(self.depth)

    def _slice_state_vector(
        self, state: torch.Tensor, wires: int | list[int], bits: str, normalize: bool = True
    ) -> torch.Tensor:
        """Get the sliced state vectors according to ``wires`` and ``bits``."""
        assert not self.den_mat
        assert not self.mps
        wires = self._convert_indices(wires)
        return slice_state_vector(state, self.nqubit, wires, bits, normalize)

    def qasm(self) -> str:
        """Get QASM of the quantum circuit."""
        allowed_ops = (
            U3Gate,
            PhaseShift,
            PauliX,
            PauliY,
            PauliZ,
            Hadamard,
            SGate,
            SDaggerGate,
            TGate,
            TDaggerGate,
            Rx,
            Ry,
            Rz,
            CNOT,
            Swap,
            Rxx,
            Ryy,
            Rzz,
            Toffoli,
            Fredkin,
            Barrier,
            Layer,
        )
        without_control_gates = (TGate, TDaggerGate, CNOT, Rxx, Ryy, Rzz, Toffoli, Fredkin, Barrier)
        single_control_gates = (U3Gate, PhaseShift, PauliY, PauliZ, Hadamard, SGate, SDaggerGate, Rx, Ry, Rz, Swap)
        qasm_lst = ['OPENQASM 2.0;\n' + 'include "qelib1.inc";\n']
        if self.wires_measure == self.wires_condition == []:
            qasm_lst.append(f'qreg q[{self.nqubit}];\n')
        else:
            qasm_lst.append(f'qreg q[{self.nqubit}];\n' + f'creg c[{self.nqubit}];\n')
        for op in self.operators:
            if not isinstance(op, allowed_ops):
                Gate._reset_qasm_new_gate()
                raise ValueError(f'{op.name} is NOT supported')
            if isinstance(op, Gate):
                if op.condition:
                    Gate._reset_qasm_new_gate()
                    raise ValueError(f'Conditional mode is NOT supported for {op.name}')
                if isinstance(op, PauliX):
                    if len(op.controls) > 4:
                        Gate._reset_qasm_new_gate()
                        raise ValueError(f'Too many control bits for {op.name}')
                elif isinstance(op, without_control_gates):
                    if len(op.controls) > 0:
                        Gate._reset_qasm_new_gate()
                        raise ValueError(f'Too many control bits for {op.name}')
                elif isinstance(op, single_control_gates) and len(op.controls) > 1:
                    Gate._reset_qasm_new_gate()
                    raise ValueError(f'Too many control bits for {op.name}')
            qasm_lst.append(op._qasm())
        for wire in self.wires_measure:
            qasm_lst.append(f'measure q[{wire}] -> c[{wire}];\n')
        Gate._reset_qasm_new_gate()
        return ''.join(qasm_lst)

    def _qasm(self) -> str:
        """Get QASM including opaque declarations for custom operations."""
        qasm_lst = ['OPENQASM 2.0;\n' + 'include "qelib1.inc";\n']
        if self.wires_measure == self.wires_condition == []:
            qasm_lst.append(f'qreg q[{self.nqubit}];\n')
        else:
            qasm_lst.append(f'qreg q[{self.nqubit}];\n' + f'creg c[{self.nqubit}];\n')
        for op in self.operators:
            qasm_lst.append(op._qasm())
        for wire in self.wires_measure:
            qasm_lst.append(f'measure q[{wire}] -> c[{wire}];\n')
        Gate._reset_qasm_new_gate()
        Channel._reset_qasm_new_gate()
        return ''.join(qasm_lst)

    def _proposal_sampler(self) -> str:
        """The proposal sampler for MCMC sampling."""
        sample_chain = ''
        mps_state = copy(self.state)
        for i in self.wires_measure:
            sample_single_wire = torch.multinomial(get_prob_mps(mps_state, i), num_samples=1)
            sample_chain += str(sample_single_wire.item())
            mps_state[i] = mps_state[i][:, [int(sample_single_wire)], :]
        return sample_chain

    def pattern(self) -> 'Pattern':
        """Get the MBQC pattern."""
        assert not self.den_mat and not self.mps, 'Currently NOT supported'
        from .mbqc import Pattern

        allowed_ops = (
            PauliX,
            PauliY,
            PauliZ,
            Hadamard,
            SGate,
            Rx,
            Ry,
            Rz,
            CNOT,
            Toffoli,
            Barrier,
            XLayer,
            YLayer,
            ZLayer,
            HLayer,
            RxLayer,
            RyLayer,
            RzLayer,
            CnotLayer,
            CnotRing,
        )
        for i in range(self.nqubit):
            self.wire2node_dict[i] = i
        state_zero = torch.zeros_like(self.init_state.state)
        if state_zero.ndim == 2:
            state_zero[0] = 1
        elif state_zero.ndim == 3:
            state_zero[:, 0] = 1
        if torch.all(self.init_state.state == state_zero):
            pattern = Pattern()
            for i in range(self.nqubit):
                pattern.add_graph(nodes_state=[i], state='zero')
        else:
            pattern = Pattern(nodes_state=self.nqubit, state=self.init_state.state)
        pattern.reupload = self.reupload
        node_next = self.nqubit
        for op in self.operators:
            assert isinstance(op, allowed_ops), f'{op.name} is NOT supported for MBQC pattern transpiler'
            encode = op in self.encoders
            if isinstance(op, Gate):
                pattern = self._update_pattern(pattern, op, node_next, encode)
                node_next += op.nancilla
            elif isinstance(op, Layer):
                for gate in op.gates:
                    pattern = self._update_pattern(pattern, gate, node_next, encode)
                    node_next += gate.nancilla
        pattern.set_nodes_out_seq([self.wire2node_dict[i] for i in range(self.nqubit)])
        return pattern

    def _update_pattern(self, pattern: 'Pattern', gate: Gate, node_next: int, encode: bool = False) -> 'Pattern':
        assert len(gate.controls) == 0, 'Control bits are NOT supported for MBQC pattern transpiler'
        assert not gate.condition, 'Conditional mode is NOT supported for MBQC pattern transpiler'
        nodes = [self.wire2node_dict[i] for i in gate.wires]
        ancilla = [node_next + i for i in range(gate.nancilla)]
        if isinstance(gate, ParametricSingleGate):
            cmds = gate.pattern(nodes, ancilla, gate.theta, gate.requires_grad)
        else:
            cmds = gate.pattern(nodes, ancilla)
        pattern.commands.extend(cmds)
        if encode:
            for i in gate.idx_enc:
                pattern.encoders.append(cmds[i])
            pattern.npara += gate.nancilla - len(gate.idx_enc)
            pattern.ndata += len(gate.idx_enc)
        else:
            pattern.npara += gate.nancilla
        for wire, node in zip(gate.wires, gate.nodes, strict=True):
            self.wire2node_dict[wire] = node
        return pattern

    def transform_cut2move(self) -> 'QubitCircuit':
        """Transform ``WireCut`` to ``Move`` and expand the observables accordingly."""
        operators = deepcopy(self.operators)
        observables = None if len(self.observables) == 0 else deepcopy(self.observables)
        operators, observables = transform_cut2move(operators, self._cut_lst, observables, False)
        cir = QubitCircuit(
            operators[0].nqubit,
            den_mat=self.den_mat,
            reupload=self.reupload,
            mps=self.mps,
            chi=self.chi,
            shots=self.shots,
        )
        for op in operators:
            cir.add(op)
        if observables is not None:
            cir.observables = observables
        return cir

    def get_subexperiments(self, qubit_labels: Sequence[Hashable] | None = None) -> tuple[dict, list[float]]:
        """Generate cutting subexperiments and their associated coefficients."""
        operators = deepcopy(self.operators)
        observables = None if len(self.observables) == 0 else deepcopy(self.observables)
        operators, observables = transform_cut2move(operators, self._cut_lst, observables, True)
        label2sub_dict, label2obs_dict = partition_problem(operators, qubit_labels, observables)
        label2qpd_dict = defaultdict(list)  # {label: [idx, ...]}
        gate_label_lst = []
        gate_coeff_lst = []
        nbasis_lst = []
        for label, sub_ops in label2sub_dict.items():
            for i, op in enumerate(sub_ops):
                if isinstance(op, SingleGateQPD):
                    label2qpd_dict[label].append(i)
                    if op.label is not None and op.label not in gate_label_lst:
                        gate_label_lst.append(op.label)
                        gate_coeff_lst.append(op.coeffs)
                        nbasis_lst.append(len(op.bases))
        indices = sorted(range(len(gate_label_lst)), key=lambda i: gate_label_lst[i])
        gate_label_lst_sorted = [gate_label_lst[i] for i in indices]
        gate_coeff_lst_sorted = [gate_coeff_lst[i] for i in indices]
        nbasis_lst_sorted = [nbasis_lst[i] for i in indices]
        ranges = [range(0, nbasis) for nbasis in nbasis_lst_sorted]
        subexperiments = defaultdict(list)
        coefficients = []
        for combination in product(*ranges):
            for label, sub_ops in label2sub_dict.items():
                nqubit = sub_ops[0].nqubit
                cir = QubitCircuit(
                    nqubit, den_mat=self.den_mat, reupload=self.reupload, mps=self.mps, chi=self.chi, shots=self.shots
                )
                if observables is not None:
                    obs = nn.ModuleList()
                    for ob in label2obs_dict[label]:
                        new_ob = Observable(ob.nqubit, [], den_mat=self.den_mat)
                        new_ob.wires = ob.wires
                        new_ob.basis = ob.basis
                        new_ob.gates.extend(ob.gates)
                        obs.append(new_ob)
                for op in sub_ops:
                    if not isinstance(op, SingleGateQPD):
                        cir.add(op)
                        continue
                    for i, idx in enumerate(combination):
                        if op.label != gate_label_lst_sorted[i]:
                            continue
                        for ops in op.bases[idx]:
                            for gate in ops:
                                cir.add(gate)
                        if observables is None:
                            continue
                        if len(op.bases[idx][0]) == 0 or not isinstance(op.bases[idx][0][-1], MeasureQPD):
                            continue
                        pauliz = PauliZ(nqubit, op.wires, den_mat=op.den_mat, tsr_mode=True)
                        for new_ob in obs:
                            new_ob.wires = new_ob.wires + [op.wires]
                            new_ob.basis = new_ob.basis + 'z'
                            new_ob.gates.append(pauliz)
                if observables is not None:
                    cir.observables = obs
                subexperiments[label].append(cir)
            coeff = 1.0
            for i, idx in enumerate(combination):
                coeff *= gate_coeff_lst_sorted[i][idx]
            coefficients.append(coeff)
        return subexperiments, coefficients

    def draw(
        self,
        output: str | None = None,
        *,
        filename: str | PathLike[str] | None = None,
        show_params: bool | str = 'brief',
        fold: int | None = None,
        scale: float = 1.0,
        ax: 'Axes | None' = None,
        reverse_bits: bool = False,
        idle_wires: bool = True,
        plot_barriers: bool = True,
    ) -> 'Figure | Drawing | str':
        """Draw gates and recorded measurements directly from the current circuit.

        Args:
            output: ``'mpl'``, ``'svg'`` or ``'text'``. By default, return a Matplotlib figure with
                a PNG preview. A .svg or .txt filename selects native SVG or text unless an axis is supplied.
            filename: Also save the result to this path. The extension selects the file format.
                Without an extension, the default figure is saved with a .png suffix.
            show_params: ``'brief'`` for compact labels, ``'all'`` or True for all scalar gate parameters,
                ``'off'`` or False to hide parameters.
            fold: Maximum drawing columns per row. By default, wrap to fit a notebook. Use -1 for one row.
            scale: Size multiplier for a new figure or SVG.
            ax: Existing Matplotlib axes for ``output='mpl'``.
            reverse_bits: Show the highest wire index first.
            idle_wires: Include wires with no operations or measurements.
            plot_barriers: Show barriers between gates.

        Returns:
            A Matplotlib figure, an SVG drawing or a string. Drawing does not run or measure the circuit.
        """
        from ._drawing import render, resolve_output, save
        from ._drawing.qubit import qubit_layout

        output = resolve_output(output, filename, ax)
        layout = qubit_layout(self, show_params, reverse_bits, idle_wires, plot_barriers)
        drawing = render(layout, output, fold, scale, ax, (self.name or 'circuit') + '.svg')
        if filename is not None:
            save(drawing, filename)
        return drawing

    def add(
        self,
        op: Operation,
        encode: bool = False,
        wires: int | list[int] | None = None,
        controls: int | list[int] | None = None,
    ) -> None:
        """A method that adds an operation to the quantum circuit.

        The operation can be a gate, a layer, or another quantum circuit. The method also updates the
        attributes of the quantum circuit. If ``wires`` is specified, the parameters of gates are shared.

        Args:
            op: The operation to add. It is an instance of ``Operation`` class or its subclasses, such as
                ``Gate``, ``Layer``, ``Channel``, or ``QubitCircuit``.
            encode: Whether the gate or layer is to encode data. Default: ``False``
            wires: The wires to apply the gate on. It can be an integer or a list of integers specifying
                the indices of the wires. Default: ``None`` (which means the gate has its own wires)
            controls: The control wires for the gate. It can be an integer or a list of integers specifying
                the indices of the control wires. Only valid when ``wires`` is not ``None``.
                Default: ``None`` (which means the gate has its own control wires)

        Raises:
            AssertionError: If the input arguments are invalid or incompatible with the quantum circuit.
        """
        assert isinstance(op, Operation)
        if wires is not None:
            assert isinstance(op, Gate)
            if controls is None:
                controls = []
            wires = self._convert_indices(wires)
            controls = self._convert_indices(controls)
            for wire in wires:
                assert wire not in controls, 'Use repeated wires'
            assert len(wires) == len(op.wires), 'Invalid input'
            op = copy(op)
            op.wires = wires
            op.controls = controls
        if isinstance(op, QubitCircuit):
            assert self.nqubit == op.nqubit
            shift = len(self.operators)
            self.operators += op.operators
            self.encoders += op.encoders
            self.observables = op.observables
            self.npara += op.npara
            self.ndata += op.ndata
            self.depth += op.depth
            for idx, wire in op._cut_lst:
                self._cut_lst.append((idx + shift, wire))
            self.wires_measure = op.wires_measure
            self.wires_condition += op.wires_condition
            self.wires_condition = list(set(self.wires_condition))
        else:
            op.tsr_mode = True
            if isinstance(op, Gate):
                if isinstance(op, WireCut):
                    self._cut_lst.append((len(self.operators), op.wires[0]))
                self.operators.append(op)
                for i in op.wires + op.controls:
                    self.depth[i] += 1
                if op.condition:
                    self.wires_condition += op.controls
                    self.wires_condition = list(set(self.wires_condition))
            elif isinstance(op, Layer):
                self.operators.extend(op.gates)
                for wire in op.wires:
                    for i in wire:
                        self.depth[i] += 1
            elif isinstance(op, Channel):
                self.operators.append(op)
            #     for i in op.wires:
            #         self.depth[i] += 1
            if encode:
                assert not op.requires_grad, 'Please set requires_grad of the operation to be False'
                self.encoders.append(op)
                self.ndata += op.npara
            else:
                self.npara += op.npara

    def u3(
        self,
        wires: int,
        inputs: Any = None,
        controls: int | list[int] | None = None,
        condition: bool = False,
        encode: bool = False,
    ) -> None:
        """Add a U3 gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        u3 = U3Gate(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=wires,
            controls=controls,
            condition=condition,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(u3, encode=encode)

    def cu(self, control: int, target: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a controlled U3 gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        cu = U3Gate(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=[target],
            controls=[control],
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(cu, encode=encode)

    def p(
        self,
        wires: int,
        inputs: Any = None,
        controls: int | list[int] | None = None,
        condition: bool = False,
        encode: bool = False,
    ) -> None:
        """Add a phase shift gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        p = PhaseShift(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=wires,
            controls=controls,
            condition=condition,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(p, encode=encode)

    def cp(self, control: int, target: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a controlled phase shift gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        cp = PhaseShift(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=[target],
            controls=[control],
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(cp, encode=encode)

    def x(self, wires: int, controls: int | list[int] | None = None, condition: bool = False) -> None:
        """Add a Pauli-X gate."""
        x = PauliX(nqubit=self.nqubit, wires=wires, controls=controls, condition=condition, den_mat=self.den_mat)
        self.add(x)

    def y(self, wires: int, controls: int | list[int] | None = None, condition: bool = False) -> None:
        """Add a Pauli-Y gate."""
        y = PauliY(nqubit=self.nqubit, wires=wires, controls=controls, condition=condition, den_mat=self.den_mat)
        self.add(y)

    def z(self, wires: int, controls: int | list[int] | None = None, condition: bool = False) -> None:
        """Add a Pauli-Z gate."""
        z = PauliZ(nqubit=self.nqubit, wires=wires, controls=controls, condition=condition, den_mat=self.den_mat)
        self.add(z)

    def h(self, wires: int, controls: int | list[int] | None = None, condition: bool = False) -> None:
        """Add a Hadamard gate."""
        h = Hadamard(nqubit=self.nqubit, wires=wires, controls=controls, condition=condition, den_mat=self.den_mat)
        self.add(h)

    def s(self, wires: int, controls: int | list[int] | None = None, condition: bool = False) -> None:
        """Add an S gate."""
        s = SGate(nqubit=self.nqubit, wires=wires, controls=controls, condition=condition, den_mat=self.den_mat)
        self.add(s)

    def sdg(self, wires: int, controls: int | list[int] | None = None, condition: bool = False) -> None:
        """Add an S dagger gate."""
        sdg = SDaggerGate(nqubit=self.nqubit, wires=wires, controls=controls, condition=condition, den_mat=self.den_mat)
        self.add(sdg)

    def t(self, wires: int, controls: int | list[int] | None = None, condition: bool = False) -> None:
        """Add a T gate."""
        t = TGate(nqubit=self.nqubit, wires=wires, controls=controls, condition=condition, den_mat=self.den_mat)
        self.add(t)

    def tdg(self, wires: int, controls: int | list[int] | None = None, condition: bool = False) -> None:
        """Add a T dagger gate."""
        tdg = TDaggerGate(nqubit=self.nqubit, wires=wires, controls=controls, condition=condition, den_mat=self.den_mat)
        self.add(tdg)

    def ch(self, control: int, target: int) -> None:
        """Add a controlled Hadamard gate."""
        ch = Hadamard(nqubit=self.nqubit, wires=[target], controls=[control], den_mat=self.den_mat)
        self.add(ch)

    def cs(self, control: int, target: int) -> None:
        """Add a controlled S gate."""
        cs = SGate(nqubit=self.nqubit, wires=[target], controls=[control], den_mat=self.den_mat)
        self.add(cs)

    def csdg(self, control: int, target: int) -> None:
        """Add a controlled S dagger gate."""
        csdg = SDaggerGate(nqubit=self.nqubit, wires=[target], controls=[control], den_mat=self.den_mat)
        self.add(csdg)

    def ct(self, control: int, target: int) -> None:
        """Add a controlled T gate."""
        ct = TGate(nqubit=self.nqubit, wires=[target], controls=[control], den_mat=self.den_mat)
        self.add(ct)

    def ctdg(self, control: int, target: int) -> None:
        """Add a controlled T dagger gate."""
        ctdg = TDaggerGate(nqubit=self.nqubit, wires=[target], controls=[control], den_mat=self.den_mat)
        self.add(ctdg)

    def rx(
        self,
        wires: int,
        inputs: Any = None,
        controls: int | list[int] | None = None,
        condition: bool = False,
        encode: bool = False,
    ) -> None:
        """Add an Rx gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        rx = Rx(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=wires,
            controls=controls,
            condition=condition,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(rx, encode=encode)

    def ry(
        self,
        wires: int,
        inputs: Any = None,
        controls: int | list[int] | None = None,
        condition: bool = False,
        encode: bool = False,
    ) -> None:
        """Add an Ry gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        ry = Ry(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=wires,
            controls=controls,
            condition=condition,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(ry, encode=encode)

    def rz(
        self,
        wires: int,
        inputs: Any = None,
        controls: int | list[int] | None = None,
        condition: bool = False,
        encode: bool = False,
    ) -> None:
        """Add an Rz gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        rz = Rz(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=wires,
            controls=controls,
            condition=condition,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(rz, encode=encode)

    def crx(self, control: int, target: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a controlled Rx gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        crx = Rx(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=[target],
            controls=[control],
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(crx, encode=encode)

    def cry(self, control: int, target: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a controlled Ry gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        cry = Ry(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=[target],
            controls=[control],
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(cry, encode=encode)

    def crz(self, control: int, target: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a controlled Rz gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        crz = Rz(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=[target],
            controls=[control],
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(crz, encode=encode)

    def j(
        self,
        wires: int,
        inputs: Any = None,
        plane: str = 'xy',
        controls: int | list[int] | None = None,
        condition: bool = False,
        encode: bool = False,
    ) -> None:
        """Add a projection matrix J."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        j = ProjectionJ(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=wires,
            plane=plane,
            controls=controls,
            condition=condition,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(j, encode=encode)

    def cnot(self, control: int, target: int) -> None:
        """Add a CNOT gate."""
        cnot = CNOT(nqubit=self.nqubit, wires=[control, target], den_mat=self.den_mat)
        self.add(cnot)

    def cx(self, control: int, target: int) -> None:
        """Add a CNOT gate."""
        cx = PauliX(nqubit=self.nqubit, wires=[target], controls=[control], den_mat=self.den_mat)
        self.add(cx)

    def cy(self, control: int, target: int) -> None:
        """Add a controlled Y gate."""
        cy = PauliY(nqubit=self.nqubit, wires=[target], controls=[control], den_mat=self.den_mat)
        self.add(cy)

    def cz(self, control: int, target: int) -> None:
        """Add a controlled Z gate."""
        cz = PauliZ(nqubit=self.nqubit, wires=[target], controls=[control], den_mat=self.den_mat)
        self.add(cz)

    def swap(self, wires: list[int], controls: int | list[int] | None = None, condition: bool = False) -> None:
        """Add a SWAP gate."""
        swap = Swap(nqubit=self.nqubit, wires=wires, controls=controls, condition=condition, den_mat=self.den_mat)
        self.add(swap)

    def iswap(self, wires: list[int], controls: int | list[int] | None = None, condition: bool = False) -> None:
        """Add an imaginary SWAP gate."""
        iswap = ImaginarySwap(
            nqubit=self.nqubit, wires=wires, controls=controls, condition=condition, den_mat=self.den_mat
        )
        self.add(iswap)

    def rxx(
        self,
        wires: list[int],
        inputs: Any = None,
        controls: int | list[int] | None = None,
        condition: bool = False,
        encode: bool = False,
    ) -> None:
        """Add an Rxx gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        rxx = Rxx(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=wires,
            controls=controls,
            condition=condition,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(rxx, encode=encode)

    def ryy(
        self,
        wires: list[int],
        inputs: Any = None,
        controls: int | list[int] | None = None,
        condition: bool = False,
        encode: bool = False,
    ) -> None:
        """Add an Ryy gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        ryy = Ryy(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=wires,
            controls=controls,
            condition=condition,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(ryy, encode=encode)

    def rzz(
        self,
        wires: list[int],
        inputs: Any = None,
        controls: int | list[int] | None = None,
        condition: bool = False,
        encode: bool = False,
    ) -> None:
        """Add an Rzz gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        rzz = Rzz(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=wires,
            controls=controls,
            condition=condition,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(rzz, encode=encode)

    def rxy(
        self,
        wires: list[int],
        inputs: Any = None,
        controls: int | list[int] | None = None,
        condition: bool = False,
        encode: bool = False,
    ) -> None:
        """Add an Rxy gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        rxy = Rxy(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=wires,
            controls=controls,
            condition=condition,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(rxy, encode=encode)

    def rbs(
        self,
        wires: list[int],
        inputs: Any = None,
        controls: int | list[int] | None = None,
        condition: bool = False,
        encode: bool = False,
    ) -> None:
        """Add a Reconfigurable Beam Splitter gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        rbs = ReconfigurableBeamSplitter(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=wires,
            controls=controls,
            condition=condition,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(rbs, encode=encode)

    def crxx(self, control: int, target1: int, target2: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a controlled Rxx gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        crxx = Rxx(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=[target1, target2],
            controls=[control],
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(crxx, encode=encode)

    def cryy(self, control: int, target1: int, target2: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a controlled Ryy gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        cryy = Ryy(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=[target1, target2],
            controls=[control],
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(cryy, encode=encode)

    def crzz(self, control: int, target1: int, target2: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a controlled Rzz gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        crzz = Rzz(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=[target1, target2],
            controls=[control],
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(crzz, encode=encode)

    def crxy(self, control: int, target1: int, target2: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a controlled Rxy gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        crxy = Rxy(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=[target1, target2],
            controls=[control],
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(crxy, encode=encode)

    def toffoli(self, control1: int, control2: int, target: int) -> None:
        """Add a Toffoli gate."""
        toffoli = Toffoli(nqubit=self.nqubit, wires=[control1, control2, target], den_mat=self.den_mat)
        self.add(toffoli)

    def ccx(self, control1: int, control2: int, target: int) -> None:
        """Add a Toffoli gate."""
        ccx = PauliX(nqubit=self.nqubit, wires=[target], controls=[control1, control2], den_mat=self.den_mat)
        self.add(ccx)

    def fredkin(self, control: int, target1: int, target2: int) -> None:
        """Add a Fredkin gate."""
        fredkin = Fredkin(nqubit=self.nqubit, wires=[control, target1, target2], den_mat=self.den_mat)
        self.add(fredkin)

    def cswap(self, control: int, target1: int, target2: int) -> None:
        """Add a Fredkin gate."""
        cswap = Swap(nqubit=self.nqubit, wires=[target1, target2], controls=[control], den_mat=self.den_mat)
        self.add(cswap)

    def any(
        self,
        unitary: Any,
        wires: int | list[int] | None = None,
        minmax: list[int] | None = None,
        controls: int | list[int] | None = None,
        name: str = 'uany',
    ) -> None:
        """Add an arbitrary unitary gate."""
        uany = UAnyGate(
            unitary=unitary,
            nqubit=self.nqubit,
            wires=wires,
            minmax=minmax,
            controls=controls,
            name=name,
            den_mat=self.den_mat,
        )
        self.add(uany)

    def latent(
        self,
        wires: int | list[int] | None = None,
        minmax: list[int] | None = None,
        inputs: Any = None,
        controls: int | list[int] | None = None,
        encode: bool = False,
        name: str = 'latent',
    ) -> None:
        """Add a latent gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        latent = LatentGate(
            inputs=inputs,
            nqubit=self.nqubit,
            wires=wires,
            minmax=minmax,
            controls=controls,
            name=name,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(latent, encode=encode)

    def hamiltonian(
        self,
        hamiltonian: Any,
        t: Any = None,
        wires: int | list[int] | None = None,
        minmax: list[int] | None = None,
        controls: int | list[int] | None = None,
        encode: bool = False,
        name: str = 'hamiltonian',
    ) -> None:
        """Add a Hamiltonian gate."""
        requires_grad = not encode
        if t is not None:
            requires_grad = False
        ham = HamiltonianGate(
            hamiltonian=hamiltonian,
            t=t,
            nqubit=self.nqubit,
            wires=wires,
            minmax=minmax,
            controls=controls,
            name=name,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(ham, encode=encode)

    def xlayer(self, wires: int | list[int] | None = None) -> None:
        """Add a layer of Pauli-X gates."""
        xl = XLayer(nqubit=self.nqubit, wires=wires, den_mat=self.den_mat)
        self.add(xl)

    def ylayer(self, wires: int | list[int] | None = None) -> None:
        """Add a layer of Pauli-Y gates."""
        yl = YLayer(nqubit=self.nqubit, wires=wires, den_mat=self.den_mat)
        self.add(yl)

    def zlayer(self, wires: int | list[int] | None = None) -> None:
        """Add a layer of Pauli-Z gates."""
        zl = ZLayer(nqubit=self.nqubit, wires=wires, den_mat=self.den_mat)
        self.add(zl)

    def hlayer(self, wires: int | list[int] | None = None) -> None:
        """Add a layer of Hadamard gates."""
        hl = HLayer(nqubit=self.nqubit, wires=wires, den_mat=self.den_mat)
        self.add(hl)

    def rxlayer(self, wires: int | list[int] | None = None, inputs: Any = None, encode: bool = False) -> None:
        """Add a layer of Rx gates."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        rxl = RxLayer(nqubit=self.nqubit, wires=wires, inputs=inputs, den_mat=self.den_mat, requires_grad=requires_grad)
        self.add(rxl, encode=encode)

    def rylayer(self, wires: int | list[int] | None = None, inputs: Any = None, encode: bool = False) -> None:
        """Add a layer of Ry gates."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        ryl = RyLayer(nqubit=self.nqubit, wires=wires, inputs=inputs, den_mat=self.den_mat, requires_grad=requires_grad)
        self.add(ryl, encode=encode)

    def rzlayer(self, wires: int | list[int] | None = None, inputs: Any = None, encode: bool = False) -> None:
        """Add a layer of Rz gates."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        rzl = RzLayer(nqubit=self.nqubit, wires=wires, inputs=inputs, den_mat=self.den_mat, requires_grad=requires_grad)
        self.add(rzl, encode=encode)

    def u3layer(self, wires: int | list[int] | None = None, inputs: Any = None, encode: bool = False) -> None:
        """Add a layer of U3 gates."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        u3l = U3Layer(nqubit=self.nqubit, wires=wires, inputs=inputs, den_mat=self.den_mat, requires_grad=requires_grad)
        self.add(u3l, encode=encode)

    def cxlayer(self, wires: list[list[int]] | None = None) -> None:
        """Add a layer of CNOT gates."""
        cxl = CnotLayer(nqubit=self.nqubit, wires=wires, den_mat=self.den_mat)
        self.add(cxl)

    def cnot_ring(self, minmax: list[int] | None = None, step: int = 1, reverse: bool = False) -> None:
        """Add a layer of CNOT gates in a cyclic way."""
        cxr = CnotRing(nqubit=self.nqubit, minmax=minmax, step=step, reverse=reverse, den_mat=self.den_mat)
        self.add(cxr)

    def bit_flip(self, wires: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a bit-flip channel."""
        assert self.den_mat
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        bf = BitFlip(inputs=inputs, nqubit=self.nqubit, wires=wires, requires_grad=requires_grad)
        self.add(bf, encode=encode)

    def phase_flip(self, wires: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a phase-flip channel."""
        assert self.den_mat
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        pf = PhaseFlip(inputs=inputs, nqubit=self.nqubit, wires=wires, requires_grad=requires_grad)
        self.add(pf, encode=encode)

    def depolarizing(self, wires: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a depolarizing channel."""
        assert self.den_mat
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        dp = Depolarizing(inputs=inputs, nqubit=self.nqubit, wires=wires, requires_grad=requires_grad)
        self.add(dp, encode=encode)

    def pauli(self, wires: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a Pauli channel."""
        assert self.den_mat
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        p = Pauli(inputs=inputs, nqubit=self.nqubit, wires=wires, requires_grad=requires_grad)
        self.add(p, encode=encode)

    def amp_damp(self, wires: int, inputs: Any = None, encode: bool = False) -> None:
        """Add an amplitude-damping channel."""
        assert self.den_mat
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        ad = AmplitudeDamping(inputs=inputs, nqubit=self.nqubit, wires=wires, requires_grad=requires_grad)
        self.add(ad, encode=encode)

    def phase_damp(self, wires: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a phase-damping channel."""
        assert self.den_mat
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        pd = PhaseDamping(inputs=inputs, nqubit=self.nqubit, wires=wires, requires_grad=requires_grad)
        self.add(pd, encode=encode)

    def gen_amp_damp(self, wires: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a generalized amplitude-damping channel."""
        assert self.den_mat
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        gad = GeneralizedAmplitudeDamping(inputs=inputs, nqubit=self.nqubit, wires=wires, requires_grad=requires_grad)
        self.add(gad, encode=encode)

    def reset(self, wires: int | list[int] | None = None, postselect: int | None = 0) -> None:
        """Add a reset operation."""
        assert not self.den_mat and not self.mps, 'Currently NOT supported'
        rs = Reset(nqubit=self.nqubit, wires=wires, postselect=postselect)
        self.add(rs)

    def barrier(self, wires: int | list[int] | None = None) -> None:
        """Add a barrier."""
        br = Barrier(nqubit=self.nqubit, wires=wires)
        self.add(br)

    def cut(self, wires: int | list[int]) -> None:
        """Add a wire-cut operation."""
        wc = WireCut(nqubit=self.nqubit, wires=wires)
        self.add(wc)

    def move(self, wire1: int, wire2: int, postselect: int | None = 0) -> None:
        """Add a move operation."""
        mv = Move(nqubit=self.nqubit, wires=[wire1, wire2], postselect=postselect)
        self.add(mv)


class DistributedQubitCircuit(QubitCircuit):
    """Quantum circuit for a distributed state vector.

    Args:
        nqubit: The number of qubits in the circuit.
        name: The name of the circuit. Default: ``None``
        reupload: Whether to use data re-uploading. Default: ``False``
        shots: The number of shots for the measurement. Default: 1024
    """

    def __init__(self, nqubit: int, name: str | None = None, reupload: bool = False, shots: int = 1024) -> None:
        super().__init__(
            nqubit=nqubit,
            init_state='zeros',
            name=name,
            den_mat=False,
            reupload=reupload,
            mps=False,
            chi=None,
            shots=shots,
        )

    def set_init_state(self, init_state: str | DistributedQubitState = 'zeros') -> None:
        """Set the initial state of the circuit."""
        if init_state == 'zeros':
            self.init_state = DistributedQubitState(self.nqubit)
        elif isinstance(init_state, DistributedQubitState):
            self.init_state = init_state

    @torch.no_grad()
    def forward(
        self, data: torch.Tensor | None = None, state: DistributedQubitState | None = None
    ) -> DistributedQubitState:
        """Perform a forward pass of the quantum circuit and return the final state.

        This method applies the ``operators`` of the quantum circuit to the initial state or the given state
        and returns the resulting state. If ``data`` is given, it is used as the input for the ``encoders``.
        The ``data`` must be a 1D tensor.

        Args:
            data: The input data for the ``encoders``. Default: ``None``
            state: The initial state for the quantum circuit. Default: ``None``
        """
        if state is None:
            self.init_state.reset()
        else:
            self.init_state = state
        with torch.enable_grad():
            self.encode(data)
        self.state = self.operators(self.init_state)
        return self.state

    def measure(
        self,
        shots: int | None = None,
        with_prob: bool = False,
        wires: int | list[int] | None = None,
        block_size: int = 2**24,
    ) -> dict | None:
        """Measure the final state.

        On multiple ranks, sampling leaves the state and communication buffer
        unchanged. Rank zero returns the counts and any requested probabilities.
        Other ranks return an empty dictionary.

        Args:
            shots: The number of shots for the measurement. Default: ``None`` (which means ``self.shots``)
            with_prob: Whether to show the true probability of the measurement. Default: ``False``
            wires: The wires to measure. Default: ``None`` (which means all wires)
            block_size: The block size for sampling. Default: 2**24
        """
        if shots is None:
            shots = self.shots
        else:
            self.shots = shots
        if wires is None:
            wires = list(range(self.nqubit))
        self.wires_measure = self._convert_indices(wires)
        if self.state is None:
            return
        else:
            return measure_dist(
                self.state, shots=shots, with_prob=with_prob, wires=self.wires_measure, block_size=block_size
            )

    def expectation(self, shots: int | None = None) -> torch.Tensor:
        """Get the expectation value according to the final state and ``observables``.

        Args:
            shots: The number of shots for the expectation value. Default: ``None``
                (which means the exact and differentiable expectation value)
        """
        assert len(self.observables) > 0, 'There is no observable'
        assert isinstance(self.state, DistributedQubitState), 'There is no final state'
        assert self.wires_condition == [], 'Expectation with conditional measurement is NOT supported'
        out = []
        if shots is None:
            parameters = []
            for op in self.operators:
                if isinstance(op, CombinedSingleGate):
                    gates = op.gates
                elif isinstance(op, Gate):
                    gates = [op]
                for gate in gates:
                    if gate.npara > 0:
                        tmp = []
                        if gate.requires_grad:
                            for p in gate.parameters():
                                tmp.append(p)
                        else:
                            for p in gate.buffers():
                                tmp.append(p)
                        parameters.append(torch.stack(tmp).squeeze(0))
            expectation = AdjointExpectation.apply
            for observable in self.observables:
                state = deepcopy(self.state)
                expval = expectation(state, self.operators, observable, *parameters)
                out.append(expval)
        else:
            self.shots = shots
            dtype = self.state.amps.real.dtype
            device = self.state.amps.device
            for observable in self.observables:
                cir_basis = DistributedQubitCircuit(self.nqubit)
                for wire, basis in zip(observable.wires, observable.basis, strict=True):
                    if basis == 'x':
                        cir_basis.h(wire)
                    elif basis == 'y':
                        cir_basis.sdg(wire)
                        cir_basis.h(wire)
                cir_basis.to(device, dtype)
                state = deepcopy(self.state)
                state = cir_basis(state=state)
                wires = sum(observable.wires, [])
                samples = measure_dist(state=state, shots=shots, wires=wires)
                if self.state.rank == 0:
                    expval = sample2expval(sample=samples).to(device, dtype).squeeze(0)
                else:
                    expval = torch.tensor([], dtype=dtype, device=device)
                out.append(expval)
        out = torch.stack(out, dim=-1)
        return out

    def cnot(self, control: int, target: int) -> None:
        """Add a CNOT gate."""
        super().cx(control, target)

    def toffoli(self, control1: int, control2: int, target: int) -> None:
        """Add a Toffoli gate."""
        super().ccx(control1, control2, target)
