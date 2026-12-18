"""Compiled single-GPU statevector execution and adjoint differentiation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any
from weakref import ref

import torch

from ..circuit import QubitCircuit
from ..qmath import measure as measure_state
from .compiler import compile_circuit, compile_pauli_observables
from .loader import load_gpu_executor, resolve_backend


class CircuitExecutor:
    """Compile a pure-state qubit circuit for one GPU.

    Compilation snapshots the gates, fixed values, initial state and Pauli observables.
    Trainable parameters stay bound to their original tensors. Recompile after changing
    a captured value or replacing a parameter. Use :meth:`expectation` for gradients.

    Args:
        circuit: A ``QubitCircuit`` with 1 to 30 qubits, ``den_mat=False`` and ``mps=False``.
        backend: ``'cuquantum'`` on CUDA or ``'ixquantum'`` on CoreX. Default: ``'auto'`` (from PyTorch)
        device: CUDA-compatible device. Default: ``None`` (current device)
    """

    def __init__(
        self, circuit: QubitCircuit, *, backend: str = 'auto', device: str | torch.device | None = None
    ) -> None:
        if not isinstance(circuit, QubitCircuit):
            raise TypeError('CircuitExecutor expects a QubitCircuit')
        if not 1 <= circuit.nqubit <= 30:
            raise ValueError('nqubit must be in [1, 30]')
        selected = torch.device('cuda' if device is None else device)
        if selected.type != 'cuda':
            raise ValueError('CircuitExecutor requires a CUDA-compatible device')
        self.gpu_backend = resolve_backend(backend)
        if not torch.cuda.is_available():
            raise RuntimeError(f'CircuitExecutor requires an available GPU for {self.gpu_backend}')
        index = torch.cuda.current_device() if selected.index is None else selected.index
        if index >= torch.cuda.device_count():
            raise ValueError(f'CUDA device {index} is not visible')
        self.gpu_device = torch.device('cuda', index)
        self.nqubit = circuit.nqubit
        self.shots = circuit.shots
        plan = compile_circuit(circuit)
        self._parameter_sources = plan.parameter_sources
        self._observable_paulis = plan.observable_paulis
        self._observable_bits = plan.observable_bits
        self._encoding = plan.encoding
        with torch.inference_mode(False), torch.enable_grad():
            self._last_data = None if plan.encoding is None else plan.encoding.default_data.to(self.gpu_device)
        self._state_version: int | None = None
        self.state: torch.Tensor | None = None
        self._forward_inputs: tuple[torch.Tensor, ...] = ()
        self._expectations: torch.Tensor | None = None
        module = load_gpu_executor(self.gpu_backend)
        self._executor = module.GPUCircuitExecutor(self.nqubit, index)
        self._executor.compile(
            plan.opcodes.tolist(),
            plan.targets,
            plan.controls,
            [None if m is None else m.to(self.gpu_device) for m in plan.matrices],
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
            None if plan.initial_state is None else plan.initial_state.to(self.gpu_device),
        )

    def __call__(self, data: torch.Tensor | None = None) -> torch.Tensor:
        """Evolve the initial state with the current trainable parameters.

        Args:
            data: One feature vector or a batch of rows. Circuits without encoders ignore it.
                Default: ``None`` (last encoded row, initially the values at compilation)

        Returns:
            A ``complex64`` state of shape :math:`(2^n,1)` for :math:`n` qubits, with a leading
            batch axis for batched encoder data. Clone a single state to keep it across another
            forward or backward pass, which can overwrite the borrowed buffer.
        """
        if self._parameter_sources:
            weights = torch.cat([p.reshape(-1).to(self.gpu_device, torch.float32) for p in self._parameter_sources])
        else:
            weights = torch.empty(0, dtype=torch.float32, device=self.gpu_device)
        encoding = self._encoding
        if encoding is None:
            # QubitCircuit ignores data on a circuit without encoders.
            inputs = (weights,)
            batched = False
        else:
            if data is None and encoding.ndata:
                # Binding reads the cached CUDA sample before the next native execution.
                self._executor.wait_for_state()
                self._last_data.record_stream(torch.cuda.current_stream(self.gpu_device))
            samples = self._last_data
            if data is not None and encoding.ndata:
                encoding.validate_data()
                if not isinstance(data, torch.Tensor) or data.ndim not in (1, 2):
                    raise ValueError('data must be a 1D sample or a 2D batch of samples')
                if data.numel() == 0:
                    raise ValueError('encoder data cannot be empty')
                if data.shape[-1] < encoding.ndata and not encoding.reupload:
                    raise ValueError(f'the circuit needs at least {encoding.ndata} input values per sample')
                samples = data.to(self.gpu_device)
                samples = samples[..., : encoding.ndata]
            # Cache the sample before reupload so each forward builds its own gradient graph.
            raw_samples = samples
            if samples.shape[-1] < encoding.ndata:
                indices = torch.arange(encoding.ndata, device=self.gpu_device) % samples.shape[-1]
                samples = samples.index_select(-1, indices)
            batched = samples.ndim == 2
            if batched:
                rows = [encoding.bind(row, weights) for row in samples]
                scalar_rows, matrix_rows = zip(*rows, strict=True)
                inputs = (torch.stack(scalar_rows), *(torch.stack(m) for m in zip(*matrix_rows, strict=True)))
            else:
                angles, matrices = encoding.bind(samples, weights)
                inputs = (angles, *matrices)

        self._forget_forward()
        if batched:
            batch_size = inputs[0].shape[0]
            states = torch.empty((batch_size, 1 << self.nqubit, 1), dtype=torch.complex64, device=self.gpu_device)
            for i in range(batch_size):
                states[i].copy_(self._execute(inputs[0][i], [m[i] for m in inputs[1:]]))
            self.state = states
        else:
            self.state = self._execute(inputs[0], inputs[1:])
        self._state_version = None if self.state.is_inference() else self.state._version
        if encoding is not None and encoding.ndata and data is not None:
            self._last_data = (raw_samples[-1] if batched else raw_samples).clone()
        self._forward_inputs = inputs if torch.is_grad_enabled() else tuple(t.detach() for t in inputs)
        return self.state

    def _execute(self, angles: torch.Tensor, matrices: Sequence[torch.Tensor]) -> torch.Tensor:
        if matrices:
            self._executor.set_runtime_matrices([m.detach() for m in matrices])
        return self._executor.execute(angles.detach()).reshape(-1, 1)

    def expectation(self) -> torch.Tensor:
        """Return the compiled Pauli expectations for the latest forward pass.

        The result has one value per observable, with a leading batch axis for batched input.
        Finish first-order backpropagation before the next forward pass. Backward clears the
        prepared state.
        """
        if not self._forward_inputs:
            raise RuntimeError('expectation requires a completed forward pass')
        if not self._observable_paulis:
            raise ValueError('There is no compiled observable')
        if self._state_version is not None and self.state._version != self._state_version:
            raise RuntimeError('prepared state was modified in place; execute forward again')
        if torch.is_grad_enabled() and any(t.requires_grad for t in self._forward_inputs):
            if self._expectations is None:
                self._expectations = _GPUAdjointExpectation.apply(self, *self._forward_inputs)
            else:
                # The batch readout can still be pending on the producing stream.
                self._executor.wait_for_state()
                self._expectations.record_stream(torch.cuda.current_stream(self.gpu_device))
            return self._expectations.clone()
        return self._read_expectations()

    def _read_expectations(self) -> torch.Tensor:
        if self.state.ndim == 2:
            return self._executor.expectation()
        return torch.stack(
            [
                self._executor.expectation_from_state(row.reshape(-1), self._observable_paulis, self._observable_bits)
                for row in self.state
            ]
        )

    def _forget_forward(self) -> None:
        self.state = None
        self._state_version = None
        self._forward_inputs = ()
        self._expectations = None

    def close(self) -> None:
        """Release GPU resources and references to bound parameters."""
        self._forget_forward()
        self._parameter_sources = ()
        self._last_data = None
        self._encoding = None
        self._executor.close()

    def memory_report(self) -> dict[str, int]:
        """Report native buffers and the current batch output in bytes.

        PyTorch can retain additional memory for caller-held states and autograd graphs.
        """
        report = self._executor.memory_report()
        batch_bytes = self.state.nbytes if self.state is not None and self.state.ndim == 3 else 0
        report['batch_state_bytes'] = batch_bytes
        report['state_bytes'] += batch_bytes
        return {'one_state_bytes': 8 * (1 << self.nqubit), **report}

    def measure(
        self, shots: int | None = None, with_prob: bool = False, wires: int | list[int] | None = None
    ) -> dict | list[dict] | None:
        """Sample the latest state in ascending wire order.

        Args:
            shots: Positive sample count, reused on subsequent calls. Default: ``None`` (current count)
            with_prob: Include each observed bit string's probability. Default: ``False``
            wires: Distinct wires to measure. Default: ``None`` (all wires)

        Returns:
            A dictionary of counts or ``(count, probability)`` pairs, a list for multiple states,
            or ``None`` if no state is available.
        """
        if self.state is None:
            return None
        shots = self.shots if shots is None else int(shots)
        if shots <= 0:
            raise ValueError('shots must be positive')
        if wires is None:
            wires = list(range(self.nqubit))
        elif isinstance(wires, int):
            wires = [wires]
        if (
            not wires
            or len(set(wires)) != len(wires)
            or any(not isinstance(w, int) or not 0 <= w < self.nqubit for w in wires)
        ):
            raise ValueError('wires must be non-empty, unique circuit wires')
        if self.state.ndim == 3 or with_prob:
            self._executor.wait_for_state()
            result = measure_state(self.state, shots=shots, with_prob=with_prob, wires=wires)
            self.shots = shots
            return result
        bit_ordering = [self.nqubit - wire - 1 for wire in sorted(wires, reverse=True)]
        randnums = torch.rand(shots, dtype=torch.float64, device='cpu')
        sampled = self._executor.sample(shots, bit_ordering, randnums)
        self.shots = shots
        return {format(value, f'0{len(wires)}b'): count for value, count in Counter(sampled.tolist()).items()}

    def expectation_from_state(self, state: torch.Tensor, observables: list[Any]) -> torch.Tensor:
        """Evaluate Pauli observables on a borrowed state without tracking gradients.

        Args:
            state: Contiguous ``complex64`` tensor on the executor's device, of shape
                :math:`(2^n,)` or :math:`(2^n,1)` with ``requires_grad=False``.
            observables: Nonempty list of Pauli observables in output order.
        """
        if not isinstance(state, torch.Tensor):
            raise TypeError('state must be a torch.Tensor')
        if state.device.type != 'cuda':
            raise ValueError('state must be a CUDA tensor')
        if state.device != self.gpu_device:
            raise ValueError(f'state must be on the circuit device {self.gpu_device}')
        if state.dtype != torch.complex64:
            raise TypeError('state must use torch.complex64')
        if state.requires_grad:
            raise ValueError('expectation_from_state is non-differentiable; state.requires_grad must be False')
        dimension = 1 << self.nqubit
        if tuple(state.shape) not in {(dimension,), (dimension, 1)}:
            raise ValueError(f'state must have shape ({dimension},) or ({dimension}, 1)')
        if not state.is_contiguous():
            raise ValueError('state must be contiguous')
        try:
            observable_list = list(observables)
        except TypeError as exc:
            raise TypeError('observables must be an iterable of DeepQuantum Pauli observables') from exc
        paulis, bits = compile_pauli_observables(self.nqubit, observable_list)
        with torch.no_grad():
            return self._executor.expectation_from_state(
                state.reshape(-1), [list(value) for value in paulis], [list(value) for value in bits]
            )


class _GPUAdjointExpectation(torch.autograd.Function):
    """Attach the native adjoint of an existing forward state to its PyTorch inputs."""

    @staticmethod
    def forward(ctx: Any, runner: CircuitExecutor, *inputs: torch.Tensor) -> torch.Tensor:
        ctx.runner = ref(runner)
        ctx.executor = runner._executor
        ctx.device = runner.gpu_device
        ctx.generation = runner._executor.generation()
        ctx.reversed = False
        ctx.batched = runner.state.ndim == 3
        if ctx.batched:
            ctx.save_for_backward(runner.state, *inputs)
        else:
            ctx.save_for_backward(*inputs)
        return runner._read_expectations()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        executor = ctx.executor
        if executor.generation() != ctx.generation:
            raise RuntimeError('prepared adjoint state is stale; execute forward again')
        tensors = ctx.saved_tensors
        stream = torch.cuda.current_stream(ctx.device)
        for tensor in tensors:
            tensor.record_stream(stream)
        runner = ctx.runner()
        if runner is not None:
            runner._forget_forward()
        weights = grad_output.to(device=ctx.device, dtype=torch.float32).contiguous()
        if ctx.batched:
            states, angles, *matrices = tensors
            gradients = []
            for i, state in enumerate(states):
                if matrices:
                    executor.set_runtime_matrices([m[i].detach() for m in matrices])
                executor.restore_forward(state.reshape(-1), angles[i].detach())
                gradients.append(_GPUAdjointExpectation._vjp(executor, angles[i], weights[i], bool(matrices)))
            inputs_grad = tuple(torch.stack(column) for column in zip(*gradients, strict=True))
        else:
            angles, *matrices = tensors
            if ctx.reversed:
                # The first reverse pass used the original state in place.
                # Replay only for a subsequent backward on the retained graph.
                if matrices:
                    executor.set_runtime_matrices([m.detach() for m in matrices])
                executor.execute(angles.detach())
            inputs_grad = _GPUAdjointExpectation._vjp(executor, angles, weights, bool(matrices))
        ctx.generation = executor.generation()
        ctx.reversed = True
        return (None, *inputs_grad)

    @staticmethod
    def _vjp(executor: Any, angles: torch.Tensor, weights: torch.Tensor, has_matrices: bool) -> tuple:
        if has_matrices:
            scalars, matrices = executor.adjoint_vjp_with_matrices(angles.detach(), weights, executor.generation())
            return scalars, *matrices
        return (executor.adjoint_vjp_prepared(angles.detach(), weights, executor.generation()),)
