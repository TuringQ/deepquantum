"""Compiled GPU statevector execution and adjoint differentiation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any
from weakref import ref

import torch

from ..circuit import QubitCircuit
from ..qmath import measure as measure_state
from ._distributed import DistributedGPUState, compile_distributed, compile_native
from .compiler import compile_circuit, compile_pauli_observables
from .loader import load_gpu_executor, resolve_backend


class CircuitExecutor:
    """Compile a pure-state qubit circuit for one or more GPUs.

    Compilation snapshots the gates, fixed values, initial state and Pauli observables.
    Trainable parameters stay bound to their original tensors. Recompile after changing
    a captured value or replacing a parameter. Use :meth:`expectation` for gradients.

    Args:
        circuit: A ``QubitCircuit`` with ``den_mat=False`` and ``mps=False``.
        backend: ``'cuquantum'`` on CUDA or ``'ixquantum'`` on CoreX. Default: ``'auto'`` (from PyTorch)
        device: Single CUDA-compatible device. Defaults to the current device.
        devices: Distinct CUDA device IDs in shard order. The count must be a power of two
            up to 32. Each device holds ``nqubit - log2(len(devices))`` local qubits (1 to 30).
            All targets whose basis values a gate can change must be local simultaneously.
            Use fewer GPUs if a gate exceeds this limit. Omit ``device`` when using ``devices``.
            The first device receives expectations and gathered states.
        dtype: Statevector precision, either ``torch.complex64`` or ``torch.complex128``.
            Defaults to the dtype of the circuit's initial state.
    """

    def __init__(
        self,
        circuit: QubitCircuit,
        *,
        backend: str = 'auto',
        device: str | torch.device | None = None,
        devices: Sequence[int] | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        if not isinstance(circuit, QubitCircuit):
            raise TypeError('CircuitExecutor expects a QubitCircuit')
        if devices is not None:
            if device is not None:
                raise ValueError('device and devices are mutually exclusive')
            devices = tuple(devices)
            if (
                not 1 <= len(devices) <= 32
                or len(devices) & (len(devices) - 1)
                or any(type(d) is not int or d < 0 for d in devices)
                or len(set(devices)) != len(devices)
            ):
                raise ValueError('devices requires a power of two unique nonnegative CUDA IDs (1..32)')
            device = torch.device('cuda', devices[0])
        self._distributed = devices is not None and len(devices) > 1
        global_bits = len(devices).bit_length() - 1 if devices else 0
        if not 1 <= circuit.nqubit - global_bits <= 30:
            raise ValueError('local nqubit must be in [1, 30]')
        selected = torch.device('cuda' if device is None else device)
        if selected.type != 'cuda':
            raise ValueError('CircuitExecutor requires a CUDA-compatible device')
        self.gpu_backend = resolve_backend(backend)
        if not torch.cuda.is_available():
            raise RuntimeError(f'CircuitExecutor requires an available GPU for {self.gpu_backend}')
        index = torch.cuda.current_device() if selected.index is None else selected.index
        self.gpu_devices = devices or (index,)
        for d in self.gpu_devices:
            if d >= torch.cuda.device_count():
                raise ValueError(f'CUDA device {d} is not visible')
        self.gpu_device = torch.device('cuda', index)
        self.nqubit = circuit.nqubit
        self.shots = circuit.shots
        plan = compile_circuit(circuit, dtype=dtype)
        self.dtype = plan.dtype
        self._real_dtype = torch.float64 if self.dtype == torch.complex128 else torch.float32
        self._parameter_sources = plan.parameter_sources
        self._observable_paulis = plan.observable_paulis
        self._observable_bits = plan.observable_bits
        self._encoding = plan.encoding
        with torch.inference_mode(False), torch.enable_grad():
            self._last_data = None if plan.encoding is None else plan.encoding.default_data.to(self.gpu_device)
        self._state_version: int | tuple | None = None
        self.state: torch.Tensor | DistributedGPUState | None = None
        self._forward_inputs: tuple[torch.Tensor, ...] = ()
        self._expectations: torch.Tensor | None = None
        module = load_gpu_executor(self.gpu_backend, double_precision=self.dtype == torch.complex128)
        if self._distributed:
            torch.cuda.init()
            self._executor, self._layout = compile_distributed(module, plan, self.gpu_devices)
        else:
            self._executor = module.GPUCircuitExecutor(self.nqubit, index)
            compile_native(self._executor, plan, self.gpu_device)

    def __call__(self, data: torch.Tensor | None = None) -> torch.Tensor | DistributedGPUState:
        """Evolve the initial state with the current trainable parameters.

        Args:
            data: One feature vector or a batch of rows. Circuits without encoders ignore it.
                Default: ``None`` (last encoded row, initially the values at compilation)

        Returns:
            On one GPU, a state of the selected dtype of shape :math:`(2^n,1)` for :math:`n` qubits, with a leading
            batch axis for batched encoder data. Clone a single state to keep it across another
            forward or backward pass, which can overwrite the borrowed buffer.
            On multiple GPUs, a ``DistributedGPUState``. Its ``gather()`` method returns
            the same logical shape on the first device.
        """
        if self._parameter_sources:
            weights = torch.cat([p.reshape(-1).to(self.gpu_device, self._real_dtype) for p in self._parameter_sources])
        else:
            weights = torch.empty(0, dtype=self._real_dtype, device=self.gpu_device)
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
                encoding.validate_data(data)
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
        if self._distributed:
            if batched:
                batch = inputs[0].shape[0]
                local = (1 << self.nqubit) // len(self.gpu_devices)
                shards = tuple(torch.empty((batch, local), dtype=self.dtype, device=d) for d in self.gpu_devices)
                for i in range(batch):
                    row = self._execute(inputs[0][i], [m[i] for m in inputs[1:]])
                    for dst, src in zip(shards, row, strict=True):
                        dst[i].copy_(src)
            else:
                shards = tuple(self._execute(inputs[0], inputs[1:]))
            self.state = DistributedGPUState(self._executor, shards, self._layout)
        elif batched:
            batch_size = inputs[0].shape[0]
            states = torch.empty((batch_size, 1 << self.nqubit, 1), dtype=self.dtype, device=self.gpu_device)
            for i in range(batch_size):
                states[i].copy_(self._execute(inputs[0][i], [m[i] for m in inputs[1:]]))
            self.state = states
        else:
            self.state = self._execute(inputs[0], inputs[1:])
        self._state_version = None if not self._distributed and self.state.is_inference() else self.state._version
        if encoding is not None and encoding.ndata and data is not None:
            self._last_data = (raw_samples[-1] if batched else raw_samples).clone()
        self._forward_inputs = inputs if torch.is_grad_enabled() else tuple(t.detach() for t in inputs)
        return self.state

    def _execute(self, angles: torch.Tensor, matrices: Sequence[torch.Tensor]) -> torch.Tensor | list[torch.Tensor]:
        if matrices:
            self._executor.set_runtime_matrices([m.detach() for m in matrices])
        state = self._executor.execute(angles.detach())
        return state if self._distributed else state.reshape(-1, 1)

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
        if self._distributed:
            shards = self.state.shards
            if self.state.ndim == 2:
                return self._executor.expectation(shards)
            return torch.stack([self._executor.expectation(row) for row in zip(*shards, strict=True)])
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

    def communication_stats(self) -> dict[str, int]:
        """Return cumulative multi-GPU layout exchange counts and estimated logical bytes sent."""
        if not self._distributed:
            raise RuntimeError('communication statistics require multiple devices')
        return self._executor.stats()

    def memory_report(self) -> dict[str, int]:
        """Report native buffers and the current batch output in bytes.

        Live buffer sizes are totals across devices. Per-device budgets cover one
        shard for forward and a second shard for the adjoint during backward.
        Snapshots, batch outputs, communication buffers and SDK workspace are extra.
        PyTorch can retain additional memory for caller-held states and autograd graphs.
        """
        report = self._executor.memory_report()
        batch_bytes = self.state.nbytes if self.state is not None and self.state.ndim == 3 else 0
        report['batch_state_bytes'] = batch_bytes
        report['state_bytes'] += batch_bytes
        one_state = self.dtype.itemsize * (1 << self.nqubit)
        shard = one_state // len(self.gpu_devices)
        return {
            'one_state_bytes': one_state,
            'forward_state_bytes_per_device': shard,
            'backward_state_bytes_per_device': 2 * shard,
            **report,
        }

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
        if self._distributed:
            self.shots = shots
            return self.state.measure(shots, wires, with_prob)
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

    def expectation_from_state(self, state: torch.Tensor | DistributedGPUState, observables: list[Any]) -> torch.Tensor:
        """Evaluate Pauli observables on a borrowed state without tracking gradients.

        Args:
            state: Contiguous tensor of the executor dtype on the first device, of shape
                :math:`(2^n,)` or :math:`(2^n,1)` with ``requires_grad=False``. A multi-GPU executor
                also accepts its own unbatched ``DistributedGPUState``.
            observables: Nonempty list of Pauli observables in output order.
        """
        if self._distributed and isinstance(state, DistributedGPUState):
            if state.ndim != 2 or state._executor is not self._executor:
                raise ValueError('expected one distributed state from this executor')
            paulis, bits = compile_pauli_observables(self.nqubit, list(observables))
            mapped = [[state.layout[b] for b in word] for word in bits]
            return self._executor.expectation_from_state(state.shards, paulis, mapped)
        if not isinstance(state, torch.Tensor):
            raise TypeError('state must be a torch.Tensor')
        if state.device.type != 'cuda':
            raise ValueError('state must be a CUDA tensor')
        if state.device != self.gpu_device:
            raise ValueError(f'state must be on the circuit device {self.gpu_device}')
        if state.dtype != self.dtype:
            raise TypeError(f'state must use {self.dtype}')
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
            if self._distributed:
                chunks = state.resolve_conj().reshape(-1).chunk(len(self.gpu_devices))
                shards = [
                    (t if self._executor.peer_access() or d == self.gpu_device.index else t.cpu()).to(d)
                    for t, d in zip(chunks, self.gpu_devices, strict=True)
                ]
                return self._executor.expectation_from_state(shards, paulis, bits)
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
        ctx.real_dtype = runner._real_dtype
        ctx.generation = runner._executor.generation()
        ctx.reversed = False
        ctx.batched = runner.state.ndim == 3
        ctx.distributed = runner._distributed
        ctx.shard_count = len(runner.gpu_devices)
        if ctx.batched:
            states = runner.state.shards if ctx.distributed else (runner.state,)
            ctx.save_for_backward(*states, *inputs)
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
        for tensor in tensors:
            tensor.record_stream(torch.cuda.current_stream(tensor.device))
        runner = ctx.runner()
        if runner is not None:
            runner._forget_forward()
        weights = grad_output.to(device=ctx.device, dtype=ctx.real_dtype).contiguous()
        if ctx.batched:
            count = ctx.shard_count
            angles, *matrices = tensors[count:]
            states = zip(*tensors[:count], strict=True) if ctx.distributed else tensors[0]
            gradients = []
            for i, state in enumerate(states):
                if matrices:
                    executor.set_runtime_matrices([m[i].detach() for m in matrices])
                executor.restore_forward(state if ctx.distributed else state.reshape(-1), angles[i].detach())
                gradients.append(
                    _GPUAdjointExpectation._vjp(executor, angles[i], weights[i], ctx.distributed or bool(matrices))
                )
            inputs_grad = tuple(torch.stack(column) for column in zip(*gradients, strict=True))
        else:
            angles, *matrices = tensors
            if ctx.reversed:
                # The first reverse pass used the original state in place.
                # Replay only for a subsequent backward on the retained graph.
                if matrices:
                    executor.set_runtime_matrices([m.detach() for m in matrices])
                executor.execute(angles.detach())
            inputs_grad = _GPUAdjointExpectation._vjp(executor, angles, weights, ctx.distributed or bool(matrices))
        ctx.generation = executor.generation()
        ctx.reversed = True
        return (None, *inputs_grad)

    @staticmethod
    def _vjp(executor: Any, angles: torch.Tensor, weights: torch.Tensor, with_matrix_outputs: bool) -> tuple:
        if with_matrix_outputs:
            scalars, matrices = executor.adjoint_vjp_with_matrices(angles.detach(), weights, executor.generation())
            return scalars, *matrices
        return (executor.adjoint_vjp_prepared(angles.detach(), weights, executor.generation()),)
