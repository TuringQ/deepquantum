# GPU simulation

`dq.custatevec.CircuitExecutor` maps a `QubitCircuit` to a reusable sequence of cuStateVec operations.
It uses cuQuantum on NVIDIA GPUs and ixquantum on Iluvatar GPUs.
The executor supports statevector simulation, measurement sampling, and adjoint gradients for Pauli expectation values.

## Installation

Run the commands from a DeepQuantum source checkout.
Choose the section for your GPU, then run the GHZ example below in that Conda environment.
Both examples use Python 3.10.
For CoreX, match the Python version to the PyTorch wheel from Iluvatar (`cp310` for Python 3.10 or `cp311` for Python 3.11).

### NVIDIA cuQuantum

This example requires a compatible NVIDIA driver, the [CUDA 12.6 Toolkit](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-installation-guide-linux/index.html) with `nvcc`, and a C++17 compiler.

```bash
conda create -n dq-cuquantum python=3.10 pip -y
conda activate dq-cuquantum
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e '.[cuquantum]' 'custatevec-cu12==1.14.0'
export CUDA_HOME=/usr/local/cuda-12.6  # Adjust to your CUDA Toolkit path.
```

### Iluvatar ixquantum

Install the GPU driver and CoreX toolkit from Iluvatar (天数智芯).
Obtain the CoreX PyTorch wheel and the ixquantum SDK files from Iluvatar as well.

- `custatevec.h` is the C API header used to compile the DeepQuantum GPU extension.
- `libcustatevec.so.1.8.0` is the ixquantum shared library that DeepQuantum links to and calls at runtime.

Please contact Iluvatar for the ixquantum SDK files using the contact details at the bottom of its [developer downloads page](https://developer.iluvatar.com/downloads).
Single-GPU execution has been tested on Linux x86_64 with a BI-V150 GPU, CoreX 5.0.0, CoreX PyTorch 2.10.0, and ixquantum 1.8.0.
Multi-GPU execution uses the same executor code and has yet to be tested on Iluvatar hardware.
A C++17 compiler and Python development headers are also required.

Set `IXQUANTUM_ROOT` to the directory containing the ixquantum SDK files.
Replace `/path/to/corex-torch.whl` with the path to the CoreX PyTorch wheel.
The commands assume CoreX is installed at `/usr/local/corex`.

```bash
conda create -n dq-ixquantum python=3.10 pip -y
conda activate dq-ixquantum
export PATH="/usr/local/corex/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:/usr/local/corex/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export IXQUANTUM_ROOT=/path/to/ixquantum
python -m pip install /path/to/corex-torch.whl
python -m pip install -e '.[ixquantum]'
python -c "import torch; assert getattr(torch, 'corex', False) and torch.cuda.is_available()"
```

The extension compiles on first use and is cached for subsequent runs.

## Build and run a circuit

Choose the backend and device when creating the executor.
The examples use `backend='cuquantum'` for NVIDIA.
Set `backend='ixquantum'` for Iluvatar.
This example checks that the three-qubit GHZ state has amplitude $1/\sqrt{2}$ on each of `000` and `111` and zero on every other bit string.

```python
import deepquantum as dq
import torch

circuit = dq.QubitCircuit(3)
circuit.h(0)
circuit.cnot(0, 1)
circuit.cnot(1, 2)

executor = dq.custatevec.CircuitExecutor(circuit, backend='cuquantum', device='cuda:0')
state = executor()
expected = torch.zeros((8, 1), device=state.device, dtype=state.dtype)
expected[[0, 7], 0] = 2**(-0.5)
torch.testing.assert_close(state, expected)
executor.close()
```

The executor uses the dtype of the circuit's initial state by default, with qubit 0 as the most significant bit.
Set `torch.set_default_dtype(torch.float64)` before building the circuit and its gates for double precision.
Pass `dtype=torch.complex64` or `dtype=torch.complex128` to `CircuitExecutor` to override the statevector precision on one or more GPUs.
The first use of each precision builds a separate cached extension.

Treat the returned state as read-only.
The executor reuses its storage, so use `state.clone()` to keep or modify a copy.
`executor.close()` releases the executor's GPU resources.
To run the circuit again after closing it, create a new executor.

## Distribute a statevector across GPUs

Pass `devices` to split each statevector across GPUs on one host.
List distinct device IDs in shard order. The number of devices must be a power of two, up to 32.
The executor uses one process and selects peer transfers when available, with pinned host memory for staging otherwise.
A one-element list uses the single-GPU executor. Specify either `device` or `devices`.

```python
import deepquantum as dq
import torch

n = 3
circuit = dq.QubitCircuit(n, init_state=dq.custatevec.ZeroState(n))
circuit.h(0)
circuit.cnot(0, 1)
circuit.cnot(1, 2)
circuit.observable([0, 2], 'zz')

executor = dq.custatevec.CircuitExecutor(circuit, devices=[0, 1])
state = executor()
torch.testing.assert_close(executor.expectation(), torch.ones(1, device='cuda:0'))
counts = executor.measure(shots=100)
assert set(counts) <= {'000', '111'}
assert sum(counts.values()) == 100
assert state.gather().shape == (2**n, 1)
executor.close()
```

On multiple GPUs, `executor()` returns a `DistributedGPUState`.
Treat its `shards` as read-only. They follow the current physical bit layout in device order.
A new forward pass, a backward pass or `close()` invalidates the borrowed state.
`expectation()` and `measure()` read the shards directly.
Call `gather()` only when you need the full tensor in logical wire order on the first device.
Batched inputs add a leading batch dimension to each shard and the gathered tensor.

`ZeroState(n)` lets the executor initialize the all-zero state directly on the selected GPUs.
Running the original circuit in PyTorch, accessing `circuit.init_state.state`, listing buffers,
saving a checkpoint or deep-copying the circuit allocates the dense initial state.
For other initial states, pass the usual `init_state` to `QubitCircuit` before compiling.

## Train a circuit

Use `encode=True` for angles supplied by the input data.
A rotation added without an angle or `encode=True` has a trainable parameter owned by the circuit.

```python
import torch
import deepquantum as dq

circuit = dq.QubitCircuit(1)
circuit.ry(0, encode=True)
circuit.ry(0)
circuit.observable(0, 'z')

executor = dq.custatevec.CircuitExecutor(circuit, backend='cuquantum', device='cuda:0')
optimizer = torch.optim.Adam(circuit.parameters(), lr=0.05)
samples = torch.tensor([[0.2], [0.7], [-0.3]])
for x in samples:
    optimizer.zero_grad()
    executor(data=x)
    loss = executor.expectation().sum()
    loss.backward()
    optimizer.step()

executor.close()
```

For two GPUs, use at least two qubits and construct the executor with `devices=[0, 1]` in place of `device='cuda:0'`.
The training loop stays the same. Each GPU computes its contribution to the gradient from its shard.

Each forward reads the current input and circuit weights.
`executor.expectation()` reads the resulting state.
Its backward pass computes first-order gradients for the trainable weights and for input data with `requires_grad=True`.
Finish all backward passes before the next forward.
If you differentiate the same output again with a retained graph, the executor replays the single-sample forward or reuses the saved batch states.

Use `executor(data=samples[0])` to run one sample, or `executor(data=samples)` to run a batch with one sample per row.
The executor evaluates each sample in turn and returns its final state.
For a batch, `executor.expectation()` returns one row of Pauli expectation values per sample.
`executor.memory_report()` includes the batch state currently held by the executor.
Use PyTorch's allocator statistics to also track statevectors held by the caller or retained for backward.

If you omit `data`, the executor uses the most recent sample, which is the last row if you passed a batch.
Before you pass any data, it uses the encoder values captured at compilation.
Set `reupload=True` on the source circuit to cycle through each sample's features when the circuit needs more encoded angles than the sample provides.

## Memory and communication

Each GPU holds between 1 and 30 local qubits.
With $p$ GPUs, an $n$-qubit circuit uses $n - \log_2 p$ local qubits per device.
The limits for 1, 2, 4 and 8 GPUs are 30, 31, 32 and 33 qubits, respectively, subject to available memory.

`executor.memory_report()` reports live buffers across devices and per-device statevector budgets in bytes.
For one sample, `forward_state_bytes_per_device` is $8 \times 2^n / p$ for `complex64` and $16 \times 2^n / p$ for `complex128`.
`backward_state_bytes_per_device` is twice that amount while the adjoint is live.
Allow extra space for initial-state snapshots, batch outputs, communication buffers and SDK workspace.

On multiple GPUs, `executor.communication_stats()` reports whether peer access is enabled and counts
forward and backward layout exchanges since compilation.
`estimated_bytes_sent` counts amplitudes that change shards during these exchanges, in bytes.
It excludes intermediate transfers through the host.

## Best practices

Build and edit the circuit with `QubitCircuit`, then create a `dq.custatevec.CircuitExecutor`.
In variational training, reuse the executor across optimization steps.
Each step can supply new input data to gates marked `encode=True` and update trainable parameters such as rotation angles or phases.
Create a new executor if you change the gates, their wiring, the initial state, or the observables.
Do the same if you replace a bound parameter tensor or change which parameters are trainable.

Use the original circuit for composition, `inverse()`, `get_unitary()`, `pattern()`, and checkpoints.

The executor supports pure-state unitary circuits with a fixed initial state, including controlled gates, encoded rotations and layers, and exact Pauli expectations.
After a forward, `executor.measure(shots=100)` samples bit strings from the final state.
Pass `with_prob=True` to include their probabilities.

Density matrices, MPS, noise, mid-circuit measurement, conditional operations, and gradients through the returned statevector are outside the executor's scope.
