# GPU simulation

Build a `QubitCircuit` once and choose how to run it when you create a `dq.custatevec.CircuitExecutor`.
Use `device='cuda:0'` for one GPU or `devices=[0, 1]` to split a single statevector across two GPUs on the same host.
Both modes use the same calls for passing inputs, sampling, evaluating Pauli expectations and computing gradients.

## Installation

Run the commands from a DeepQuantum source checkout.
Choose the section for your GPU, then run the [GHZ example](#check-the-installation) in that Conda environment.
Both installation examples use Python 3.10.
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

## Check the installation

By default, `backend='auto'` selects cuQuantum on NVIDIA GPUs or ixquantum on Iluvatar GPUs based on the installed PyTorch build.
You can also specify `backend='cuquantum'` or `backend='ixquantum'` explicitly.
DeepQuantum builds and caches the GPU extension on first use for each backend and precision.

Run this three-qubit GHZ circuit on one GPU.
Only `000` and `111` should have nonzero amplitudes, both equal to $1/\sqrt{2}$.

```python
import deepquantum as dq
import torch

circuit = dq.QubitCircuit(3)
circuit.h(0)
circuit.cnot(0, 1)
circuit.cnot(1, 2)

executor = dq.custatevec.CircuitExecutor(circuit, device='cuda:0')
state = executor()
expected = torch.zeros((8, 1), device=state.device, dtype=state.dtype)
expected[[0, 7], 0] = 2**(-0.5)
torch.testing.assert_close(state, expected)
executor.close()
```

## Build and run a circuit

The following examples use the same four-qubit circuit for inference and training.
The first rotation takes its angle from `data` because it has `encode=True`.
The second rotation has a trainable angle owned by the circuit.

```python
import deepquantum as dq
import torch

circuit = dq.QubitCircuit(4)
circuit.ry(0, encode=True)
circuit.ry(0)
circuit.cnot(0, 1)
circuit.cnot(1, 2)
circuit.cnot(2, 3)
circuit.observable(3, 'z')

x = torch.tensor([0.2])
```

### Run on one GPU

Call the executor to evolve the state, then read the expectation value of Z on qubit 3 and sample all four qubits.

```python
executor = dq.custatevec.CircuitExecutor(circuit, device='cuda:0')
state = executor(data=x)
values = executor.expectation()
counts = executor.measure(shots=1000)
executor.close()
```

On one GPU, `state` is a tensor of shape `(16, 1)` with qubit 0 as the most significant bit.
The executor reuses this buffer. Use `state.clone()` before another forward pass, a backward pass or `close()` if you need to keep a copy.

### Distribute a statevector across GPUs

To run the same circuit on two GPUs, replace `device='cuda:0'` with `devices=[0, 1]`.
One Python process manages both GPUs. Run the script directly with `python`.

```python
executor = dq.custatevec.CircuitExecutor(circuit, devices=[0, 1])
state = executor(data=x)
values = executor.expectation()
counts = executor.measure(shots=1000)

# Optional checks for this small circuit
shards = state.shards
assert [shard.numel() for shard in shards] == [8, 8]
full_state = state.gather()
assert full_state.shape == (16, 1)
executor.close()
```

On multiple GPUs, `state` is a `DistributedGPUState`.
`expectation()` and `measure()` read the shards directly. Pass `with_prob=True` to `measure()` to include probabilities with the counts.
You can skip both optional checks during sampling and training.

- Use `state.shards` to inspect the read-only tensors in device order. They follow the current physical bit layout.
  A new forward pass, a backward pass or `close()` invalidates the borrowed state.
- Use `state.gather()` to compare amplitudes with a reference or pass the full tensor to another routine.
  It restores logical wire order and requires enough memory on the first GPU for the entire statevector.

Specify either `device` or `devices`. The device IDs in `devices` must be distinct, and their count must be a power of two up to 32.
A one-element list selects the single-GPU executor.

Each GPU holds $n_{\mathrm{local}} = n_{\mathrm{qubit}} - \log_2(N_{\mathrm{GPU}})$ local qubits.
All targets whose basis values a gate can change must fit on one GPU at the same time.
For example, a two-qubit circuit on two GPUs has one local qubit per GPU.
CNOT needs only its target to be local, and Rzz is diagonal, so both gates work.
Rxx and RBS each mix amplitudes across both targets and require two local qubits.
If a gate exceeds this limit, use fewer GPUs to increase the number of local qubits.

## Train a circuit on multiple GPUs

Reuse the four-qubit circuit above. Create the executor once and pass the circuit parameters to the optimizer.
Each forward pass reads the current input and the latest parameter values.
For single-GPU training, change only the device selection to `device='cuda:0'`.

```python
executor = dq.custatevec.CircuitExecutor(circuit, devices=[0, 1])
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

`loss.backward()` uses adjoint differentiation to compute first-order gradients for the trainable weights and for input data with `requires_grad=True`.
Each GPU computes its contribution from its shard. The executor sums these contributions across devices.
Finish all backward passes before the next forward.
If you differentiate the same output again with a retained graph, the executor replays the single-sample forward or reuses the saved batch states.

### Batched inputs

Use `executor(data=samples[0])` to run one sample, or `executor(data=samples)` to run a batch with one sample per row.
The executor evaluates each sample in turn. The returned state, each shard and the gathered tensor have a leading batch dimension.
For a batch, `executor.expectation()` returns one row of Pauli expectation values per sample.
`executor.memory_report()` includes the batch state currently held by the executor.
Use PyTorch's allocator statistics to also track statevectors held by the caller or retained for backward.

If you omit `data`, the executor uses the most recent sample, which is the last row if you passed a batch.
Before you pass any data, it uses the encoder values captured at compilation.
Set `reupload=True` on the source circuit to cycle through each sample's features when the circuit needs more encoded angles than the sample provides.

## Choose the precision

By default, the executor inherits the dtype of the circuit's initial state, usually `torch.complex64`.
For double precision throughout, set the PyTorch default to `torch.float64` before creating the circuit, gates and inputs.
The executor keeps the circuit's precision even if you later restore the PyTorch default.

```python
import deepquantum as dq
import torch

previous_dtype = torch.get_default_dtype()
torch.set_default_dtype(torch.float64)
circuit = dq.QubitCircuit(4)
circuit.h(0)
circuit.cnot(0, 1)
torch.set_default_dtype(previous_dtype)

executor = dq.custatevec.CircuitExecutor(circuit, device='cuda:0')
assert executor().dtype == torch.complex128
executor.close()
```

Pass `dtype=torch.complex64` or `dtype=torch.complex128` to override the statevector precision on one or more GPUs.
For example, run the same double-precision circuit in single precision on two GPUs without changing its parameters.

```python
executor = dq.custatevec.CircuitExecutor(circuit, devices=[0, 1], dtype=torch.complex64)
state = executor()
assert all(shard.dtype == torch.complex64 for shard in state.shards)
executor.close()
```

Converting a gate matrix to double precision cannot recover digits lost when it was created in single precision.

## Simulate a large circuit

For a circuit that starts in the all-zero state, use `dq.custatevec.ZeroState` to initialize each shard directly on its GPU.
At 32 qubits this avoids constructing a 32 GiB `complex64` initial state on the host.
The following example prepares a GHZ state on four GPUs and samples it without gathering the amplitudes.

```python
import deepquantum as dq

nqubit = 32
circuit = dq.QubitCircuit(nqubit, init_state=dq.custatevec.ZeroState(nqubit))
circuit.h(0)
for i in range(nqubit - 1):
    circuit.cnot(i, i + 1)

executor = dq.custatevec.CircuitExecutor(circuit, devices=[0, 1, 2, 3])
executor()
counts = executor.measure(shots=1000)
print(counts)
print(executor.memory_report())
print(executor.communication_stats())
executor.close()
```

The only possible outcomes are 32 zeros and 32 ones, each with probability $1/2$.

With `ZeroState`, the initial state stays unallocated until you access its amplitudes.
Running the original circuit in PyTorch, accessing `circuit.init_state.state`, listing buffers,
saving a checkpoint or deep-copying the circuit materializes the dense initial state.
For other initial states, pass the usual `init_state` to `QubitCircuit` before compiling.

## Benchmark results

Both benchmarks used `complex64` statevectors and five warm-up runs.
For GHZ and QFT Roundtrip, we report the median of 20 runs, each including circuit execution and 1,024 shots.
For QAOA MaxCut, we report the total time for 20 Adam steps.
Speedup is the Lightning GPU runtime divided by the `CircuitExecutor` runtime for the same circuit and GPU count.

### Speedup over PennyLane Lightning GPU on Single-GPU Systems

Both backends ran 30-qubit circuits on the same NVIDIA A100 PCIe (80 GB).

| Algorithm | `CircuitExecutor` | Lightning GPU | Speedup |
| --- | ---: | ---: | ---: |
| GHZ | 0.194 s | 0.190 s | 0.98× |
| QFT Roundtrip | 4.556 s | 6.338 s | 1.39× |
| QAOA MaxCut | 295.941 s | 471.796 s | 1.59× |

### Speedup over PennyLane Lightning GPU on Multi-GPU Systems

Both backends ran 30-qubit circuits by distributing one statevector across 2, 4 or 8 NVIDIA H200 GPUs on the same host.

| Algorithm | 2 GPUs | 4 GPUs | 8 GPUs |
| --- | ---: | ---: | ---: |
| GHZ | 1.58× | 1.61× | 1.33× |
| QFT Roundtrip | 1.62× | 2.07× | 2.45× |
| QAOA MaxCut | 2.08× | 2.49× | 3.64× |

On eight H200 GPUs, 20 QAOA MaxCut training steps took 16.481 s with `CircuitExecutor` and 60.019 s with Lightning GPU.

## Best practices

Reuse the executor when only the inputs or parameter values change.
Create a new executor if you change the gates, their wiring, the initial state, the execution precision or the observables.
Do the same if you replace a bound parameter tensor or change which parameters are trainable.
`executor.close()` releases the executor's GPU resources. To run the circuit again after closing it, create a new executor.

Use the original circuit for composition, `inverse()`, `get_unitary()`, `pattern()`, and checkpoints.

The executor supports pure-state unitary circuits with a fixed initial state, including controlled gates, encoded rotations and layers, and exact Pauli expectations.

Density matrices, MPS, noise, mid-circuit measurement, conditional operations, and gradients through the returned statevector are outside the executor's scope.
