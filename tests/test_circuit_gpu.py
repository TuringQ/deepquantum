"""Numerical comparisons for single- and multi-GPU cuStateVec execution."""

import math
import os
from copy import deepcopy
from pathlib import Path

import pytest
import torch

import deepquantum as dq
from deepquantum.custatevec.loader import resolve_backend, resolve_sdk


@pytest.fixture(scope='module', autouse=True)
def gpu_backend():
    requested = os.environ.get('DQ_GPU_BACKEND', 'auto')
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('requires CUDA/CoreX PyTorch and an available GPU')
        backend = resolve_backend(requested)
        resolve_sdk(backend)
        from torch.utils.cpp_extension import verify_ninja_availability

        verify_ninja_availability()
        if backend == 'cuquantum':
            from torch.utils.cpp_extension import CUDA_HOME

            if CUDA_HOME is None or not (Path(CUDA_HOME) / 'bin' / 'nvcc').is_file():
                raise RuntimeError('requires a CUDA toolkit with nvcc; set CUDA_HOME')
    except (ImportError, RuntimeError) as exc:
        if requested != 'auto':
            pytest.fail(f'{requested} test prerequisites: {exc}', pytrace=False)
        pytest.skip(str(exc))
    return backend


@pytest.fixture
def gpu(gpu_backend):
    default_device = os.environ.get('DQ_GPU_DEVICE', 'cuda:0')
    torch.cuda.set_device(default_device)
    runners = []

    def compile_circuit(circuit, *, device=default_device):
        runner = dq.custatevec.CircuitExecutor(circuit, backend=gpu_backend, device=device)
        runners.append(runner)
        return runner

    yield compile_circuit
    for runner in runners:
        runner.close()


def test_runner_reads_latest_forward(gpu):
    circuit = dq.QubitCircuit(1)
    circuit.ry(0)
    circuit.observable(0)
    parameter = next(circuit.parameters())
    with torch.no_grad():
        parameter.fill_(0.37)
    runner = gpu(circuit)
    with pytest.raises(RuntimeError, match='forward|run'):
        runner.expectation()
    runner()
    value = runner.expectation().sum()
    value.backward()
    assert value.item() == pytest.approx(math.cos(0.37), abs=3e-5)
    assert parameter.grad.item() == pytest.approx(-math.sin(0.37), abs=1e-4)


@pytest.mark.parametrize('batched', [False, True])
def test_repeated_expectation_and_retained_backward(gpu, batched):
    circuit = dq.QubitCircuit(1)
    circuit.ry(0, encode=True)
    circuit.ry(0)
    circuit.observable(0, 'z')
    circuit.observable(0, 'x')
    theta = next(circuit.parameters())
    with torch.no_grad():
        theta.fill_(0.37)
    x = torch.tensor([[0.2], [0.5]] if batched else [0.2])
    expected_angles = theta.detach() + x.squeeze(-1)
    runner = gpu(circuit)
    runner(data=x)
    loss = runner.expectation()[..., 0].sum() + runner.expectation()[..., 1].sum()
    (gradient,) = torch.autograd.grad(loss, theta)
    torch.testing.assert_close(gradient, (expected_angles.cos() - expected_angles.sin()).sum())

    runner(data=x)
    values = runner.expectation()
    (grad_z,) = torch.autograd.grad(values[..., 0].sum(), theta, retain_graph=True)
    (grad_x,) = torch.autograd.grad(values[..., 1].sum(), theta, retain_graph=True)
    torch.testing.assert_close(grad_z, -expected_angles.sin().sum())
    torch.testing.assert_close(grad_x, expected_angles.cos().sum())
    runner(data=-x)
    with pytest.raises(RuntimeError, match='stale'):
        torch.autograd.grad(values[..., 0].sum(), theta)


def test_batch_state_memory_report(gpu):
    circuit = dq.QubitCircuit(1)
    circuit.ry(0, encode=True)
    runner = gpu(circuit)
    state = runner(data=torch.zeros(8, 1))
    report = runner.memory_report()
    assert report['batch_state_bytes'] == state.nbytes
    assert report['state_bytes'] == report['one_state_bytes'] + state.nbytes
    runner()
    report = runner.memory_report()
    assert report['batch_state_bytes'] == 0
    assert report['state_bytes'] == report['one_state_bytes']


def add_gates(circuit):
    circuit.h(0)
    circuit.rx(1, inputs=0.23)
    circuit.ry(2, inputs=-0.41)
    circuit.rz(0, inputs=0.61)
    circuit.cnot(0, 3)
    circuit.cy(3, 1)
    circuit.cz(1, 2)
    circuit.cp(0, 2, inputs=0.37)
    circuit.swap([0, 3])
    circuit.iswap([1, 2])
    circuit.rzz([1, 3], inputs=0.21)
    circuit.observable([0, 2], 'xy')
    circuit.observable(3, 'z')


@pytest.mark.parametrize('random_initial', [False, True])
def test_forward_expectations(gpu, random_initial):
    generator = torch.Generator().manual_seed(123)
    initial = torch.randn(16, dtype=torch.complex64, generator=generator)
    initial /= initial.norm()
    initial = initial if random_initial else 'zeros'
    circuit = dq.QubitCircuit(4, init_state=initial)
    expected = dq.QubitCircuit(4, init_state=initial)
    add_gates(circuit)
    actual = gpu(circuit)
    add_gates(expected)
    expected.double()
    torch.testing.assert_close(actual().cpu().to(torch.complex128), expected(), atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(actual.expectation().cpu().double(), expected.expectation(), atol=3e-5, rtol=3e-4)
    external = actual.expectation_from_state(actual.state, list(circuit.observables))
    torch.testing.assert_close(external, actual.expectation())


def add_trainable_gates(circuit):
    circuit.h(0)
    circuit.rx(1)
    circuit.ry(2, controls=0)
    circuit.rzz([0, 3])
    circuit.cp(3, 2)
    circuit.cnot(1, 3)
    circuit.swap([0, 2])
    circuit.observable([0, 1], 'yz')
    circuit.observable(2, 'x')


def test_gradients(gpu):
    circuit = dq.QubitCircuit(4)
    add_trainable_gates(circuit)
    with torch.no_grad():
        for parameter, value in zip(circuit.parameters(), (0.23, -0.41, 0.61, 0.37), strict=True):
            parameter.fill_(value)
    expected = deepcopy(circuit).double()
    weights = torch.tensor([0.3, 0.7], device='cuda')
    actual = gpu(circuit)
    expected()
    reference = (expected.expectation() * weights.cpu()).sum()
    reference.backward()
    actual()
    value = (actual.expectation() * weights).sum()
    torch.testing.assert_close(value.cpu().double(), reference.detach(), atol=3e-5, rtol=3e-4)
    value.backward()
    for parameter, ref in zip(circuit.parameters(), expected.parameters(), strict=True):
        torch.testing.assert_close(parameter.grad.double(), ref.grad, atol=1e-4, rtol=1e-3)


def test_shared_inverse_parameters(gpu):
    actual = dq.QubitCircuit(3)
    expected = dq.QubitCircuit(3)
    for circuit in (actual, expected):
        gate = dq.Ry(nqubit=3, wires=0, requires_grad=True)
        with torch.no_grad():
            gate.theta.fill_(0.37)
        circuit.add(gate)
        circuit.cnot(0, 1)
        circuit.add(gate, wires=2)
        circuit.add(gate.inverse(), wires=1)
        circuit.observable(2, 'z')
        circuit.observable([0, 1], 'xx')
    expected.double()
    expected()
    expected.expectation().sum().backward()
    runner = gpu(actual)
    runner()
    runner.expectation().sum().backward()
    torch.testing.assert_close(
        next(actual.parameters()).grad.double(), next(expected.parameters()).grad, atol=1e-4, rtol=1e-3
    )
    assert len(list(actual.parameters())) == 1


def test_five_target_permutation(gpu):
    generator = torch.Generator().manual_seed(91)
    initial = torch.randn(128, dtype=torch.complex64, generator=generator)
    initial /= initial.norm()
    permutation = torch.randperm(32, generator=generator)
    diagonal = torch.exp(1j * torch.randn(32, generator=generator))
    matrix = torch.diag(diagonal)[:, permutation]
    expected = dq.QubitCircuit(7, init_state=initial)
    expected.any(matrix, wires=[4, 0, 6, 1, 3], controls=[2])
    reference = expected()
    runner = gpu(expected)
    torch.testing.assert_close(runner().cpu(), reference, atol=2e-5, rtol=2e-4)


def test_sampling_order_and_reuse(gpu):
    circuit = dq.QubitCircuit(4)
    circuit.x(0)
    circuit.x(2)
    runner = gpu(circuit)
    runner()
    assert runner.measure(shots=7) == {'1010': 7}
    assert runner.measure(shots=128) == {'1010': 128}
    assert runner.measure(shots=17, wires=[3, 0]) == {'10': 17}
    runner.close()
    runner.close()
    with pytest.raises(RuntimeError, match='closed'):
        runner()


def test_non_default_stream(gpu):
    with torch.cuda.stream(torch.cuda.Stream()):
        circuit = dq.QubitCircuit(3)
        circuit.h(0)
        gate = dq.Ry(inputs=0.37, nqubit=3, wires=1, controls=0, requires_grad=True)
        circuit.add(gate)
        circuit.observable(1)
        runner = gpu(circuit)
        runner()
        value = runner.expectation().sum()
        value.backward()
        assert abs(value.item() - (1 + math.cos(0.37)) / 2) < 3e-5
        assert abs(gate.theta.grad.item() + math.sin(0.37) / 2) < 1e-4


@pytest.mark.parametrize('angle', [0.0, 0.37])
def test_retained_backward_uses_forward_weights(gpu, angle):
    circuit = dq.QubitCircuit(1)
    circuit.add(dq.Ry(inputs=angle, wires=0, requires_grad=True))
    circuit.observable(0, 'z')
    circuit.cuda()
    theta = next(circuit.parameters())
    runner = gpu(circuit)
    runner()
    with torch.no_grad():
        theta.fill_(math.pi / 2)
    value = runner.expectation().sum()
    assert value.item() == pytest.approx(math.cos(angle), abs=3e-5)
    for retain_graph in (True, False):
        (grad,) = torch.autograd.grad(value, theta, retain_graph=retain_graph)
        assert grad.item() == pytest.approx(-math.sin(angle), abs=1e-4)


@pytest.mark.parametrize('mutation', ['forward', 'close'])
def test_stale_backward(gpu, mutation):
    circuit = dq.QubitCircuit(2)
    circuit.rx(0)
    circuit.observable(0)
    runner = gpu(circuit)
    runner()
    value = runner.expectation()
    if mutation == 'forward':
        runner()
    else:
        runner.close()
    with pytest.raises(RuntimeError):
        value.sum().backward()


def test_independent_parameter_gradients_with_shared_storage(gpu):
    actual = dq.QubitCircuit(1)
    expected = dq.QubitCircuit(1)
    for circuit in (actual, expected):
        initial = torch.tensor(0.37)
        circuit.add(dq.Rx(inputs=initial, requires_grad=True))
        circuit.add(dq.Ry(inputs=initial, requires_grad=True))
        circuit.observable(0, 'z')
    expected()
    expected.expectation().sum().backward()
    runner = gpu(actual)
    runner()
    runner.expectation().sum().backward()
    for parameter, reference in zip(actual.parameters(), expected.parameters(), strict=True):
        assert parameter.grad is not None
        torch.testing.assert_close(parameter.grad.cpu(), reference.grad, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize('initialize_circuit', [True, False])
def test_replacing_parameter_requires_new_runner(gpu, initialize_circuit):
    circuit = dq.QubitCircuit(1)
    gate = dq.Ry(inputs=0.37, requires_grad=True)
    circuit.add(gate)
    circuit.observable(0, 'z')
    old = gate.theta
    first = gpu(circuit)
    first()
    pending = first.expectation().sum()

    (circuit if initialize_circuit else gate).init_para()
    assert gate.theta is not old
    with torch.no_grad():
        gate.theta.fill_(0.9)
    second = gpu(circuit)
    second()
    new_value = second.expectation().sum()
    new_value.backward()
    pending.backward()
    assert pending.item() == pytest.approx(math.cos(0.37), abs=3e-5)
    assert old.grad.item() == pytest.approx(-math.sin(0.37), abs=1e-4)
    assert new_value.item() == pytest.approx(math.cos(0.9), abs=3e-5)
    assert gate.theta.grad.item() == pytest.approx(-math.sin(0.9), abs=1e-4)
    with torch.no_grad():
        old.fill_(0.6)
        first()
        assert first.expectation().item() == pytest.approx(math.cos(0.6), abs=3e-5)
        second()
        assert second.expectation().item() == pytest.approx(math.cos(0.9), abs=3e-5)


def test_trainable_input_buffer(gpu):
    theta = torch.tensor(0.37, requires_grad=True)
    circuit = dq.QubitCircuit(1)
    circuit.ry(0, inputs=theta)
    circuit.observable(0, 'z')
    runner = gpu(circuit)
    runner()
    runner.expectation().sum().backward()
    assert theta.grad.item() == pytest.approx(-math.sin(0.37), abs=1e-4)


def test_u3_trainable_input_buffer(gpu):
    circuit = dq.QubitCircuit(1, init_state='equal')
    reference = dq.QubitCircuit(1, init_state='equal')
    theta = torch.tensor(0.37, requires_grad=True)
    theta_ref = theta.detach().clone().requires_grad_()
    for model, angle in ((circuit, theta), (reference, theta_ref)):
        model.u3(0, inputs=[angle, angle, 0.2])
        model.observable(0, 'x')
    runner = gpu(circuit)
    torch.testing.assert_close(runner().cpu(), reference())
    actual, expected = runner.expectation(), reference.expectation()
    torch.testing.assert_close(actual.cpu(), expected)
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(theta.grad, theta_ref.grad)


def test_arbitrary_matrix_rejects_trainable_input(gpu):
    circuit = dq.QubitCircuit(1)
    circuit.any(torch.eye(2, dtype=torch.complex64, requires_grad=True), wires=[0])
    with pytest.raises(ValueError, match='grad|trainable'):
        gpu(circuit)


def test_conjugated_external_state(gpu):
    circuit = dq.QubitCircuit(1)
    circuit.observable(0, 'y')
    runner = gpu(circuit)
    state = torch.tensor([1, 1j], device='cuda') / math.sqrt(2)
    assert runner.expectation_from_state(state, circuit.observables).item() == pytest.approx(1, abs=3e-5)
    assert runner.expectation_from_state(state.conj(), circuit.observables).item() == pytest.approx(-1, abs=3e-5)


def test_negative_view_weights(gpu):
    circuit = dq.QubitCircuit(1)
    gate = dq.Ry(inputs=0.37, wires=0, requires_grad=True)
    circuit.add(gate)
    circuit.observable(0, 'z')
    runner = gpu(circuit)
    weights = torch.tensor([1j], device='cuda').conj().imag
    runner()
    runner.expectation().backward(weights)
    assert gate.theta.grad.item() == pytest.approx(math.sin(0.37), abs=1e-4)


def test_forward_buffer_survives_inference_mode(gpu):
    circuit = dq.QubitCircuit(1)
    gate = dq.Ry(inputs=0.37, wires=0, requires_grad=True)
    circuit.add(gate)
    circuit.observable(0, 'z')
    runner = gpu(circuit)
    with torch.inference_mode():
        address = runner().data_ptr()
        assert runner.expectation().item() == pytest.approx(math.cos(0.37), abs=3e-5)
    assert runner().data_ptr() == address
    runner.expectation().sum().backward()
    assert gate.theta.grad.item() == pytest.approx(-math.sin(0.37), abs=1e-4)


def test_stale_backward_preserves_new_state(gpu):
    circuit = dq.QubitCircuit(1)
    gate = dq.Ry(inputs=0.37, wires=0, requires_grad=True)
    circuit.add(gate)
    circuit.observable(0, 'z')
    runner = gpu(circuit)
    runner()
    old_value = runner.expectation()
    with torch.no_grad():
        gate.theta.zero_()
        runner()
    with pytest.raises(RuntimeError, match='stale'):
        old_value.sum().backward()
    assert runner.measure(16) == {'0': 16}


def test_backward_rejects_inplace_edit_of_borrowed_state(gpu):
    circuit = dq.QubitCircuit(1)
    circuit.ry(0)
    circuit.observable(0, 'z')
    runner = gpu(circuit)
    state = runner()
    value = runner.expectation()
    state.zero_()
    with pytest.raises(RuntimeError, match='modified in place'):
        value.sum().backward()


@pytest.mark.parametrize('conjugate', [False, True])
def test_readout_after_switching_streams(gpu, conjugate):
    if not hasattr(torch.cuda, '_sleep'):
        pytest.skip('requires torch.cuda._sleep to delay the producer stream')
    circuit = dq.QubitCircuit(1)
    if conjugate:
        circuit.h(0)
        circuit.s(0)
        circuit.observable(0, 'y')
    else:
        circuit.x(0)
        circuit.observable(0, 'z')
    runner = gpu(circuit)
    state = runner()
    state.copy_(torch.tensor([[1], [0]], device='cuda', dtype=state.dtype))
    torch.cuda.current_stream().synchronize()
    producer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    if conjugate:
        # Warm the reader allocator so a first allocation cannot synchronize the test.
        with torch.cuda.stream(reader):
            runner.expectation_from_state(state.conj(), circuit.observables)
    with torch.cuda.stream(producer):
        torch.cuda._sleep(500_000_000)
        state = runner()
    with torch.cuda.stream(reader):
        value = runner.expectation_from_state(state.conj(), circuit.observables) if conjugate else runner.expectation()
        assert value.item() == pytest.approx(-1, abs=3e-5)
        runner()
    with torch.cuda.stream(producer):
        assert runner().data_ptr() == state.data_ptr()
        if not conjugate:
            assert runner.measure(16) == {'1': 16}


def test_two_optimizer_steps_reuse_one_native_plan(gpu):
    circuit = dq.QubitCircuit(1)
    circuit.ry(0)
    circuit.observable(0)
    parameter = next(circuit.parameters())
    with torch.no_grad():
        parameter.fill_(0.4)
    optimizer = torch.optim.SGD(circuit.parameters(), lr=0.1)
    runner = gpu(circuit)
    executor = runner._executor
    version = executor.plan_version()
    assert version == 1
    assert next(circuit.parameters()) is parameter
    assert parameter.device.type == 'cpu'
    for _ in range(2):
        angle = parameter.item()
        generation = executor.generation()
        optimizer.zero_grad()
        state = runner()
        assert state.shape == (2, 1)
        assert executor.generation() == generation + 1
        loss = runner.expectation().sum()
        assert executor.generation() == generation + 1
        assert loss.item() == pytest.approx(math.cos(angle), abs=3e-5)
        loss.backward()
        assert executor.generation() == generation + 2
        assert parameter.grad.item() == pytest.approx(-math.sin(angle), abs=1e-4)
        optimizer.step()
        assert parameter.item() == pytest.approx(angle + 0.1 * math.sin(angle), abs=1e-5)
        assert runner._executor is executor
        assert executor.plan_version() == version
    assert circuit.state is None


def test_memory_report_and_borrowed_state(gpu):
    circuit = dq.QubitCircuit(3)
    circuit.ry(0)
    circuit.observable(0)
    runner = gpu(circuit)
    assert runner.measure(3) is None
    state = runner()
    report = runner.memory_report()
    assert report['state_bytes'] == state.numel() * state.element_size()
    assert report['initial_snapshot_bytes'] == 0
    assert report['adjoint_bytes'] == 0
    runner.expectation().sum().backward()
    report = runner.memory_report()
    assert report['adjoint_bytes'] == 0
    assert report['forward_state_bytes_per_device'] == state.nbytes
    assert report['backward_state_bytes_per_device'] == 2 * state.nbytes
    assert report['live_workspace_bytes'] == 0
    with torch.no_grad():
        assert runner().data_ptr() == state.data_ptr()
        assert not runner.expectation().requires_grad


def test_runtime_encoded_rotation(gpu):
    circuit = dq.QubitCircuit(2)
    circuit.rx(0, encode=True)
    circuit.observable(0)
    runner = gpu(circuit)
    x = torch.tensor([0.37], requires_grad=True)
    runner(data=x)
    value = runner.expectation().sum()
    value.backward()
    assert value.item() == pytest.approx(math.cos(0.37), abs=3e-5)
    assert x.grad.item() == pytest.approx(-math.sin(0.37), abs=1e-4)


@pytest.mark.parametrize(('batch', 'reupload'), [(None, False), (1, False), (3, False), (3, True)])
def test_encoded_layers_and_upstream_gradients(gpu, batch, reupload):
    generator = torch.Generator().manual_seed(907)
    initial = torch.randn(8, dtype=torch.complex64, generator=generator)
    circuit = dq.QubitCircuit(3, init_state=initial / initial.norm(), reupload=reupload)
    circuit.rxlayer([2, 0], encode=True)
    circuit.rylayer([1, 2], encode=True)
    circuit.rzlayer([0, 1], encode=True)
    circuit.u3layer([2, 1], encode=True)
    circuit.cu(0, 2, encode=True)
    circuit.rxy([2, 0], controls=1, encode=True)
    circuit.cp(2, 1, encode=True)
    shared = dq.Ry(inputs=0.45, nqubit=3, wires=2, requires_grad=True)
    circuit.add(shared)
    circuit.add(shared.inverse(), wires=0, controls=2)
    circuit.observable(1, 'y')
    circuit.observable([2, 0], 'xz')
    reference = deepcopy(circuit)
    runner = gpu(circuit)

    # Width five wraps within a U3 gate. Without reupload the last two features are unused.
    width = 5 if reupload else circuit.ndata + 2
    features = torch.nn.Linear(4, width)
    with torch.no_grad():
        features.weight.copy_(torch.randn(width, 4, generator=generator))
        features.bias.copy_(torch.randn(width, generator=generator))
    features_ref = deepcopy(features)
    features.cuda()
    shape = (4,) if batch is None else (batch, 4)
    raw_ref = torch.randn(shape, generator=generator, requires_grad=True)
    raw = raw_ref.detach().cuda().requires_grad_()
    encoded = features(raw)
    encoded_ref = features_ref(raw_ref)
    encoded.retain_grad()
    encoded_ref.retain_grad()
    state = runner(data=encoded)
    assert not state.requires_grad
    torch.testing.assert_close(state.cpu(), reference(data=encoded_ref), atol=3e-5, rtol=3e-4)
    values, expected = runner.expectation(), reference.expectation()
    torch.testing.assert_close(values.cpu(), expected, atol=3e-5, rtol=3e-4)
    coefficients = torch.randn(expected.shape, generator=generator)
    values.backward(coefficients.cuda())
    expected.backward(coefficients)
    for actual_grad, expected_grad in (
        (encoded.grad, encoded_ref.grad),
        (raw.grad, raw_ref.grad),
        (features.weight.grad, features_ref.weight.grad),
        (features.bias.grad, features_ref.bias.grad),
        (shared.theta.grad, next(reference.parameters()).grad),
    ):
        torch.testing.assert_close(actual_grad.cpu(), expected_grad, atol=1e-4, rtol=1e-3)
    assert circuit.state is None


@pytest.mark.parametrize('batch', [None, 3])
def test_encoded_matrix_gate_gradients(gpu, batch):
    generator = torch.Generator().manual_seed(9831)
    initial = torch.randn(8, dtype=torch.complex64, generator=generator)
    circuit = dq.QubitCircuit(3, init_state=initial / initial.norm())
    circuit.rbs([2, 0], controls=1, encode=True)
    for plane in ('xy', 'yz', 'zx'):
        circuit.j(1, plane=plane, controls=2, encode=True)
    circuit.latent(0, controls=[1, 2], encode=True)
    circuit.observable([0, 1], 'xy')
    circuit.observable(2, 'x')
    reference = deepcopy(circuit)
    runner = gpu(circuit)
    shape = (circuit.ndata,) if batch is None else (batch, circuit.ndata)
    x = torch.randn(shape, generator=generator, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    torch.testing.assert_close(runner(data=x).cpu(), reference(data=x_ref), atol=3e-5, rtol=3e-4)
    values, expected = runner.expectation(), reference.expectation()
    torch.testing.assert_close(values.cpu(), expected, atol=3e-5, rtol=3e-4)
    weights = torch.randn(expected.shape, generator=generator)
    values.backward(weights.cuda())
    expected.backward(weights)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-4, rtol=1e-3)


def test_encoded_defaults_checkpoint_and_runner_independence(gpu):
    circuit = dq.QubitCircuit(2)
    circuit.u3layer([0, 1], encode=True)
    circuit.observable(1, 'x')
    reference = deepcopy(circuit)
    reference.encode(torch.tensor([0.1, -0.2, 0.3, 0.4, 0.5, -0.6]))
    circuit.load_state_dict(reference.state_dict(), strict=True)
    first, second = gpu(circuit), gpu(circuit)
    default = reference().detach().clone()
    torch.testing.assert_close(first().cpu(), default)
    torch.testing.assert_close(second().cpu(), default)
    rows = torch.tensor([[0.7, 0.6, 0.5, 0.4, 0.3, 0.2], [-0.6, 0.1, 0.3, -0.2, 0.8, -0.4]])
    torch.testing.assert_close(first(data=rows).cpu(), reference(data=rows))
    torch.testing.assert_close(first().cpu(), reference())
    assert circuit.state is None
    torch.testing.assert_close(circuit(), default)
    second(data=rows[0])
    circuit(data=-rows[0])
    torch.testing.assert_close(first().cpu(), reference(data=rows[-1]))
    torch.testing.assert_close(second().cpu(), reference(data=rows[0]))
    torch.testing.assert_close(circuit(), reference(data=-rows[0]))


def test_default_after_batch_differentiates_last_sample(gpu):
    circuit = dq.QubitCircuit(1)
    circuit.ry(0, inputs=0.2, encode=True)
    circuit.observable(0)
    runner = gpu(circuit)
    x = torch.tensor([[0.6], [-1.1]], requires_grad=True)
    runner(data=x)
    assert runner().shape == (2, 1)
    runner.expectation().sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([[0.0], [math.sin(1.1)]]))


def test_cached_reupload_supports_separate_backwards(gpu):
    circuit = dq.QubitCircuit(1, reupload=True)
    circuit.ry(0, encode=True)
    circuit.u3(0, encode=True)
    circuit.observable(0, 'x')
    reference = deepcopy(circuit)
    x = torch.tensor([[0.7, -0.4], [0.3, 0.9]], requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    runner = gpu(circuit)
    for supplied in (True, False):
        x.grad = x_ref.grad = None
        runner(data=x if supplied else None)
        reference(data=x_ref if supplied else None)
        values, expected = runner.expectation(), reference.expectation()
        torch.testing.assert_close(values.cpu(), expected)
        values.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-4, rtol=1e-3)


def test_differentiable_source_encoding_before_compile(gpu):
    circuit = dq.QubitCircuit(1)
    circuit.u3(0, encode=True)
    circuit.observable(0, 'y')
    reference = deepcopy(circuit)
    x = torch.tensor([0.3, 0.6, -0.2], requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    circuit.encode(x)
    reference.encode(x_ref)
    runner = gpu(circuit)
    circuit.encode(-x.detach())
    torch.testing.assert_close(runner().cpu(), reference())
    runner.expectation().sum().backward()
    reference.expectation().sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad)


def test_trainable_latent_compiled_in_inference_mode(gpu):
    circuit = dq.QubitCircuit(1)
    initial = torch.tensor([[1.0, 0.3], [-0.2, 1.4]]).T
    gate = dq.LatentGate(wires=0, inputs=initial, requires_grad=True)
    circuit.add(gate)
    circuit.observable(0, 'x')
    reference = deepcopy(circuit)
    with torch.inference_mode():
        runner = gpu(circuit)
    torch.testing.assert_close(runner().cpu(), reference())
    runner.expectation().sum().backward()
    reference.expectation().sum().backward()
    torch.testing.assert_close(gate.latent.grad, next(reference.parameters()).grad, atol=1e-4, rtol=1e-3)


def test_trainable_weight_with_noncontiguous_encoder_data(gpu):
    circuit = dq.QubitCircuit(1)
    circuit.ry(0, encode=True)
    gate = dq.Ry(inputs=0.7, wires=0, requires_grad=True)
    circuit.add(gate)
    circuit.observable(0)
    runner = gpu(circuit)
    rows = torch.tensor([[0.1, 0.3, -0.6], [0.5, 0.8, -0.9]], requires_grad=True)
    runner(data=rows.T)
    expected = rows[0].detach() + gate.theta.item()
    values = runner.expectation().squeeze(-1)
    torch.testing.assert_close(values.cpu(), expected.cos())
    values.sum().backward()
    torch.testing.assert_close(rows.grad, torch.stack([-expected.sin(), torch.zeros_like(expected)]))
    torch.testing.assert_close(gate.theta.grad, -expected.sin().sum())


def test_encoder_data_shape_errors(gpu):
    circuit = dq.QubitCircuit(1)
    circuit.u3(0, encode=True)
    runner = gpu(circuit)
    for data in (torch.zeros(2), torch.empty(0, 3), torch.empty(1, 0), torch.zeros(1, 1, 3)):
        with pytest.raises(ValueError, match='data|input|batch'):
            runner(data=data)


@pytest.mark.parametrize('batch', [None, 1, 3])
def test_encoded_sampling_and_state_readout(gpu, batch):
    circuit = dq.QubitCircuit(3)
    circuit.ry(2, encode=True)
    circuit.cnot(2, 0)
    circuit.observable([0, 2], 'zz')
    reference = deepcopy(circuit)
    runner = gpu(circuit)
    rows = torch.tensor([[0.0], [torch.pi], [0.0]])
    x = rows[0] if batch is None else rows[:batch]
    state = runner(data=x)
    reference(x)
    torch.testing.assert_close(state[..., 5, 0].cpu().squeeze(), reference.get_amplitude('101'), atol=3e-5, rtol=3e-4)
    torch.testing.assert_close(state[..., 5, 0].abs().square().cpu().squeeze(), reference.get_prob('101'))
    assert runner.measure(shots=11, wires=[2, 0]) == reference.measure(shots=11, wires=[2, 0])
    samples = runner.measure(shots=11, with_prob=True, wires=2)
    expected = reference.measure(shots=11, with_prob=True, wires=2)
    if isinstance(expected, dict):
        assert isinstance(samples, dict)
        samples, expected = [samples], [expected]
    for counts, ref_counts in zip(samples, expected, strict=True):
        assert counts.keys() == ref_counts.keys()
        for bit, (count, prob) in counts.items():
            assert count == ref_counts[bit][0]
            assert float(prob) == pytest.approx(float(ref_counts[bit][1]), abs=3e-5)
    torch.testing.assert_close(runner.expectation().cpu(), reference.expectation())


def test_training_across_encoded_minibatches_reuses_plan(gpu):
    circuit = dq.QubitCircuit(2)
    circuit.ry(0, encode=True)
    circuit.cnot(0, 1)
    circuit.rx(1)
    circuit.observable(1, 'z')
    with torch.no_grad():
        next(circuit.parameters()).fill_(0.71)
    reference = deepcopy(circuit)
    runner = gpu(circuit)
    executor, version = runner._executor, runner._executor.plan_version()
    opt = torch.optim.SGD(circuit.parameters(), lr=0.15)
    opt_ref = torch.optim.SGD(reference.parameters(), lr=0.15)
    for rows in ([[0.2], [-0.3]], [[0.4], [0.8], [-1.3]], [[1.1]]):
        opt.zero_grad()
        opt_ref.zero_grad()
        x = torch.tensor(rows)
        runner(data=x)
        reference(x)
        loss, expected = runner.expectation().mean(), reference.expectation().mean()
        torch.testing.assert_close(loss.cpu(), expected)
        loss.backward()
        expected.backward()
        opt.step()
        opt_ref.step()
        torch.testing.assert_close(next(circuit.parameters()), next(reference.parameters()))
        assert runner._executor is executor
        assert executor.plan_version() == version


@pytest.mark.parametrize('inverse_encoder', [False, True])
def test_composed_encoded_inverse(gpu, inverse_encoder):
    block = dq.QubitCircuit(2)
    block.ry(1, controls=0, encode=True)
    block.cu(1, 0, encode=True)
    prefix = dq.QubitCircuit(2)
    prefix.hlayer()
    prefix.add(block)
    prefix.rx(1, inputs=-0.4)
    circuit = prefix + block.inverse(encode=inverse_encoder)
    circuit.observable([0, 1], 'xx')
    reference = deepcopy(circuit)
    runner = gpu(circuit)
    x = torch.linspace(-0.8, 1.2, circuit.ndata, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    torch.testing.assert_close(runner(data=x).cpu(), reference(data=x_ref), atol=3e-5, rtol=3e-4)
    runner.expectation().sum().backward()
    reference.expectation().sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-4, rtol=1e-3)


def test_source_unitary_and_pattern_after_encoded_forward(gpu):
    circuit = dq.QubitCircuit(1)
    circuit.ry(0, inputs=0.5, encode=True)
    unitary = circuit.get_unitary().clone()
    runner = gpu(circuit)
    x = torch.tensor([1.2])
    state = runner(data=x).cpu()
    torch.testing.assert_close(circuit.get_unitary(), unitary)
    pattern = circuit.pattern()
    pattern_state = pattern(data=-x).graph.full_state
    torch.testing.assert_close(pattern_state.reshape(-1).abs(), state.reshape(-1).abs(), atol=3e-5, rtol=3e-4)
    circuit.encode(x)
    torch.testing.assert_close(circuit.get_unitary() @ circuit.init_state.state, state)


def test_stale_encoded_batch_backward_preserves_new_sample(gpu):
    circuit = dq.QubitCircuit(1)
    circuit.ry(0, encode=True)
    circuit.observable(0)
    runner = gpu(circuit)
    x = torch.tensor([[0.3], [0.9]], requires_grad=True)
    runner(data=x)
    old = runner.expectation().sum()
    runner(data=torch.tensor([torch.pi]))
    with pytest.raises(RuntimeError, match='stale'):
        old.backward()
    assert runner.measure(8) == {'1': 8}


@pytest.mark.parametrize('cached', [False, True])
def test_batch_state_modified_before_expectation(gpu, cached):
    circuit = dq.QubitCircuit(1)
    circuit.ry(0, encode=True)
    circuit.observable(0)
    runner = gpu(circuit)
    state = runner(data=torch.tensor([[0.3], [0.7]], requires_grad=True))
    if cached:
        runner.expectation()
    state.zero_()
    with pytest.raises(RuntimeError, match='modified|stale'):
        runner.expectation()


def test_cached_batch_expectation_on_another_stream(gpu, monkeypatch):
    if not hasattr(torch.cuda, '_sleep'):
        pytest.skip('requires torch.cuda._sleep to delay the producer stream')
    circuit = dq.QubitCircuit(1)
    circuit.ry(0, encode=True)
    circuit.observable(0)
    runner = gpu(circuit)
    producer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    rows = torch.tensor([[0.37], [0.61]], requires_grad=True)
    read = runner._read_expectations

    def delayed_read():
        value = read()
        result = torch.zeros_like(value)
        producer.synchronize()
        torch.cuda._sleep(250_000_000)
        return result.copy_(value)

    monkeypatch.setattr(runner, '_read_expectations', delayed_read)
    with torch.cuda.stream(producer):
        runner(data=rows)
        runner.expectation()
    with torch.cuda.stream(reader):
        result = runner.expectation()
        torch.testing.assert_close(result.cpu(), rows.detach().cos())


def test_cached_encoded_data_survives_another_stream_replacing_it(gpu):
    if not hasattr(torch.cuda, '_sleep'):
        pytest.skip('requires torch.cuda._sleep to delay the reader stream')
    circuit = dq.QubitCircuit(1)
    circuit.u3(0, encode=True)
    runner = gpu(circuit)
    producer, reader, replacement = (torch.cuda.Stream() for _ in range(3))

    with torch.no_grad(), torch.cuda.stream(producer):
        runner(data=torch.zeros(3, device='cuda'))
        cached_address = runner._last_data.data_ptr()
    producer.synchronize()
    with torch.no_grad(), torch.cuda.stream(reader):
        torch.cuda._sleep(900_000_000)
        state = runner().clone()
    with torch.no_grad(), torch.cuda.stream(replacement):
        runner(data=torch.zeros(3, device='cuda'))
    with torch.cuda.stream(producer):
        allocations = []
        for _ in range(120):
            buffer = torch.empty(3, device='cuda')
            allocations.append(buffer)
            if buffer.data_ptr() == cached_address:
                buffer.copy_(torch.tensor([torch.pi, 0.0, 0.0], device='cuda'))
                break
    reader.synchronize()
    torch.testing.assert_close(state.cpu().flatten(), torch.tensor([1.0, 0.0], dtype=torch.complex64))


def test_read_encoded_batch_on_another_stream(gpu, monkeypatch):
    if not hasattr(torch.cuda, '_sleep'):
        pytest.skip('requires torch.cuda._sleep to delay the producer stream')
    from deepquantum.custatevec import circuit as gpu_circuit

    circuit = dq.QubitCircuit(1)
    circuit.ry(0, encode=True)
    circuit.observable(0)
    runner = gpu(circuit)
    rows = torch.tensor([[0.0], [torch.pi]], device='cuda')
    producer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    original = runner._execute

    def slow_copy(*args):
        state = original(*args)
        # Delay the producer's copy into its batch output after the native state is ready.
        torch.cuda._sleep(100_000_000)
        return state

    with torch.cuda.stream(reader):
        runner(data=rows)
        runner.measure(4, with_prob=True)
        runner.expectation()
    torch.cuda.synchronize()
    monkeypatch.setattr(runner, '_execute', slow_copy)
    measure = gpu_circuit.measure_state

    def measure_ready_state(state, **kwargs):
        # Check before multinomial sampling so a regression does not poison the CUDA context.
        torch.testing.assert_close(state.abs().square().sum(dim=1).cpu(), torch.ones(2, 1))
        return measure(state, **kwargs)

    monkeypatch.setattr(gpu_circuit, 'measure_state', measure_ready_state)
    with torch.cuda.stream(producer):
        runner(data=rows.flip(0))
    with torch.cuda.stream(reader):
        samples = runner.measure(4, with_prob=True)
        for counts, bit in zip(samples, ('1', '0'), strict=True):
            assert set(counts) == {bit}
            count, prob = counts[bit]
            assert count == 4
            assert float(prob) == pytest.approx(1.0, abs=3e-5)
    with torch.cuda.stream(producer):
        runner(data=rows)
    with torch.cuda.stream(reader):
        torch.testing.assert_close(runner.expectation().cpu(), torch.tensor([[1.0], [-1.0]]))


def test_non_default_stream_sampling(gpu):
    with torch.cuda.stream(torch.cuda.Stream()):
        circuit = dq.QubitCircuit(3)
        circuit.x(0)
        circuit.swap([0, 2])
        circuit.observable(2, 'z')
        runner = gpu(circuit)
        runner()
        assert abs(runner.expectation().item() + 1) < 3e-5
        assert runner.measure(31) == {'001': 31}


@pytest.mark.parametrize('gate_type', ['Rx', 'Ry', 'Rz', 'Rxx', 'Ryy', 'Rzz', 'Rxy'])
@pytest.mark.parametrize('inverse', [False, True])
def test_controlled_rotation_derivatives(gpu, gate_type, inverse):
    generator = torch.Generator().manual_seed(712)
    initial = torch.randn(16, dtype=torch.complex64, generator=generator)
    initial /= initial.norm()
    actual = dq.QubitCircuit(4, init_state=initial)
    expected = dq.QubitCircuit(4, init_state=initial)
    wires = [2, 0] if len(gate_type) == 3 else [2]
    for circuit in (actual, expected):
        gate = getattr(dq, gate_type)(nqubit=4, wires=wires, controls=3, requires_grad=True)
        with torch.no_grad():
            gate.theta.fill_(0.37)
        circuit.add(gate.inverse() if inverse else gate)
        circuit.observable([0, 1], 'xy')
        circuit.observable([2, 3], 'zx')
    expected.double()
    expected()
    loss = expected.expectation().sum()
    loss.backward()
    runner = gpu(actual)
    runner()
    value = runner.expectation().sum()
    value.backward()
    torch.testing.assert_close(value.cpu().double(), loss.detach(), atol=3e-5, rtol=3e-4)
    torch.testing.assert_close(
        next(actual.parameters()).grad.double(), next(expected.parameters()).grad, atol=1e-4, rtol=1e-3
    )


def test_ghz_sampling_distribution(gpu):
    circuit = dq.QubitCircuit(3)
    circuit.h(0)
    circuit.cnot(0, 1)
    circuit.cnot(1, 2)
    runner = gpu(circuit)
    runner()
    counts = runner.measure(4096)
    assert set(counts) == {'000', '111'}
    assert sum(counts.values()) == 4096
    assert abs(counts['000'] / 4096 - 0.5) < 0.05


def test_cnot_with_additional_controls(gpu):
    initial = torch.randn(32, dtype=torch.complex64, generator=torch.Generator().manual_seed(91))
    initial /= initial.norm()
    expected = dq.QubitCircuit(5, init_state=initial)
    expected.add(dq.CNOT(nqubit=5, wires=[1, 4]), wires=[1, 4], controls=[0, 3])
    runner = gpu(expected)
    torch.testing.assert_close(runner().cpu(), expected(), atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize('flip_first_wire', [False, True])
def test_recompile_uses_edited_cnot_matrix(gpu, flip_first_wire):
    circuit = dq.QubitCircuit(2)
    circuit.x(0)
    circuit.cnot(0, 1)
    original = gpu(circuit)
    matrix = torch.eye(4, dtype=torch.complex64)
    if flip_first_wire:
        matrix = matrix[[2, 3, 0, 1]]
    circuit.operators[1].matrix.copy_(matrix)
    recompiled = gpu(circuit)
    assert original().abs().argmax().item() == 3
    torch.testing.assert_close(recompiled().cpu().flatten(), matrix[:, 2])


@pytest.mark.parametrize('controls', [[], [1], [1, 3]])
@pytest.mark.parametrize('inverse', [False, True])
def test_phase_generator_gradients(gpu, controls, inverse):
    initial = torch.randn(16, dtype=torch.complex64, generator=torch.Generator().manual_seed(482))
    initial /= initial.norm()
    actual = dq.QubitCircuit(4, init_state=initial)
    expected = dq.QubitCircuit(4, init_state=initial)
    for circuit in (actual, expected):
        gate = dq.PhaseShift(nqubit=4, wires=2, controls=controls, requires_grad=True)
        with torch.no_grad():
            gate.theta.fill_(0.37)
        circuit.add(gate.inverse() if inverse else gate)
        circuit.observable([0, 2], 'xy')
        circuit.observable([2, 3], 'yz')
    expected.double()
    expected()
    weights = torch.tensor([0.3, -0.7])
    reference = (expected.expectation() * weights).sum()
    reference.backward()
    runner = gpu(actual)
    runner()
    value = (runner.expectation() * weights.cuda()).sum()
    value.backward()
    torch.testing.assert_close(value.cpu().double(), reference, atol=3e-5, rtol=3e-4)
    torch.testing.assert_close(
        next(actual.parameters()).grad.double(), next(expected.parameters()).grad, atol=1e-4, rtol=1e-3
    )


@pytest.mark.parametrize('inverse', [False, True])
def test_fixed_gate_matrix_snapshot(gpu, inverse):
    initial = torch.tensor([0.6, 0.8j], dtype=torch.complex64)
    circuit = dq.QubitCircuit(1, init_state=initial)
    gate = dq.U3Gate(inputs=[0.3, 0.4, 0.5], nqubit=1, wires=0)
    circuit.add(gate.inverse() if inverse else gate)
    runner = gpu(circuit)
    original = circuit().clone()
    torch.testing.assert_close(runner().cpu(), original, atol=2e-5, rtol=2e-4)
    circuit.operators[0].theta.fill_(0.9)
    changed = circuit()
    assert not torch.allclose(changed, original)
    torch.testing.assert_close(runner().cpu(), original, atol=2e-5, rtol=2e-4)
    recompiled = gpu(circuit)
    torch.testing.assert_close(recompiled().cpu(), changed, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize('setter', ['set_wires', 'set_controls'])
def test_gate_wiring_snapshot(gpu, setter):
    circuit = dq.QubitCircuit(3)
    circuit.x(0)
    circuit.x(2, controls=0)
    first = gpu(circuit)
    original = circuit().clone()
    getattr(circuit.operators[1], setter)(1)
    changed = circuit()
    assert not torch.allclose(original, changed)
    second = gpu(circuit)
    torch.testing.assert_close(first().cpu(), original)
    torch.testing.assert_close(second().cpu(), changed)


@pytest.mark.parametrize('replace', [False, True])
def test_observable_snapshot(gpu, replace):
    from deepquantum.layer import Observable

    circuit = dq.QubitCircuit(2)
    circuit.x(0)
    circuit.observable(0, 'z')
    first = gpu(circuit)
    if replace:
        circuit.observables[0] = Observable(nqubit=2, wires=0, basis='x')
    else:
        circuit.observables[0].set_wires(1)
    second = gpu(circuit)
    circuit()
    first()
    second()
    assert first.expectation().item() == pytest.approx(-1, abs=3e-5)
    torch.testing.assert_close(second.expectation().cpu(), circuit.expectation())


def test_compile_rejects_nonstandard_pauli_matrix(gpu):
    circuit = dq.QubitCircuit(1)
    circuit.observable(0, 'z')
    circuit.observables[0].gates[0].matrix = dq.PauliX().matrix
    with pytest.raises(ValueError, match='standard Pauli matrices'):
        gpu(circuit)


def test_compile_rejects_trainable_initial_state(gpu):
    circuit = dq.QubitCircuit(1, init_state='equal')
    circuit.init_state.state.requires_grad_()
    with pytest.raises(ValueError, match='non-differentiable'):
        gpu(circuit)


@pytest.mark.parametrize('initial', ['zeros', 'ghz'])
@pytest.mark.parametrize('assign', [False, True])
def test_compile_after_loading_cpu_checkpoint(gpu, initial, assign):
    circuit = dq.QubitCircuit(2)
    circuit.ry(1)
    circuit.observable(1)
    reference = dq.QubitCircuit(2, init_state=initial)
    reference.ry(1)
    reference.observable(1)
    with torch.no_grad():
        reference.operators[0].theta.fill_(0.4)
    checkpoint = torch.nn.ModuleDict({'circuit': reference}).state_dict()
    parent = torch.nn.ModuleDict({'circuit': circuit})
    parent.load_state_dict(checkpoint, strict=True, assign=assign)
    runner = gpu(circuit)
    torch.testing.assert_close(runner().cpu(), reference())
    runner.expectation().sum().backward()
    reference.expectation().sum().backward()
    torch.testing.assert_close(circuit.operators[0].theta.grad, reference.operators[0].theta.grad)


def test_barrier_and_reset_before_recompile(gpu):
    circuit = dq.QubitCircuit(2)
    circuit.h(0)
    circuit.barrier()
    circuit.cnot(0, 1)
    circuit.observable(0)
    first = gpu(circuit)
    state = first().cpu()
    torch.testing.assert_close(state.flatten(), torch.tensor([1, 0, 0, 1], dtype=torch.complex64) / math.sqrt(2))
    assert abs(first.expectation().item()) < 3e-5
    circuit.reset_circuit()
    circuit.x(1)
    circuit.observable(1)
    second = gpu(circuit)
    second()
    assert abs(second.expectation().item() + 1) < 3e-5
    torch.testing.assert_close(first().cpu(), state)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires two visible GPUs')
def test_native_calls_restore_device(gpu):
    original = torch.cuda.current_device()
    device = (original + 1) % torch.cuda.device_count()
    circuit = dq.QubitCircuit(2)
    circuit.x(0)
    circuit.observable(0)
    runner = gpu(circuit, device=f'cuda:{device}')
    assert torch.cuda.current_device() == original
    runner()
    assert torch.cuda.current_device() == original
    assert abs(runner.expectation().item() + 1) < 3e-5
    assert torch.cuda.current_device() == original
    assert runner.measure(8) == {'10': 8}
    assert torch.cuda.current_device() == original
    value = runner.expectation_from_state(runner.state, list(circuit.observables))
    assert abs(value.item() + 1) < 3e-5
    assert torch.cuda.current_device() == original
    with pytest.raises(ValueError, match='parameters must be'):
        runner._executor.execute(torch.empty(0))
    assert torch.cuda.current_device() == original
    runner.close()
    runner.close()
    assert torch.cuda.current_device() == original


@pytest.fixture
def distributed(gpu_backend):
    runners = []

    def make(circuit, count=2, *, dtype=None):
        if torch.cuda.device_count() < count:
            pytest.skip(f'requires {count} GPUs')
        runner = dq.custatevec.CircuitExecutor(circuit, backend=gpu_backend, devices=list(range(count)), dtype=dtype)
        runners.append(runner)
        return runner

    yield make
    for runner in runners:
        runner.close()


@pytest.mark.parametrize('count', [1, 2])
def test_executor_precision_override(distributed, count):
    circuit = dq.QubitCircuit(3, init_state=dq.custatevec.ZeroState(3))
    circuit.x(0)
    double = distributed(circuit, count, dtype=torch.complex128)
    circuit.double()
    single = distributed(circuit, count, dtype=torch.complex64)
    for runner, dtype in [(double, torch.complex128), (single, torch.complex64)]:
        state = runner()
        assert (state if count == 1 else state.gather()).dtype == dtype
        assert runner.measure(8) == {'100': 8}
    assert circuit.init_state._is_lazy_zero


@pytest.mark.parametrize('count', [1, 2])
@pytest.mark.parametrize('batch', [None, 2])
def test_double_precision(distributed, count, batch):
    generator = torch.Generator().manual_seed(321)
    initial = torch.randn(16, dtype=torch.complex128, generator=generator)
    circuit = dq.QubitCircuit(4, init_state=initial / initial.norm())
    circuit.rz(0, encode=True)
    circuit.rx(1, encode=True)
    circuit.cp(1, 0, encode=True)
    circuit.cnot(1, 0)
    circuit.u3(2, encode=True)
    circuit.add(dq.Ry(inputs=0.47, nqubit=4, wires=3, requires_grad=True))
    circuit.observable([0, 1, 2], 'xyz')
    circuit.observable([2, 3], 'zz')
    circuit.double()
    reference = deepcopy(circuit)
    runner = distributed(circuit, count)
    shape = (circuit.ndata,) if batch is None else (batch, circuit.ndata)
    data = torch.randn(shape, dtype=torch.float64, generator=generator, requires_grad=True)
    ref_data = data.detach().clone().requires_grad_()
    state = runner(data)
    actual = state if count == 1 else state.gather()
    torch.testing.assert_close(actual.cpu(), reference(ref_data), atol=1e-12, rtol=1e-12)
    values = runner.expectation()
    expected = reference.expectation()
    torch.testing.assert_close(values.cpu(), expected, atol=1e-12, rtol=1e-12)
    values.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(data.grad, ref_data.grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        next(circuit.parameters()).grad, next(reference.parameters()).grad, atol=1e-12, rtol=1e-12
    )
    assert runner.memory_report()['forward_state_bytes_per_device'] == initial.nbytes // count


@pytest.mark.parametrize('count', [1, 2, 4])
def test_zero_state_execution(distributed, count):
    circuit = dq.QubitCircuit(3, init_state=dq.custatevec.ZeroState(3))
    reference = dq.QubitCircuit(3)
    for c in (circuit, reference):
        c.x(2)
        c.rx(0, encode=True)
        c.add(dq.Ry(inputs=0.47, nqubit=3, wires=1, requires_grad=True))
        c.cnot(0, 1)
        c.observable(1)
    circuit.cuda(0)
    runner = distributed(circuit, count)
    x = torch.tensor([0.32], requires_grad=True)
    y = x.detach().clone().requires_grad_()
    state = runner(x)
    actual = state if count == 1 else state.gather()
    torch.testing.assert_close(actual.cpu(), reference(y), atol=2e-5, rtol=2e-4)
    assert runner.measure(32, wires=[2]) == {'1': 32}
    value = runner.expectation()
    expected = reference.expectation()
    torch.testing.assert_close(value.cpu(), expected, atol=3e-5, rtol=3e-4)
    value.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(x.grad, y.grad, atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(
        next(circuit.parameters()).grad.cpu(), next(reference.parameters()).grad, atol=1e-4, rtol=1e-3
    )
    assert circuit.init_state._is_lazy_zero
    assert circuit.init_state.state.device == torch.device('cuda:0')


@pytest.mark.parametrize('n', [3, 8, 15])
def test_distributed_layout_reuse(distributed, n):
    circuit = dq.QubitCircuit(n)
    circuit.h(1)
    circuit.h(0)
    circuit.rx(0, encode=True)
    for wire in range(1, n):
        circuit.h(wire)
    circuit.observable(0, 'x')
    runner = distributed(circuit)
    data = torch.tensor([0.34], requires_grad=True)
    state = runner(data)
    assert state.layout == tuple(range(n))
    assert [t.numel() for t in state.shards] == [1 << (n - 1)] * 2
    torch.testing.assert_close(state.gather().cpu(), circuit(data.detach()), atol=2e-5, rtol=2e-4)
    stats = runner.communication_stats()
    assert stats['forward_swap_calls'] == stats['forward_swap_pairs'] == 2
    assert stats['estimated_bytes_sent'] == 8 * (1 << n)
    values = runner.expectation()
    values.sum().backward(retain_graph=True)
    assert runner.communication_stats()['forward_calls'] == 1
    # Both states cross the second layout boundary on the way back to Rx.
    assert runner.communication_stats()['backward_swap_calls'] == 2
    values.sum().backward()
    torch.testing.assert_close(data.grad, torch.zeros_like(data), atol=1e-4, rtol=1e-3)
    with pytest.raises(RuntimeError, match='stale'):
        state.gather()


@pytest.mark.parametrize('count', [2, 4])
def test_distributed_rotation_schedule(distributed, count):
    # A rotation must precede the next use of its wire as a control or target.
    n = 10
    circuit = dq.QubitCircuit(n)
    for _ in range(2):
        for wire in range(n):
            circuit.rx(wire, encode=True)
            circuit.rz(wire, encode=True)
            circuit.rx(wire, encode=True)
        for wire in range(n):
            circuit.cnot(wire, (wire + 1) % n)
    for wire in range(n):
        circuit.observable([wire, (wire + 1) % n], 'zz')
    runner = distributed(circuit, count)
    reference = deepcopy(circuit).double()
    x = torch.randn(circuit.ndata, generator=torch.Generator().manual_seed(1234), requires_grad=True)
    y = x.detach().double().requires_grad_()
    state = runner(x)
    torch.testing.assert_close(state.gather().cpu().cdouble(), reference(y), atol=2e-5, rtol=2e-4)
    values = runner.expectation()
    expected = reference.expectation()
    torch.testing.assert_close(values.cpu().double(), expected, atol=3e-5, rtol=3e-4)
    weights = torch.linspace(-0.7, 0.9, n).reshape_as(values)
    values.backward(weights.to(values.device))
    expected.backward(weights.double())
    torch.testing.assert_close(x.grad.double(), y.grad, atol=1e-4, rtol=1e-3)
    stats = runner.communication_stats()
    assert stats['forward_swap_calls'] == 2
    assert stats['backward_swap_calls'] == 4
    assert stats['estimated_bytes_sent'] == 6 * 8 * (1 << n) * (count - 1) // count


@pytest.mark.parametrize('count', [2, 4])
@pytest.mark.parametrize('batch', [None, 3])
def test_distributed_gradients(distributed, count, batch):
    generator = torch.Generator().manual_seed(892)
    initial = torch.randn(32, dtype=torch.complex64, generator=generator)
    circuit = dq.QubitCircuit(5, init_state=initial / initial.norm())
    circuit.rz(0, encode=True)
    circuit.rzz([0, 1], encode=True)
    circuit.cp(3, 0, encode=True)
    circuit.z(0)
    circuit.cnot(0, 3)
    circuit.rbs([3, 4], controls=0, encode=True)
    circuit.rxx([0, 1], encode=True)
    circuit.rxy([0, 3], controls=1, encode=True)
    circuit.u3(1, encode=True)
    circuit.iswap([1, 4])
    shared = dq.Ry(inputs=0.45, nqubit=5, wires=3, requires_grad=True)
    circuit.add(shared)
    circuit.add(shared.inverse(), wires=2, controls=0)
    for bit in range(5):
        circuit.observable(bit, 'y')
    circuit.observable([0, 2, 4], 'xyz')
    circuit.observable([2, 3], 'zz')
    reference = deepcopy(circuit).double()
    runner = distributed(circuit, count)
    shape = (circuit.ndata,) if batch is None else (batch, circuit.ndata)
    data = torch.randn(shape, generator=generator, requires_grad=True)
    ref_data = data.detach().double().requires_grad_()
    state = runner(data)
    expected_state = reference(data=ref_data)
    torch.testing.assert_close(state.gather().cpu().cdouble(), expected_state, atol=2e-5, rtol=2e-4)
    if batch is None:
        for source in (state, state.gather()):
            external = runner.expectation_from_state(source, list(circuit.observables))
            torch.testing.assert_close(external, runner.expectation(), atol=3e-5, rtol=3e-4)
    values = runner.expectation()
    expected = reference.expectation()
    torch.testing.assert_close(values.cpu().double(), expected, atol=3e-5, rtol=3e-4)
    weights = torch.randn(values.shape, generator=generator)
    values.backward(weights.to(values.device))
    expected.backward(weights.double())
    torch.testing.assert_close(data.grad.double(), ref_data.grad, atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(shared.theta.grad.double(), next(reference.parameters()).grad, atol=1e-4, rtol=1e-3)
    assert runner.communication_stats()['forward_calls'] == (batch or 1)
    report = runner.memory_report()
    assert report['adjoint_bytes'] == 0
    assert report['forward_state_bytes_per_device'] == initial.nbytes // count
    assert report['backward_state_bytes_per_device'] == 2 * initial.nbytes // count


def test_distributed_measurement(distributed):
    circuit = dq.QubitCircuit(4)
    circuit.rz(0, encode=True)
    circuit.cnot(0, 2)
    circuit.cz(0, 1)
    runner = distributed(circuit)
    runner(torch.tensor([0.7]))
    assert runner.communication_stats()['forward_swap_calls'] == 0
    circuit.x(0)
    circuit.h(1)
    runner = distributed(circuit)
    state = runner(torch.tensor([[0.3], [0.7]]))
    assert state.layout != tuple(range(4))
    assert runner.communication_stats()['forward_swap_calls'] == 2
    for result in runner.measure(512, wires=[3, 1, 0], with_prob=True):
        assert set(result) == {'100', '110'}
        assert sum(count for count, _ in result.values()) == 512
        for count, prob in result.values():
            assert 150 < count < 362
            assert prob.item() == pytest.approx(0.5, abs=2e-5)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_distributed_matrix_workspace(distributed, dtype):
    # A six-target dense matrix requests extra workspace on cuStateVec.
    h = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex64)
    matrix = h
    for _ in range(5):
        matrix = torch.kron(matrix, h)
    circuit = dq.QubitCircuit(7)
    circuit.h(0)
    circuit.ry(6, encode=True)
    circuit.any(matrix / 8, wires=list(range(1, 7)))
    circuit.observable(6)
    circuit.to(dtype=dtype)
    reference = deepcopy(circuit)
    runner = distributed(circuit)
    if not runner.memory_report()['workspace_bytes']:
        pytest.skip('SDK requires no extra workspace for this matrix')

    data = torch.tensor([0.4], dtype=dtype, requires_grad=True)
    ref_data = data.detach().clone().requires_grad_()
    torch.testing.assert_close(runner(data).gather().cpu(), reference(ref_data))
    assert runner.memory_report()['live_workspace_bytes'] == 0
    values = runner.expectation()
    expected = reference.expectation()
    torch.testing.assert_close(values.cpu(), expected)
    values.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(data.grad, ref_data.grad)
    assert runner.memory_report()['live_workspace_bytes'] == 0


def test_distributed_stale_state_and_streams(distributed):
    circuit = dq.QubitCircuit(3)
    circuit.rx(0, encode=True)
    circuit.observable(0)
    runner = distributed(circuit)
    data = torch.tensor([0.42], requires_grad=True)
    with torch.cuda.stream(torch.cuda.Stream(device=0)):
        state = runner(data)
    loss = runner.expectation().sum()
    state.shards[1].zero_()
    with pytest.raises(RuntimeError, match='modified'):
        loss.backward()
    runner(data)
    loss = runner.expectation().sum()
    runner(data)
    with pytest.raises(RuntimeError, match='stale'):
        loss.backward()


def test_distributed_wire_swap_and_global_readout(distributed):
    circuit = dq.QubitCircuit(2)
    circuit.ry(0, inputs=0.34)
    circuit.swap([0, 1])
    circuit.cnot(0, 1)
    circuit.rz(0, inputs=0.4)
    circuit.observable([1, 0], 'xy')
    reference = deepcopy(circuit).double()
    runner = distributed(circuit)
    state = runner()
    torch.testing.assert_close(state.gather().cpu().cdouble(), reference(), atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(runner.expectation().cpu().double(), reference.expectation(), atol=3e-5, rtol=3e-4)
    assert runner.communication_stats()['forward_swap_calls'] == 0


def test_distributed_simultaneous_pairs(distributed):
    initial = torch.randn(16, dtype=torch.complex64, generator=torch.Generator().manual_seed(128))
    circuit = dq.QubitCircuit(4, init_state=initial / initial.norm())
    circuit.ryy([0, 1], inputs=0.35)
    circuit.swap([0, 2])
    circuit.cp(0, 3, inputs=-0.52)
    circuit.observable([0, 2, 3], 'yxy')
    runner = distributed(circuit, 4)
    state = runner()
    torch.testing.assert_close(state.gather().cpu(), circuit(), atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(runner.expectation().cpu(), circuit.expectation(), atol=3e-5, rtol=3e-4)
    stats = runner.communication_stats()
    assert stats['forward_swap_calls'] == 1
    assert stats['forward_swap_pairs'] == 2
    assert stats['estimated_bytes_sent'] == 12 * 8


def test_distributed_group_future_targets(distributed):
    initial = torch.randn(64, dtype=torch.complex64, generator=torch.Generator().manual_seed(43))
    circuit = dq.QubitCircuit(6, init_state=initial / initial.norm())
    circuit.h(2)
    circuit.h(0)
    circuit.cp(4, 1, inputs=0.81)
    circuit.rz(3, encode=True)
    circuit.h(1)
    circuit.h(0)
    circuit.observable([5, 1, 3], 'yxx')
    reference = deepcopy(circuit).double()
    x = torch.tensor([0.49], requires_grad=True)
    x_ref = x.detach().double().requires_grad_()
    runner = distributed(circuit, 4)
    state = runner(x)
    torch.testing.assert_close(state.gather().cpu().cdouble(), reference(x_ref), atol=2e-5, rtol=2e-4)
    assert state.layout != tuple(range(6))
    stats = runner.communication_stats()
    assert stats['forward_swap_calls'] == 1
    assert stats['forward_swap_pairs'] == 2
    assert stats['estimated_bytes_sent'] == 48 * 8
    runner.expectation().sum().backward()
    reference.expectation().sum().backward()
    torch.testing.assert_close(x.grad.double(), x_ref.grad, atol=1e-4, rtol=1e-3)
    assert runner.communication_stats()['backward_swap_calls'] == 0


@pytest.mark.parametrize('count', [2, 4])
def test_distributed_initial_global_column(distributed, count):
    circuit = dq.QubitCircuit(5)
    circuit.h(0)
    circuit.cnot(0, 2)
    circuit.ry(3, inputs=0.63)
    circuit.cp(3, 0, encode=True)
    circuit.cz(2, 0)
    circuit.observable([0, 2], 'yx')
    runner = distributed(circuit, count)
    ref = deepcopy(circuit).double()
    x = torch.tensor([0.52], requires_grad=True)
    y = x.detach().double().requires_grad_()
    torch.testing.assert_close(runner(x).gather().cpu().cdouble(), ref(y), atol=2e-5, rtol=2e-4)
    runner.expectation().sum().backward()
    ref.expectation().sum().backward()
    assert y.grad.abs().item() > 0.01
    torch.testing.assert_close(x.grad.double(), y.grad, atol=1e-4, rtol=1e-3)
    assert runner.communication_stats()['forward_swap_calls'] == 0

    circuit = dq.QubitCircuit(3)
    circuit.y(0)
    circuit.cnot(0, 2)
    runner = distributed(circuit, count)
    torch.testing.assert_close(runner().gather().cpu(), circuit(), atol=2e-5, rtol=2e-4)
    assert runner.measure(32) == {'101': 32}
