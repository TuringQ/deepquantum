"""Test CPU-side plan compilation, encoding and observables without a GPU."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

import deepquantum as dq
from deepquantum.custatevec._distributed import _schedule
from deepquantum.custatevec.compiler import compile_circuit


def test_zero_state_compilation_and_edits():
    circuit = dq.QubitCircuit(4, init_state=dq.custatevec.ZeroState(4)).double()
    circuit.h(0)
    circuit.rx(1, encode=True)
    circuit.ry(2)
    plan = compile_circuit(circuit)
    assert plan.initial_state is None
    assert plan.matrices[0].dtype == torch.complex128
    assert plan.parameter_sources[0] is next(circuit.parameters())
    assert plan.encoding.ndata == 1
    assert circuit.init_state._is_lazy_zero
    clone = dq.QubitCircuit(4, init_state=deepcopy(circuit.init_state))
    assert clone.init_state._is_lazy_zero
    with torch.inference_mode():
        initial = clone.init_state.state
    assert initial.dtype == torch.cdouble
    assert initial.shape == (16, 1)
    assert initial[0] == 1 and initial.count_nonzero() == 1
    initial[0], initial[3] = 0, 1
    snapshot = compile_circuit(clone).initial_state
    initial.zero_()
    assert snapshot[3] == 1 and snapshot.count_nonzero() == 1
    assert circuit.init_state._is_lazy_zero
    assert dict(circuit.named_buffers())['init_state.state'] is circuit.init_state.state

    source = dq.QubitCircuit(2, init_state=dq.custatevec.ZeroState(2))
    copied = deepcopy(source)
    torch.testing.assert_close(copied.init_state.state, source.init_state.state)
    assert copied.init_state.state.data_ptr() != source.init_state.state.data_ptr()


def test_zero_state_native_forward_and_checkpoint():
    circuit = dq.QubitCircuit(2, init_state=dq.custatevec.ZeroState(2))
    circuit.x(0)
    expected = torch.tensor([[1], [0], [0], [0]], dtype=torch.cfloat)
    torch.testing.assert_close(circuit(), expected.roll(2, 0))
    checkpoint = dq.QubitCircuit(2, init_state=dq.custatevec.ZeroState(2)).state_dict()
    torch.testing.assert_close(checkpoint['init_state.state'], expected)
    with pytest.raises(RuntimeError, match='init_state.state'):
        dq.QubitCircuit(2, init_state=dq.custatevec.ZeroState(2)).load_state_dict({}, strict=True)
    checkpoint['init_state.state'] = expected.roll(1, 0)
    for assign in (False, True):
        restored = dq.QubitCircuit(2, init_state=dq.custatevec.ZeroState(2))
        restored.load_state_dict(checkpoint, strict=True, assign=assign)
        torch.testing.assert_close(restored(), checkpoint['init_state.state'])
        torch.testing.assert_close(compile_circuit(restored).initial_state, checkpoint['init_state.state'].flatten())


def test_independent_parameters_with_shared_storage():
    initial = torch.tensor(0.37)
    circuit = dq.QubitCircuit(1)
    rx = dq.Rx(inputs=initial, requires_grad=True)
    ry = dq.Ry(inputs=initial, requires_grad=True)
    circuit.add(rx)
    circuit.add(ry)
    assert rx.theta is not ry.theta and rx.theta.data_ptr() == ry.theta.data_ptr()
    plan = compile_circuit(circuit)
    assert plan.parameter_indices.tolist() == [0, 1]
    assert plan.parameter_sources[0] is rx.theta
    assert plan.parameter_sources[1] is ry.theta


def test_compiler_order_and_shared_parameters():
    circuit = dq.QubitCircuit(4)
    circuit.h(0)
    circuit.cnot(0, 3)
    gate = dq.Rx(nqubit=4, wires=1, requires_grad=True)
    circuit.add(gate)
    circuit.add(gate, wires=2)
    circuit.add(gate.inverse())
    circuit.observable([0, 3], 'xy')
    plan = compile_circuit(circuit)
    assert plan.targets[:2] == ((3,), (0,))
    assert plan.controls[1] == (3,)
    assert plan.observable_bits == ((3, 0),)
    assert plan.parameter_indices.tolist() == [-1, -1, 0, 0, 0]
    assert plan.parameter_scales[-3:].tolist() == [1, 1, -1]


def test_encoder_bindings_follow_registration_order_and_shared_gate_buffers():
    circuit = dq.QubitCircuit(3, reupload=True)
    layer = dq.RyLayer(nqubit=3, wires=[2, 1], inputs=[0.1, 0.2], requires_grad=False)
    circuit.add(layer, encode=True)
    circuit.add(layer.gates[0].inverse(), wires=0)
    circuit.add(layer.gates[0], encode=True)
    circuit.rx(0)
    plan = compile_circuit(circuit)
    binding = plan.encoding
    assert binding.reupload and binding.ndata == 3
    torch.testing.assert_close(binding.default_data, torch.tensor([0.1, 0.2, 0.1]))
    data = torch.tensor([0.3, 0.5, 0.7], requires_grad=True)
    theta = torch.tensor([-0.2], requires_grad=True)
    angles, matrices = binding.bind(data, theta)
    ordered = angles[plan.parameter_indices.tolist()]
    torch.testing.assert_close(ordered, torch.tensor([0.7, 0.5, 0.7, 0.7, -0.2]))
    assert plan.parameter_scales.tolist() == [1, 1, -1, 1, 1]
    assert not matrices
    ordered.sum().backward()
    torch.testing.assert_close(data.grad, torch.tensor([0.0, 1.0, 3.0]))
    torch.testing.assert_close(theta.grad, torch.ones(1))
    torch.testing.assert_close(layer.gates[0].theta, torch.tensor(0.1))


def test_runtime_matrix_bindings_match_deepquantum_on_cpu():
    circuit = dq.QubitCircuit(3)
    circuit.u3layer(wires=[1, 2], encode=True)
    circuit.j(2, plane='yz', controls=0, encode=True)
    circuit.rbs([2, 0], controls=1, encode=True)
    circuit.latent(wires=1, encode=True)
    circuit.add(dq.U3Gate(nqubit=3, wires=2, controls=0).inverse(), encode=True)
    circuit.add(dq.ProjectionJ(nqubit=3, wires=1, plane='xy').inverse(), encode=True)
    reference = deepcopy(circuit)
    plan = compile_circuit(circuit)
    data = torch.linspace(-0.9, 1.2, circuit.ndata, requires_grad=True)
    angles, matrices = plan.encoding.bind(data, torch.empty(0))
    reference.encode(data)
    assert angles.numel() == 0 and plan.opcodes.tolist() == [4] * len(reference.operators)
    assert all(matrix.is_contiguous() and matrix.dtype == torch.complex64 for matrix in matrices)
    for matrix, gate in zip(matrices, reference.operators, strict=True):
        torch.testing.assert_close(matrix, gate.update_matrix())
    matrices[-2].real.sum().backward()
    assert data.grad[-4:-1].abs().sum() > 0
    torch.testing.assert_close(circuit.operators[-2].theta, plan.encoding.default_data[-4])


def test_runtime_matrix_with_partially_shared_trainable_parameters():
    circuit = dq.QubitCircuit(1)
    angle = torch.tensor(0.35, requires_grad=True)
    circuit.u3(0, inputs=[angle, angle, 0.8])
    circuit.ry(0, inputs=angle)
    plan = compile_circuit(circuit)
    assert len(plan.parameter_sources) == 1 and plan.parameter_sources[0] is angle
    assert plan.encoding.ndata == 0
    packed = torch.tensor([-0.25], requires_grad=True)
    angles, matrices = plan.encoding.bind(plan.encoding.default_data, packed)
    torch.testing.assert_close(angles, packed)
    torch.testing.assert_close(matrices[0], dq.U3Gate(inputs=[packed[0], packed[0], 0.8]).update_matrix())


def test_runtime_u3_with_length_one_angle_tensors():
    circuit = dq.QubitCircuit(1)
    theta = torch.tensor([0.3], requires_grad=True)
    zero = torch.zeros(1)
    circuit.u3(0, inputs=[theta, zero, zero])
    plan = compile_circuit(circuit)
    _, (matrix,) = plan.encoding.bind(plan.encoding.default_data, theta)
    expected = circuit().flatten()
    torch.testing.assert_close(matrix[:, 0], expected)
    (actual_grad,) = torch.autograd.grad(matrix[1, 0].real, theta)
    (expected_grad,) = torch.autograd.grad(expected[1].real, theta)
    torch.testing.assert_close(actual_grad, expected_grad)


def test_trainable_latent_preserves_updates_and_gradients_for_noncontiguous_tensor():
    circuit = dq.QubitCircuit(1)
    initial = torch.tensor([[0.9, 0.3], [-0.2, 1.4]]).T
    gate = dq.LatentGate(wires=0, inputs=initial, requires_grad=True)
    circuit.add(gate)
    circuit.add(gate.inverse())
    with torch.inference_mode():
        plan = compile_circuit(circuit)
    assert len(plan.parameter_sources) == 1 and plan.parameter_sources[0] is gate.latent
    assert plan.encoding.n_parameters == initial.numel()
    for _ in range(2):
        packed = torch.cat([source.reshape(-1) for source in plan.parameter_sources])
        _, (direct, inverse) = plan.encoding.bind(plan.encoding.default_data, packed)
        expected = gate.update_matrix()
        torch.testing.assert_close(direct, expected)
        torch.testing.assert_close(inverse, expected.mH)
        actual_grad = torch.autograd.grad(direct[0, 1].real, gate.latent)[0]
        expected_grad = torch.autograd.grad(expected[0, 1].real, gate.latent)[0]
        torch.testing.assert_close(actual_grad, expected_grad)
        with torch.no_grad():
            gate.latent[0, 1] += 0.3


@pytest.mark.parametrize('compile_context', [torch.no_grad, torch.inference_mode])
def test_preencoded_defaults_preserve_data_gradient_and_snapshot(compile_context):
    circuit = dq.QubitCircuit(1)
    circuit.ry(0, encode=True)
    source = torch.tensor([0.4], requires_grad=True)
    circuit.encode(source)
    with compile_context():
        plan = compile_circuit(circuit)
    with torch.no_grad():
        source.add_(1)
    angles, _ = plan.encoding.bind(plan.encoding.default_data, torch.empty(0))
    torch.testing.assert_close(angles, torch.tensor([0.4]))
    angles.cos().sum().backward()
    torch.testing.assert_close(source.grad, -torch.tensor([0.4]).sin())


def test_encoder_data_shape_and_reupload():
    circuit = dq.QubitCircuit(1)
    circuit.u3(0, encode=True)
    encoding = compile_circuit(circuit).encoding
    encoding.validate_data(torch.zeros(3))
    encoding.validate_data(torch.zeros(2, 4))
    with pytest.raises(ValueError, match='at least 3'):
        encoding.validate_data(torch.zeros(2))

    circuit.reupload = True
    encoding = compile_circuit(circuit).encoding
    encoding.validate_data(torch.zeros(2))
    with pytest.raises(ValueError, match='empty'):
        encoding.validate_data(torch.empty(1, 0))
    with pytest.raises(ValueError, match='2D batch'):
        encoding.validate_data(torch.zeros(1, 1, 3))


def test_encoded_hamiltonian_matches_default_and_explains_flat_data_failure():
    circuit = dq.QubitCircuit(1)
    circuit.hamiltonian([[0.4, 'x0'], [0.1, 'y0']], t=0.7, encode=True)
    plan = compile_circuit(circuit)
    _, (matrix,) = plan.encoding.bind(plan.encoding.default_data, torch.empty(0))
    torch.testing.assert_close(matrix, circuit.operators[0].update_matrix())
    data = torch.tensor([0.3])
    with pytest.raises(ValueError):
        circuit.encode(data)
    with pytest.raises(ValueError, match='HamiltonianGate.*flat data'):
        plan.encoding.validate_data(data)


def test_combined_gate_uses_enclosing_controls_and_targets_after_remap():
    circuit = dq.QubitCircuit(3)
    angle = dq.Ry(requires_grad=True)
    u3 = dq.U3Gate(requires_grad=True).inverse()
    combined = dq.CombinedSingleGate([angle, u3], nqubit=3, wires=2, controls=1)
    circuit.add(combined, wires=0, controls=2)
    circuit.cut(0)
    plan = compile_circuit(circuit)
    assert plan.targets == ((2,), (2,)) and plan.controls == ((0,), (0,))
    native, (matrix,) = plan.encoding.bind(torch.empty(0), torch.stack(plan.parameter_sources))
    actual = matrix @ dq.Ry(inputs=native[0]).update_matrix()
    torch.testing.assert_close(actual, combined.update_matrix())
    assert angle.wires == [2] and angle.controls == [1]


def test_fixed_zero_width_encoder_and_invalid_flat_combined_encoder():
    circuit = dq.QubitCircuit(1)
    fixed = dq.Hadamard()
    fixed.requires_grad = False
    circuit.add(fixed, encode=True)
    assert compile_circuit(circuit).encoding is None
    torch.testing.assert_close(circuit(torch.tensor([[0.1], [0.2]])), circuit())

    composite = dq.CombinedSingleGate([dq.Rx(inputs=0.4)])
    composite.requires_grad = False
    circuit.add(composite, encode=True)
    plan = compile_circuit(circuit)
    data = torch.tensor([0.1])
    with pytest.raises(TypeError):
        circuit(data)
    with pytest.raises(ValueError, match='encoder data'):
        plan.encoding.validate_data(data)


@pytest.mark.parametrize('method, wires', [('reset', (0,)), ('move', (0, 1))])
def test_nonunitary_operations_require_eager_execution(method, wires):
    circuit = dq.QubitCircuit(2)
    getattr(circuit, method)(*wires)
    with pytest.raises(ValueError, match='nonunitary'):
        compile_circuit(circuit)


def test_compiler_rejects_invalid_observable():
    from deepquantum.custatevec.compiler import compile_pauli_observables

    with pytest.raises(ValueError, match='unique circuit wires'):
        compile_pauli_observables(2, [SimpleNamespace(wires=[0, 0], basis='zz')])


def test_external_pauli_observable_uses_wire_and_basis_description():
    from deepquantum.custatevec.compiler import compile_pauli_observables
    from deepquantum.layer import Observable

    observable = Observable(nqubit=1, wires=0, basis='z', den_mat=True)
    assert compile_pauli_observables(2, [observable]) == (((3,),), ((1,),))


def test_external_and_compiled_observables_use_the_actual_pauli_gates():
    from deepquantum.custatevec.compiler import compile_pauli_observables

    circuit = dq.QubitCircuit(2)
    circuit.observable(0, 'z')
    observable = circuit.observables[0]
    observable.gates[0] = dq.PauliX(nqubit=2, wires=1)

    plan = compile_circuit(circuit)
    assert (plan.observable_paulis, plan.observable_bits) == (((1,),), ((0,),))
    assert compile_pauli_observables(2, [observable]) == (plan.observable_paulis, plan.observable_bits)


def test_specialized_api_dispatch():
    from deepquantum.custatevec.compiler import (
        GRAD_PAULI_GENERATOR,
        GRAD_PHASE,
        OP_MATRIX,
        OP_PAULI_ROTATION,
        OP_PERMUTATION,
        OP_PHASE,
    )

    circuit = dq.QubitCircuit(5)
    circuit.h(0)
    circuit.cx(0, 4)
    circuit.cz(3, 1)
    circuit.swap([4, 2])
    circuit.toffoli(0, 1, 2)
    circuit.fredkin(0, 3, 4)
    circuit.cp(0, 1)
    circuit.rzz([1, 4])
    circuit.rxy([2, 3])
    plan = compile_circuit(circuit)
    assert plan.opcodes.tolist() == [OP_MATRIX] + [OP_PERMUTATION] * 5 + [OP_PHASE] + [OP_PAULI_ROTATION] * 3
    assert plan.controls[4] == (4, 3)
    assert plan.targets[4] == (2,)
    assert plan.controls[5] == (4,)
    assert plan.targets[5] == (0, 1)
    assert all(matrix is None for matrix in plan.matrices[1:])
    assert plan.gradient_kinds[6:].tolist() == [GRAD_PHASE] + [GRAD_PAULI_GENERATOR] * 3
    assert plan.parameter_indices[-1] == plan.parameter_indices[-2]


@pytest.mark.parametrize('requires_grad', [False, True])
def test_custom_gate_sharing_a_builtin_name_uses_the_generic_matrix_path(requires_grad):
    from deepquantum.custatevec.compiler import OP_PERMUTATION

    class Rx(dq.Rx):
        def update_matrix(self):
            return dq.PauliX().matrix

    circuit = dq.QubitCircuit(1)
    circuit.add(Rx(inputs=0.0, requires_grad=requires_grad))

    if requires_grad:
        with pytest.raises(ValueError, match='trainable inputs are unsupported for generic matrix gates'):
            compile_circuit(circuit)
    else:
        plan = compile_circuit(circuit)
        assert plan.opcodes.tolist() == [OP_PERMUTATION]
        assert plan.permutations == ((1, 0),)
        assert plan.diagonals == ((1, 1),)


def test_compiler_refreshes_fixed_inverse_and_skips_barrier():
    circuit = dq.QubitCircuit(1)
    gate = dq.U3Gate(inputs=[0.3, 0.4, 0.5], nqubit=1, wires=0)
    original = gate.matrix.clone()
    circuit.add(gate.inverse())
    circuit.barrier()
    plan = compile_circuit(circuit)
    assert len(plan.opcodes) == 1
    torch.testing.assert_close(plan.matrices[0], original.mH)


def test_compiler_reads_fixed_gate_matrix_without_deepcopy(monkeypatch):
    from deepquantum.custatevec import compiler

    circuit = dq.QubitCircuit(1)
    circuit.h(0)
    gate = circuit.operators[0]
    expected = gate.matrix.clone()
    copies = []

    def track_copy(value):
        copies.append(value)
        return deepcopy(value)

    monkeypatch.setattr(compiler, 'deepcopy', track_copy)
    plan = compile_circuit(circuit)
    gate.matrix.copy_(torch.eye(2))
    torch.testing.assert_close(plan.matrices[0], expected)
    assert not copies


def test_compile_reuses_fixed_matrix_analysis_by_value(monkeypatch):
    circuit = dq.QubitCircuit(3)
    circuit.cnot(0, 1)
    circuit.cnot(2, 0)
    checks = []
    original_equal = torch.equal

    def track_equal(left, right):
        checks.append(left.shape)
        return original_equal(left, right)

    monkeypatch.setattr(torch, 'equal', track_equal)
    plan = compile_circuit(circuit)
    assert plan.controls == ((2,), (0,))
    assert plan.targets == ((1,), (2,))
    assert plan.permutations == ((1, 0), (1, 0))
    assert checks == [torch.Size([4, 4])]

    circuit.operators[1].matrix.copy_(torch.eye(4))
    recompiled = compile_circuit(circuit)
    assert recompiled.permutations == ((1, 0), (0, 1))
    assert plan.permutations == ((1, 0), (1, 0))


def test_double_precision_plan():
    circuit = dq.QubitCircuit(2).double()
    circuit.init_state.state[1] = 1j * (0.25 + 2**-38)
    circuit.rx(0, encode=True)
    circuit.u3(1, encode=True)
    plan = compile_circuit(circuit)
    torch.testing.assert_close(plan.initial_state, circuit.init_state.state.flatten(), atol=0, rtol=0)
    x = torch.tensor([0.5 + 2**-38, 0.2, -0.3, 0.8], dtype=torch.float64)
    angles, (matrix,) = plan.encoding.bind(x, torch.empty(0, dtype=torch.float64))
    torch.testing.assert_close(angles, x[:1], atol=0, rtol=0)
    circuit.encode(x)
    torch.testing.assert_close(matrix, circuit.operators[1].update_matrix(), atol=1e-14, rtol=1e-14)
    assert plan.matrices[1].dtype == torch.complex128


def test_precision_override():
    circuit = dq.QubitCircuit(3, init_state=dq.custatevec.ZeroState(3))
    circuit.h(0)
    assert compile_circuit(circuit, dtype=torch.complex128).matrices[0].dtype == torch.complex128
    circuit.double()
    assert compile_circuit(circuit, dtype=torch.complex64).matrices[0].dtype == torch.complex64
    assert circuit.init_state._is_lazy_zero
    with pytest.raises(ValueError, match='dtype'):
        compile_circuit(circuit, dtype=torch.float64)


@pytest.mark.parametrize('gate', ['rxx', 'rbs'])
def test_distributed_mixing_target_limit(gate):
    circuit = dq.QubitCircuit(2)
    circuit.cnot(0, 1)
    circuit.rzz([0, 1], encode=True)
    _schedule(compile_circuit(circuit), local=1)

    getattr(circuit, gate)([0, 1], encode=True)
    with pytest.raises(ValueError, match=r'operation 2.*2 mixing targets.*1 local qubit.*Reduce the number of GPUs'):
        _schedule(compile_circuit(circuit), local=1)


@pytest.mark.parametrize('global_bits', [1, 2, 3])
def test_grouped_layout_at_local_qubit_limit(global_bits):
    local = 30
    n = local + global_bits
    circuit = dq.QubitCircuit(n, init_state=dq.custatevec.ZeroState(n))
    circuit.h(global_bits)
    for wire in range(global_bits):
        circuit.h(wire)
    plan = compile_circuit(circuit)
    layouts, swaps, _ = _schedule(plan, local)
    assert [len(pairs) for pairs in swaps if pairs] == [global_bits]
    for layout, targets in zip(layouts, plan.targets, strict=True):
        assert sorted(layout) == list(range(n))
        assert all(layout[bit] < local for bit in targets)
    assert circuit.init_state._is_lazy_zero
