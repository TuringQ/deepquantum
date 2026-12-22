from copy import deepcopy

import pytest
import torch

import deepquantum as dq


def test_qubit_deepcopy_encoded_batch():
    cir = dq.QubitCircuit(1)
    cir.ry(0, 0.0, encode=True)
    cir.observable(0)
    x = torch.tensor([[0.2], [0.4]], requires_grad=True)
    cir(data=x)
    original = cir.expectation()
    other = deepcopy(cir)
    snapshot = other.expectation()
    torch.testing.assert_close(snapshot, original)
    assert not snapshot.requires_grad
    angle = other.encoders[0].theta
    assert angle.is_leaf and angle.requires_grad

    z = torch.tensor([[0.6], [0.8]], requires_grad=True)
    other(data=z)
    for value, data, unrelated in [(original, x, z), (other.expectation(), z, x)]:
        torch.testing.assert_close(value.reshape_as(data), data.cos())
        grad, unused = torch.autograd.grad(value.sum(), (data, unrelated), allow_unused=True)
        torch.testing.assert_close(grad, -data.sin())
        assert unused is None


def test_qubit_deepcopy_trainable_mps():
    cir = dq.QubitCircuit(1, mps=True)
    cir.add(dq.Ry(0.35, requires_grad=True))
    cir.observable(0)
    cir()
    other = deepcopy(cir)
    assert not other.state[0].requires_grad
    with torch.no_grad():
        other.operators[0].theta.fill_(0.6)
    torch.testing.assert_close(cir.operators[0].theta, torch.tensor(0.35))
    other()
    for circuit in (cir, other):
        theta = circuit.operators[0].theta
        z = circuit.expectation().sum()
        torch.testing.assert_close(z, theta.cos())
        torch.testing.assert_close(torch.autograd.grad(z, theta)[0], -theta.sin())


def test_qubit_default_double_precision(request):
    previous = torch.get_default_dtype()
    request.addfinalizer(lambda: torch.set_default_dtype(previous))
    torch.set_default_dtype(torch.double)
    cir = dq.QubitCircuit(1, init_state='equal')
    cir.h(0)
    cir.ry(0, 0.35)
    cir.observable(0)
    assert cir.init_state.state.dtype == torch.cdouble
    cir()
    torch.testing.assert_close(cir.expectation().squeeze(), torch.tensor(0.35).cos(), atol=1e-12, rtol=0)


@pytest.mark.parametrize('options', [{}, {'den_mat': True}, {'mps': True}], ids=['vector', 'density', 'mps'])
def test_qubit_mixed_precision(options):
    angle = torch.tensor(0.35, dtype=torch.double, requires_grad=True)
    cir = dq.QubitCircuit(2, **options)
    cir.x(0)
    cir.ry(1, angle, controls=0)
    cir.x(1)
    cir.observable(1)
    state = cir()
    if not options:
        torch.testing.assert_close(state, cir.get_unitary()[:, :1], atol=1e-12, rtol=0)
    z = cir.expectation().squeeze()
    torch.testing.assert_close(z, -angle.cos(), atol=1e-12, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(z, angle)[0], angle.sin(), atol=1e-12, rtol=0)


def test_qubit_amplitude_list_gradient():
    t = torch.tensor(0.35, dtype=torch.double, requires_grad=True)
    cir = dq.QubitCircuit(1, init_state=[t.cos(), t.sin()])
    cir.observable(0, 'x')
    cir()
    x = cir.expectation().squeeze()
    torch.testing.assert_close(x, (2 * t).sin(), atol=1e-12, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(x, t)[0], 2 * (2 * t).cos(), atol=1e-12, rtol=0)


def test_qubit_hamiltonian_scalar_precision():
    t = torch.tensor(0.35, dtype=torch.double, requires_grad=True)
    cir = dq.QubitCircuit(1)
    cir.hamiltonian([[1.0, 'y0']], t)
    cir.hamiltonian([[0.0, 'z0'], [t, 'y0']], 0.5)
    cir.observable(0)
    cir.to('cpu')  # Moving the Pauli buffers must preserve the Hamiltonian's higher precision.
    cir()
    z = cir.expectation().squeeze()
    torch.testing.assert_close(z, (3 * t).cos(), atol=1e-12, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(z, t)[0], -3 * (3 * t).sin(), atol=1e-12, rtol=0)


def test_qubit_circuit_to_with_barrier():
    cir = dq.QubitCircuit(2)
    cir.h(0)
    cir.barrier()
    cir.rx(1, 0.1)

    cir.to(torch.double)
    state = cir()
    assert state.dtype == torch.cdouble


def test_qubit_mps():
    nqubit = 3
    cir = dq.QubitCircuit(nqubit, mps=True, chi=64)
    cir.rx(0, 0.1)
    cir.cnot(0, 1)
    cir.ry(1, 0.2)
    cir.cnot(1, 2)
    state1 = dq.MatrixProductState(3, cir()).full_tensor().reshape(-1)

    cir = dq.QubitCircuit(nqubit)
    cir.rx(0, 0.1)
    cir.cnot(0, 1)
    cir.ry(1, 0.2)
    cir.cnot(1, 2)
    state2 = cir().reshape(-1)
    assert torch.allclose(state1, state2, rtol=1e-5, atol=1e-5)


def test_fock_mps():
    nmode = 3
    cutoff = 8
    cir = dq.QumodeCircuit(nmode, init_state='zeros', cutoff=cutoff, backend='fock', basis=False, mps=True, chi=64)
    cir.s(0, 0.1)
    cir.s(1, 0.2)
    cir.s(2, 0.3)
    cir.bs([0, 1], [0.1, 0.2])
    cir.bs([1, 2], [0.3, 0.4])
    state1 = dq.MatrixProductState(nmode, cir()).full_tensor().reshape(-1)

    cir = dq.QumodeCircuit(nmode, init_state='zeros', cutoff=cutoff, backend='fock', basis=False)
    cir.s(0, 0.1)
    cir.s(1, 0.2)
    cir.s(2, 0.3)
    cir.bs([0, 1], [0.1, 0.2])
    cir.bs([1, 2], [0.3, 0.4])
    state2 = cir().reshape(-1)
    assert torch.allclose(state1, state2, rtol=1e-5, atol=1e-5)


def test_qubit_dist():
    data = torch.randn(10)
    cir = dq.DistributedQubitCircuit(4, reupload=True)
    cir.rxlayer(encode=True)
    cir.rylayer(encode=True)
    cir.rzlayer(encode=True)
    cir.u3layer(encode=True)
    cir.hlayer()
    cir.cnot_ring()
    cir.toffoli(0, 1, 2)
    cir.fredkin(2, 1, 0)
    cir.swap([2, 3])
    cir.rx(0, controls=[1, 2, 3], encode=True)
    cir.ry(1, controls=[0, 2, 3], encode=True)
    cir.rz(2, controls=[0, 1, 3], encode=True)
    cir.rxx([0, 1], controls=[2, 3], encode=True)
    cir.ryy([1, 2], controls=[0, 3], encode=True)
    cir.rzz([2, 3], controls=[0, 1], encode=True)
    cir.rxy([3, 0], controls=[1, 2], encode=True)
    state1 = cir(data=data).amps

    cir = dq.QubitCircuit(4, reupload=True)
    cir.rxlayer(encode=True)
    cir.rylayer(encode=True)
    cir.rzlayer(encode=True)
    cir.u3layer(encode=True)
    cir.hlayer()
    cir.cnot_ring()
    cir.toffoli(0, 1, 2)
    cir.fredkin(2, 1, 0)
    cir.swap([2, 3])
    cir.rx(0, controls=[1, 2, 3], encode=True)
    cir.ry(1, controls=[0, 2, 3], encode=True)
    cir.rz(2, controls=[0, 1, 3], encode=True)
    cir.rxx([0, 1], controls=[2, 3], encode=True)
    cir.ryy([1, 2], controls=[0, 3], encode=True)
    cir.rzz([2, 3], controls=[0, 1], encode=True)
    cir.rxy([3, 0], controls=[1, 2], encode=True)
    state2 = cir(data=data).reshape(-1)
    assert torch.allclose(state1, state2)


def test_qubit_expectation_and_differentiation_dist():
    data1 = torch.arange(10, dtype=torch.float, requires_grad=True)
    cir1 = dq.DistributedQubitCircuit(4, reupload=True)
    cir1.rxlayer(encode=True)
    cir1.rylayer(encode=True)
    cir1.rzlayer(encode=True)
    cir1.u3layer(encode=True)
    cir1.hlayer()
    cir1.cnot_ring()
    cir1.toffoli(0, 1, 2)
    cir1.fredkin(2, 1, 0)
    cir1.swap([2, 3])
    cir1.rx(0, controls=[1, 2, 3], encode=True)
    cir1.ry(1, controls=[0, 2, 3], encode=True)
    cir1.rz(2, controls=[0, 1, 3], encode=True)
    cir1.rxx([0, 1], controls=[2, 3], encode=True)
    cir1.ryy([1, 2], controls=[0, 3], encode=True)
    cir1.rzz([2, 3], controls=[0, 1], encode=True)
    cir1.rxy([3, 0], controls=[1, 2], encode=True)
    cir1.observable(0)
    cir1.observable(1, 'x')
    cir1.observable([2, 3], 'xy')
    cir1(data=data1)
    exp1 = cir1.expectation().sum()
    exp1.backward()

    data2 = torch.arange(10, dtype=torch.float, requires_grad=True)
    cir2 = dq.QubitCircuit(4, reupload=True)
    cir2.rxlayer(encode=True)
    cir2.rylayer(encode=True)
    cir2.rzlayer(encode=True)
    cir2.u3layer(encode=True)
    cir2.hlayer()
    cir2.cnot_ring()
    cir2.toffoli(0, 1, 2)
    cir2.fredkin(2, 1, 0)
    cir2.swap([2, 3])
    cir2.rx(0, controls=[1, 2, 3], encode=True)
    cir2.ry(1, controls=[0, 2, 3], encode=True)
    cir2.rz(2, controls=[0, 1, 3], encode=True)
    cir2.rxx([0, 1], controls=[2, 3], encode=True)
    cir2.ryy([1, 2], controls=[0, 3], encode=True)
    cir2.rzz([2, 3], controls=[0, 1], encode=True)
    cir2.rxy([3, 0], controls=[1, 2], encode=True)
    cir2.observable(0)
    cir2.observable(1, 'x')
    cir2.observable([2, 3], 'xy')
    cir2(data=data2)
    exp2 = cir2.expectation().sum()
    exp2.backward()

    assert torch.allclose(exp1, exp2)
    assert torch.allclose(data1.grad, data2.grad)


def test_deepcopy_distributed_fock_amplitudes():
    t = torch.tensor(0.35, requires_grad=True)
    cir = dq.DistributedQumodeCircuit(1, [(t.cos(), [0]), (t.sin(), [1])], cutoff=2)
    cir()
    other = deepcopy(cir)
    # Each run resets the distributed amplitudes from the stored input list.
    with torch.no_grad():
        other.init_state.state[0][0].zero_()
    assert other().amps[0] == 0
    torch.testing.assert_close(cir().amps[0].real, t.cos())


def test_qumode_dist():
    nmode = 5
    cutoff = 6
    shots = 10000
    data = torch.randn(20)
    key = dq.FockState([0])

    cir = dq.DistributedQumodeCircuit(nmode, [0] * nmode, cutoff)
    for i in range(nmode):
        cir.s(i, encode=True)
    for i in range(nmode - 1):
        cir.bs([i, i + 1], encode=True)
    state1 = cir(data).amps
    rst1 = cir.measure(shots=shots, with_prob=True, wires=[0])

    cir = dq.QumodeCircuit(nmode, [0] * nmode, cutoff, basis=False)
    for i in range(nmode):
        cir.s(i, encode=True)
    for i in range(nmode - 1):
        cir.bs([i, i + 1], encode=True)
    state2 = cir(data)
    rst2 = cir.measure(shots=shots, with_prob=True, wires=[0])

    assert torch.allclose(state1, state2)
    assert torch.allclose(rst1[key][1], rst2[key][1])
