from datetime import timedelta
from itertools import combinations

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import deepquantum as dq
import deepquantum.photonic as dqp
from deepquantum.photonic.distributed import dist_swap_gate as photonic_swap

pytestmark = pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason='CPU distributed tests require Gloo'
)


def _assert_state_matches(state, expected):
    expected_local = expected.reshape(-1).chunk(state.world_size)[state.rank]
    torch.testing.assert_close(state.amps.reshape(-1), expected_local, atol=1e-6, rtol=1e-5)
    norm = state.amps.abs().square().sum()
    dist.all_reduce(norm)
    torch.testing.assert_close(norm, torch.ones_like(norm), atol=1e-6, rtol=1e-5)


def _check_qubit_swaps():
    circuit = dq.DistributedQubitCircuit(4)
    reference = dq.QubitCircuit(4)
    for cir in (circuit, reference):
        cir.h(0)
        # Even ranks with an inactive control must promote their receive buffers before the swap.
        cir.ry(3, torch.tensor(0.35, dtype=torch.double), controls=0)
        cir.swap([0, 1])  # Both targets are rank bits with four processes.
        cir.h(0)  # Another exchange exposes amps/buffer aliasing after SWAP.
    state = circuit()
    assert state.amps.dtype == state.buffer.dtype == torch.cdouble
    _assert_state_matches(state, reference())


def _check_qubit_gates():
    circuit = dq.DistributedQubitCircuit(4)
    reference = dq.QubitCircuit(4)
    for cir in (circuit, reference):
        cir.hlayer()
        for target in range(4):
            others = [wire for wire in range(4) if wire != target]
            for ncontrol in range(4):
                for controls in combinations(others, ncontrol):
                    cir.rx(target, 0.37, controls=list(controls))
        for wires in combinations(range(4), 2):
            cir.rxx(list(wires), 0.23)
        cir.rx(0, controls=[3], encode=True)
        cir.ry(1, controls=[0, 3], encode=True)
        cir.observable([0, 1], 'zy')
        cir.to(torch.double)
    data = torch.tensor([0.12, 0.29], dtype=torch.double, requires_grad=True)
    data_ref = data.detach().clone().requires_grad_()
    dense = reference(data_ref)
    _assert_state_matches(circuit(data), dense)
    # Check a nonuniform marginal before using the same state for adjoint differentiation.
    counts = circuit.measure(wires=[3, 0], shots=32, with_prob=True, block_size=2)
    if dist.get_rank() == 0:
        probs = dense.abs().square().reshape(2, 4, 2).sum(1).flatten()
        assert sum(count for count, _ in counts.values()) == 32
        for key, (_, prob) in counts.items():
            assert isinstance(key, str) and isinstance(prob, float)
            assert prob == pytest.approx(probs[int(key, 2)].item())
    value = circuit.expectation().sum()
    value_ref = reference.expectation().sum()
    value.backward()
    value_ref.backward()
    torch.testing.assert_close(value, value_ref)
    torch.testing.assert_close(data.grad, data_ref.grad)


def _check_photonic_gates():
    circuit = dq.DistributedQumodeCircuit(4, [1, 0, 0, 0], cutoff=2)
    reference = dq.QumodeCircuit(4, [1, 0, 0, 0], cutoff=2, basis=False)
    for cir in (circuit, reference):
        for wires in ([0, 1], [1, 2], [2, 3], [0, 3]):
            cir.bs(wires, [0.27, -0.19])
    _assert_state_matches(circuit(), reference())
    for cir in (circuit, reference):
        cir.set_hardware_model(dqp.HardwareModel(seed=17).gaussian(sigma=0.02))
    _assert_state_matches(circuit(), reference())
    # A double-precision gate on a rank wire also needs a double-precision receive buffer.
    for cir in (circuit, reference):
        cir.ps(0, torch.tensor(0.35, dtype=torch.double))
    _assert_state_matches(circuit(), reference())


def _check_photonic_moments():
    # The two shards have unequal weights and their sum is not one.
    initial = [(0.25j, [0, 0, 1]), (0.5, [0, 1, 1]), (0.75, [1, 0, 0]), (0.125j, [1, 1, 1])]
    circuit = dq.DistributedQumodeCircuit(3, initial, cutoff=2).double()
    reference = dq.QumodeCircuit(3, initial, cutoff=2, basis=False).double()
    state = circuit()
    local = state.amps.requires_grad_()
    # An empty circuit must leave a caller's differentiable shard intact.
    assert not circuit(state=state).amps.requires_grad
    assert circuit(state=state, with_grad=True).amps is local
    dense = reference().requires_grad_()
    before = local.detach().clone()

    def readout(cir):
        wires = [2, 0]
        rows = [(0, 0), (1, 2), (3, 0), (2, 2), (0, 1), (1, 2)]
        return (
            *cir.photon_number_mean_var(wires),
            *cir.photon_number_moments(wires),
            *cir.photon_number_moments(centered=False, normalize=False),
            *cir.photon_number_moments(wires, normal_ordered=True),
            cir.photon_number_moments([0], powers=[(1,)], centered=True, normalize=False),
            cir.photon_number_moments(wires, powers=rows),
            cir.photon_number_moments(wires, powers=rows, centered=True, normalize=False),
            cir.photon_number_moments(wires, powers=rows, normal_ordered=True),
        )

    for actual, expected in zip(readout(circuit), readout(reference), strict=True):
        torch.testing.assert_close(actual, expected)
        grad = torch.autograd.grad(actual.sum(), local, retain_graph=True)[0]
        grad_ref = torch.autograd.grad(expected.sum(), dense, retain_graph=True)[0]
        torch.testing.assert_close(grad, grad_ref.reshape(state.world_size, *local.shape)[state.rank])
    torch.testing.assert_close(local, before)

    # Empty shards take part in every reduction. Only a globally zero weight is invalid.
    vacuum = dq.DistributedQumodeCircuit(1, 'vac', cutoff=2)
    shard = vacuum()
    cov, mean = vacuum.photon_number_moments()
    assert mean.item() == cov.item() == 0
    shard.amps.zero_()
    with pytest.raises(ValueError, match='positive state weight'):
        vacuum.photon_number_moments()
    assert vacuum.photon_number_moments(powers=[(3,)], centered=True, normalize=False).item() == 0

    # Initially only rank zero has support. Both ranks contribute after the first beam splitter.
    amplitudes = torch.tensor([0.7, -0.3j, 0.15], dtype=torch.cdouble, requires_grad=True)
    data = torch.tensor([0.37, 0.21, -0.48, 0.26], dtype=torch.double, requires_grad=True)
    terms = [(amplitudes[0], [0, 0, 1]), (amplitudes[1], [0, 1, 0]), (amplitudes[2], [0, 1, 1])]
    circuit = dq.DistributedQumodeCircuit(3, terms, cutoff=2)
    reference = dq.QumodeCircuit(3, terms, cutoff=2, basis=False)

    for cir in (circuit, reference):
        cir.bs([0, 2], encode=True)
        cir.bs([1, 2], encode=True)
        cir.bs([0, 1], [0.29, -0.13])
        cir.double()

    def loss(cir, **kwargs):
        cir(data, **kwargs)
        total = sum(value.sum() for value in readout(cir))
        cir(-data, **kwargs)
        return total + cir.photon_number_moments([2, 0], powers=[(2, 1)], centered=True).sum()

    with torch.inference_mode():
        assert not circuit(data, with_grad=True).amps.requires_grad
    actual, expected = loss(circuit, with_grad=True), loss(reference)
    # The opt-in is per call. Inference must preserve both pending graphs.
    assert not circuit(data).amps.requires_grad
    torch.testing.assert_close(actual, expected)
    grad = torch.autograd.grad(actual, (amplitudes, data))
    grad_ref = torch.autograd.grad(expected, (amplitudes, data))
    torch.testing.assert_close(grad, grad_ref)


def _check_photonic_swaps():
    # Infer one dtype on every rank, including ranks without an occupied basis state.
    a = torch.tensor(0.6, dtype=torch.float32)
    b = torch.tensor(0.8j, dtype=torch.cdouble)
    state = dq.DistributedFockState([(a, [0, 0, 0, 0]), (b, [1, 0, 0, 0])], cutoff=2)
    expected = torch.zeros([2] * 4, dtype=torch.cdouble)
    expected[0, 0, 0, 0], expected[1, 0, 0, 0] = a, b
    assert state.buffer.dtype == expected.dtype
    _assert_state_matches(state, expected)
    photonic_swap(state, 0, 3)
    _assert_state_matches(state, expected.transpose(0, 3))

    # Exercise exchanges between two rank digits as well as local/global swaps.
    generator = torch.Generator().manual_seed(917)
    expected = torch.randn([2] * 4, dtype=torch.cdouble, generator=generator)
    expected /= expected.norm()
    state = dq.DistributedFockState([1, 0, 0, 0], nmode=4, cutoff=2).to(torch.double)
    state.amps.copy_(expected.reshape(-1).chunk(state.world_size)[state.rank].reshape(state.amps.shape))
    for target1, target2 in ((0, 1), (2, 3), (2, 3), (0, 3), (1, 2), (0, 1)):
        photonic_swap(state, target1, target2)
        expected = expected.transpose(3 - target1, 3 - target2).contiguous()
        _assert_state_matches(state, expected)

    if state.nmode_global == 2:
        # With no local modes, the exchange must preserve a scalar shard.
        scalar = dq.DistributedFockState([1, 0], cutoff=2)
        photonic_swap(scalar, 0, 1)
        assert scalar.amps.ndim == 0 and scalar.amps.item() == int(scalar.rank == 1)


def _check_measurements():
    bits = [1, 0, 0, 1]
    qubit = dq.DistributedQubitCircuit(4)
    qubit.x(0)
    qubit.x(3)
    photonic = dq.DistributedQumodeCircuit(4, bits, cutoff=2)
    for circuit in (qubit, photonic):
        state = circuit()
        original = state.amps.clone()
        buffer = state.buffer.clone()
        for nwires in range(1, 5):
            for wires in combinations(range(4), nwires):
                # Match dense measurement's ascending wire order, even for an unsorted request.
                result = circuit.measure(shots=16, with_prob=True, wires=list(reversed(wires)))
                torch.testing.assert_close(state.amps, original)
                torch.testing.assert_close(state.buffer, buffer)
                if state.rank == 0:
                    actual = {}
                    for key, (count, prob) in result.items():
                        if not isinstance(key, str):
                            key = key.state.tolist()
                        actual[tuple(map(int, key))] = (count, float(prob))
                    assert actual == {tuple(bits[wire] for wire in wires): (16, 1.0)}
                else:
                    assert result == {}

    # Full counts need only reach rank zero when probabilities are omitted.
    assert qubit.measure(shots=3) == ({'1001': 3} if dist.get_rank() == 0 else {})

    nglobal = photonic.init_state.nmode_global
    if nglobal > 1:
        # Omit the first rank digit. Even with one shot both shards contribute
        # to the same outcome, for scalar shards and for a mixed rank/local readout.
        for nlocal in (0, 1):
            nmode = nglobal + nlocal
            record = [1] + [0] * (nmode - 2)
            terms = [(0.6, [0, *record]), (0.8, [1, *record])]
            pair = dq.DistributedQumodeCircuit(nmode, terms, cutoff=2)
            pair()
            result = pair.measure(shots=1, wires=list(range(1, nmode)), with_prob=True)
            if dist.get_rank() == 0:
                count, prob = result[dq.FockState(record)]
                assert count == 1 and prob.item() == pytest.approx(1.0)
            else:
                assert result == {}
    # Span multiple probability blocks when tracing out the local modes.
    _check_photonic_sampling_grad(nglobal + 9)


def _check_photonic_sampling_grad(nmode):
    # Exercise compact marginals and sampling conditional on the rank on one graph.
    circuit = dq.DistributedQumodeCircuit(nmode, [1] * (nmode - 1) + [0], cutoff=2)
    circuit.bs([0, nmode - 1], encode=True)
    x = torch.tensor([0.37, 0.21], dtype=torch.double, requires_grad=True)
    state = circuit(x, with_grad=True)
    amps = state.amps
    original = amps.detach().clone()
    buffer = state.buffer.clone()
    prob = x[0].detach().sin().square()
    for wires in (None, [nmode - 1], [0], list(range(1, nmode))):
        with torch.set_grad_enabled(wires is None):
            result = circuit.measure(shots=32, wires=wires, with_prob=True)
        assert state.amps is amps
        torch.testing.assert_close(state.amps, original)
        torch.testing.assert_close(state.buffer, buffer)
        if state.rank == 0:
            assert sum(count for count, _ in result.values()) == 32
            for key, (_, p) in result.items():
                assert not p.requires_grad
                at_last = key.state[0] == 0 if wires == [0] else key.state[-1] == 1
                torch.testing.assert_close(p, prob if at_last else 1 - prob)
        else:
            assert result == {}
    moment = circuit.photon_number_moments([nmode - 1], powers=[(1,)]).sum()
    torch.testing.assert_close(moment, prob)
    torch.testing.assert_close(torch.autograd.grad(moment, x)[0], torch.stack([(2 * x[0]).sin(), x[1] * 0]))


def _distributed_worker(rank, world_size, init_method, check):
    torch.set_num_threads(1)
    dist.init_process_group(
        'gloo', init_method=init_method, rank=rank, world_size=world_size, timeout=timedelta(seconds=30)
    )
    exchange = dist.all_to_all_single

    def exchange_without_overlap(output, input, *args, **kwargs):  # noqa: A002
        if input.numel() and output.numel():
            assert input.is_contiguous() and output.is_contiguous()
            assert input.untyped_storage().data_ptr() != output.untyped_storage().data_ptr(), (
                'Receiving must not overwrite amplitudes that are still being sent'
            )
        return exchange(output, input, *args, **kwargs)

    # Aliased communication can succeed by chance; enforce the buffer invariant as well as numerical accuracy.
    dist.all_to_all_single = exchange_without_overlap
    try:
        check()
    finally:
        dist.all_to_all_single = exchange
        dist.destroy_process_group()


def _run_distributed(tmp_path, world_size, check):
    # A fresh file store avoids fixed-port collisions and also works under pytest-xdist.
    mp.spawn(
        _distributed_worker,
        args=(world_size, (tmp_path / 'rendezvous').as_uri(), check),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.parametrize('world_size', [2, 4])
@pytest.mark.parametrize(
    'check',
    [_check_qubit_swaps, _check_qubit_gates, _check_photonic_gates, _check_photonic_swaps],
    ids=['qubit_swaps', 'qubit_gates', 'photonic_gates', 'photonic_swaps'],
)
def test_distributed(tmp_path, world_size, check):
    _run_distributed(tmp_path, world_size, check)


def test_distributed_photonic_moments(tmp_path):
    _run_distributed(tmp_path, 2, _check_photonic_moments)


@pytest.mark.parametrize('world_size', [2, 4, 8])
def test_distributed_measurements(tmp_path, world_size):
    _run_distributed(tmp_path, world_size, _check_measurements)
