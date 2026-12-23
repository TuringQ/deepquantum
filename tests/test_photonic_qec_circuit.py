"""Preserve QEC calibration and exact loss derivatives across native circuit calls."""

import gc
import weakref

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec import GKPResource, bosonic_to_bargmann, circuit_output, gkp_quality

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('backend', ['bosonic', 'bargmann'])
@pytest.mark.parametrize('override', [False, True])
def test_circuit_output_batched_loss_gradients(device, backend, override):
    # A coherent input remains coherent with <n> = |alpha|^2 T1 T2.
    # Each stage has a different fully attenuated batch element.
    first = dqp.QumodeCircuit(1, 'vac', backend=backend, den_mat=True)
    first.d(0, 0.5, 0.0)
    first.loss_t(0, inputs=0.5, encode=True)
    t1 = torch.tensor([[0.0], [0.52], [0.5]], dtype=torch.double, device=device, requires_grad=True)
    t2 = torch.tensor([[0.6], [0.0], [0.4]], dtype=torch.double, device=device, requires_grad=True)
    first.to(device=device, dtype=torch.double)(t1)
    intermediate = circuit_output(first)
    second = (
        dqp.QumodeCircuit(1, 'vac', backend=backend, den_mat=True) if override else dqp.QumodeCircuit(1, intermediate)
    )
    second.loss_t(0, inputs=0.5, encode=True)
    second.to(device=device, dtype=torch.double)(t2, state=intermediate if override else None)
    out = circuit_output(second)
    photons = gkp_quality(out)['photon_mean'].sum()
    torch.testing.assert_close(photons, (0.25 * t1 * t2).sum(), atol=1e-12, rtol=0)
    grads = torch.autograd.grad(photons, (t1, t2))
    torch.testing.assert_close(grads, (0.25 * t2, 0.25 * t1), atol=1e-12, rtol=0)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('backend', ['bosonic', 'bargmann'])
@pytest.mark.parametrize('override', [False, True])
def test_circuit_output_reference_frequencies(device, backend, override):
    source = GKPResource('qunaught', squeezing_db=8, backend=backend, cutoff=20, max_memory='1MiB').to(device)
    circuit = dqp.QumodeCircuit(1, 'vac', backend=backend) if override else dqp.QumodeCircuit(1, source.state)
    circuit.ps(0, 0.0)
    circuit.to(device=device, dtype=torch.double)(state=source.state if override else None)
    out = circuit_output(circuit)
    assert out is not source.state and out is not circuit.state
    assert out.cutoff == 20 and out._max_memory == source.max_memory and out._gkp_finite
    if backend == 'bargmann':
        assert not out._is_gkp_grid()
        assert source.state._is_gkp_grid()
    torch.testing.assert_close(gkp_quality(out)['stabilizers'], source.quality()['stabilizers'])
    if override:
        circuit()
        vacuum = circuit_output(circuit)
        assert not hasattr(vacuum, '_gkp_frequencies')
        assert not vacuum._gkp_finite and vacuum._max_memory is None


@pytest.mark.parametrize('backend', ['bosonic', 'bargmann'])
def test_circuit_output_calibration_belongs_to_this_run(backend):
    """Keep calibration after the resource is released, without tagging the native circuit."""
    cir = dqp.QumodeCircuit(1, 'vac', backend=backend)
    cir.ps(0, 0.0)
    cir.double()
    units = dqp.hbar, dqp.kappa
    for label in ('qunaught', '0', 'qunaught'):
        src = GKPResource(label, squeezing_db=8, backend=backend, cutoff=18, max_memory='1MiB')
        reference = src.quality()['stabilizers'].detach()
        owner = weakref.ref(src.state)
        cir(state=src.state)
        del src
        gc.collect()
        assert owner() is None
        state = circuit_output(cir)
        assert state.cutoff == 18 and state._max_memory == 2**20
        torch.testing.assert_close(gkp_quality(state)['stabilizers'], reference)
        assert not hasattr(cir, '_input_reference')
        if backend == 'bosonic':
            assert not any(hasattr(t, '_quadrature_scale') for t in cir.state)
    assert (dqp.hbar, dqp.kappa) == units


def test_circuit_output_does_not_guess_grid_from_a_copy():
    src = GKPResource('qunaught', squeezing_db=8, backend='bosonic', cutoff=18)
    cir = dqp.QumodeCircuit(1, src.state)
    cir.ps(0, 0.0)
    copied = [x.clone() for x in (src.state.cov, src.state.mean, src.state.weight)]
    cir.double()(state=copied)
    unlabelled = circuit_output(cir)
    assert not hasattr(unlabelled, '_gkp_frequencies')
    explicit = circuit_output(cir, source=src)
    torch.testing.assert_close(gkp_quality(explicit)['stabilizers'], src.quality()['stabilizers'])


def test_circuit_output_override_keeps_native_calibration_and_strictest_budget():
    source = GKPResource('qunaught', squeezing_db=8, backend='bosonic', cutoff=20)
    state = source.state
    native = dqp.BosonicState([state.cov, state.mean, state.weight], cutoff=20)
    native._gkp_frequencies = state._gkp_frequencies
    native._max_memory = 4096
    circuit = dqp.QumodeCircuit(1, 'vac', backend='bosonic')
    circuit.ps(0, 0.0)
    circuit.double()(state=native)
    # The native backend returns only tensors. Supply the original state when
    # custom readout metadata lives exclusively on that input object.
    calibrated = circuit_output(circuit, input_state=native)
    torch.testing.assert_close(gkp_quality(calibrated)['stabilizers'], source.quality()['stabilizers'])
    square = GKPResource('0', squeezing_db=8, backend='bosonic', max_memory='1MiB')
    explicit = circuit_output(circuit, input_state=native, source=square)
    assert explicit._gkp_frequencies == square.state._gkp_frequencies
    assert explicit._max_memory == calibrated._max_memory == native._max_memory
    with pytest.raises(ValueError, match='actual state'):
        circuit_output(circuit, input_state=square.state)


def test_circuit_output_cannot_override_incompatible_input_units(monkeypatch):
    source = GKPResource('qunaught', squeezing_db=8, backend='bosonic')
    monkeypatch.setattr(dqp, 'hbar', 2 * dqp.hbar)
    circuit = dqp.QumodeCircuit(1, 'vac', backend='bosonic')
    circuit.ps(0, 0.0)
    circuit.double()(state=source.state)
    with pytest.raises(ValueError, match='units changed'):
        circuit_output(circuit, source=circuit.init_state)


@pytest.mark.parametrize('use_resource', [True, False])
def test_circuit_output_explicit_source_and_budget(use_resource):
    original = GKPResource('qunaught', squeezing_db=8, backend='bosonic', cutoff=20)
    source = GKPResource(original.state, backend='bosonic', max_memory=original.estimate_dm_bytes() - 1)
    circuit = dqp.QumodeCircuit(1, 'vac', backend='bosonic')
    circuit.ps(0, 0.0)
    circuit.double()(state=source.state)
    out = circuit_output(circuit, source=source if use_resource else source.state)
    assert out.cutoff == 20 and out._gkp_scale == source.state._gkp_scale
    torch.testing.assert_close(gkp_quality(out)['stabilizers'], source.quality()['stabilizers'])
    with pytest.raises(MemoryError, match='max_memory'):
        bosonic_to_bargmann(out)


def test_circuit_output_keeps_stricter_density_budget():
    source = GKPResource('qunaught', squeezing_db=8, backend='bargmann', cutoff=20, max_memory='1MiB')
    density = source.to_dm(max_memory='128KiB')
    circuit = dqp.QumodeCircuit(1, 'vac', backend='bargmann', den_mat=True)
    circuit.ps(0, 0.0)
    circuit.double()(state=density)
    out = circuit_output(circuit, source=source)
    assert out.den_mat and out.cutoff == 20 and out._max_memory == 128 * 1024
    torch.testing.assert_close(gkp_quality(out)['stabilizers'], source.quality()['stabilizers'])


def test_circuit_output_keeps_protected_weights():
    ket = GKPResource('0', squeezing_db=9, amp_cutoff=0.15, backend='bargmann')
    initial = GKPResource(ket.state, backend='bosonic')
    circuit = dqp.QumodeCircuit(1, initial.state)
    circuit.ps(0, 0.0)
    circuit.double()()
    with pytest.raises(ValueError, match='weights would underflow'):
        circuit_output(circuit).float()
    assert initial.state.weight.dtype == torch.cdouble


def test_circuit_output_rejects_missing_or_incompatible_results(monkeypatch):
    circuit = dqp.QumodeCircuit(1, 'vac', backend='bosonic', cutoff=2)
    circuit.ps(0, 0.0)
    with pytest.raises(ValueError, match='state mode'):
        circuit_output(circuit)
    gaussian = dqp.QumodeCircuit(1, 'vac', backend='gaussian', cutoff=2)
    gaussian.ps(0, 0.0)
    gaussian()
    with pytest.raises(ValueError, match='state mode'):
        circuit_output(gaussian)
    circuit()
    with pytest.raises(TypeError, match='source'):
        circuit_output(circuit, source='vac')
    monkeypatch.setattr(dqp, 'hbar', 2 * dqp.hbar)
    with pytest.raises(ValueError, match='units changed'):
        circuit_output(circuit)
