"""Public M1.1 behavior, including accuracy checks independent of the adaptive solver."""

import copy
import io
import math

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec import GKPResource, bargmann_to_bosonic, bosonic_to_bargmann, gkp_quality

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
LABELS = ['0', '1', '+', '-', '+i', '-i']


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('db', [8, 10, 12, 15])
def test_accuracy_against_oscillator_basis(device, db):
    eps = math.atanh(10 ** (-db / 10))
    r = GKPResource(
        '+i',
        backend='auto',
        squeezing_db=torch.tensor(float(db), device=device),
        target_accuracy=1e-7,
        max_memory='8GB',
    )
    # Compare against high-order damped Hermite coefficients. This calculation
    # never constructs either a Bargmann kernel or a Wigner grid.
    index = torch.arange(-20, 21, dtype=torch.double)
    x = math.sqrt(math.pi) * index
    waves = [math.pi**-0.25 * torch.exp(-x.square() / 2)]
    waves.append(math.sqrt(2) * x * waves[0])
    for n in range(1, 767):
        waves.append((math.sqrt(2) * x * waves[n] - math.sqrt(n) * waves[n - 1]) / math.sqrt(n + 1))
    numbers = torch.arange(len(waves), dtype=torch.double)
    coeff = torch.stack(waves).to(torch.cdouble) @ (1j ** index.remainder(2))
    prob = (coeff * torch.exp(-eps * numbers)).abs().square()
    prob /= prob.sum()
    mean = prob @ numbers
    var = prob @ (numbers - mean).square()
    info = r.quality()
    assert info['photon_mean'].device.type == device
    assert abs(info['photon_mean'].item() - mean.item()) < 1e-7
    assert abs(info['photon_var'].item() - var.item()) < 1e-7
    assert r.metadata['estimated_error'] <= 1e-7
    assert r.backend == ('bosonic' if db == 15 else 'bargmann')
    if db == 15:
        assert 'target_accuracy' in r.metadata['fallback'][0]
        with pytest.raises(ValueError, match='target_accuracy'):
            GKPResource('+i', backend='bargmann', squeezing_db=db, target_accuracy=1e-7)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('units', [(1.0, 2**-0.5), (2.0, 0.5)])
def test_native_loss_batch_and_bridge(device, units, monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', units[0])
    monkeypatch.setattr(dqp, 'kappa', units[1])
    level = torch.tensor(10.0, device=device)
    labels = LABELS + [(0.8, 0.3)]
    opts = dict(squeezing_db=level, orthonormalize=True, amp_cutoff=1e-8, backend='auto')
    ket = GKPResource.batch(labels, **opts)
    grid = GKPResource.batch(labels, task='gaussian', **opts)
    assert isinstance(grid.state, dqp.BosonicState)
    assert isinstance(ket.state, dqp.BargmannState) and not ket.state.den_mat
    torch.testing.assert_close(grid.quality(), ket.quality(), atol=1e-8, rtol=0)
    rho = grid.to_dm().to_fock(8)
    v = ket.state.to_fock(8)
    torch.testing.assert_close(rho, v[:, :, None] * v.conj()[:, None, :], atol=1e-8, rtol=0)
    results = []
    for r in (grid, ket):
        circuit = dqp.QumodeCircuit(1, r.for_circuit(loss=True))
        assert circuit.backend == r.backend
        circuit.ps(0, 0.12)
        circuit.loss_t(0, 0.92)
        circuit.to(device=device, dtype=torch.double)
        circuit()
        results.append(circuit.photon_number_mean_var())
    assert ket.conversions[-1][2] == 'loss' and not ket.state.den_mat
    torch.testing.assert_close(*results, atol=1e-7, rtol=0)


@pytest.mark.parametrize('device', DEVICES)
def test_differentiable_bosonic_and_grid_branch(device):
    # Rebuild each source at every step. Only index geometry can be reused.
    for theta in (0.0, 1.1):
        x = torch.tensor([theta, 0.7, 9.7], device=device, dtype=torch.double, requires_grad=True)
        gradients = []
        for backend in ('bargmann', 'bosonic'):
            r = GKPResource((x[0], x[1]), squeezing_db=x[2], amp_cutoff=1e-8, backend=backend, orthonormalize=True)
            q = r.quality()
            loss = q['stabilizers'].real.sum() + 0.03 * q['photon_var'].sum() + q['photon_mean'].sum()
            gradients.append(torch.autograd.grad(loss, x)[0])
        torch.testing.assert_close(*gradients, atol=1e-8, rtol=0)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('backend', ['bargmann', 'bosonic'])
def test_grid_keeps_zero_coefficients_with_forward_tangents(device, backend):
    def energy(theta):
        grid = GKPResource((theta, 0.0), squeezing_db=4.5, backend=backend, amp_cutoff=1e-6)
        return grid.quality()['photon_mean'].sum()

    zero = torch.zeros((), device=device, dtype=torch.double)
    _, slope = torch.func.jvp(energy, (zero,), (torch.ones_like(zero),))
    expected = (energy(zero + 1e-6) - energy(zero - 1e-6)) / 2e-6
    assert expected.abs() > 0.1
    torch.testing.assert_close(slope, expected, atol=1e-8, rtol=0)


def test_preserve_native_and_explicit_conversion():
    source = dqp.GKPState(0.7, 0.1, epsilon=0.1).to(torch.double)
    r = GKPResource(source, backend='auto')
    assert r.state is source and r.for_circuit(loss=True) is source and r.conversions == []
    assert GKPResource(source).backend == 'bargmann'
    bridged = GKPResource(source, backend='auto', task='fock')
    assert bridged.backend == 'bargmann' and bridged.state.den_mat
    assert r.estimate_dm_bytes() == bridged.state.estimate_dm_bytes()
    with pytest.raises(MemoryError):
        r.to_dm(max_memory=1)
    assert not r.conversions
    torch.testing.assert_close(r.quality(), bridged.quality(), atol=1e-5, rtol=1e-5)
    aux = dqp.BargmannState([1])
    assert GKPResource(aux, backend='auto').state is aux
    with pytest.raises(ValueError, match='Auxiliary'):
        GKPResource(aux, backend='bosonic')


def test_grid_calibration_survives_conversion_and_checkpoint():
    r = GKPResource('qunaught', squeezing_db=10, cutoff=24, max_memory='4MiB')
    expected = r.quality()
    assert expected['squeezing_db'].min() > 9.9
    for state in (r.state, r.to_dm('test')):
        torch.testing.assert_close(gkp_quality(state), expected)
        torch.testing.assert_close(GKPResource(state, backend='auto').quality(), expected)
    buf = io.BytesIO()
    torch.save(r.state_dict(), buf)
    buf.seek(0)
    other = GKPResource('0', squeezing_db=13)
    other.load_state_dict(torch.load(buf, weights_only=True))
    assert other.metadata['label'] == 'qunaught' and other.state.cutoff == 24
    assert other.conversions == r.conversions and other.state._max_memory == 4 * 1024**2
    torch.testing.assert_close(other.quality(), expected)
    r = GKPResource('qunaught', squeezing_db=8, backend='bosonic')
    wrapped = bargmann_to_bosonic(bosonic_to_bargmann(r.state))
    torch.testing.assert_close(GKPResource(wrapped, backend='auto').quality(), r.quality())


def test_checkpoint_event_rates_and_legacy():
    r = GKPResource(dqp.BargmannState([1]), probability=0.25, event=(1,))
    bare = GKPResource(dqp.BargmannState([1]))
    raw = bare.state_dict()
    bare.load_state_dict(r.state_dict())
    assert bare.probability.item() == 0.25 and bare.metadata['event'] == (1,)
    bare.load_state_dict(raw)
    assert bare.probability is None
    raw.pop('_extra_state')
    with pytest.warns(UserWarning, match='Legacy'):
        bare.load_state_dict(raw)


def test_accuracy_limits_and_invalid_options():
    with pytest.raises(ValueError, match='epsilon_reg'):
        GKPResource('0', backend='bosonic')
    with pytest.raises(ValueError, match='conflict'):
        GKPResource('0', squeezing_db=10, backend='bosonic', force_bargmann=True)
    with pytest.raises(ValueError, match='backend'):
        GKPResource('0', squeezing_db=10, backend='unknown')
    with pytest.raises(ValueError, match='target_accuracy'):
        GKPResource('0', squeezing_db=10, target_accuracy=0)
    with pytest.raises(ValueError, match='qubit'):
        GKPResource.batch(['0', 'qunaught'], squeezing_db=10)
    with pytest.raises(MemoryError):
        GKPResource('+i', squeezing_db=10, backend='auto', max_memory='1B')
    compact = GKPResource('+i', squeezing_db=10, backend='auto', task='gaussian', max_memory='1KiB')
    assert compact.backend == 'bargmann' and compact.metadata['fallback']
    with pytest.raises(MemoryError):
        compact.for_circuit(loss=True)
    assert torch.isfinite(compact.quality()['stabilizers']).all()
    with pytest.raises(ValueError, match='normalized'):
        GKPResource(dqp.BosonicState([torch.eye(2), torch.zeros(2, 1), [0.8]]), backend='auto')


def test_no_grid_fast_path_after_gate_and_no_budget_leakage():
    r = GKPResource('+i', squeezing_db=10)
    limited = GKPResource(r.state, backend='auto', max_memory='32KiB', frequencies=(1.0, 2.0))
    assert r.state._max_memory is None and limited.state._max_memory == 32 * 1024
    assert limited.state._gkp_frequencies != r.state._gkp_frequencies
    circuit = dqp.QumodeCircuit(1, r.state)
    circuit.ps(0, 0.2)
    circuit.to(torch.double)
    out = circuit()
    assert not getattr(out, '_gkp_grid', False)
    torch.testing.assert_close(gkp_quality(out), gkp_quality(out.to_dm()))


def test_metadata_snapshot_and_units(monkeypatch):
    x = torch.tensor([0.4, -0.7], requires_grad=True)
    r = GKPResource((x[0], x[1]), squeezing_db=10, backend='bosonic')
    saved = copy.deepcopy(r.state_dict())
    expected = x.detach().clone()
    with torch.no_grad():
        x.add_(1)
    torch.testing.assert_close(torch.stack(r.metadata['label']), expected)
    assert not saved['_extra_state']['metadata']['label'][0].requires_grad
    monkeypatch.setattr(dqp, 'hbar', 2 * dqp.hbar)
    for method in (r.quality, r.for_circuit, r.to_dm):
        with pytest.raises(ValueError, match='units changed'):
            method()


def test_adaptive_cutoff_can_refine_coarse_inputs():
    state = GKPResource('1', squeezing_db=10, amp_cutoff=0.99, target_accuracy=1e-7)
    assert state.metadata['estimated_error'] <= 1e-7
    assert state.metadata['amp_cutoff'] < 0.99


def test_checkpoint_with_broadcast_covariance():
    def prepare(phi):
        return GKPResource(dqp.GKPState(0.7, phi, amp_cutoff=1e-6).to(torch.double))

    source, target = prepare(0.2), prepare(-0.2)
    target.load_state_dict(source.state_dict())
    torch.testing.assert_close(source.state.to_fock(8), target.state.to_fock(8))


def test_low_budget_grid_norm_rewrap_and_scaling():
    r = GKPResource('qunaught', squeezing_db=10, max_memory='1KiB')
    wrapped = GKPResource(r.state, backend='auto')
    torch.testing.assert_close(wrapped.quality(), r.quality())
    with pytest.raises(MemoryError):
        r.to_dm()
    # Verify the actual overlap is computed even for a modified ket coefficient.
    r.state.coeff_c = r.state.coeff_c * (1.3 + 0.5j)
    torch.testing.assert_close(r.state.norm(), torch.tensor([1.94], dtype=torch.double))
    with pytest.raises(ValueError, match='normalized'):
        GKPResource(r.state)


def test_frequencies_follow_bare_conversions():
    grid = GKPResource('qunaught', backend='bosonic', squeezing_db=10)
    expected = grid.quality()
    for state in (grid.to_dm(), bosonic_to_bargmann(grid.state), GKPResource(grid.state).state):
        torch.testing.assert_close(gkp_quality(state), expected)
    with pytest.raises(ValueError, match='frequencies'):
        gkp_quality(grid.state, frequencies=(1.0, -1.0))


@pytest.mark.parametrize('legacy', [False, True])
def test_rotated_checkpoint_does_not_reuse_position_comb(legacy):
    target = GKPResource('+i', squeezing_db=10)
    circuit = dqp.QumodeCircuit(1, target.state)
    circuit.ps(0, 0.37)
    rotated = circuit.to(torch.double)()
    if legacy:
        record = GKPResource(rotated).state_dict()
        record.pop('_extra_state')
        with pytest.warns(UserWarning, match='Legacy'):
            target.load_state_dict(record)
    else:
        target.state.load_state_dict(rotated.state_dict())
    torch.testing.assert_close(target.state.norm(), rotated.norm())
    torch.testing.assert_close(target.quality(), gkp_quality(rotated))
    torch.testing.assert_close(target.state.photon_number_mean_var(), rotated.photon_number_mean_var())


def test_qunaught_calibration_on_mode_and_batch_operations():
    state = GKPResource('qunaught', squeezing_db=10).state
    expected = gkp_quality(state)
    for same in (state.reorder([0]), state._select_batch(0), state._cat_batch([state, state])._select_batch(1)):
        torch.testing.assert_close(gkp_quality(same), expected)


def test_checkpoint_rejects_unsafe_cast_before_changing_target():
    source = GKPResource('+i', squeezing_db=15)
    a = torch.zeros_like(source.state.mat_a, dtype=torch.cfloat)
    poly = dqp.BargmannPolyExp(a, a[..., 0].clone(), a[..., 0, 0] + 1 / a.shape[1])
    target = GKPResource(dqp.BargmannState(poly))
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ValueError, match='double precision'):
        target.load_state_dict(source.state_dict())
    assert target.metadata == before['_extra_state']['metadata']
    torch.testing.assert_close(target.state.mat_a, before['state.mat_a'])
    # assign=True keeps the checkpoint dtype instead of casting to the receiver.
    target.load_state_dict(source.state_dict(), assign=True)
    assert target.state.mat_a.dtype == torch.cdouble
    torch.testing.assert_close(target.state.norm(), source.state.norm())


def test_characteristic_backend_respects_budget_and_explicit_choice(monkeypatch):
    from deepquantum.photonic.qec import GKPProduct, _lattice

    kwargs = dict(squeezing_db=10, task='characteristic', amp_cutoff=1e-6)
    direct = GKPResource('+i', **kwargs)
    assert direct.backend == 'bosonic'
    monkeypatch.setattr(_lattice, '_sites', lambda *args: pytest.fail('unexpected lattice allocation'))
    compact = GKPResource('+i', max_memory='1KiB', **kwargs)
    assert compact.backend == 'bargmann' and compact.metadata['fallback']
    assert GKPResource('+i', backend='bargmann', **kwargs).backend == 'bargmann'
    k = [0.3, -0.1]
    torch.testing.assert_close(GKPProduct(compact).characteristic(k), GKPProduct(direct).characteristic(k))
