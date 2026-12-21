"""GKP source preparation, optical readout and post-selection contracts."""

import math

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec import GKPResource, IdealGKPState, QECBargmannState, gkp_bell


@pytest.fixture(autouse=True)
def canonical_units(monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', 1.0)
    monkeypatch.setattr(dqp, 'kappa', 2**-0.5)


@pytest.mark.parametrize(
    ('label', 'logical'),
    [('0', [1, 0]), ('1', [0, 1]), ('+', [1, 1]), ('-', [1, -1]), ('+i', [1, 1j]), ('-i', [1, -1j])],
)
def test_six_states(label, logical):
    target = torch.tensor(logical, dtype=torch.cdouble)
    target /= torch.linalg.vector_norm(target)
    ideal = GKPResource(label)
    assert isinstance(ideal.state, IdealGKPState)
    torch.testing.assert_close(ideal.state.logical_dm, torch.outer(target, target.conj()))
    assert ideal.quality()['photon_mean'] is None
    state = GKPResource(label, squeezing_db=10, cutoff=48).state
    assert not state.den_mat
    torch.testing.assert_close(state.norm(), torch.ones(1, dtype=torch.double))
    # Independent Fock reference: evaluate oscillator eigenfunctions at the ideal
    # comb, then multiply Fock coefficient n by exp(-epsilon*n).
    n = torch.arange(-7, 8)
    x = math.sqrt(math.pi) * n.double()
    waves = [math.pi ** (-0.25) * (-x.square() / 2).exp()]
    waves.append(math.sqrt(2) * x * waves[0])
    for i in range(1, 47):
        waves.append((math.sqrt(2) * x * waves[i] - math.sqrt(i) * waves[i - 1]) / math.sqrt(i + 1))
    reference = torch.stack(waves).to(torch.cdouble) @ target[n.remainder(2)]
    reference *= torch.exp(-math.atanh(0.1) * torch.arange(48, dtype=torch.double))
    actual = state.to_fock()[0]
    torch.testing.assert_close(actual / actual.norm(), reference / reference.norm(), atol=1e-10, rtol=1e-9)


def test_finite_orthogonal_basis_and_bloch():
    def encode(state):
        return GKPResource(state, squeezing_db=8, amp_cutoff=1e-8, orthonormalize=True).state.to_fock(100)[0]

    zero, one = encode('0'), encode('1')
    assert torch.vdot(zero, one).abs() < 1e-7
    for theta, phi in [(0.2, -1.0), (math.pi / 2, math.pi / 2), (1.7, 0.1)]:
        expected = math.cos(theta / 2) * zero + math.sin(theta / 2) * complex(math.cos(phi), -math.sin(phi)) * one
        torch.testing.assert_close(encode((theta, phi)), expected, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(encode((math.pi / 2, -math.pi / 2)), encode('+i'))


def test_bloch_phase_matches_existing_gkp_state():
    # The two preparations truncate different series. Compare low Fock
    # coefficients in double precision, without renormalizing either series.
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.double)
        rng = torch.Generator().manual_seed(1701)
        for theta, phi in torch.rand((3, 2), generator=rng) * math.pi:
            eps = torch.tensor(math.atanh(0.1))
            old = dqp.GKPState(theta, phi, epsilon=eps, amp_cutoff=1e-10)
            rho = dqp.qec.bosonic_to_bargmann(old).to_fock(12)[0]
            ket = GKPResource((theta, phi), epsilon=eps).state.to_fock(12)[0]
            torch.testing.assert_close(rho, torch.outer(ket, ket.conj()), atol=1e-7, rtol=0)
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize('db', [8, 10, 12, 15])
def test_qunaught(db):
    resource = GKPResource('qunaught', squeezing_db=db, epsilon=math.atanh(10 ** (-db / 10)))
    info = resource.quality()
    assert info['stabilizers'].shape == (1, 2)
    assert info['squeezing_db'].min() > db - 0.1
    # A square qunaught is invariant under a quarter turn. The independent
    # envelope cutoff gives a small finite tail.
    fock = resource.state.to_fock(32)[0]
    assert fock[1::2].abs().max() < 1e-12
    assert fock[2::4].abs().max() < 1e-4
    assert not resource.metadata['precision_limited']


def test_regularization_and_density():
    assert GKPResource('qunaught').state.logical_dm is None
    with pytest.raises(ValueError, match='epsilon_reg'):
        GKPResource('0', force_bargmann=True)
    with pytest.raises(ValueError, match='epsilon_reg'):
        GKPResource('0').to_dm()
    energies = []
    for eps in (0.15, 0.1):
        resource = GKPResource('0', force_bargmann=True, epsilon_reg=eps)
        assert resource.metadata['regularized'] and resource.metadata['epsilon'] == eps
        energies.append(resource.quality()['photon_mean'].item())
        dm = resource.to_dm('loss')
        assert dm.den_mat and not resource.state.den_mat
        count = resource.state.polyexp.nlin
        assert resource.conversions == [('ket', 'dm', 'loss', count, count**2)]
        torch.testing.assert_close(dm.norm(), torch.ones(1, dtype=torch.double))
    assert energies[0] < energies[1]


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_trainable_bloch_and_damping(device):
    inputs = torch.tensor([1.4, 0.8, 10.2], dtype=torch.double, device=device, requires_grad=True)

    def evaluate(x):
        resource = GKPResource((x[0], x[1]), squeezing_db=x[2], orthonormalize=True)
        assert resource.state.mat_a.device == x.device
        return resource.state.to_fock(5).real, resource.quality()['photon_mean']

    assert torch.autograd.gradcheck(evaluate, inputs, atol=1e-6)
    assert GKPResource((inputs[0], inputs[1]), squeezing_db=10).state.mat_a.device == inputs.device
    assert GKPResource((1.2, inputs[1])).state.logical_dm.device == inputs.device


@pytest.mark.parametrize('method', ['qunaught_bs', 'controlled'])
def test_bell_preparation(method):
    state = gkp_bell(10, method=method)
    assert state.nmode == 2 and not state.den_mat
    torch.testing.assert_close(state.norm(), torch.ones(1, dtype=torch.double))
    cov, _ = state.quadrature_moments()
    v, _ = GKPResource('0' if method == 'controlled' else 'qunaught', squeezing_db=10).state.quadrature_moments()
    q, p = v[0].diagonal()
    if method == 'controlled':
        # A Fourier-transformed zero and another zero followed by SUM.
        expected = torch.diag(torch.stack([p, q, q, p]))
        s = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, -1], [0, 0, 0, 1]], dtype=torch.double)
        expected = s @ expected @ s.T
    else:
        expected = torch.diag(torch.stack([q, q, p, p]))
        # Ideal beam splitter leaves the joint vacuum amplitude invariant.
        single = GKPResource('qunaught', squeezing_db=10).state.to_fock(2)
        torch.testing.assert_close(state.to_fock(2)[0, 0, 0], single[0, 0] ** 2)
    torch.testing.assert_close(cov[0], expected)


def test_bell_correlations_and_unequal_envelopes():
    # With equal envelopes, passive optics commutes with joint damping. The
    # Fock coefficients of the damped logical Bell pair have Schmidt rank two.
    state = gkp_bell(10, amp_cutoff=1e-8)
    singular = torch.linalg.svdvals(state.to_fock(20)[0])
    assert singular[1] > 0.65 and singular[2] < 1e-10
    unequal = gkp_bell((8, 12))
    assert unequal.quadrature_moments()[0][0, 0, 1].abs() > 0.5
    with pytest.raises(ValueError, match='pair'):
        gkp_bell((10,))


def test_resource_unsafe_downcast_is_atomic():
    resource = GKPResource('0', squeezing_db=10)
    with pytest.raises(ValueError, match='double precision'):
        resource.to(torch.float32)
    torch.testing.assert_close(resource.state.norm(), torch.ones(1, dtype=torch.double))


def test_batched_heralded_inputs():
    data = torch.eye(2, dtype=torch.cdouble)
    resource = GKPResource(dqp.BargmannState(data, nmode=1), probability=[0.4, 0.5])
    quality = resource.quality()
    assert quality['stabilizers'].shape == (2, 2)
    torch.testing.assert_close(quality['photon_mean'], data.real[:, 1:])
    with pytest.raises(ValueError, match='probability'):
        GKPResource(resource.state, probability=torch.ones(3))


def test_asymmetric_resource_quality():
    circuit = dqp.QumodeCircuit(1, 'vac', backend='bargmann')
    circuit.s(0, 0.3, 0.0)
    circuit.to(torch.double)
    quality = GKPResource(circuit()).quality()
    widths = torch.tensor([[-0.3, 0.3]], dtype=torch.double).exp() / math.sqrt(2)
    torch.testing.assert_close(quality['peak_std'], widths, atol=1e-7, rtol=0)


def test_precision_limited_grid():
    with pytest.warns(RuntimeWarning, match='precision'):
        resource = GKPResource('+i', squeezing_db=15, amp_cutoff=1e-8)
    assert resource.metadata['precision_limited']
    assert torch.isfinite(resource.quality()['stabilizers']).all()
    with pytest.warns(RuntimeWarning, match='precision'):
        bell = gkp_bell(15)
    torch.testing.assert_close(bell.norm(), torch.ones(1, dtype=torch.double))
    expected = GKPResource('qunaught', squeezing_db=15).quality()['photon_mean']
    torch.testing.assert_close(bell.photon_number_mean_var()[0], expected.expand(1, 2), atol=1e-6, rtol=0)


@pytest.mark.parametrize('detector', ['pnrd', 'threshold'])
def test_bargmann_heralding(detector):
    circuit = dqp.QumodeCircuit(2, 'vac', backend='bargmann')
    circuit.s2([0, 1], 0.3)
    circuit.to(torch.double)
    circuit()
    state, p = circuit.post_select(0, 1, detector=detector)
    resource = GKPResource(state, event=(1,), probability=p)
    assert resource.state is state and resource.metadata['event'] == (1,)
    torch.testing.assert_close(resource.probability, p)
    quality = resource.quality()
    if detector == 'pnrd':
        assert resource.state.polyexp.aux_shape == (2,)
        assert quality['photon_mean'].item() == pytest.approx(1.0)
        expected = (1 - 2 * math.pi) * math.exp(-math.pi)
        torch.testing.assert_close(quality['stabilizers'], state.coeff_c.new_full((1, 2), expected))
    else:
        assert resource.state.den_mat and resource.to_dm() is state
        assert quality['photon_mean'].item() == pytest.approx(math.cosh(0.3) ** 2)
    follow = dqp.QumodeCircuit(1, resource.state)
    follow.ps(0, 0.2)
    follow.to(torch.double)
    torch.testing.assert_close(follow().norm(), state.norm())
    with pytest.raises(ValueError, match='probability'):
        GKPResource(state, probability=0)


def test_external_input_checks():
    assert GKPResource(dqp.GKPState(0.7, 0.5, epsilon=0.1).to(torch.double)).state.den_mat
    with pytest.raises(ValueError, match='single-mode'):
        GKPResource(dqp.BargmannState(nmode=2))
    with pytest.raises(ValueError, match='normalized'):
        GKPResource(dqp.BargmannState(torch.tensor([0.0, 0.5]), nmode=1))
    with pytest.raises(ValueError, match='positive'):
        GKPResource('0', epsilon=0)
    with pytest.raises(ValueError, match='real'):
        GKPResource('0', epsilon=torch.tensor(0.1 + 0.2j))
    with pytest.raises(ValueError, match='odd'):
        GKPResource('+', squeezing_db=8, amp_cutoff=0.9)
    with pytest.raises(ValueError, match='Inconsistent'):
        GKPResource('0', epsilon=0.1, squeezing_db=15)


def test_unmodified_fock_import_roundtrip_and_gradient():
    data = torch.arange(1, 32, dtype=torch.double, requires_grad=True)
    rho = torch.diag(data / data.sum())
    state = QECBargmannState(rho, nmode=1, den_mat=True, cutoff=31)
    actual = state.to_fock()[0]
    torch.testing.assert_close(actual, rho.to(torch.cdouble))
    observed = torch.autograd.grad(actual[0, 0].real, data, retain_graph=True)[0]
    torch.testing.assert_close(observed, torch.autograd.grad(rho[0, 0], data)[0])
