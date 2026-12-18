"""Factorized Bell source checks against full optical kernels, Fock spectra and analytic limits."""

import copy
import math

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec import FactorizedBell, gkp_bell

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
METHODS = ['qunaught_bs', 'controlled']


def _displaced_overlap(state, k):
    """Evaluate a joint characteristic function with native two-mode displacement gates."""
    circuit = dqp.QumodeCircuit(2, state)
    for mode, z in enumerate(torch.complex(-k[2:], k[:2]) / math.sqrt(2)):
        circuit.d(mode, z.abs(), z.angle())
    evolved = circuit.to(device=k.device, dtype=torch.double)()
    return evolved.polyexp.tensor_product(state.polyexp.conj()).contract([(0, 2), (1, 3)]).evaluate()[0]


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('device', DEVICES)
def test_factorized_bell_matches_native_optics(method, device, monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', 1.7)
    monkeypatch.setattr(dqp, 'kappa', 0.6)
    db = torch.tensor([5.3, 8.7], device=device, dtype=torch.double, requires_grad=True)
    pair = gkp_bell(tuple(db), method=method, factorized=True, cutoff=9)
    assert isinstance(pair, FactorizedBell) and pair.nmode == 2
    native = gkp_bell(tuple(db), method=method, cutoff=9)
    generic = dqp.BargmannState(native.polyexp)
    torch.testing.assert_close(pair.norm(), generic.norm())
    torch.testing.assert_close(pair.to_bargmann().to_fock(), native.to_fock(), atol=1e-11, rtol=0)
    assert pair.estimate_dm_bytes() == native.estimate_dm_bytes()
    expected = generic.photon_number_moments([1, 0])
    actual = pair.photon_number_moments([1, 0])
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=0)
    torch.testing.assert_close(pair.quadrature_moments(), generic.quadrature_moments(), atol=1e-10, rtol=0)
    torch.testing.assert_close(pair.quadrature_moments([1], phi=0.71), generic.quadrature_moments([1], phi=0.71))
    torch.testing.assert_close(pair.photon_number_mean_var(0), generic.photon_number_mean_var(0))
    k = db.new_tensor([[0.3, -0.4, 0.6, 0.25], [1.7, -1.8, 0.0, 0.0], [0.0, 0.0, 1.3, 1.5]])
    chi = pair.characteristic(k)
    ref = torch.stack([_displaced_overlap(generic, v) for v in k])
    torch.testing.assert_close(chi.to(ref.dtype), ref, atol=1e-10, rtol=0)

    def grad(moments, values):
        cov, mean = moments
        return torch.autograd.grad(values.sum() + cov[0, 0, 1] + cov[0, 0, 0] - 0.7 * mean[0, 1], db)[0]

    torch.testing.assert_close(grad(actual, chi), grad(expected, ref.real), atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('device', DEVICES)
def test_strong_squeezing_without_dense_kernels(device, method, monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail('A factored readout must not use a dense kernel')

    monkeypatch.setattr(dqp.BargmannPolyExp, 'tensor_product', reject)
    for db in (20.0, 30.0, 40.0):
        level = torch.tensor(db, dtype=torch.double, device=device, requires_grad=True)
        pair = gkp_bell(level, method=method, amp_cutoff=1e-10, max_memory='32KiB', factorized=True)
        scale = 10 ** (level / 10)
        # In this regime the nonzero Fourier images and inter-peak overlaps
        # are exponentially small. Both single-mode second moments are scale/2.
        controlled = method == 'controlled'
        expected = (0.75 if controlled else 0.5) * scale - 0.5
        var = (0.625 if controlled else 0.25) * scale.square() - 0.25
        corr = (0.25 if controlled else 0.0) * scale.square()
        cov, mean = pair.photon_number_moments()
        torch.testing.assert_close(mean, expected.expand(1, 2), rtol=1e-12, atol=1e-10)
        torch.testing.assert_close(cov[0].diagonal(), var.expand(2), rtol=1e-12, atol=1e-9)
        torch.testing.assert_close(cov[0, 0, 1], corr, rtol=1e-12, atol=1e-7)
        torch.testing.assert_close(pair.norm(), mean.new_ones(1), rtol=0, atol=1e-12)
        grad = torch.autograd.grad(mean[0, 0] + 0.03 * cov[0, 0, 0], level)[0]
        reference = torch.autograd.grad(expected + 0.03 * var, level)[0]
        torch.testing.assert_close(grad, reference, rtol=1e-11, atol=1e-9)
        with pytest.raises(MemoryError):
            pair.to_bargmann()


@pytest.mark.parametrize('factorized', [False, True])
def test_bell_symmetry_preserves_zero_quadrature_gradient(factorized):
    db = torch.tensor([5.3, 6.1], dtype=torch.double, requires_grad=True)
    pair = gkp_bell(tuple(db), factorized=factorized)
    mean = pair.quadrature_moments()[1]
    torch.testing.assert_close(torch.autograd.grad(mean.sum(), db)[0], torch.zeros_like(db))


@pytest.mark.parametrize('factorized', [False, True])
@pytest.mark.parametrize('method', METHODS)
def test_bell_forward_derivative_preserves_source_grid(factorized, method):
    # A fixed logical zero has only even peaks, also when jvp wraps its constant amplitudes.
    def readout(level):
        pair = gkp_bell(level, method=method, factorized=factorized)
        return torch.stack((pair.photon_number_mean_var()[0].sum(), pair.quadrature_moments()[0][0, 0, 0]))

    db = torch.tensor(5.5, dtype=torch.double)
    value, slope = torch.func.jvp(readout, (db,), (torch.ones_like(db),))
    torch.testing.assert_close(value, readout(db))
    torch.testing.assert_close(slope, (readout(db + 1e-5) - readout(db - 1e-5)) / 2e-5, atol=1e-8, rtol=0)


def test_characteristic_chunking_gradients_and_roundtrip():
    source = gkp_bell((7.0, 11.0), method='controlled', factorized=True, amp_cutoff=1e-6, max_memory=128)
    target = gkp_bell(10.0, factorized=True)
    target.load_state_dict(copy.deepcopy(source.state_dict()))
    assert target.input_components == source.input_components and target.max_memory == 128
    k = torch.linspace(-2, 2, 24, dtype=torch.double).reshape(2, 3, 4).requires_grad_()
    ref = gkp_bell((7.0, 11.0), method='controlled', factorized=True, amp_cutoff=1e-6)
    torch.testing.assert_close(target.characteristic(k), ref.characteristic(k))
    assert torch.autograd.gradcheck(target.characteristic, (k[0, 0],))
    assert target.characteristic(k[0, 1]).ndim == 0
    with pytest.raises(ValueError, match='double precision'):
        source.float()
    for bad in ([], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0, math.inf], [1.0, 2.0, 3.0, 4j]):
        with pytest.raises(ValueError, match='xxpp'):
            target.characteristic(bad)
    with pytest.raises(ValueError, match='precision'):
        gkp_bell(30.0, factorized=True).to_bargmann()


def test_equal_support_keeps_independent_bell_widths_after_restore():
    levels = torch.tensor([6.0, 6.2], dtype=torch.double, requires_grad=True)
    pair = gkp_bell(tuple(levels), factorized=True)
    assert pair.input_components[0] == pair.input_components[1]
    k = levels.new_tensor([0.03, 0.28, 0.12, -0.13])
    expected = _displaced_overlap(gkp_bell(tuple(levels)), k).real
    actual = pair.characteristic(k)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, levels)[0], torch.autograd.grad(expected, levels)[0])
    target = gkp_bell((7.0, 11.0), factorized=True)
    assert target.input_components[0] != target.input_components[1]
    target.load_state_dict(pair.state_dict())
    torch.testing.assert_close(target.characteristic(k), actual)


@pytest.mark.parametrize('device', DEVICES)
def test_physical_schmidt_decomposition(device):
    db = torch.tensor(3.0, dtype=torch.double, device=device)
    pair = gkp_bell(db, amp_cutoff=0.03, factorized=True)
    spec = pair.schmidt(1e-12)
    x, t = spec['centers'], spec['width']
    gram = (-(x[:, None] - x).square() / (4 * t)).exp()
    for side in ('left', 'right'):
        vecs = spec[side]
        torch.testing.assert_close(vecs.T @ gram @ vecs, torch.eye(spec['rank'], device=device, dtype=t.dtype))
    # The peaks are nonorthogonal here. Singular values of the raw
    # coefficient array would give the wrong spectrum.
    fock = pair.to_bargmann().to_fock(40)[0]
    weights = torch.linalg.svdvals(fock).square()
    torch.testing.assert_close(spec['weights'], weights[: len(x)], atol=2e-9, rtol=0)
    assert spec['tail_weight'] <= 1e-12
    high = gkp_bell(db.new_tensor(30.0), amp_cutoff=1e-9, factorized=True).schmidt(1e-9, max_rank=2)
    assert high['rank'] == 2 and high['tail_weight'] < 1e-15


def test_schmidt_rank_is_not_assumed():
    finite = gkp_bell(12, factorized=True)
    spec = finite.schmidt(1e-9)
    assert spec['rank'] > 2
    assert spec['weights'][spec['rank'] - 1 :].sum() > 1e-9 >= spec['tail_weight']
    with pytest.raises(ValueError, match='Need rank'):
        finite.schmidt(1e-9, max_rank=2)
    for pair in (gkp_bell((8.0, 9.0), factorized=True), gkp_bell(8, method='controlled', factorized=True)):
        with pytest.raises(ValueError, match='equally'):
            pair.schmidt()
    with pytest.raises(MemoryError, match='Gram'):
        gkp_bell(15.0, factorized=True, max_memory=32).schmidt()


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('device', DEVICES)
def test_adaptive_bell_support_and_gradients(method, device):
    db = torch.tensor(30.0, device=device, dtype=torch.double, requires_grad=True)
    pair = gkp_bell(db, method=method, factorized=True, target_accuracy=1e-7)
    assert pair.estimated_error <= 1e-7
    assert pair.amp_cutoff < 1e-4
    expected = gkp_bell(db, method=method, factorized=True, amp_cutoff=1e-12)
    chosen = pair.photon_number_moments()
    reference = expected.photon_number_moments()
    torch.testing.assert_close(chosen, reference, atol=1e-7, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(chosen[0].sum(), db)[0], torch.autograd.grad(reference[0].sum(), db)[0]
    )
    with pytest.raises(ValueError, match='precision'):
        gkp_bell(db, method=method, target_accuracy=1e-7)
    with pytest.raises(ValueError, match='resolution'):
        gkp_bell(db, method=method, factorized=True, target_accuracy=1e-16)
    small = gkp_bell(8, method=method, target_accuracy=1e-7)
    assert isinstance(small, dqp.BargmannState)
    torch.testing.assert_close(
        small.photon_number_moments(),
        gkp_bell(8, method=method, factorized=True, target_accuracy=1e-7).photon_number_moments(),
    )


@pytest.mark.parametrize('level', [0.0, -1.0, 3200.0, float('nan'), (3.0,), (None, 4.0)])
def test_invalid_bell_squeezing(level):
    with pytest.raises(ValueError):
        gkp_bell(level, factorized=True)


def test_inference_mode_keeps_factorization():
    with torch.inference_mode():
        pair = gkp_bell((15.0, 30.0), factorized=True, amp_cutoff=1e-10)
        assert torch.isfinite(pair.photon_number_moments()[0]).all()
        torch.testing.assert_close(pair.norm(), torch.ones(1, dtype=torch.double))
        with pytest.raises(ValueError, match='precision'):
            pair.to_bargmann()


def test_signed_schmidt_vectors_reconstruct_masked_diamond():
    bell = gkp_bell(8, factorized=True, amp_cutoff=0.03)
    spec = bell.schmidt(1e-15)
    x, t = spec['centers'], spec['width']
    gram = (-(x[:, None] - x).square() / (4 * t)).exp()
    n = len(x) // 2
    i = torch.arange(-n, n + 1)
    support = (i.abs()[:, None] + i.abs() <= n) & ((i[:, None] + i) % 2 == 0)
    a = (-math.pi * t * i.square() / 2).exp()
    expected = a[:, None] * a * support
    expected = expected / (expected * (gram @ expected @ gram)).sum().sqrt()
    actual = (spec['left'] * spec['singular_values']) @ spec['right'].T
    residual = expected - actual
    tail = (residual * (gram @ residual @ gram)).sum()
    torch.testing.assert_close(tail, tail.new_tensor(spec['tail_weight']), atol=1e-20, rtol=1e-8)
