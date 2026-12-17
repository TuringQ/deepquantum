"""Structured GKP contractions against the generic Bargmann integrals."""

import math
import warnings

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec import _grid
from deepquantum.photonic.qec._bell import gkp_bell
from deepquantum.photonic.qec._grid import damped_comb, damping, grid_moments, logical_ket

_DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
_LABELS = ('0', '1', '+', '-', '+i', '-i')


@pytest.mark.parametrize('db', [8, 10, 12, 15])
@pytest.mark.parametrize('orthogonal', [False, True])
def test_shared_grid_matches_independent_preparations(db, orthogonal):
    eps = damping(db, None)
    logical = torch.stack([logical_ket(label) for label in _LABELS])
    batch, _ = damped_comb(logical, eps, 1e-4, 24, orthogonal)
    expected = [damped_comb(ket, eps, 1e-4, 24, orthogonal)[0].to_fock() for ket in logical]
    torch.testing.assert_close(batch.to_fock(), torch.cat(expected), atol=1e-11, rtol=0)
    torch.testing.assert_close(batch.norm(), torch.ones(6, dtype=torch.double), atol=1e-11, rtol=0)
    # Loading into expanded buffers with overlapping storage would fail.
    other, _ = damped_comb(logical.flip(0), eps, 1e-4, 24, orthogonal)
    other.load_state_dict(batch.state_dict())
    torch.testing.assert_close(other.to_fock(), batch.to_fock())


def test_chunked_grid_moments(monkeypatch):
    x = torch.tensor(10.0, dtype=torch.double, requires_grad=True)
    probes = dqp.GKPResource.batch(_LABELS, squeezing_db=x, orthonormalize=True, max_memory='96KiB')
    k = x.new_tensor([1.86, 2 * math.pi / 1.86])
    t, y, u = _grid._position_grid(probes.state)
    expected = _grid.position_moments(t[:1], y[:1], u, k)
    sizes = []
    original = _grid._grid_pairs

    def observe(t, y, u):
        sizes.append(len(u))
        return original(t, y, u)

    monkeypatch.setattr(_grid, '_grid_pairs', observe)
    actual = grid_moments(probes.state, k)
    assert sum(sizes) == 6 and max(sizes) < 6
    torch.testing.assert_close(actual, expected)
    diff = torch.autograd.grad((actual[1] - expected[1]).sum(), x)[0]
    torch.testing.assert_close(diff, x.new_zeros(()))


@pytest.mark.parametrize('device', _DEVICES)
def test_grid_analytic_moments(device):
    # Unequal positive frequencies and a complex Bloch superposition test both axes.
    freq = (1.86, 2 * math.pi / 1.86)
    k = torch.tensor(freq, dtype=torch.double, device=device)
    eps = damping(15, None, k.device)
    logical = torch.stack([logical_ket(label, k.device) for label in (*_LABELS, (0.7, -0.9))])
    for code in (None, logical):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            ket, limited = damped_comb(code, eps, 1e-8, 12, False, warn=False)
        assert limited
        # An untagged kernel exercises general contraction, outside the fast grid dispatch.
        raw = dqp.BargmannState(ket.polyexp)
        ref = dqp.qec.gkp_quality(raw, frequencies=freq)
        values = grid_moments(ket, k)
        for value, key in zip(values, ('stabilizers', 'photon_mean', 'photon_var'), strict=True):
            torch.testing.assert_close(value, ref[key], atol=1e-9, rtol=0)


@pytest.mark.parametrize('device', _DEVICES)
def test_batch_bloch_and_width_gradients(device):
    args = torch.tensor([1.4, 0.9, 10.2], dtype=torch.double, device=device, requires_grad=True)
    k = args.new_tensor([1.86, 2 * math.pi / 1.86])

    def evaluate(x):
        logical = torch.stack([logical_ket('0', x.device), logical_ket((x[0], x[1]))])
        ket, _ = damped_comb(logical, damping(x[2], None, x.device), 1e-4, 4, True)
        return ket.to_fock(), *grid_moments(ket, k)

    assert torch.autograd.gradcheck(evaluate, args)


@pytest.mark.parametrize(('method', 'levels'), [('qunaught_bs', (12, 15)), ('controlled', (15, 15))])
def test_masked_bell_norm_and_gradients(method, levels, monkeypatch):
    def reject_expansion(_state):
        raise AssertionError('Preparing a Bell ket must not materialize its joint density')

    def vacuum_amplitude(x):
        return gkp_bell((x[0], x[1]), method=method).coeff_c.sum()

    db = torch.tensor(levels, dtype=torch.double, requires_grad=True)
    with monkeypatch.context() as patch:
        patch.setattr(dqp.BargmannState, 'norm', reject_expansion)
        with pytest.warns(RuntimeWarning, match='Bell comb truncated'):
            state = gkp_bell(levels, method=method)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Bell comb truncated')
            assert torch.autograd.gradcheck(vacuum_amplitude, db, atol=1e-7)
    assert state._gkp_finite
    torch.testing.assert_close(state.to(torch.double).norm(), torch.ones(1, dtype=torch.double), atol=1e-9, rtol=0)


def test_bell_memory_limit_survives_mask_and_interference():
    with pytest.raises(MemoryError):
        gkp_bell((12, 15), max_memory='2KiB')
    with pytest.warns(RuntimeWarning, match='Bell comb truncated'):
        state = gkp_bell((12, 15), max_memory='40KiB')
    with pytest.raises(MemoryError):
        state.to_dm()


def test_bell_shared_squeezing_gradient():
    db = torch.tensor(15.0, dtype=torch.double, requires_grad=True)
    levels = db.detach().repeat(2).requires_grad_()
    with pytest.warns(RuntimeWarning, match='Bell comb truncated'):
        shared = gkp_bell(db)
        separate = gkp_bell(tuple(levels))
    torch.testing.assert_close(shared.coeff_c, separate.coeff_c)
    grad = torch.autograd.grad(shared.coeff_c.real.sum(), db)[0]
    reference = torch.autograd.grad(separate.coeff_c.real.sum(), levels)[0].sum()
    torch.testing.assert_close(grad, reference)


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('backend', ['bosonic', 'bargmann'])
def test_tensor_angles_and_gradients(device, backend):
    src = torch.tensor([[0.0, 0.7, 2.1], [-0.4, 0.3, -1.5]], device=device, dtype=torch.double, requires_grad=True)
    db = torch.tensor(9.8, device=device, dtype=torch.double, requires_grad=True)
    opts = dict(squeezing_db=db, orthonormalize=True, backend=backend)
    probes = dqp.GKPResource.batch(src.T, **opts)
    actual = probes.quality(frequencies=(1.8, 3.4))
    rows = [dqp.GKPResource(tuple(row), **opts).quality(frequencies=(1.8, 3.4)) for row in src.T]
    ref = {key: torch.cat([row[key] for row in rows]) for key in actual}
    torch.testing.assert_close(actual, ref, atol=1e-10, rtol=1e-10)

    def score(values):
        return values['stabilizers'].real.sum() + values['photon_mean'].sum() - 0.03 * values['photon_var'].sum()

    torch.testing.assert_close(
        torch.autograd.grad(score(actual), (src, db)), torch.autograd.grad(score(ref), (src, db))
    )
    snap = probes.state_dict()
    saved = snap['_extra_state']['metadata']['label']
    assert not saved.requires_grad
    with torch.no_grad():
        src.add_(1)
    assert not torch.equal(saved, src.T)
    other = dqp.GKPResource.batch(saved.flip(0), **opts)
    other.load_state_dict(snap)
    torch.testing.assert_close(other.quality(), probes.quality())


@pytest.mark.parametrize('device', _DEVICES)
def test_large_shared_grid_vs_full_integral(device):
    db = torch.tensor(10.0, device=device, dtype=torch.double, requires_grad=True)
    angles = torch.linspace(-2.6, 2.3, 160, device=device, dtype=torch.double).reshape(-1, 2).requires_grad_()
    opts = dict(squeezing_db=db, max_memory='64KiB', orthonormalize=True)
    probes = dqp.GKPResource.batch(angles, **opts)
    with pytest.raises(MemoryError):
        probes.to_dm()
    freq = (1.85, 2.9)
    quality = probes.quality(frequencies=freq)
    state = probes.state
    ref = dqp.BargmannState(state.polyexp)
    expected = dqp.qec.gkp_quality(ref, frequencies=freq)
    torch.testing.assert_close(quality, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(state.norm(), ref.norm())
    torch.testing.assert_close(state.photon_number_mean_var(), (expected['photon_mean'], expected['photon_var']))

    def grad(values):
        loss = values['stabilizers'].real.mean() + values['photon_var'].mean()
        return torch.autograd.grad(loss, (db, angles), retain_graph=True)

    torch.testing.assert_close(grad(quality), grad(expected), atol=1e-9, rtol=1e-9)
    other = dqp.GKPResource.batch([tuple(x) for x in angles], **opts)
    torch.testing.assert_close(other.quality(frequencies=freq), expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize(
    'angles',
    [
        torch.ones(2),
        torch.zeros(0, 2),
        torch.zeros(3, 2, dtype=torch.cfloat),
        torch.zeros(2, 3),
        torch.tensor([[0.0, math.inf]]),
    ],
)
def test_invalid_tensor_angles(angles):
    with pytest.raises(ValueError, match='Bloch'):
        dqp.GKPResource.batch(angles, squeezing_db=10)


@pytest.mark.parametrize('leaf', [True, False])
def test_edited_grid_preserves_independent_width_gradients(leaf):
    grid = dqp.GKPResource.batch(['+', '-i'], squeezing_db=8).state
    delta = torch.zeros_like(grid.mat_a, requires_grad=True)
    grid.mat_a = grid.mat_a.detach().clone().requires_grad_() if leaf else grid.mat_a + delta
    ref = dqp.BargmannState(grid.polyexp)
    actual = torch.autograd.grad(grid.norm().sum(), grid.mat_a)[0]
    expected = torch.autograd.grad(ref.norm().sum(), grid.mat_a)[0]
    torch.testing.assert_close(actual, expected)
    grid.coeff_c.zero_()
    with pytest.raises(ValueError, match='positive'):
        grid.photon_number_mean_var()


@pytest.mark.parametrize('inference', [True, False])
def test_in_place_change_to_one_probe_disables_shared_grid(inference):
    with torch.inference_mode(inference):
        state = dqp.GKPResource.batch(['+', '-i'], squeezing_db=8).state
        assert state._is_gkp_grid()
        state.vec_b[1].mul_(0.98)
        assert not state._is_gkp_grid()
        ref = dqp.BargmannState(state.polyexp)
        torch.testing.assert_close(state.norm(), ref.norm())
        torch.testing.assert_close(state.photon_number_mean_var(), ref.photon_number_mean_var())
