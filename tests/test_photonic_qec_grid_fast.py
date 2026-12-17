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
