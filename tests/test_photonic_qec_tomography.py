import io
import math

import numpy as np
import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.moments import quadrature_moments_fock
from deepquantum.photonic.qec import GKPResource, gkp_quality, import_tomography


def _record(rho=None, *, lattice='square', **kwargs):
    if rho is None:
        rho = torch.diag(torch.tensor([0.8, 0.2], dtype=torch.double))
    return import_tomography(rho, source='synthetic-v1', reference_plane='homodyne', lattice=lattice, **kwargs)


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_tomography_fock_marginals_and_stabilizers(device, monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', 1)
    monkeypatch.setattr(dqp, 'kappa', 2**-0.5)
    # (|0> + i |1>) / sqrt(2) distinguishes ket and bra order in the p marginal.
    rho = torch.tensor([[0.5, -0.5j], [0.5j, 0.5]], dtype=torch.cdouble, device=device)
    record = _record(rho, events=[(3, 3, 3)], metadata={'sample_count': 45})
    resource = GKPResource(record)
    state = resource.state
    assert state.den_mat and state.nmode == 1 and resource.probability is None
    assert record.metadata['events'] == ((3, 3, 3),)
    assert record.metadata['sample_count'] == 45 and record.metadata['reference_plane'] == 'homodyne'
    assert record.metadata['hbar'] == 1 and record.metadata['cutoff'] == 2
    quality = resource.quality()
    assert quality['photon_mean'].item() == pytest.approx(0.5)
    fock_moments = quadrature_moments_fock(rho, nmode=1, cutoff=2, wires=[0], den_mat=True)
    torch.testing.assert_close(state.quadrature_moments(), fock_moments)
    recovered = state.to_fock()[0]
    torch.testing.assert_close(recovered, rho)
    x = torch.linspace(-8, 8, 257, dtype=torch.double, device=device)
    vacuum = torch.exp(-x.square() / 2) / math.pi**0.25
    for phase, shift in [(1, 0), (-1j, 1)]:
        basis = torch.stack((vacuum, phase * math.sqrt(2) * x * vacuum)).to(rho.dtype)
        marginal = torch.einsum('ij,ix,jx->x', recovered, basis, basis.conj()).real
        expected = vacuum.square() * (0.5 + x.square() + shift * math.sqrt(2) * x)
        torch.testing.assert_close(marginal, expected)
        stabilizer = torch.trapezoid(marginal * torch.exp(2j * math.sqrt(math.pi) * x), x)
        target = math.exp(-math.pi) * (1 - math.pi + shift * 1j * math.sqrt(2 * math.pi))
        assert stabilizer.item() == pytest.approx(target, abs=1e-12)
        assert quality['stabilizers'][0, shift].item() == pytest.approx(target, abs=1e-12)


def test_tomography_numpy_counts_survive_weights_only_checkpoint():
    event = (np.int64(1), np.int64(2))
    rho = torch.diag(torch.tensor([0.8, 0.2], dtype=torch.double))
    record = _record({event: rho}, events=[event], probabilities={event: 0.5}, metadata={'sample_count': np.int64(32)})
    source = GKPResource(record)
    stream = io.BytesIO()
    torch.save(source.state_dict(), stream)
    stream.seek(0)
    target = GKPResource(_record(rho))
    target.load_state_dict(torch.load(stream, weights_only=True))
    assert target.metadata['events'] == ((1, 2),)
    assert target.metadata['sample_count'] == 32
    torch.testing.assert_close(target.probability, source.probability)
    torch.testing.assert_close(target.quality(), source.quality())


def test_tomography_event_selection_and_mixing():
    data = {(1,): torch.diag(torch.tensor([1.0, 0.0])), (2,): torch.diag(torch.tensor([0.0, 1.0]))}
    probs = {(1,): 0.2, (2,): 0.3}
    selected = _record(data, events=[(2,)], probabilities=probs)
    assert selected.probability == 0.3
    torch.testing.assert_close(selected.state.to_fock()[0], data[(2,)].to(torch.cfloat))
    record = _record(data, events=[(1,), (2,)], probabilities=probs)
    assert record.probability == 0.5 and record.metadata['fractions'] == pytest.approx((0.4, 0.6))
    relative = _record(data, events=[(2,), (1,)], weights={(1,): 2, (2,): 3})
    assert relative.probability is None
    torch.testing.assert_close(relative.state.to_fock(), record.state.to_fock())
    mean, var = record.state.photon_number_mean_var()
    assert mean.item() == pytest.approx(0.6) and var.item() == pytest.approx(0.24)


@pytest.mark.parametrize(
    'kwargs',
    [
        {},
        {'events': [(1,), (2,)]},
        {'events': [(1,), (1,)]},
        {'events': [(1,), (1, 2)]},
        {'events': [(-1,)]},
        {'events': [(0,)]},
        {'events': [(1,)], 'probabilities': {}},
        {'events': [(1,)], 'probabilities': {(1,): 0}},
        {'events': [(1,), (2,)], 'probabilities': {(1,): 0.4, (2,): 0.7}},
        {'events': [(1,)], 'weights': {(1,): float('nan')}},
    ],
)
def test_tomography_invalid_selection(kwargs):
    data = {(1,): torch.ones(1, 1), (2,): torch.ones(1, 1)}
    with pytest.raises(ValueError):
        _record(data, **kwargs)


@pytest.mark.parametrize(
    'kwargs', [{'lattice': 'rectangular'}, {'metadata': {'phase': 0.1}}, {'metadata': {'offset': (0, 1)}}]
)
@pytest.mark.parametrize(('rho', 'photon_mean'), [(torch.ones(1, 1), 0.0), (None, 0.2)])
def test_tomography_incompatible_grid_allows_diagnostics(kwargs, rho, photon_mean):
    """Unaligned inputs allow source diagnostics only, even if public metadata is edited."""
    record = _record(rho, **kwargs)
    assert record.state.norm().item() == 1
    quality = gkp_quality(record.state, frequencies=(3.0, 1.5))
    assert quality['photon_mean'].item() == pytest.approx(photon_mean)
    with pytest.raises(ValueError, match='aligned square'):
        GKPResource(record)

    record.metadata.update(lattice='square', phase=0.0, offset=(0, 0))
    with pytest.raises(ValueError, match='calibrated frequencies'):
        gkp_quality(record.state)
    joined = record.state._cat_batch([record.state, record.state])
    for source in (record, record.state, joined._select_batch(0)):
        with pytest.raises(ValueError, match='aligned square'):
            GKPResource(source)
    with pytest.raises(ValueError, match='aligned square'):
        record.for_qec()


@pytest.mark.parametrize(
    ('rho', 'error'),
    [
        (torch.zeros(2, 3), 'square'),
        (torch.zeros(0, 0), 'non-empty'),
        (torch.tensor([[math.nan]]), 'finite'),
        (torch.eye(2), 'unit trace'),
        (torch.tensor([[1.0, 0.2], [0.0, 0.0]]), 'Hermitian'),
        (torch.diag(torch.tensor([1.1, -0.1])), 'positive'),
    ],
)
def test_tomography_invalid_density(rho, error):
    with pytest.raises(ValueError, match=error):
        _record(rho)


def test_tomography_roundoff_correction():
    rho = torch.tensor([[1.0, 0.0], [0.0, -1e-9]], dtype=torch.double)
    record = _record(rho, atol=1e-8)
    checks = record.metadata['validation'][0]
    assert checks['min_eigenvalue'] == pytest.approx(-1e-9)
    assert checks['max_correction'] == pytest.approx(1e-9)
    assert record.state.norm().item() == pytest.approx(1.0)
    assert rho[1, 1] < 0


def test_tomography_rejects_inconsistent_cutoffs():
    with pytest.raises(ValueError, match='cutoff'):
        _record(torch.ones(1, 1), metadata={'cutoff': 2})
    data = {(1,): torch.ones(1, 1), (2,): torch.eye(2) / 2}
    with pytest.raises(ValueError, match='cutoff'):
        _record(data, events=list(data), weights={(1,): 1.0, (2,): 1.0})


def test_tomography_cutoff_convergence():
    # Coherent state with alpha = 1, whose untruncated photon number is one.
    errors = []
    for cutoff in (3, 6, 9):
        v = torch.exp(-0.5 * torch.arange(1, cutoff + 1, dtype=torch.double).lgamma())
        record = _record(torch.outer(v, v) / v.square().sum())
        errors.append(abs(record.state.photon_number_mean_var()[0].item() - 1))
    assert errors[0] > errors[1] > errors[2] and errors[2] < 1e-5


def test_tomography_keeps_source_and_runtime_distinct():
    """Source metadata cannot replace the requested task, backend or simulation units."""
    metadata = dict(hbar=3.0, kappa=0.4, task='unknown', requested_backend='bosonic', mode_order=[7])
    record = _record(events=[(1,)], probabilities={(1,): 0.25}, metadata=metadata)
    for source in (record, record.for_qec()):
        resource = GKPResource(source, task='fock', backend='bargmann')
        info = resource.metadata
        assert (info['task'], info['requested_backend']) == ('fock', 'bargmann')
        assert (info['hbar'], info['kappa']) == (dqp.hbar, dqp.kappa)
        assert (info['source_hbar'], info['source_kappa']) == (3.0, 0.4)
        assert info['mode_order'] == (7,)
        assert (info['reference_plane'], info['events']) == ('homodyne', ((1,),))
        assert resource.probability.item() == 0.25
    assert GKPResource(record).metadata['source_metadata']['task'] == 'unknown'
    with pytest.raises(ValueError, match='preparation record'):
        GKPResource(record.state, probability=0.75)


@pytest.mark.parametrize('lattice', ['square', 'rectangular'])
def test_tomography_native_checkpoint(lattice):
    """Rewrapping a restored kernel must respect the saved grid and preparation rate."""
    metadata = {'mode_order': [np.int64(3)], 'sample_count': np.int64(32), 'phase': np.float32(0)}
    record = _record(lattice=lattice, events=[(2,)], probabilities={(2,): 0.25}, metadata=metadata)
    stream = io.BytesIO()
    torch.save(record.state.state_dict(), stream)
    stream.seek(0)
    state = _record().state
    state.load_state_dict(torch.load(stream, weights_only=True))
    if lattice == 'rectangular':
        with pytest.raises(ValueError, match='aligned square'):
            GKPResource(state)
    else:
        resource = GKPResource(state)
        assert resource.probability.item() == 0.25
        assert resource.metadata['sample_count'] == 32
        assert resource.metadata['mode_order'] == (3,)


@pytest.mark.parametrize(
    ('key', 'value'),
    [
        ('mode_order', (7, 8)),
        ('mode_order', (-1,)),
        ('sample_count', -1),
        ('sample_count', 1.5),
        ('hbar', 0),
        ('kappa', -0.4),
        ('phase', math.nan),
        ('offset', (0, math.inf)),
        ('offset', (0,)),
    ],
)
def test_invalid_source_calibration(key, value):
    """Bad source values should be diagnosed at import, including for diagnostic-only grids."""
    with pytest.raises(ValueError, match=key):
        _record(lattice='rectangular', metadata={key: value})


@pytest.mark.parametrize('native', [True, False])
@pytest.mark.parametrize('legacy', [True, False])
def test_wrapper_restores_source_after_loading(native, legacy):
    """Resource records also protect native receivers and older tensor-only metadata."""
    source = GKPResource(_record(events=[(2,)], probabilities={(2,): 0.25}, metadata={'hbar': 3.0}))
    saved = source.state_dict()
    if legacy:
        saved = dict(saved)
        info = saved['_extra_state']['metadata']
        for key in ('hbar', 'kappa'):
            info[key] = info.pop('source_' + key)
    if native:
        rho = torch.diag(torch.tensor([0.6, 0.4], dtype=torch.double))
        target = GKPResource(dqp.BargmannState(rho, nmode=1, cutoff=2, den_mat=True))
    else:
        target = GKPResource(_record())
    target.load_state_dict(saved)
    restored = GKPResource(target.state)
    assert restored.metadata['source_hbar'] == 3.0
    assert restored.metadata['reference_plane'] == 'homodyne' and restored.metadata['events'] == ((2,),)
    assert restored.probability.item() == 0.25
