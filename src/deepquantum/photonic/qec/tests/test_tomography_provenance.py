"""Regression tests for source calibration and preparation records on reconstructed states."""

import io
import math

import numpy as np
import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec import GKPResource, gkp_quality, import_tomography


def _record(lattice='square', **kwargs):
    rho = torch.diag(torch.tensor([0.8, 0.2], dtype=torch.double))
    return import_tomography(rho, source='experiment', reference_plane='homodyne', lattice=lattice, **kwargs)


@pytest.mark.parametrize(
    'kwargs', [{'lattice': 'rectangular'}, {'metadata': {'phase': 0.1}}, {'metadata': {'offset': (0, 1)}}]
)
def test_unaligned_state_retains_source_only_access(kwargs):
    """A bare kernel still permits diagnostics without acquiring square-grid calibration."""
    record = _record(**kwargs)
    assert gkp_quality(record.state, frequencies=(3.0, 1.5))['photon_mean'].item() == pytest.approx(0.2)
    record.metadata.update(lattice='square', phase=0.0, offset=(0, 0))
    with pytest.raises(ValueError, match='calibrated frequencies'):
        gkp_quality(record.state)
    joined = record.state._cat_batch([record.state, record.state])
    for source in (record, record.state, joined._select_batch(0)):
        with pytest.raises(ValueError, match='aligned square'):
            GKPResource(source)
    with pytest.raises(ValueError, match='aligned square'):
        record.for_qec()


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
    record = _record(lattice, events=[(2,)], probabilities={(2,): 0.25}, metadata=metadata)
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
        _record('rectangular', metadata={key: value})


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
