"""Allocation, precision and conversion diagnostics at the GKP resource boundary."""

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic import qec


def _size(state):
    return sum(t.numel() * t.element_size() for t in (state.mat_a, state.vec_b, state.coeff_c))


def test_shape_only_and_density_preflight(monkeypatch):
    """A three-mode ket fits, but its outer product must not be allocated."""
    data = qec.GKPResource('+i', squeezing_db=10)
    pair = qec.gkp_bell(10, factorized=True)
    product = qec.GKPProduct(data, pair, max_memory=None)
    joint = product.to_bargmann()
    assert joint.polyexp.nlin == 1815

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected preparation or allocation')

    monkeypatch.setattr(qec.GKPResource, '__init__', forbidden)
    monkeypatch.setattr(qec.FactorizedBell, 'to_bargmann', forbidden)
    monkeypatch.setattr(dqp.BargmannPolyExp, 'tensor_product', forbidden)
    rng = torch.random.get_rng_state()
    size = qec.estimate_bargmann_bytes(3, 15 * 121, den_mat=True)
    assert qec.estimate_bargmann_bytes(3, 15 * 121) == product.estimate_bytes() == _size(joint) == 377520
    assert size == product.estimate_dm_bytes() == joint.estimate_dm_bytes() == 2266426800
    assert torch.equal(rng, torch.random.get_rng_state())

    with pytest.raises(qec.QECMemoryError) as error:
        joint.to_dm(max_memory='1GiB')
    assert error.value.stage == 'bargmann.to_dm'
    assert error.value.required_bytes == size and error.value.budget_bytes == 2**30
    assert error.value.excess_bytes == 1192684976
    assert joint._check_product(True, '3GiB') == 3 * 2**30
    with pytest.raises(MemoryError):
        product.to_bargmann(den_mat=True, max_memory='1GiB')
    assert product.last_conversion['stage'] == 'product.to_bargmann'
    assert product.last_conversion['excess_bytes'] == error.value.excess_bytes
    assert product.last_conversion['status'] == 'failed'
    assert data.last_conversion is None and not data.conversions


@pytest.mark.parametrize('dtype', [torch.cfloat, torch.cdouble])
@pytest.mark.parametrize('aux', [(), (1,), (2, 1), (2, 3)])
def test_shape_estimate_includes_normalized_auxiliary_axes(dtype, aux):
    """The abstract shape follows the native kernel's elimination of singleton axes."""
    n = 1 + len(aux)
    a = torch.zeros(2, 3, n, n, dtype=dtype)
    kernel = dqp.BargmannPolyExp(a, a[..., 0], a.new_ones(2, 3, *aux))
    state = qec.QECBargmannState(kernel)
    for output in (state, state.to_dm()):
        estimate = qec.estimate_bargmann_bytes(1, 3, aux_shape=aux, batch=2, dtype=dtype, den_mat=output.den_mat)
        assert estimate == _size(output)


@pytest.mark.parametrize('kwargs', [dict(batch=True), dict(dtype=torch.float32), dict(aux_shape=(0,)), dict(den_mat=1)])
def test_shape_rejects_invalid_specs(kwargs):
    """An invalid shape or dtype must not produce a misleading estimate."""
    with pytest.raises(ValueError):
        qec.estimate_bargmann_bytes(2, 3, **kwargs)


def test_conversion_reports_count_actual_terms_and_preserve_history():
    """Distinguish realized, failed and unchanged paths without replaying them."""
    source = qec.GKPResource('0', squeezing_db=4, amp_cutoff=0.01)
    product = qec.GKPProduct(source, dqp.BargmannState('vac', nmode=2).double())
    ket = product.to_bargmann()
    assert product.last_conversion['output_components'] == 3 and _size(ket) == 624
    dm = product.to_bargmann(den_mat=True)
    assert product.last_conversion['output_components'] == 9 and _size(dm) == 6192
    with pytest.raises(ValueError):
        product.to_bargmann(max_memory=-1)
    assert product.last_conversion['status'] == 'failed'
    source.for_circuit(loss=True)
    previous = list(source.conversions)
    assert source.last_conversion['reason'] == 'loss' and source.last_conversion['status'] == 'success'
    with pytest.raises(MemoryError):
        source.to_dm('retry', max_memory=1)
    assert source.conversions == previous
    assert source.last_conversion['status'] == 'failed' and source.last_conversion['reason'] == 'retry'
    assert source.last_conversion['excess_bytes'] == source.estimate_dm_bytes() - 1
    mixed = qec.GKPResource(source.to_dm())
    assert mixed.to_dm() is mixed.state and mixed.last_conversion['status'] == 'unchanged'
    combo = qec.GKPProduct(mixed, source)
    assert combo.to_bargmann().den_mat and combo.last_conversion['reason'] == 'mixed_input'


def test_bosonic_integer_weight_uses_promoted_dtype():
    """A 64-bit integer weight does not promote single-precision optical buffers."""
    raw = dqp.BosonicState(
        [torch.eye(2, dtype=torch.float32), torch.zeros(2, 1, dtype=torch.cfloat), torch.tensor([1])]
    )
    source = qec.GKPResource(raw, backend='auto')
    product = qec.GKPProduct(raw)
    assert source.estimate_dm_bytes() == product.estimate_bytes() == 56
    assert _size(product.to_bargmann(max_memory=56)) == _size(source.to_dm(max_memory=56)) == 56


def test_nonphysical_external_moments():
    """Unit trace alone does not make negative photon moments physical."""
    dm = dqp.BargmannState(torch.diag(torch.tensor([1.2, -0.2], dtype=torch.double)), nmode=1, cutoff=2, den_mat=True)
    with pytest.raises(ValueError, match='photon number'):
        qec.GKPResource(dm).quality()


@pytest.mark.parametrize('db', [8, 10, 15])
def test_squeezing_direction_and_precision_guards(db):
    """Test each direction separately when the ket cross terms exceed floating-point range."""
    source = qec.GKPResource('+i', squeezing_db=db, backend='bosonic')
    back = qec.bargmann_to_bosonic(source.to_dm())
    torch.testing.assert_close(qec.gkp_quality(back), source.quality(), atol=1e-9, rtol=0)
    ket = qec.GKPResource('+i', squeezing_db=db).state
    before = ket.coeff_c.clone()
    if db == 8:
        torch.testing.assert_close(qec.gkp_quality(qec.bargmann_to_bosonic(ket)), qec.gkp_quality(ket))
    else:
        with pytest.raises(ValueError, match='out of range'):
            qec.bargmann_to_bosonic(ket)
    assert torch.equal(ket.coeff_c, before)


def test_failed_bridge_retains_input_and_cause():
    """A refused promotion must remain distinguishable from a missing request."""
    source = qec.GKPResource('0', squeezing_db=16, backend='bosonic')
    with pytest.raises(ValueError, match='out of range'):
        source.to_dm('diagnostic')
    assert not source.conversions
    assert source.last_conversion['source'] == 'bosonic'
    assert source.last_conversion['error_type'] == 'ValueError'
    assert 'out of range' in source.last_conversion['error']
    assert torch.isfinite(source.quality()['photon_mean']).all()


def test_joint_batch_preflight_includes_padding(monkeypatch):
    """A larger auxiliary axis can push the entire padded batch over its budget."""
    left = qec.QECBargmannState(torch.tensor([0, 1], dtype=torch.cdouble), nmode=1)
    right = qec.QECBargmannState(torch.tensor([0, 0, 1], dtype=torch.cdouble), nmode=1)
    size = _size(left._cat_batch([left, right]))
    wrapped = qec.GKPResource(left, max_memory=size - 1)
    monkeypatch.setattr(dqp.BargmannState, '_cat_batch', lambda *args: pytest.fail('Unexpected concatenation'))
    with pytest.raises(qec.QECMemoryError) as error:
        wrapped.state._cat_batch([wrapped.state, right])
    assert error.value.stage == 'bargmann.cat_batch' and error.value.excess_bytes == 1
