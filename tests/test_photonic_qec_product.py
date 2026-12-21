"""Independent GKP factors and native finite-support Bell contractions."""

import math
import warnings

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec import GKPProduct, GKPResource, QECBargmannState, gkp_bell

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('backend', ['bargmann', 'bosonic'])
def test_product_readout_and_expansion(device, backend, monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', 1.5)
    monkeypatch.setattr(dqp, 'kappa', 0.6)
    params = torch.tensor([4.1, 3.2, 4.8, 0.41], dtype=torch.double, device=device, requires_grad=True)
    data = GKPResource.batch(['+i', (params[3], 0.25)], backend=backend, squeezing_db=params[0], amp_cutoff=0.13)
    pair = gkp_bell((params[1], params[2]), amp_cutoff=0.13, factorized=True)
    product = GKPProduct(data, pair)
    assert product.nmode == 3 and product.batch == 2
    joint = product.to_bargmann()
    assert product.estimate_bytes() == sum(t.numel() * t.element_size() for t in joint.buffers())
    assert product.estimate_dm_bytes() == joint.estimate_dm_bytes()
    torch.testing.assert_close(product.norm(), joint.norm(), atol=1e-10, rtol=0)
    order = [2, 0, 1]
    cov, mean = product.photon_number_moments(order)
    expected = joint.photon_number_moments(order)
    torch.testing.assert_close((cov, mean), expected, atol=1e-10, rtol=0)
    torch.testing.assert_close(
        product.photon_number_mean_var(order), joint.photon_number_mean_var(order), atol=1e-10, rtol=0
    )
    torch.testing.assert_close(product.quadrature_moments(order), joint.quadrature_moments(order), atol=1e-10, rtol=0)
    torch.testing.assert_close(
        product.quadrature_moments([2, 0], phi=[0.2, -0.4]), joint.quadrature_moments([2, 0], phi=[0.2, -0.4])
    )
    assert (cov[:, 1, (0, 2)] == 0).all()
    assert cov[0, 0, 2].abs() > 1e-3
    assert product.photon_number_mean_var(1)[0].shape == (2, 1)
    score = (mean + cov.sum(-1)).sum()
    reference = (expected[1] + expected[0].sum(-1)).sum()
    grad = torch.autograd.grad(score, params, retain_graph=True)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(reference, params)[0], atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('method', ['qunaught_bs', 'controlled'])
def test_masked_bell_uses_actual_support(method, device):
    levels = torch.tensor([14.4, 15.0], device=device, dtype=torch.double, requires_grad=True)
    with pytest.warns(RuntimeWarning, match='Bell comb truncated'):
        source = gkp_bell(tuple(levels), method=method, max_memory='64KiB')
    full = dqp.BargmannState(source.polyexp)
    with pytest.raises(MemoryError):
        source.to_dm()
    with torch.no_grad():
        torch.testing.assert_close(source.norm(), full.norm(), atol=1e-9, rtol=0)
        torch.testing.assert_close(
            source.quadrature_moments([1, 0]), full.quadrature_moments([1, 0]), atol=1e-9, rtol=0
        )
        ref = full.photon_number_moments([1, 0])
    actual = source.photon_number_moments([1, 0])
    torch.testing.assert_close(actual, ref, atol=1e-9, rtol=0)
    torch.testing.assert_close(
        source.photon_number_mean_var([1, 0]), (ref[1], ref[0].diagonal(dim1=1, dim2=2)), atol=1e-9, rtol=0
    )
    # Check both derivatives of the inter-mode covariance on a fixed support.
    grad = torch.autograd.grad(actual[0][0, 0, 1], levels)[0]

    def value(db):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            other = gkp_bell(tuple(db), method=method)
        return other.photon_number_moments()[0][0, 0, 1]

    step = levels.new_tensor(1e-4)
    with torch.no_grad():
        basis = torch.eye(2, device=device, dtype=levels.dtype)
        expected = torch.stack([(value(levels + step * v) - value(levels - step * v)) / (2 * step) for v in basis])
    torch.testing.assert_close(grad, expected, atol=1e-6, rtol=1e-6)


def test_edited_coefficients_invalidate_bell_support():
    state = gkp_bell(5)
    assert state._has_bell_source()
    state.coeff_c[0, 0] *= 0.7 + 0.9j
    assert not state._has_bell_source()
    generic = dqp.BargmannState(state.polyexp)
    torch.testing.assert_close(state.photon_number_moments(), generic.photon_number_moments())
    torch.testing.assert_close(state.quadrature_moments(), generic.quadrature_moments())
    torch.testing.assert_close(state.norm(), generic.norm())


def test_multimode_product_memory_guard_and_batch_broadcast(monkeypatch):
    data = GKPResource.batch(['0', '+i'], squeezing_db=10, max_memory='2KiB')
    bell = gkp_bell(10, factorized=True)
    product = GKPProduct(data.state, bell, bell, max_memory='8GiB')
    assert product.nmode == 5
    size = 2 * (data.state.polyexp.nlin * math.prod(bell.input_components) ** 2) ** 2 * (100 + 10 + 1) * 16
    assert product.estimate_dm_bytes() == size
    monkeypatch.setattr(dqp.BargmannPolyExp, 'tensor_product', lambda *args: pytest.fail('Unexpected dense expansion'))
    with pytest.raises(MemoryError, match='2048'):
        product.to_bargmann()
    with pytest.raises(MemoryError, match=str(size)):
        product.to_bargmann(den_mat=True)
    torch.testing.assert_close(product.norm(), torch.ones(2, dtype=torch.double))
    assert product.quadrature_moments()[0].shape == (2, 10, 10)
    assert product.photon_number_moments()[0].shape == (2, 5, 5)
    torch.testing.assert_close(product.photon_number_mean_var([4, 0, 2])[0][:, 1], data.quality()['photon_mean'][:, 0])
    with pytest.raises(ValueError, match='distinct'):
        product.photon_number_moments([0, 0])
    with pytest.raises(ValueError, match='broadcastable'):
        GKPProduct(data, GKPResource.batch(['0', '1', '+'], squeezing_db=8))


def test_mixed_factor_budget_and_range():
    data = GKPResource('+i', squeezing_db=30, backend='auto', amp_cutoff=1e-9)
    bell = gkp_bell(30, factorized=True, amp_cutoff=1e-9)
    assert data.backend == 'bosonic' and 'precision' in data.metadata['fallback'][0]
    p = GKPProduct(data, bell)
    assert p.estimate_dm_bytes() > 10**15
    torch.testing.assert_close(
        p.photon_number_mean_var()[0], torch.full((1, 3), 499.5, dtype=torch.double), atol=1e-7, rtol=0
    )
    with pytest.raises(MemoryError):
        p.to_bargmann()
    r = GKPResource('+i', squeezing_db=15)
    with pytest.raises(ValueError, match='density coefficients would underflow'):
        GKPProduct(r, r).to_bargmann(den_mat=True)
    with pytest.raises(ValueError, match='ket coefficients would underflow'):
        GKPProduct(r, r, r).to_bargmann()
    with pytest.warns(RuntimeWarning, match='precision'):
        assert GKPResource('+i', squeezing_db=25, backend='bargmann').metadata['precision_limited']


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('label', ['0', '+i'])
def test_product_allows_safe_ket_before_density_underflow(device, label):
    state = GKPResource(label, squeezing_db=15).to(device).state
    pair = GKPProduct(state, state)
    ket = pair.to_bargmann()
    assert not ket.den_mat
    single = state.to_fock(6)
    torch.testing.assert_close(ket.to_fock(6), single[:, :, None] * single[:, None, :])
    torch.testing.assert_close(ket.coeff_c, state.tensor_product(state).coeff_c)
    torch.testing.assert_close(pair.norm(), state.norm().square())
    mixed = GKPProduct(state, state.to_dm())
    for fn in (ket.to_dm, ket.norm, ket.photon_number_mean_var, mixed.to_bargmann):
        with pytest.raises(ValueError, match='density coefficients would underflow'):
            fn()


def test_auxiliary_kernel_count_and_mixed_promotion():
    fock = dqp.BargmannState([1])
    dm = dqp.BargmannState([2], den_mat=True)
    comb = GKPResource('0', squeezing_db=5)
    for factor in (dm, fock):
        product = GKPProduct(comb, factor)
        joint = product.to_bargmann()
        assert joint.den_mat == factor.den_mat
        assert product.estimate_dm_bytes() == joint.estimate_dm_bytes()
        assert product.estimate_bytes() == sum(t.numel() * t.element_size() for t in joint.buffers())
        torch.testing.assert_close(product.photon_number_mean_var(), joint.photon_number_mean_var())


@pytest.mark.parametrize('device', DEVICES)
def test_native_layout_after_transfer_and_replacement(device):
    with pytest.warns(RuntimeWarning, match='Bell comb truncated'):
        state = gkp_bell(15.0, max_memory='64KiB')
    expected = state.photon_number_moments()
    state = state.to(device=device, dtype=torch.double)
    assert state._has_bell_source()
    assert '_bell_mask' not in state.state_dict()
    torch.testing.assert_close(tuple(t.cpu() for t in state.photon_number_moments()), expected)
    state.load_state_dict(state.state_dict())
    assert not state._has_bell_source()
    with pytest.raises(MemoryError):
        state.photon_number_moments()


def test_product_checkpoint_and_coefficient_budget():
    source = GKPProduct(GKPResource('qunaught', squeezing_db=8), gkp_bell(15.0, factorized=True), max_memory='1MiB')
    target = GKPProduct(GKPResource('qunaught', squeezing_db=8), gkp_bell(5.0, factorized=True, method='controlled'))
    target.load_state_dict(source.state_dict())
    assert target.max_memory == 1 << 20
    torch.testing.assert_close(target.photon_number_moments(), source.photon_number_moments())
    with pytest.raises(MemoryError):
        target.to_bargmann(den_mat=True)
    raw = dqp.BargmannState('vac')
    wrapped = GKPProduct(raw, max_memory=64).to_bargmann()
    assert not hasattr(raw, '_max_memory') and wrapped._max_memory == 64


@pytest.mark.parametrize('device', DEVICES)
def test_grid_quadrature_moments_and_gradients(device):
    params = torch.tensor([1.13, -0.67, 5.2], device=device, dtype=torch.double, requires_grad=True)
    state = GKPResource.batch(['-', '1', (params[0], params[1])], squeezing_db=params[2], max_memory='4KiB').state
    raw = dqp.BargmannState(state.polyexp)
    with pytest.raises(MemoryError):
        state.to_dm()
    direct = state.quadrature_moments()
    expected = raw.quadrature_moments()
    torch.testing.assert_close(direct, expected, atol=1e-10, rtol=0)
    torch.testing.assert_close(state.photon_number_moments(), raw.photon_number_moments(), atol=1e-10, rtol=0)

    def grad(pair):
        return torch.autograd.grad(pair[0].sum() + pair[1].sum(), params, retain_graph=True)[0]

    torch.testing.assert_close(grad(direct), grad(expected), atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('method', ['qunaught_bs', 'controlled'])
def test_product_characteristic_matches_joint_kernel_and_gradients(device, method):
    db = torch.tensor(4.5, device=device, dtype=torch.double, requires_grad=True)
    data = GKPResource.batch([(1.3, -0.4), '0'], squeezing_db=db, amp_cutoff=0.06)
    bell = gkp_bell((db, db + 0.3), method=method, factorized=True, amp_cutoff=0.05)
    factored = GKPProduct(data, bell)
    native = GKPProduct(data.state, bell.to_bargmann())
    full = GKPProduct(factored.to_bargmann())
    k = torch.tensor([0.72, -0.57, 0.31, 1.1, 0.17, -0.18], dtype=torch.double, device=device, requires_grad=True)
    expected = full.characteristic(k)

    def grad(value):
        return torch.autograd.grad(value.real.sum() + 0.4 * value.imag.sum(), (db, k), retain_graph=True)

    reference = grad(expected)
    for state in (factored, native):
        value = state.characteristic(k)
        torch.testing.assert_close(value, expected, atol=1e-10, rtol=0)
        torch.testing.assert_close(grad(value), reference, atol=1e-9, rtol=1e-9)


def test_joint_logical_grid_survives_high_squeezing(monkeypatch):
    data = GKPResource('+i', squeezing_db=30, backend='auto', target_accuracy=1e-7)
    bell = gkp_bell(30, factorized=True, target_accuracy=1e-7)
    product = GKPProduct(data, bell)
    monkeypatch.setattr(dqp.BargmannPolyExp, 'tensor_product', lambda *args: pytest.fail('Unexpected dense expansion'))
    k = math.sqrt(math.pi)
    # The Bell grid survives even when the covariance of the two photon
    # numbers is negligible. Each local logical Z has very low contrast.
    assert product.characteristic([0, k, -k, 0, 0, 0]).real.item() > 0.998
    assert product.characteristic([0, 0, 0, 0, k, k]).real.item() > 0.998
    assert product.characteristic([0, k, 0, 0, 0, 0]).abs().item() < 1e-10
    torch.testing.assert_close(product.characteristic([2 * k, 0, 0, 0, 0, 0]), data.quality()['stabilizers'][:, 0])
    with pytest.raises(ValueError, match='xxpp'):
        product.characteristic([0.0, 1.0])


@pytest.mark.parametrize('device', DEVICES)
def test_repeated_bell_characteristic_keeps_distinct_frequencies_and_gradients(device, monkeypatch):
    db = torch.tensor(8.5, dtype=torch.double, device=device, requires_grad=True)
    shared = gkp_bell(db, factorized=True, max_memory=128)
    other = gkp_bell(db.clone(), method='controlled', factorized=True)
    data = GKPResource.batch(['0', '1'], squeezing_db=db)
    states = GKPProduct(shared, data, other, shared, shared)
    k = torch.linspace(-0.13, 0.31, 18, device=device, dtype=torch.double, requires_grad=True)
    q, p = k.chunk(2)

    def local(i):
        return torch.cat((q[i : i + 2], p[i : i + 2]))

    expected = GKPProduct(data).characteristic(k[[2, 11]]) * other.characteristic(local(3))
    for i in (0, 5, 7):
        expected = expected * shared.characteristic(local(i))
    original = shared.characteristic
    calls = []

    def counted(vectors):
        calls.append(vectors.shape)
        return original(vectors)

    monkeypatch.setattr(shared, 'characteristic', counted)
    actual = states.characteristic(k)
    assert calls == [(3, 4)]
    torch.testing.assert_close(actual, expected)
    grad = torch.autograd.grad(actual.real.sum(), (k, db), retain_graph=True)
    torch.testing.assert_close(grad, torch.autograd.grad(expected.real.sum(), (k, db)))


@pytest.mark.parametrize('device', DEVICES)
def test_characteristic_preserves_trainable_frequencies_in_lists(device):
    bell = gkp_bell(8.0, factorized=True).to(device)
    product = GKPProduct(bell, bell)
    x = torch.tensor(0.37, dtype=torch.double, device=device, requires_grad=True)
    y = torch.tensor(-0.12, dtype=torch.double, device=device, requires_grad=True)
    rows = [[x, 0.0, y, 0.0], [0.0, y, 0.0, -x]]
    k = torch.stack([x, x * 0, y, x * 0, x * 0, y, x * 0, -x])
    for source, values, vector in ((bell, rows, k.view(2, 4)), (product, rows[0] + rows[1], k)):
        actual = source.characteristic(values)
        expected = source.characteristic(vector)
        torch.testing.assert_close(actual, expected)
        grad = torch.autograd.grad(actual.real.sum(), (x, y))
        ref = torch.autograd.grad(expected.real.sum(), (x, y), retain_graph=True)
        torch.testing.assert_close(grad, ref)


def test_mixed_complex_characteristic_and_zero_frequency_gradient(monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', 1.0)
    monkeypatch.setattr(dqp, 'kappa', 2**-0.5)
    mean = torch.tensor([[0.2], [-0.7]], dtype=torch.double)
    coherent = dqp.BosonicState([torch.eye(2, dtype=torch.double) / 2, mean, [1.0]])
    fock = dqp.BargmannState([1]).to(torch.double)
    product = GKPProduct(coherent, fock)
    k = torch.tensor([0.9, -0.7, 0.6, 0.25], dtype=torch.double)
    expected = torch.exp(1j * (k[0] * mean[0, 0] + k[2] * mean[1, 0]) - k.square().sum() / 4) * (
        1 - k[1::2].square().sum() / 2
    )
    torch.testing.assert_close(product.characteristic(k)[0], expected)
    zero = torch.zeros_like(k, requires_grad=True)
    grad = torch.autograd.grad(product.characteristic(zero).imag.sum(), zero)[0]
    torch.testing.assert_close(grad, k.new_tensor([0.2, 0.0, -0.7, 0.0]))


def test_displaced_product_covariance_is_centered():
    cov = torch.eye(2, dtype=torch.double) / 2
    coherent = dqp.BosonicState([cov, torch.tensor([[1e9], [2e9]], dtype=torch.double), [1.0]])
    prod = GKPProduct(coherent, gkp_bell(10, factorized=True))
    actual, mean = prod.quadrature_moments(0)
    torch.testing.assert_close(actual[0], cov)
    torch.testing.assert_close(mean[0], coherent.mean[0, 0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_cuda_hermitian_cross_terms_at_unequal_squeezing():
    levels = torch.tensor([25.0, 30.0], device='cuda', dtype=torch.double)
    with pytest.warns(RuntimeWarning, match='precision'):
        native = gkp_bell(tuple(levels), method='controlled')
    # This checks the numerical consistency of the retained native kernel.
    # Its finite support differs from the unclipped position comb.
    torch.testing.assert_close(native.norm(), levels.new_ones(1), atol=1e-9, rtol=0)
    number, variance = native.photon_number_mean_var()
    cov, mean = native.photon_number_moments()
    torch.testing.assert_close(number, mean, atol=1e-8, rtol=1e-10)
    torch.testing.assert_close(variance, cov.diagonal(dim1=-2, dim2=-1), atol=1e-8, rtol=1e-10)


def test_repeated_sources_share_only_one_readout_per_call(monkeypatch):
    level = torch.tensor(12.0, dtype=torch.double, requires_grad=True)
    same = gkp_bell(level, factorized=True)
    different = gkp_bell(level.clone(), factorized=True)
    product = GKPProduct(same, different, same)
    original = type(same).photon_number_mean_var
    observed = []

    def count(state):
        observed.append(state)
        return original(state)

    monkeypatch.setattr(type(same), 'photon_number_mean_var', count)
    mean, _ = product.photon_number_mean_var()
    assert observed == [same, different]
    expected = original(same)[0]
    grad = torch.autograd.grad(mean.sum(), level, retain_graph=True)[0]
    torch.testing.assert_close(grad, 3 * torch.autograd.grad(expected.sum(), level)[0])
    product.photon_number_mean_var([0, 5])
    assert observed == [same, different, same]


@pytest.mark.parametrize('mode', ['factorized', 'native'])
def test_product_precision_rejection_leaves_earlier_factor_intact(mode):
    data = GKPResource('+i', backend='bosonic', squeezing_db=12)
    pair = gkp_bell(10.0, factorized=mode == 'factorized')
    p = GKPProduct(data, pair)
    before = tuple(data.state.buffers())
    with pytest.raises(ValueError, match='double precision'):
        p.float()
    assert all(a is b for a, b in zip(before, data.state.buffers(), strict=True))


@pytest.mark.parametrize('device', DEVICES)
def test_native_bell_inference_and_budget_wrapper(device):
    with torch.inference_mode():
        with pytest.warns(RuntimeWarning, match='Bell comb truncated'):
            bell = gkp_bell(torch.tensor(15.0, device=device), max_memory='64KiB')
        cov, mean = bell.photon_number_moments()
        assert torch.isfinite(cov).all()
        assert torch.isfinite(mean).all()
        assert not cov.requires_grad
        wrapped = GKPProduct(bell, max_memory='48KiB').to_bargmann()
        assert wrapped._max_memory == 48 * 1024 and bell._max_memory == 64 * 1024
        for state in (wrapped, QECBargmannState(bell)):
            torch.testing.assert_close(state.photon_number_moments(), (cov, mean))
        bell.coeff_c.mul_(0.9)
        assert not bell._has_bell_source()
        assert not wrapped._has_bell_source()
        torch.testing.assert_close(bell.norm(), mean.new_tensor([0.81]), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('kind', ['ket', 'density', 'bosonic'])
def test_shared_probes_match_independent_values_and_gradients(device, kind, monkeypatch):
    from deepquantum.photonic.qec import product

    angle = torch.tensor(0.37, dtype=torch.double, device=device, requires_grad=True)
    if kind == 'bosonic':
        source = GKPResource.batch(['0', (angle, 0.2)], squeezing_db=8, backend='bosonic')
    else:
        psi = torch.stack([angle.cos(), 1j * angle.sin(), angle * 0])
        data = torch.stack([psi, psi.flip(0)])
        if kind == 'density':
            data = data[..., None] * data.conj()[:, None]
        source = dqp.BargmannState(data, nmode=1, den_mat=kind == 'density')

    count = 9
    k = torch.linspace(-0.18, 0.22, 2 * count, dtype=torch.double, device=device, requires_grad=True)
    local = GKPProduct(source)
    expected = torch.stack([local.characteristic(v) for v in k.reshape(2, count).T]).prod(0)
    shared = GKPProduct(*([source] * count))

    def compare():
        actual = shared.characteristic(k)
        torch.testing.assert_close(actual, expected)

        def grad(z):
            return torch.autograd.grad((z.real - z.imag).sum(), (angle, k), retain_graph=True)

        torch.testing.assert_close(grad(actual), grad(expected))

    compare()
    if kind == 'bosonic':
        monkeypatch.setattr(product, '_BOSONIC_BLOCK_BYTES', 1)
        compare()


def test_shared_fock_probes_avoid_displacement_cache_thrashing():
    from deepquantum.photonic.qec._diagnostics import _fixed_displacements

    state = dqp.BargmannState([30]).double()
    product = GKPProduct(*([state] * 9))
    k = torch.linspace(-0.04, 0.02, 18, dtype=torch.double)
    first = product.characteristic(k)
    info = _fixed_displacements.cache_info()
    torch.testing.assert_close(product.characteristic(k), first)
    after = _fixed_displacements.cache_info()
    assert after.hits == info.hits + 1 and after.misses == info.misses


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('kind', ['ket', 'density', 'bosonic'])
def test_long_single_precision_register_zero_frequency(device, kind):
    generator = torch.Generator().manual_seed(0)
    v = torch.randn(16, generator=generator, dtype=torch.cfloat)
    v = (v / v.norm()).to(device)
    if kind == 'bosonic':
        state = GKPResource('+i', squeezing_db=8, backend='bosonic').to(device=device, dtype=torch.float32)
    else:
        data = v if kind == 'ket' else torch.outer(v, v.conj())
        state = dqp.BargmannState(data, nmode=1, den_mat=kind == 'density')
    result = GKPProduct(*([state] * 128)).characteristic([0.0] * 256)
    torch.testing.assert_close(result, torch.ones_like(result), atol=1e-11, rtol=0)
