"""Test photon-number moments across photonic backends."""

import functools
import math

import pytest
import torch

import deepquantum as dq
import deepquantum.photonic as dqp
from deepquantum.photonic.moments import (
    photon_number_moments_bosonic,
    photon_number_moments_fock,
    photon_number_moments_gaussian,
)

_requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason='MPS is unavailable')
_cpu_mps = ['cpu', pytest.param('mps', marks=_requires_mps)]


@pytest.mark.parametrize('backend', ['gaussian', 'bargmann', 'bosonic', 'fock'])
def test_coherent_state_exact_factorial_and_covariance(backend):
    alpha_r, alpha_theta = 0.6, 0.4
    kwargs = {'cutoff': 16, 'basis': False, 'den_mat': True} if backend == 'fock' else {}
    cir = dq.QumodeCircuit(2, 'vac', backend=backend, **kwargs)
    cir.d(0, torch.tensor(alpha_r, dtype=torch.double), torch.tensor(alpha_theta, dtype=torch.double))
    cir.d(1, torch.tensor(0.45, dtype=torch.double), torch.tensor(-0.3, dtype=torch.double))
    cir.double()
    cir()

    nbar = torch.tensor([alpha_r**2, 0.45**2], dtype=torch.double)
    cov, mean = cir.photon_number_moments()
    g2_num, mean_no = cir.photon_number_moments(normal_ordered=True)
    raw2, _ = cir.photon_number_moments(centered=False)

    torch.testing.assert_close(mean[0], nbar, atol=1e-10, rtol=1e-9)
    torch.testing.assert_close(mean_no[0], nbar, atol=1e-10, rtol=1e-9)
    # Independent coherent states: diagonal variance = nbar, zero off-diagonal covariance.
    torch.testing.assert_close(cov[0], nbar.diag(), atol=1e-10, rtol=1e-9)
    # Normal-ordered G^(2)_ij = nbar_i * nbar_j (g^(2)_ij = 1 everywhere).
    torch.testing.assert_close(g2_num[0], nbar[:, None] * nbar[None, :], atol=1e-10, rtol=1e-9)
    torch.testing.assert_close(raw2[0], nbar[:, None] * nbar[None, :] + nbar.diag(), atol=1e-10, rtol=1e-9)

    powers = [(0, 0), (1, 0), (2, 1), (3, 1), (2, 2)]
    fac = cir.photon_number_moments(powers=powers, normal_ordered=True)
    expected_fac = torch.tensor(
        [nbar[0] ** k0 * nbar[1] ** k1 for k0, k1 in powers],
        dtype=torch.double,
    )
    torch.testing.assert_close(fac[0], expected_fac, atol=1e-9, rtol=1e-8)


@pytest.mark.parametrize('backend', ['gaussian', 'bargmann', 'bosonic'])
def test_squeezed_and_tmsv_exact_correlations(backend):
    r = torch.tensor(0.45, dtype=torch.double)
    s2 = r.sinh().square()
    c2 = r.cosh().square()

    # Single-mode squeezed vacuum: Var(n) = 2 s^2 c^2, <:n^2:> = 3 s^4 + s^2, <:n^3:> = 15 s^6 + 9 s^4.
    cir1 = dq.QumodeCircuit(1, 'vac', backend=backend)
    cir1.s(0, r, torch.tensor(0.3, dtype=torch.double))
    cir1.double()
    cir1()
    cov1, mean1 = cir1.photon_number_moments()
    g2_1, _ = cir1.photon_number_moments(normal_ordered=True)
    fac1 = cir1.photon_number_moments(powers=[(0,), (1,), (2,), (3,)], normal_ordered=True)
    torch.testing.assert_close(mean1[0, 0], s2)
    torch.testing.assert_close(cov1[0, 0, 0], 2 * s2 * c2)
    torch.testing.assert_close(g2_1[0, 0, 0], 3 * s2**2 + s2)
    expected_fac1 = torch.stack([torch.ones_like(s2), s2, 3 * s2**2 + s2, 15 * s2**3 + 9 * s2**2])
    torch.testing.assert_close(fac1[0], expected_fac1)

    # Two-mode squeezed vacuum: Cov(n0, n1) = Var(n0) = s^2 c^2, G^(2)_01 = s^2 (1 + 2 s^2).
    cir2 = dq.QumodeCircuit(2, 'vac', backend=backend)
    cir2.s2([0, 1], r, torch.tensor(-0.2, dtype=torch.double))
    cir2.double()
    cir2()
    cov2, mean2 = cir2.photon_number_moments()
    g2_2, _ = cir2.photon_number_moments(normal_ordered=True)
    torch.testing.assert_close(mean2[0], torch.stack([s2, s2]))
    torch.testing.assert_close(cov2[0], torch.full((2, 2), (s2 * c2).item(), dtype=torch.double))
    expected_g2_2 = torch.tensor(
        [[2 * s2**2, s2 * (1 + 2 * s2)], [s2 * (1 + 2 * s2), 2 * s2**2]],
        dtype=torch.double,
    )
    torch.testing.assert_close(g2_2[0], expected_g2_2)


@pytest.mark.parametrize('squeezed', [False, True])
def test_gaussian_fourth_moment_of_one_mode(squeezed):
    """The marginal count is Poisson for a coherent state and geometric for a two-mode squeezed vacuum."""
    r = torch.tensor(0.45, dtype=torch.double, requires_grad=True)
    cir = dq.QumodeCircuit(2, 'vac', backend='gaussian')
    if squeezed:
        cir.s2([0, 1], r, 0.0)
        n = r.sinh().square()
        raw = n + 14 * n**2 + 36 * n**3 + 24 * n**4
        central = n + 10 * n**2 + 18 * n**3 + 9 * n**4
    else:
        cir.d(0, r, 0.0)
        n = r.square()
        raw = n + 7 * n**2 + 6 * n**3 + n**4
        central = n + 3 * n**2
    cir.double()
    cir()
    for centered, expected in [(False, raw), (True, central)]:
        marginal = cir.photon_number_moments(powers=[(4, 0)], centered=centered)
        selected = cir.photon_number_moments(wires=[0], powers=[(4,)], centered=centered)
        torch.testing.assert_close(marginal, selected)
        torch.testing.assert_close(marginal.squeeze(), expected, atol=1e-12, rtol=1e-11)
        grad = torch.autograd.grad(marginal.sum(), r, retain_graph=True)[0]
        torch.testing.assert_close(grad, torch.autograd.grad(expected, r, retain_graph=True)[0])
    if squeezed:
        joint = cir.photon_number_moments(powers=[(2, 2)])
        torch.testing.assert_close(joint.squeeze(), raw)


@pytest.mark.parametrize('device', _cpu_mps)
@pytest.mark.parametrize('centered', [False, True])
def test_gaussian_single_mode_matches_joint_recurrence(device, centered, set_photonic_units):
    set_photonic_units(0.5, 1.0)
    dtype = torch.double if device == 'cpu' else torch.float
    cir = dq.QumodeCircuit(2, 'vac', backend='gaussian')
    cir.thermal(0, 0.4)
    cir.s(1, encode=True)
    cir.d(1, encode=True)
    cir.bs([0, 1], [0.39, -0.21])
    cir.to(dtype)
    cir.to(device)
    data = torch.tensor(
        [[0.31, 0.41, 0.73, 0.27], [0.18, -0.2, 0.35, 0.6]], device=device, dtype=dtype, requires_grad=True
    )
    cir(data)
    rows = [(4, 0), (0, 0), (2, 0), (8, 0), (1, 0), (4, 0), (3, 0)]
    values = cir.photon_number_moments([1, 0], powers=rows, centered=centered)
    # Adding a marginal on the other wire forces the general multimode calculation.
    joint = cir.photon_number_moments([1, 0], powers=[*rows, (0, 4)], centered=centered)
    tol = 3e-5 if device == 'mps' else 1e-11
    torch.testing.assert_close(values, joint[:, :-1], rtol=tol, atol=tol)
    grad = torch.autograd.grad(values.sum(), data, retain_graph=True)[0]
    expected = torch.autograd.grad(joint[:, :-1].sum(), data)[0]
    torch.testing.assert_close(grad, expected, rtol=tol, atol=tol)


def test_gaussian_kernel_keeps_complex_displacements():
    """The continued Gaussian kernel uses d^T d, including the imaginary displacement."""
    t = torch.tensor(1.0, dtype=torch.double, requires_grad=True)
    mean = torch.stack([t.new_tensor(2.0), 1j * t]).reshape(2, 1)
    raw = photon_number_moments_gaussian(torch.eye(2, dtype=t.dtype), mean, [0], powers=[(2,)])
    n = 1 - t.square() / 4
    expected = n + n.square()
    torch.testing.assert_close(raw.squeeze(), expected)
    torch.testing.assert_close(torch.autograd.grad(raw.sum(), t)[0], torch.autograd.grad(expected, t)[0])


@pytest.mark.parametrize('den_mat', [False, True])
def test_fock_number_state_non_gaussian_moments(den_mat):
    # Prepare |2, 1> on Bargmann and Fock backends.
    state_b = dq.BargmannState([2, 1], den_mat=den_mat).double()
    ket = torch.zeros(1, 5, 5, dtype=torch.complex128)
    ket[0, 2, 1] = 1.0
    cir_f = dq.QumodeCircuit(2, 'vac', cutoff=5, backend='fock', basis=False, den_mat=den_mat).double()
    init = torch.einsum('bij,bkl->bijkl', ket, ket.conj()) if den_mat else ket
    cir_f(state=init)

    powers = [(0, 0), (1, 0), (2, 0), (3, 0), (2, 1), (2, 2)]
    expected_fac = torch.tensor([[1.0, 2.0, 2.0, 0.0, 2.0, 0.0]], dtype=torch.double)
    expected_raw = torch.tensor([[1.0, 2.0, 4.0, 8.0, 4.0, 4.0]], dtype=torch.double)
    expected_cen = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.double)

    for reader in (state_b, cir_f):
        cov, mean = reader.photon_number_moments()
        torch.testing.assert_close(mean, torch.tensor([[2.0, 1.0]], dtype=torch.double), atol=1e-12, rtol=0)
        torch.testing.assert_close(cov, torch.zeros(1, 2, 2, dtype=torch.double), atol=1e-12, rtol=0)
        torch.testing.assert_close(
            reader.photon_number_moments(powers=powers, normal_ordered=True), expected_fac, atol=1e-12, rtol=0
        )
        torch.testing.assert_close(reader.photon_number_moments(powers=powers), expected_raw, atol=1e-12, rtol=0)
        torch.testing.assert_close(
            reader.photon_number_moments(powers=powers, centered=True), expected_cen, atol=1e-12, rtol=0
        )


@pytest.mark.parametrize('units', [(2.0, 2 ** (-0.5)), (1.0, 0.5), (0.5, 1.0), (2.0, 1.0)])
def test_four_backend_parity_with_loss_and_units(units, set_photonic_units):
    set_photonic_units(*units)

    def build(backend):
        kw = {}
        if backend == 'fock':
            kw = {'cutoff': 10, 'basis': False, 'den_mat': True}
        elif backend == 'bargmann':
            kw = {'den_mat': True}
        cir = dq.QumodeCircuit(3, 'vac', backend=backend, **kw)
        cir.s(0, torch.tensor(0.20, dtype=torch.double), torch.tensor(0.2, dtype=torch.double))
        cir.s2([1, 2], torch.tensor(0.18, dtype=torch.double), torch.tensor(-0.3, dtype=torch.double))
        cir.d(0, torch.tensor(0.18, dtype=torch.double), torch.tensor(0.4, dtype=torch.double))
        cir.d(2, torch.tensor(0.15, dtype=torch.double), torch.tensor(-0.5, dtype=torch.double))
        cir.mzi([0, 1], [torch.tensor(0.7, dtype=torch.double), torch.tensor(0.3, dtype=torch.double)])
        cir.mzi([1, 2], [torch.tensor(0.9, dtype=torch.double), torch.tensor(-0.4, dtype=torch.double)])
        cir.loss_db(0, torch.tensor(1.2, dtype=torch.double))
        cir.loss_db(2, torch.tensor(0.8, dtype=torch.double))
        cir.double()
        cir()
        return cir

    ref = build('gaussian')
    wires = [2, 0]  # Subset and reversed order.
    powers = [(0, 0), (1, 0), (1, 1), (2, 1), (1, 2), (2, 2), (3, 0)]

    ref_cov, ref_mean = ref.photon_number_moments(wires)
    ref_g2, _ = ref.photon_number_moments(wires, normal_ordered=True)
    ref_raw2, _ = ref.photon_number_moments(wires, centered=False)
    ref_p_raw = ref.photon_number_moments(wires, powers=powers)
    ref_p_no = ref.photon_number_moments(wires, powers=powers, normal_ordered=True)
    ref_p_cen = ref.photon_number_moments(wires, powers=powers, centered=True)

    # Diagonal of covariance and mean must match photon_number_mean_var.
    mv_mean, mv_var = ref.photon_number_mean_var([0, 2])
    torch.testing.assert_close(ref_mean, mv_mean.flip(-1))
    torch.testing.assert_close(ref_cov.diagonal(dim1=-2, dim2=-1), mv_var.flip(-1))

    for backend in ('bargmann', 'bosonic', 'fock'):
        cir = build(backend)
        tol = {'atol': 1e-4, 'rtol': 1e-4} if backend == 'fock' else {'atol': 1e-11, 'rtol': 1e-10}
        cov, mean = cir.photon_number_moments(wires)
        g2, _ = cir.photon_number_moments(wires, normal_ordered=True)
        raw2, _ = cir.photon_number_moments(wires, centered=False)
        torch.testing.assert_close(mean, ref_mean, **tol)
        torch.testing.assert_close(cov, ref_cov, **tol)
        torch.testing.assert_close(g2, ref_g2, **tol)
        torch.testing.assert_close(raw2, ref_raw2, **tol)
        torch.testing.assert_close(cir.photon_number_moments(wires, powers=powers), ref_p_raw, **tol)
        torch.testing.assert_close(
            cir.photon_number_moments(wires, powers=powers, normal_ordered=True), ref_p_no, **tol
        )
        torch.testing.assert_close(cir.photon_number_moments(wires, powers=powers, centered=True), ref_p_cen, **tol)


@pytest.mark.parametrize('device', _cpu_mps)
@pytest.mark.parametrize('amplitude', [0.001, 0.01, 0.1])
def test_weak_odd_cat_photon_moments(device, amplitude):
    """An odd cat has Poisson counts conditioned on odd parity."""
    r = torch.tensor(amplitude, device=device, requires_grad=True)
    cir = dq.QumodeCircuit(1, 'vac', backend='bosonic')
    cir.cat(0, r, theta=0.37, p=1)
    cir.s(0, r=0)
    cir.to(device)
    cir()

    x = amplitude**2
    mean = x / math.tanh(x)
    var = x**2 + mean * (1 - mean)
    dmean = 2 * var / amplitude
    dvar = 4 * amplitude**3 + (1 - 2 * mean) * dmean
    number, variance = cir.photon_number_mean_var()
    cov, first = cir.photon_number_moments()
    for value, expected, grad in [(number, mean, dmean), (variance, var, dvar), (first, mean, dmean), (cov, var, dvar)]:
        assert value.item() == pytest.approx(expected, abs=1e-6)
        actual = torch.autograd.grad(value, r, retain_graph=True)[0]
        assert actual.item() == pytest.approx(grad, abs=4 * torch.finfo(r.dtype).eps / amplitude)

    second, third = cir.photon_number_moments(powers=[(2,), (3,)], centered=True)[0]
    assert second.item() == pytest.approx(var, abs=1e-6)
    assert third.item() == pytest.approx(amplitude * dvar / 2, abs=2e-6)


@pytest.mark.parametrize('device', _cpu_mps)
def test_squeezed_weak_odd_cat(device):
    # At pi/4 the order-r² correction to the squeezed single-photon count moments vanishes.
    cat = dq.CatState(0.0005, math.pi / 4, p=1)
    cir = dq.QumodeCircuit(1, cat, backend='bosonic')
    cir.s(0, 0.4, 0.0)
    cir.to(device)
    cir()

    # The number of added photon pairs for a squeezed single photon is negative binomial.
    n = math.sinh(0.4) ** 2
    mean = 1 + 3 * n
    var = 6 * n * (1 + n)
    central = 2 * (1 + 2 * n) * var
    raw = central + 3 * mean * var + mean**3
    factorial = raw - 3 * (var + mean**2) + 2 * mean
    number, variance = cir.photon_number_mean_var()
    assert number.item() == pytest.approx(mean, rel=3e-6)
    assert variance.item() == pytest.approx(var, rel=3e-6)
    for options, expected in [({}, raw), ({'normal_ordered': True}, factorial), ({'centered': True}, central)]:
        result = cir.photon_number_moments(powers=[(3,)], **options)
        assert result.item() == pytest.approx(expected, rel=5e-6)


def test_bosonic_weight_gradient_after_cat_input_override():
    cir = dq.QumodeCircuit(1, 'vac', backend='bosonic')
    cir.cat(0, 0.01, theta=0.0)
    cir()
    # Replace the cat with a mixture of vacuum and a coherent state of mean one.
    weight = torch.tensor([0.25, 0.75], requires_grad=True)
    mean = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
    cir(state=[torch.eye(2), mean, weight])
    cov, first = cir.photon_number_moments()
    assert first.item() == pytest.approx(0.75)
    assert cov.item() == pytest.approx(0.9375)
    torch.testing.assert_close(torch.autograd.grad(first, weight)[0], torch.tensor([-0.75, 0.25]))


def test_odd_cat_variance_under_vmap():
    def variance(r: torch.Tensor) -> torch.Tensor:
        cir = dq.QumodeCircuit(1, dq.CatState(r, 0.0), backend='bosonic')
        cir()
        return cir.photon_number_mean_var()[1].squeeze()

    r = torch.tensor([0.01, 0.4], dtype=torch.double)
    grad, var = torch.vmap(torch.func.grad_and_value(variance))(r)
    x = r.square()
    mean = x / x.tanh()
    expected = x.square() + mean * (1 - mean)
    torch.testing.assert_close(var, expected, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(grad, 4 * r**3 + (1 - 2 * mean) * 2 * expected / r, rtol=1e-10, atol=1e-12)
    with pytest.raises(ValueError, match='nonzero displacement'):
        torch.vmap(variance)(torch.tensor([0.01, 0.0]))


def test_cat_zero_amplitude():
    with pytest.raises(ValueError, match='nonzero displacement'):
        dq.CatState(0.0, 0.0, p=1)
    even = dq.CatState(0.0, 0.0, p=0)
    assert even.weight.sum().item() == 1
    assert torch.count_nonzero(even.mean) == 0


def test_bosonic_cat_state_interfered_matches_fock():
    # Bosonic CatState has complex-mean off-diagonal Gaussian components: strong test of holomorphic formulas.
    cat = dq.CatState(r=0.8, theta=0.2, p=0, cutoff=16).double()
    vac = dq.BosonicState('vac', nmode=1, cutoff=16).double()
    cir_bos = dq.QumodeCircuit(2, [cat, vac], backend='bosonic', cutoff=16)
    cir_bos.bs([0, 1], [torch.tensor(0.65, dtype=torch.double), torch.tensor(0.3, dtype=torch.double)])
    cir_bos.loss_db(0, torch.tensor(0.5, dtype=torch.double))
    cir_bos.double()
    cir_bos()

    # Exact even cat ket |cat+> ~ |alpha> + |-alpha> on Fock backend.
    alpha = 0.8 * math.cos(0.2) + 1j * 0.8 * math.sin(0.2)
    cutoff = 16
    n = torch.arange(cutoff, dtype=torch.double)
    coh = torch.exp(torch.tensor(-0.5 * abs(alpha) ** 2, dtype=torch.double)) * (
        torch.tensor(alpha, dtype=torch.complex128) ** n / torch.lgamma(n + 1).mul(0.5).exp()
    )
    coh_neg = torch.exp(torch.tensor(-0.5 * abs(alpha) ** 2, dtype=torch.double)) * (
        torch.tensor(-alpha, dtype=torch.complex128) ** n / torch.lgamma(n + 1).mul(0.5).exp()
    )
    cat_ket = coh + coh_neg
    cat_ket = cat_ket / torch.linalg.vector_norm(cat_ket)
    init_ket = torch.zeros(1, cutoff, cutoff, dtype=torch.complex128)
    init_ket[0, :, 0] = cat_ket
    init_dm = torch.einsum('bij,bkl->bijkl', init_ket, init_ket.conj())

    cir_fock = dq.QumodeCircuit(2, 'vac', cutoff=cutoff, backend='fock', basis=False, den_mat=True)
    cir_fock.bs([0, 1], [torch.tensor(0.65, dtype=torch.double), torch.tensor(0.3, dtype=torch.double)])
    cir_fock.loss_db(0, torch.tensor(0.5, dtype=torch.double))
    cir_fock.double()
    cir_fock(state=init_dm)

    powers = [(0, 0), (1, 1), (2, 1), (2, 2), (3, 0)]
    for kw in [
        {},
        {'normal_ordered': True},
        {'centered': False},
        {'powers': powers},
        {'powers': powers, 'normal_ordered': True},
        {'powers': powers, 'centered': True},
    ]:
        out_bos = cir_bos.photon_number_moments(**kw)
        out_fock = cir_fock.photon_number_moments(**kw)
        if isinstance(out_bos, tuple):
            torch.testing.assert_close(out_bos[0], out_fock[0], atol=1e-7, rtol=1e-7)
            torch.testing.assert_close(out_bos[1], out_fock[1], atol=1e-7, rtol=1e-7)
        else:
            torch.testing.assert_close(out_bos, out_fock, atol=1e-7, rtol=1e-7)


def test_bargmann_post_select_unnormalized_sum_and_zero_branch():
    # Verify event-weighted conservation across mutually exclusive threshold outcomes (0 and 1),
    # and clean zero output for impossible zero-probability batch entries.
    cir = dq.QumodeCircuit(3, 'vac', backend='bargmann', den_mat=True)
    cir.s2([0, 2], encode=True)
    cir.bs([0, 1], [torch.tensor(0.6, dtype=torch.double), torch.tensor(0.25, dtype=torch.double)])
    cir.d(1, torch.tensor(0.15, dtype=torch.double), torch.tensor(0.4, dtype=torch.double))
    cir.loss_db(2, torch.tensor(0.7, dtype=torch.double))
    cir.double()

    # batch[0]: r=0 (impossible click on mode 2); batch[1]: r=0.35 (nonzero click).
    data = torch.tensor([[0.0, 0.0], [0.35, 0.1]], dtype=torch.double)
    cir(data)

    powers = [(0, 0), (1, 0), (1, 1), (2, 1)]
    uncond_raw2, uncond_mean = cir.photon_number_moments([0, 1], centered=False)
    uncond_g2, _ = cir.photon_number_moments([0, 1], normal_ordered=True)
    uncond_p = cir.photon_number_moments([0, 1], powers=powers)

    branch0, p0 = cir.post_select(2, 0, detector='threshold', normalize=False)
    branch1, p1 = cir.post_select(2, 1, detector='threshold', normalize=False)

    # Zero-probability branch must produce finite exact zeros with normalize=False, and reject normalize=True.
    b1_cov_u, b1_mean_u = branch1.photon_number_moments(centered=True, normalize=False)
    b1_p_u = branch1.photon_number_moments(powers=powers, normalize=False)
    b1_p_cen_u = branch1.photon_number_moments(powers=powers, centered=True, normalize=False)
    assert torch.count_nonzero(b1_cov_u[0]) == 0
    assert torch.count_nonzero(b1_mean_u[0]) == 0
    assert torch.count_nonzero(b1_p_u[0]) == 0
    assert torch.count_nonzero(b1_p_cen_u[0]) == 0
    torch.testing.assert_close(b1_p_u[:, 0], p1)
    with pytest.raises(ValueError, match='positive state weight'):
        branch1.photon_number_moments()

    # Event-weighted raw and normal-ordered moments sum exactly to the unconditional state moments.
    r2_0, m_0 = branch0.photon_number_moments(centered=False, normalize=False)
    r2_1, m_1 = branch1.photon_number_moments(centered=False, normalize=False)
    g2_0, _ = branch0.photon_number_moments(normal_ordered=True, normalize=False)
    g2_1, _ = branch1.photon_number_moments(normal_ordered=True, normalize=False)
    p_0 = branch0.photon_number_moments(powers=powers, normalize=False)

    torch.testing.assert_close(m_0 + m_1, uncond_mean, atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(r2_0 + r2_1, uncond_raw2, atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(g2_0 + g2_1, uncond_g2, atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(p_0 + b1_p_u, uncond_p, atol=1e-12, rtol=1e-11)

    # Normalized conditional moments on PNR post-selection (naux > 0 path) match Fock density matrix.
    cir_f = dq.QumodeCircuit(3, 'vac', cutoff=9, backend='fock', basis=False, den_mat=True)
    cir_f.s2([0, 2], encode=True)
    cir_f.bs([0, 1], [torch.tensor(0.6, dtype=torch.double), torch.tensor(0.25, dtype=torch.double)])
    cir_f.d(1, torch.tensor(0.15, dtype=torch.double), torch.tensor(0.4, dtype=torch.double))
    cir_f.loss_db(2, torch.tensor(0.7, dtype=torch.double))
    cir_f.double()
    cir_f(data[1])
    cir(data[1])
    pnr_b, _ = cir.post_select(2, 1, detector='pnrd', normalize=True)
    pnr_f_state, _ = cir_f.post_select(2, 1, detector='pnrd', normalize=True)
    cir_f_read = dq.QumodeCircuit(2, 'vac', cutoff=9, backend='fock', basis=False, den_mat=True).double()
    cir_f_read(state=pnr_f_state.state)
    torch.testing.assert_close(
        pnr_b.photon_number_moments(powers=powers, centered=True),
        cir_f_read.photon_number_moments(powers=powers, centered=True),
        atol=1e-4,
        rtol=1e-4,
    )
    torch.testing.assert_close(
        pnr_b.photon_number_moments(normal_ordered=True)[0],
        cir_f_read.photon_number_moments(normal_ordered=True)[0],
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.parametrize('backend', ['gaussian', 'bosonic', 'bargmann', 'fock'])
def test_batched_autograd_gradients_match_finite_difference(backend):
    def eval_obj(data):
        if backend == 'bosonic':
            cat = dq.CatState(r=0.45, theta=0.2, p=0, cutoff=10).double()
            vac = dq.BosonicState('vac', nmode=1, cutoff=10).double()
            cir = dq.QumodeCircuit(2, [cat, vac], backend='bosonic', cutoff=10)
        else:
            kw = {'cutoff': 8, 'basis': False, 'den_mat': True} if backend == 'fock' else {}
            if backend == 'bargmann':
                kw = {'den_mat': True}
            cir = dq.QumodeCircuit(2, 'vac', backend=backend, **kw)
            cir.s(0, torch.tensor(0.25, dtype=torch.double))
            cir.d(1, torch.tensor(0.2, dtype=torch.double))
        cir.mzi([0, 1], encode=True)
        cir.loss_db(0, torch.tensor(0.6, dtype=torch.double))
        cir.double()
        cir(data)
        cov, mean = cir.photon_number_moments()
        higher = cir.photon_number_moments(powers=[(2, 1), (1, 1)], centered=True)
        fac = cir.photon_number_moments(powers=[(2, 1)], normal_ordered=True)
        return (cov.sum() + mean.sum() + higher.sum() + fac.sum()).reshape(())

    data = torch.tensor([[0.4, 0.3], [0.9, -0.2]], dtype=torch.double, requires_grad=True)
    val = eval_obj(data)
    val.backward()
    assert data.grad is not None and torch.isfinite(data.grad).all()

    eps = 1e-6
    fd_grad = torch.zeros_like(data)
    with torch.no_grad():
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                dp = data.clone()
                dm = data.clone()
                dp[i, j] += eps
                dm[i, j] -= eps
                fd_grad[i, j] = (eval_obj(dp) - eval_obj(dm)) / (2 * eps)
    torch.testing.assert_close(data.grad, fd_grad, atol=1e-6, rtol=1e-5)


# Keep the existing [backend-dtype-device] IDs when routing devices through the shared fixture.
@pytest.mark.parametrize('torch_device', ['cpu', 'cuda', 'mps'], indirect=True)
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('backend', ['gaussian', 'bosonic', 'bargmann', 'fock'])
def test_photon_number_moments_device_dtype_and_grad(torch_device, dtype, backend, require_complex_solve):
    device = torch_device
    if device == 'mps' and dtype == torch.float64:
        pytest.skip('MPS does not support float64')
    if backend == 'bargmann':
        require_complex_solve(device)

    def build_and_eval(target_device):
        if backend == 'bosonic':
            cat = dq.CatState(r=0.45, theta=0.2, p=0, cutoff=10).to(device=target_device, dtype=dtype)
            vac = dq.BosonicState('vac', nmode=1, cutoff=10).to(device=target_device, dtype=dtype)
            cir = dq.QumodeCircuit(2, [cat, vac], backend='bosonic', cutoff=10)
        elif backend == 'bargmann':
            cir = dq.QumodeCircuit(2, [1, 0], backend='bargmann', den_mat=True)
        elif backend == 'fock':
            cir = dq.QumodeCircuit(2, 'vac', cutoff=8, backend='fock', basis=False, den_mat=True)
        else:
            cir = dq.QumodeCircuit(2, 'vac', backend='gaussian')
        cir.s(0, 0.22)
        if target_device == 'mps' or device == 'mps':
            # Parameter gradient without vmap avoids upstream PyTorch MPS scatter/vmap limitations while
            # verifying full forward + backward parity of photon_number_moments on Apple GPUs.
            params = torch.tensor([0.35, 0.2], device=target_device, dtype=dtype, requires_grad=True)
            if backend == 'fock':
                # Exercise both squeezing phase derivatives in the same CPU/MPS comparison.
                cir.s(0, params[0], params[1])
                cir.s2([0, 1], params[1], params[0])
            cir.bs([0, 1], [params[0], params[1]])
            cir.loss_db(0, 0.5)
            cir.to(device=target_device, dtype=dtype)
            cir()
        else:
            cir.mzi([0, 1], encode=True)
            cir.loss_db(0, 0.5)
            cir.to(device=target_device, dtype=dtype)
            params = torch.tensor([[0.35, 0.2], [0.75, -0.15]], device=target_device, dtype=dtype, requires_grad=True)
            cir(params)
        powers = torch.tensor([[0, 0], [1, 1], [2, 1], [3, 0]], device=target_device)
        cov, mean = cir.photon_number_moments([1, 0])
        g2_num, _ = cir.photon_number_moments([1, 0], normal_ordered=True)
        p_raw = cir.photon_number_moments([1, 0], powers=powers)
        p_no = cir.photon_number_moments([1, 0], powers=powers, normal_ordered=True)
        p_cen = cir.photon_number_moments([1, 0], powers=powers, centered=True)
        loss = cov.sum() + mean.sum() + g2_num.sum() + p_raw.sum() + p_no.sum() + p_cen.sum()
        loss.backward()
        return (cov, mean, g2_num, p_raw, p_no, p_cen, params.grad)

    outputs = build_and_eval(device)
    for tensor in outputs:
        assert tensor.device.type == device
        assert tensor.dtype == dtype
        assert torch.isfinite(tensor).all()

    if device != 'cpu':
        cpu_outputs = build_and_eval('cpu')
        tol = {'atol': 5e-5, 'rtol': 5e-4} if dtype == torch.float32 else {'atol': 1e-11, 'rtol': 1e-10}
        for dev_tensor, cpu_tensor in zip(outputs, cpu_outputs, strict=True):
            torch.testing.assert_close(dev_tensor.cpu(), cpu_tensor, **tol)


@pytest.mark.parametrize('backend', ['fock', 'bargmann'])
def test_photon_number_moments_small_state_weight_and_batched_non_gaussian(backend):
    # Tiny state weight (1e-200) must not underflow to NaN or wrong central moments.
    ket = torch.ones(1, 3, dtype=torch.complex128) * (1e-100 / math.sqrt(3))
    cir = dq.QumodeCircuit(1, ket, backend=backend, cutoff=3, basis=False)
    cir()
    cov, mean = cir.photon_number_moments()
    p_cen = cir.photon_number_moments(powers=[(2,), (3,), (4,)], centered=True)
    w_cov, w_mean = cir.photon_number_moments(normalize=False)
    w_p_cen = cir.photon_number_moments(powers=[(2,), (3,), (4,)], centered=True, normalize=False)
    torch.testing.assert_close(mean[0, 0], torch.tensor(1.0, dtype=torch.double))
    torch.testing.assert_close(cov[0, 0, 0], torch.tensor(2.0 / 3.0, dtype=torch.double))
    torch.testing.assert_close(p_cen[0], torch.tensor([2.0 / 3.0, 0.0, 2.0 / 3.0], dtype=torch.double))
    torch.testing.assert_close(w_cov / 1e-200, cov)
    torch.testing.assert_close(w_mean / 1e-200, mean)
    torch.testing.assert_close(w_p_cen / 1e-200, p_cen)


def test_direct_moments_broadcast_and_unbatched_bosonic_shapes():
    cov1 = torch.eye(4, dtype=torch.double).unsqueeze(0)
    mean3 = torch.randn(3, 4, 1, dtype=torch.double)
    cov_a, mean_a = photon_number_moments_gaussian(cov1, mean3, [0, 1])
    p_a = photon_number_moments_gaussian(cov1, mean3, [0, 1], powers=[(0, 0), (1, 0), (2, 0)])
    assert cov_a.shape == (3, 2, 2) and mean_a.shape == (3, 2) and p_a.shape == (3, 3)

    cov3 = torch.eye(4, dtype=torch.double).unsqueeze(0).expand(3, -1, -1).clone()
    mean1 = torch.zeros(1, 4, 1, dtype=torch.double)
    p_b = photon_number_moments_gaussian(cov3, mean1, [0, 1], powers=[(0, 0), (1, 0), (2, 0)])
    assert p_b.shape == (3, 3)

    cat = dq.CatState(r=0.5, theta=0.1, p=0, cutoff=8).double()
    cov_bos, mean_bos = photon_number_moments_bosonic(cat.cov[0], cat.mean[0], cat.weight[0], [0])
    p_bos = photon_number_moments_bosonic(cat.cov[0], cat.mean[0], cat.weight[0], [0], powers=[(0,), (2,)])
    assert cov_bos.shape == (1, 1, 1) and mean_bos.shape == (1, 1) and p_bos.shape == (1, 2)


def test_bargmann_tdm_loop_photon_number_moments_matches_global():
    cir = dq.QumodeCircuit(2, 'vac', backend='bargmann', den_mat=True)
    cir.s(0, torch.tensor(0.25, dtype=torch.double))
    cir.mzi([0, 1], [torch.tensor(0.6, dtype=torch.double), torch.tensor(0.2, dtype=torch.double)])
    cir.delay(
        0,
        ntau=1,
        inputs=[torch.tensor(0.5, dtype=torch.double), torch.tensor(0.1, dtype=torch.double)],
        convention='mzi',
    )
    cir.double()

    # Step 0 then step 1 via explicit memory vs global_circuit(nstep=2).
    joint0 = cir()
    out0 = cir.tdm_output_wires(1)[0].tolist()
    mem = joint0.partial_trace(out0)
    cir(memory=mem)
    cov_loop, mean_loop = cir.photon_number_moments()
    p_loop = cir.photon_number_moments(powers=[(1, 1), (2, 1)], normal_ordered=True)

    g_cir = cir.global_circuit(nstep=2)
    g_st = g_cir()
    step1_wires = cir.tdm_output_wires(2)[1].tolist()
    cov_g, mean_g = g_st.photon_number_moments(step1_wires)
    p_g = g_st.photon_number_moments(step1_wires, powers=[(1, 1), (2, 1)], normal_ordered=True)

    torch.testing.assert_close(mean_loop, mean_g, atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(cov_loop, cov_g, atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(p_loop, p_g, atol=1e-12, rtol=1e-11)


def test_distributed_moments_without_process_group():
    """A single shard retains the Fock weight and the cutoff of the supplied state."""
    state = dq.DistributedFockState([(0.5, [2, 1]), (0.5j, [0, 0])], cutoff=3)
    cir = dq.DistributedQumodeCircuit(2, state)
    # The trainable phase leaves photon counts unchanged. Inference reuses the local storage.
    cir.ps(0, torch.tensor(0.35, requires_grad=True))
    amps = state.amps
    assert cir().amps is amps and not amps.requires_grad
    with torch.no_grad():
        assert not cir(with_grad=True).amps.requires_grad
    cov, mean = cir.photon_number_moments([1, 0])
    torch.testing.assert_close(mean, torch.tensor([[0.5, 1.0]]))
    torch.testing.assert_close(cov, torch.tensor([[[0.25, 0.5], [0.5, 1.0]]]))
    factorial = cir.photon_number_moments([1, 0], powers=[(0, 0), (1, 2)], normal_ordered=True, normalize=False)
    torch.testing.assert_close(factorial, torch.tensor([[0.5, 0.5]]))
    mean, var = cir.photon_number_mean_var([1, 0])
    torch.testing.assert_close(mean, torch.tensor([[0.5, 0.25]]))
    torch.testing.assert_close(var, torch.tensor([[0.75, 0.1875]]))


def test_photon_number_moments_validation_and_unsupported():
    cir = dq.QumodeCircuit(2, 'vac', backend='gaussian').double()
    cir()
    with pytest.raises(ValueError, match='normal_ordered and centered'):
        cir.photon_number_moments(normal_ordered=True, centered=True)
    with pytest.raises(ValueError, match='powers'):
        cir.photon_number_moments(powers=[[-1, 0]])
    with pytest.raises(ValueError, match='powers'):
        cir.photon_number_moments(powers=[])
    with pytest.raises(ValueError, match='wires'):
        cir.photon_number_moments(wires=[0, 0])

    cir_basis = dq.QumodeCircuit(2, [1, 0], backend='fock', basis=True)
    cir_basis()
    with pytest.raises(NotImplementedError, match='basis=False'):
        cir_basis.photon_number_moments()

    cir_mps = dq.QumodeCircuit(2, 'vac', cutoff=3, backend='fock', basis=False, mps=True, chi=4)
    cir_mps()
    with pytest.raises(NotImplementedError, match='MPS'):
        cir_mps.photon_number_moments()

    cir_delay_g = dq.QumodeCircuit(2, 'vac', backend='gaussian')
    cir_delay_g.delay(0, ntau=1, convention='mzi')
    cir_delay_g()
    with pytest.raises(NotImplementedError, match='TDM'):
        cir_delay_g.photon_number_moments()


@pytest.mark.parametrize('backend', ['gaussian', 'bosonic'])
def test_coherent_state_float32_no_2nd_order_cancellation(backend):
    cir = dq.QumodeCircuit(2, 'vac', backend=backend)
    cir.d(0, 0.01, 0.0)
    cir.d(1, 5000.0, 0.0)
    cir()

    g2_weak, mean_weak = cir.photon_number_moments(0, normal_ordered=True)
    g2_weak_p = cir.photon_number_moments(0, powers=[(2,)], normal_ordered=True)
    var_strong, mean_strong = cir.photon_number_moments(1)
    var_strong_p = cir.photon_number_moments(1, powers=[(2,)], centered=True)

    torch.testing.assert_close(mean_weak[0, 0], torch.tensor(1e-4, dtype=torch.float32), atol=1e-9, rtol=1e-5)
    torch.testing.assert_close(g2_weak[0, 0, 0], torch.tensor(1e-8, dtype=torch.float32), atol=1e-12, rtol=1e-5)
    torch.testing.assert_close(g2_weak_p[0, 0], torch.tensor(1e-8, dtype=torch.float32), atol=1e-12, rtol=1e-5)
    torch.testing.assert_close(mean_strong[0, 0], torch.tensor(2.5e7, dtype=torch.float32), atol=0.0, rtol=1e-5)
    torch.testing.assert_close(var_strong[0, 0, 0], torch.tensor(2.5e7, dtype=torch.float32), atol=0.0, rtol=1e-5)
    if backend == 'gaussian':
        torch.testing.assert_close(var_strong_p[0, 0], torch.tensor(2.5e7, dtype=torch.float32), atol=0.0, rtol=1e-5)
        # Higher-order centered moments of strong coherent state (alpha=5000) via cumulants.
        c4 = cir.photon_number_moments(1, powers=[(4,)], centered=True)[0, 0]
        lam = 2.5e7
        torch.testing.assert_close(c4, torch.tensor(lam + 3 * lam**2, dtype=torch.float32), atol=0.0, rtol=1e-5)


def test_bargmann_float32_weak_coherent_and_high_order_fock_centered():
    cir = dq.QumodeCircuit(2, 'vac', backend='bargmann')
    cir.d(0, 0.01, 0.0)
    cir.d(1, 5.0, 0.0)
    cir()
    g2_weak, _ = cir.photon_number_moments(0, normal_ordered=True)
    var_strong, _ = cir.photon_number_moments(1)
    torch.testing.assert_close(g2_weak[0, 0, 0], torch.tensor(1e-8, dtype=torch.float32), atol=1e-12, rtol=1e-5)
    torch.testing.assert_close(var_strong[0, 0, 0], torch.tensor(25.0, dtype=torch.float32), atol=1e-4, rtol=1e-5)

    # Number state |6> has identically zero central moments of all positive orders.
    state = dq.BargmannState([6])
    cen = state.photon_number_moments(powers=[(2,), (4,), (6,), (8,)], centered=True)
    torch.testing.assert_close(cen, torch.zeros(1, 4, dtype=torch.float32), atol=1e-6, rtol=0.0)


@pytest.mark.parametrize('backend', ['fock', 'gaussian', 'bosonic', 'bargmann'])
def test_high_order_vacuum_moments_no_overflow_or_nan(backend):
    kw = {'cutoff': 64, 'basis': False} if backend == 'fock' else {}
    cir = dq.QumodeCircuit(1, 'vac', backend=backend, **kw)
    cir()
    for options in ({}, {'normal_ordered': True}, {'centered': True}):
        val = cir.photon_number_moments(powers=[(27,)], **options)
        assert torch.isfinite(val).all()
        torch.testing.assert_close(val, torch.zeros(1, 1, dtype=val.dtype), atol=0.0, rtol=0.0)

    if backend == 'fock':
        ket = torch.zeros(1, 64, dtype=torch.complex64, requires_grad=True)
        init = ket + torch.eye(1, 64, dtype=torch.complex64)
        cir(state=init)
        loss = (
            cir.photon_number_moments(powers=[(27,)]).sum()
            + cir.photon_number_moments(powers=[(27,)], normal_ordered=True).sum()
            + cir.photon_number_moments(powers=[(27,)], centered=True).sum()
        )
        loss.backward()
        assert ket.grad is not None and torch.isfinite(ket.grad).all()


@pytest.mark.parametrize('device', _cpu_mps)
@pytest.mark.parametrize('kind', ['raw', 'factorial', 'centered'])
@pytest.mark.parametrize('powers', [None, [(2,)]], ids=['matrix', 'powers'])
def test_fock_second_moment_hessian(device, kind, powers):

    def moment(t):
        cir = dq.QumodeCircuit(1, 'vac', backend='fock', cutoff=3, basis=False).to(device)
        ket = torch.stack([t.cos(), torch.zeros_like(t), t.sin()]).cfloat()
        cir(state=ket[None])
        result = cir.photon_number_moments(
            powers=powers, normal_ordered=kind == 'factorial', centered=kind == 'centered'
        )
        return (result[0] if powers is None else result).sum()

    # For cos(t)|0> + sin(t)|2>, the three moments are 4 sin²(t), 2 sin²(t) and sin²(2t).
    t = torch.tensor(0.25, device=device)
    expected = {'raw': 8 * (2 * t).cos(), 'factorial': 4 * (2 * t).cos(), 'centered': 8 * (4 * t).cos()}
    torch.testing.assert_close(torch.autograd.functional.hessian(moment, t), expected[kind])
    torch.testing.assert_close(torch.func.hessian(moment)(t), expected[kind])


def test_fock_high_order_gradients_through_zero_terms():
    # Positive probabilities whose partial sums over one wire cancel at t = 0.
    t = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    probs = 0.25 + t * torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float64)
    cir = dq.QumodeCircuit(2, 'vac', cutoff=2, basis=False, den_mat=True)
    cir(state=torch.diag(probs.to(torch.complex128)).reshape(1, 2, 2, 2, 2))
    cov = cir.photon_number_moments()[0][0, 0, 1]
    m11 = cir.photon_number_moments(powers=[(1, 1)], centered=True).sum()
    grad_cov = torch.autograd.grad(cov, t, retain_graph=True)[0]
    grad_m11 = torch.autograd.grad(m11, t)[0]
    torch.testing.assert_close(grad_m11, grad_cov)
    torch.testing.assert_close(grad_m11, torch.tensor(1.0, dtype=torch.float64))

    # A probability that is zero at t = 0 but has a nonzero derivative.
    num = torch.arange(3, dtype=torch.float64)
    options = {
        'raw': ({}, lambda p, mean: (p * num**2).sum()),
        'normal_ordered': ({'normal_ordered': True}, lambda p, mean: (p * num * (num - 1)).sum()),
        'centered': ({'centered': True}, lambda p, mean: (p * (num - mean) ** 2).sum()),
    }
    for name, (kwargs, reference) in options.items():
        t = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        probs = torch.stack([0.5 + 0 * t, 0.5 - t, t])
        cir = dq.QumodeCircuit(1, 'vac', cutoff=3, basis=False, den_mat=True)
        cir(state=torch.diag(probs.to(torch.complex128)).reshape(1, 3, 3))
        value = cir.photon_number_moments(powers=[(2,)], **kwargs).sum()
        expected = reference(probs, (probs * num).sum())
        torch.testing.assert_close(value, expected, msg=name)
        grad = torch.autograd.grad(value, t, retain_graph=True)[0]
        torch.testing.assert_close(grad, torch.autograd.grad(expected, t)[0], msg=name)


def test_fock_high_order_overflow_on_zero_probability():
    # 63**200 overflows float64, but those levels have zero probability in the vacuum.
    ket = torch.zeros(1, 64, dtype=torch.complex128, requires_grad=True)
    cir = dq.QumodeCircuit(1, 'vac', cutoff=64, basis=False)
    cir(state=ket + torch.eye(1, 64, dtype=torch.complex128))
    loss = 0
    for options in ({}, {'normal_ordered': True}, {'centered': True}):
        val = cir.photon_number_moments(powers=[(200,)], **options)
        torch.testing.assert_close(val, torch.zeros(1, 1, dtype=val.dtype), atol=0.0, rtol=0.0)
        loss = loss + val.sum()
    loss.backward()
    assert ket.grad is not None and torch.isfinite(ket.grad).all()


@pytest.mark.parametrize(('device', 'order'), [('cpu', 500), pytest.param('mps', 60, marks=_requires_mps)])
def test_fock_centered_vacuum_gradient_across_multiple_chunks(device, order):
    # Even the gradient between two power chunks can overflow the accumulation dtype.
    ket = torch.zeros(1, 64, device=device, dtype=torch.cfloat)
    ket[0, 0] = 1
    ket.requires_grad_()
    cir = dq.QumodeCircuit(1, 'vac', cutoff=64, basis=False).to(device)
    cir(state=ket)
    moment = cir.photon_number_moments(powers=[(order,)], centered=True)
    torch.testing.assert_close(torch.autograd.grad(moment.sum(), ket)[0], torch.zeros_like(ket))


def _rare_level_moment(t, k, **options):
    # p[35] = 1e-10 t is zero at t = 0, and the moment is linear in t with slope 1e-10 * 35**k.
    p = t.new_zeros(36)
    p[35] = t.new_full((), 1e-10) * t
    p[0] = 1 - p[35]
    cir = dq.QumodeCircuit(1, 'vac', cutoff=36, basis=False, den_mat=True).to(t.device)
    cir(state=p.diag().to(torch.complex64)[None])
    return cir.photon_number_moments(powers=[(k,)], normalize=False, **options).sum()


@pytest.mark.parametrize('device', _cpu_mps)
def test_fock_directional_derivative_through_zero_probability(device):
    # 35**26 * 1e-10 fits float32 although 35**26 does not: the value and the tangent of the zero probability
    # at t = 0 must not overflow or be dropped by the overflow guard.
    one = torch.tensor(1.0, device=device)
    slope = torch.tensor(1e-10 * 35.0**26, device=device)
    for options in ({}, {'centered': True}):
        torch.testing.assert_close(_rare_level_moment(one, 26, **options), slope, rtol=1e-5, atol=0)
        zero = torch.zeros_like(one)
        _, tangent = torch.func.jvp(functools.partial(_rare_level_moment, k=26, **options), (zero,), (one,))
        torch.testing.assert_close(tangent, slope, rtol=1e-5, atol=0)
    # Every level of the 36th factorial moment is below 36, so it vanishes before any product overflows.
    assert _rare_level_moment(one, 36, normal_ordered=True).item() == 0


@pytest.mark.parametrize('device', _cpu_mps)
@pytest.mark.parametrize('normal_ordered', [False, True])
def test_fock_scaled_reverse_gradient_at_zero_probability(device, normal_ordered):
    # The level factor overflows float32, but the gradient of the scaled loss fits.
    # Its slope must be the same at zero and at a small positive probability.
    t = torch.tensor([0.0, 1e-10], device=device, requires_grad=True)
    p = t.new_zeros(2, 36)
    p[:, 0], p[:, 35] = 1 - t, t
    cir = dq.QumodeCircuit(1, 'vac', cutoff=36, basis=False, den_mat=True).to(device)
    cir(state=p.diag_embed().cfloat())
    k = 35 if normal_ordered else 26
    factor = math.factorial(35) if normal_ordered else 35**26
    moment = cir.photon_number_moments(powers=[(k,)], normal_ordered=normal_ordered, normalize=False)
    grad = torch.autograd.grad(1e-10 * moment.sum(), t)[0]
    torch.testing.assert_close(grad, torch.full_like(t, 1e-10 * factor), rtol=1e-5, atol=0)


@pytest.mark.parametrize('device', _cpu_mps)
def test_joint_fock_zero_probability_gradients(device):
    # Each individual factor 9**21 fits, but their product would give 0 * inf in the ket gradient.
    ket = torch.zeros(1, 10, 10, device=device, dtype=torch.cfloat)
    ket[0, 0, 0] = 1
    ket.requires_grad_()
    cir = dq.QumodeCircuit(2, 'vac', cutoff=10, basis=False).to(device)
    cir(state=ket)
    value = cir.photon_number_moments(powers=[(21, 21)]).sum()
    assert value.item() == 0
    torch.testing.assert_close(torch.autograd.grad(value, ket)[0], torch.zeros_like(ket))

    # The same joint exponent has a finite directional derivative for a small incoming probability.
    def moment(t):
        p = t.new_zeros(100)
        p[-1] = t * t.new_full((), 1e-10)
        p[0] = 1 - p[-1]
        state = p.diag().cfloat().reshape(1, 10, 10, 10, 10)
        circuit = dq.QumodeCircuit(2, 'vac', cutoff=10, basis=False, den_mat=True).to(device)
        circuit(state=state)
        return circuit.photon_number_moments(powers=[(21, 21)], normalize=False).sum()

    one = torch.tensor(1.0, device=device)
    _, tangent = torch.func.jvp(moment, (torch.zeros_like(one),), (one,))
    torch.testing.assert_close(tangent, one * (1e-10 * 9**42), rtol=1e-5, atol=0)


def test_fock_level_terms_with_float32_accumulation():
    # MPS accumulates in float32: the factor 35**26 overflows there, so it must be applied in chunks.
    from deepquantum.photonic.moments import _fock_level_terms

    num = torch.arange(36, dtype=torch.float32)

    def total(t, k, falling=False):
        p = t.new_zeros(36)
        p[35] = 1e-10 * t
        p[0] = 1 - p[35]
        return _fock_level_terms(p, num, k, falling=falling, max_base=35).sum()

    one, slope = torch.tensor(1.0), torch.tensor(1e-10 * 35.0**26)
    torch.testing.assert_close(total(one, 26), slope, rtol=1e-5, atol=0)
    _, tangent = torch.func.jvp(lambda t: total(t, 26), (torch.tensor(0.0),), (one,))
    torch.testing.assert_close(tangent, slope, rtol=1e-5, atol=0)
    assert total(one, 36, falling=True).item() == 0


def _bosonic_cancelling_state(t):
    # Two components whose weights cancel at t = 0; the weighted variance is t / 4 + t**2 / 2.
    cov = torch.stack([(1 + t) * torch.eye(2), torch.eye(2)])
    mean = torch.zeros(2, 2, 1, dtype=torch.cfloat)
    weight = torch.stack([torch.ones_like(t), t - 1])
    return [cov[None], mean[None], weight[None]]


def test_zero_weight_jvp_with_explicit_powers():
    def bargmann(t):
        rho = t * torch.eye(2, dtype=torch.cfloat) / 2
        state = dq.BargmannState(rho, nmode=1, den_mat=True)
        return state.photon_number_moments(powers=[(2,)], centered=True, normalize=False).sum()

    def bosonic(t):
        cir = dq.QumodeCircuit(1, 'vac', backend='bosonic')
        cir(state=_bosonic_cancelling_state(t))
        return cir.photon_number_moments(powers=[(2,)], centered=True, normalize=False).sum()

    for fn in (bargmann, bosonic):
        _, tangent = torch.func.jvp(fn, (torch.tensor(0.0),), (torch.tensor(1.0),))
        torch.testing.assert_close(tangent, torch.tensor(0.25), msg=fn.__name__)


def test_zero_weight_high_order_jvp_includes_covariance_change():
    def moments(t):
        cir = dq.QumodeCircuit(1, 'vac', backend='bosonic')
        cir(state=_bosonic_cancelling_state(t))
        return cir.photon_number_moments(powers=[(2,), (4,), (8,)], centered=True, normalize=False)

    zero = torch.tensor(0.0)
    value, tangent = torch.func.jvp(moments, (zero,), (torch.ones_like(zero),))
    # The limiting normalized distribution puts equal probability on zero and one photon.
    torch.testing.assert_close(value, torch.zeros_like(value))
    torch.testing.assert_close(tangent, torch.tensor([[0.25, 0.0625, 1 / 256]]))


def _cancelling_components(t, shift):
    # Component 0 changes its covariance (and its mean when shift != 0) with t; component 1 is the
    # vacuum. The weights 1 and t - 1 cancel at t = 0, where both components are the vacuum.
    scale = dqp.hbar / (4 * dqp.kappa**2)
    eye = torch.eye(2, dtype=torch.float64)
    cov = torch.stack([(1 + t) * scale * eye, scale * eye])
    mean = torch.stack([torch.stack([shift * t * scale**0.5, 0 * t]), torch.zeros(2, dtype=torch.float64)])
    weight = torch.stack([torch.ones_like(t), t - 1])
    return cov, mean.unsqueeze(-1), weight


@pytest.mark.parametrize('shift', [0.0, 1.5])
def test_zero_weight_jvp_includes_component_changes(shift):
    from deepquantum.photonic.bargmann import BargmannPolyExp, gaussian_to_bargmann

    def bosonic(t):
        cov, mean, weight = _cancelling_components(t, shift)
        cir = dq.QumodeCircuit(1, 'vac', backend='bosonic')
        cir(state=[cov[None], mean[None].to(torch.complex128), weight[None].to(torch.complex128)])
        return cir.photon_number_moments(normalize=False)[0].sum()

    def bargmann(t):
        cov, mean, weight = _cancelling_components(t, shift)
        mat_a, vec_b, coeff_c = gaussian_to_bargmann(cov, mean, den_mat=True)
        coeff = coeff_c.to(mat_a.dtype) * weight.to(mat_a.dtype)
        polyexp = BargmannPolyExp._from_tensors(mat_a[None], vec_b[None], coeff[None])
        return dq.BargmannState(polyexp, nmode=1, den_mat=True).photon_number_moments(normalize=False)[0].sum()

    for fn in (bosonic, bargmann):
        zero = torch.tensor(0.0, dtype=torch.float64)
        _, tangent = torch.func.jvp(fn, (zero,), (torch.ones_like(zero),))
        # Richardson extrapolation of the right difference quotient cancels its O(h) error.
        h = torch.tensor(1e-3, dtype=torch.float64)
        reference = 2 * fn(h) / h - fn(2 * h) / (2 * h)
        torch.testing.assert_close(tangent, reference, atol=1e-5, rtol=1e-5, msg=fn.__name__)
        if shift == 0.0:
            # Weighted variance t / 4 + t**2 / 2 from the review.
            torch.testing.assert_close(tangent, torch.tensor(0.25, dtype=torch.float64), msg=fn.__name__)


def test_zero_weight_jvp_keeps_shot_noise_of_bright_components():
    # rho(w) = w * rho_0 has unnormalized covariance w * Cov(rho_0), so the right derivative at w = 0 is the
    # covariance of rho_0. For bright components it is far below mean**2, which must not cancel in float32.
    def bosonic(means, weights):
        nmode = means.shape[-1] // 2
        cov = torch.eye(2 * nmode).expand(1, len(weights), -1, -1)
        mean = means.to(torch.cfloat).reshape(1, len(weights), 2 * nmode, 1)

        def covariance(w):
            cir = dq.QumodeCircuit(nmode, 'vac', backend='bosonic')
            cir(state=[cov, mean, w * torch.tensor([weights], dtype=torch.cfloat)])
            return cir.photon_number_moments(normalize=False)[0]

        return covariance

    # Review case: an equal mixture of |+5000> and |-5000> is Poissonian with variance 25000000.
    covariance = bosonic(torch.tensor([[10000.0, 0.0], [-10000.0, 0.0]]), [0.5, 0.5])
    _, tangent = torch.func.jvp(covariance, (torch.tensor(0.0),), (torch.tensor(1.0),))
    torch.testing.assert_close(tangent, torch.tensor([[[25000000.0]]]))

    # Three bright components on two modes, against the covariance from a float64 state.
    means = torch.tensor([[8000.0, 3000.0, 0.0, 0.0], [-8000.0, -3000.0, 0.0, 0.0], [8000.0, -3000.0, 500.0, 0.0]])
    weights = [0.25, 0.25, 0.5]
    _, tangent = torch.func.jvp(bosonic(means, weights), (torch.tensor(0.0),), (torch.tensor(1.0),))
    cir = dq.QumodeCircuit(2, 'vac', backend='bosonic')
    state = [torch.eye(4, dtype=torch.float64).expand(1, 3, 4, 4), means.to(torch.cdouble).reshape(1, 3, 4, 1)]
    cir(state=[*state, torch.tensor([weights], dtype=torch.cdouble)])
    expected = cir.photon_number_moments()[0]
    torch.testing.assert_close(tangent.double(), expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize('device', _cpu_mps)
def test_zero_weight_jvp_ignores_unused_bright_component(device):
    # Padding the equal mixture of |+5000> and |-5000> with a zero-weight |20000>
    # must not change the derivative of its unnormalized variance.
    cov = torch.eye(2, device=device).expand(1, 3, 2, 2)
    mean = torch.tensor([10000.0, 0.0, -10000.0, 0.0, 40000.0, 0.0], device=device, dtype=torch.cfloat).view(1, 3, 2, 1)
    weights = torch.tensor([[0.5, 0.5, 0.0]], device=device)

    def variance(t):
        cir = dq.QumodeCircuit(1, 'vac', backend='bosonic').to(device)
        cir(state=[cov, mean, t * weights])
        return cir.photon_number_moments(normalize=False)[0].sum()

    one = torch.tensor(1.0, device=device)
    _, tangent = torch.func.jvp(variance, (torch.zeros_like(one),), (one,))
    torch.testing.assert_close(tangent, one * 25000000, rtol=1e-5, atol=0)


def test_bargmann_high_order_centered_moments_of_number_state():
    # Post-selection leaves the deterministic number state |8>, whose central moments all vanish.
    cir = dq.QumodeCircuit(2, [8, 0], backend='bargmann')
    cir.bs([0, 1], [0.1, 0.0])
    cir()
    state, _ = cir.post_select(1, 0, normalize=False)
    central = state.photon_number_moments(powers=[(2,), (4,), (8,)], centered=True)
    # The terms cancelled here are of order 8**8; the result must vanish far below that scale.
    torch.testing.assert_close(central, torch.zeros_like(central), atol=1e-3, rtol=0.0)
    raw = state.photon_number_moments(powers=[(1,), (8,)])
    torch.testing.assert_close(raw, torch.tensor([[8.0, 8.0**8]]), rtol=1e-5, atol=0.0)


@pytest.mark.parametrize('backend', ['gaussian', 'bosonic'])
def test_bright_coherent_high_order_moments_match_poisson(backend):
    cir = dq.QumodeCircuit(1, 'vac', backend=backend)
    cir.d(0, 100.0, 0.0)
    cir()
    lam = cir.photon_number_moments()[1].item()
    torch.testing.assert_close(lam, 1e4, rtol=1e-6, atol=0.0)
    # Poisson moments from all cumulants equal to lam.
    central = [lam, lam, 3 * lam**2 + lam, 105 * lam**4 + 490 * lam**3 + 119 * lam**2 + lam]
    raw = [lam**2 + lam, lam**3 + 3 * lam**2 + lam]
    got_central = cir.photon_number_moments(powers=[(2,), (3,), (4,), (8,)], centered=True)
    got_raw = cir.photon_number_moments(powers=[(2,), (3,)])
    torch.testing.assert_close(got_central.double(), torch.tensor([central], dtype=torch.float64), rtol=1e-5, atol=0.0)
    torch.testing.assert_close(got_raw.double(), torch.tensor([raw], dtype=torch.float64), rtol=1e-5, atol=0.0)


def test_bosonic_single_component_powers_scale_with_weight():
    # Coherent state with |alpha|^2 = 1: central moments 1, 1, 4 for orders 2, 3, 4.
    scale = dqp.hbar / (4 * dqp.kappa**2)

    def moments(t):
        mean = torch.tensor([[[2.0 * scale**0.5], [0.0]]], dtype=torch.cfloat)
        cir = dq.QumodeCircuit(1, 'vac', backend='bosonic')
        cir(state=[(scale * torch.eye(2))[None, None], mean[None], t.reshape(1, 1).to(torch.cfloat)])
        return cir.photon_number_moments(powers=[(2,), (3,), (4,)], centered=True, normalize=False)

    expected = torch.tensor([[1.0, 1.0, 4.0]])
    torch.testing.assert_close(moments(torch.tensor(0.3)), 0.3 * expected)
    _, tangent = torch.func.jvp(moments, (torch.tensor(0.0),), (torch.tensor(1.0),))
    torch.testing.assert_close(tangent, expected)
    t = torch.tensor(0.0, requires_grad=True)
    grad = torch.autograd.grad(moments(t).sum(), t)[0]
    torch.testing.assert_close(grad, expected.sum())


def test_single_gaussian_zero_weight_derivatives_are_linear():
    # A coherent state with |alpha|^2 = 1 scaled by the weight t has unnormalized variance t.
    def bargmann(t):
        rho = dq.BargmannState(t.reshape(1, 1), nmode=1, den_mat=True)
        cir = dq.QumodeCircuit(1, rho, backend='bargmann', den_mat=True)
        cir.d(0, 1.0, 0.0)
        cir()
        return cir.photon_number_moments(normalize=False)[0].sum()

    def bosonic(t):
        scale = dqp.hbar / (4 * dqp.kappa**2)  # vacuum variance of each quadrature
        mean = torch.tensor([[[2.0 * scale**0.5], [0.0]]], dtype=torch.cfloat)
        cir = dq.QumodeCircuit(1, 'vac', backend='bosonic')
        cir(state=[(scale * torch.eye(2))[None, None], mean[None], t.reshape(1, 1)])
        return cir.photon_number_moments(normalize=False)[0].sum()

    for fn in (bargmann, bosonic):
        _, tangent = torch.func.jvp(fn, (torch.tensor(0.0),), (torch.tensor(1.0),))
        torch.testing.assert_close(tangent, torch.tensor(1.0), msg=fn.__name__)
        t = torch.tensor(0.0, requires_grad=True)
        grad = torch.autograd.grad(fn(t), t)[0]
        torch.testing.assert_close(grad, torch.tensor(1.0), msg=fn.__name__)
        torch.testing.assert_close(fn(torch.tensor(0.3)), torch.tensor(0.3), msg=fn.__name__)


def _poisson_raw_moments(lam: float | torch.Tensor, order: int) -> list[float | torch.Tensor]:
    # Touchard recurrence E[n^(k+1)] = lam * sum_i C(k, i) E[n^i], independent of the implementation.
    moments = [1.0]
    for k in range(order):
        moments.append(lam * sum(math.comb(k, i) * moments[i] for i in range(k + 1)))
    return moments


def _weighted_coherent(backend, w, alpha):
    if backend == 'bargmann':
        rho = dq.BargmannState(w.reshape(1, 1), nmode=1, den_mat=True)
        cir = dq.QumodeCircuit(1, rho, backend='bargmann', den_mat=True)
        cir.d(0, alpha, 0.0)
        cir()
        return cir
    cir = dq.QumodeCircuit(1, 'vac', backend='bosonic')
    cov, mean, _ = cir()
    cir.d(0, alpha, 0.0)
    cir(state=[cov, mean, w.reshape(1, 1)])
    return cir


@pytest.mark.parametrize('device', _cpu_mps)
@pytest.mark.parametrize('components', [1, 2])
@pytest.mark.parametrize(('nbar', 'weight'), [(10, 1e-6), (20, 1e-8)])
def test_weighted_thermal_moments_and_gradient(device, components, nbar, weight):
    # Thermal factorial moments are j! nbar**j. Convert with exact integer Stirling numbers.
    order = 20
    stirling = [1]
    for _ in range(order):
        stirling = [0] + [j * stirling[j] + stirling[j - 1] for j in range(1, len(stirling))] + [1]
    terms = [s * math.factorial(j) * nbar**j for j, s in enumerate(stirling)]
    expected = weight * sum(terms)
    slope = weight * sum(j * term for j, term in enumerate(terms)) / nbar

    n = torch.tensor(float(nbar), device=device, requires_grad=True)
    cov = (1 + 2 * torch.stack([n, 0 * n]).repeat(2)).diag()[None, None]
    mean = torch.zeros(1, 1, 4, 1, dtype=torch.cfloat, device=device)
    cir = dq.QumodeCircuit(2, 'vac', backend='bosonic').to(device)
    weights = torch.tensor([[weight], [0.0]], device=device).expand(-1, components) / components
    cir(state=[cov, mean, weights])
    for wires, rows in [([0], [(order,)]), ([0, 1], [(order, 0), (0, 1)])]:
        result = cir.photon_number_moments(wires, powers=rows, normalize=False)[:, 0]
        assert result[0].item() == pytest.approx(expected, rel=1e-5)
        assert result[1].item() == 0
        assert torch.autograd.grad(result.sum(), n, retain_graph=True)[0].item() == pytest.approx(slope, rel=1e-5)


def _thermal_raw_moments(nbar, order):
    # For geometric photon counts, N conditioned on N > 0 has the law of 1 + N.
    moments = [1]
    for k in range(1, order + 1):
        moments.append(nbar * sum(math.comb(k, j) * moments[j] for j in range(k)))
    return moments


def _thermal_mixture(n, weight):
    cov = (1 + 2 * n[..., None, None]) * torch.eye(2, dtype=n.dtype, device=n.device)
    mean = n.new_zeros(*n.shape, 2, 1) + 0j
    cir = dq.QumodeCircuit(1, 'vac', backend='bosonic').to(n.device, n.dtype)
    cir(state=[cov, mean, weight])
    return cir


@pytest.mark.parametrize('device', _cpu_mps)
def test_normalized_thermal_weight_gradient_across_overflow(device):
    n = torch.tensor([[1.0, 1.0], [0.0, 1.0]], device=device)
    w = n.new_tensor([[0.5, 0.5], [1e-24, 0.75]], requires_grad=True)

    def read(weight):
        cir = _thermal_mixture(n, weight)
        # Request the first moment separately to exercise the native MPS recurrence.
        low = cir.photon_number_moments(powers=[(1,)])
        high = cir.photon_number_moments(powers=[(20,), (40,)])
        return torch.cat([low, high], -1)

    values = read(w)
    _, tangent = torch.func.jvp(read, (w.detach(),), (n.new_tensor([[0, 1], [0, 1]]),))
    raw = _thermal_raw_moments(1, 40)
    torch.testing.assert_close(values[:, 1], n.new_full((2,), float(raw[20])), rtol=1e-5, atol=0)
    assert values[:, 2].isposinf().all()
    for j, k in enumerate((1, 20, 40)):
        grad = torch.autograd.grad(values[:, j].sum(), w, retain_graph=True)[0]
        # Only the second mixture depends on its weights, through w1 / (w0 + w1).
        expected = n.new_tensor([[0, 0], [-raw[k] / 0.75, raw[k] * 1e-24 / 0.75**2]])
        torch.testing.assert_close(grad, expected, rtol=1e-5, atol=0)
        torch.testing.assert_close(tangent[:, j], expected[:, 1], rtol=1e-5, atol=0)


def test_normalized_thermal_weight_gradient_at_extreme_traces():
    n = torch.tensor([[1e240, 1.0], [1e3, 1.0]], dtype=torch.double)
    w = n.new_tensor([[1e252, 1.0], [1e-280, 1e-280]], requires_grad=True)
    values = _thermal_mixture(n, w).photon_number_moments(powers=[(1,), (3,), (8,)])
    assert values[0, 1].isposinf()
    # The first two derivatives scale as (M_k(n) - M_k(1)) / (1e252 + 1)**2.
    slope = (_thermal_raw_moments(1000, 8)[8] - _thermal_raw_moments(1, 8)[8]) / 4e-280
    for output, index, expected in [(values[0, 0], 0, 1e-264), (values[0, 1], 0, 6e216), (values[1, 2], 1, slope)]:
        grad = torch.autograd.grad(output, w, retain_graph=True)[0]
        torch.testing.assert_close(grad[index, 0], n.new_tensor(expected), rtol=1e-12, atol=0)


@pytest.mark.parametrize('device', _cpu_mps)
def test_thermal_mixture_overflow_preserves_other_orders_and_gradients(device):
    """The eighth moment can exceed float32 while its slope and the seventh moment still fit."""
    n = torch.tensor([3e4, 1.8e4, 3e4, 1e6, 1e5], device=device, requires_grad=True)
    weights = n.new_tensor([[0.5, 0.5], [0.5, 0.5], [1e-6, 0.5], [0.0, 1.0], [0.5, 0.5]])
    cir = _thermal_mixture(torch.stack([n, torch.ones_like(n)], -1), weights)

    ref = n.detach().cpu().double().requires_grad_()
    moments = _thermal_raw_moments(torch.stack([ref, torch.ones_like(ref)], -1), 8)
    w = weights.cpu().double()
    for orders, normalize in [([1, 4, 8], False), ([8, 7, 4, 4, 2, 1], True)]:
        expected = torch.stack([(w * moments[k]).sum(1) for k in orders], -1)
        if normalize:
            expected = expected / w.sum(1, keepdim=True)
        actual = cir.photon_number_moments(powers=[(k,) for k in orders], normalize=normalize)
        assert actual.device == n.device and actual.dtype == n.dtype
        torch.testing.assert_close(actual.cpu(), expected.float(), rtol=1e-5, atol=0)
        for order in dict.fromkeys(orders):
            j = orders.index(order)
            slope = torch.autograd.grad(expected[:, j].sum(), ref, retain_graph=True)[0]
            grad = torch.autograd.grad(actual[:, j].sum(), n, retain_graph=True)[0]
            torch.testing.assert_close(grad.cpu(), slope.float(), rtol=1e-5, atol=0)


@pytest.mark.parametrize('device', _cpu_mps)
def test_zero_weight_thermal_component_beyond_double_range(device):
    """A bright component with zero mass still has a nonzero weight derivative."""
    n = torch.tensor([[1e35, 1.0], [1e20, 1.0]], device=device, requires_grad=True)
    weight = n.new_tensor([[0.0, 1.0], [0.5, 0.5]], requires_grad=True)
    cir = _thermal_mixture(n, weight)

    raw = _thermal_raw_moments(1, 20)[20]
    for options, expected in [
        ({}, raw),
        ({'normal_ordered': True}, math.factorial(20)),
        ({'centered': True}, (1 + raw) / 2),
    ]:
        result = cir.photon_number_moments(powers=[(1,), (20,)], **options)
        assert result[0, 1].item() == pytest.approx(expected, rel=1e-5)
        assert result[1, 1].isposinf()
        dn, dw = torch.autograd.grad(result[0, 1], (n, weight), retain_graph=True)
        assert dn[0, 0] == 0 and dw[0, 1] == 0
        assert (dn[1] == 0).all() and (dw[1] == 0).all()
        grad = torch.autograd.grad(result[:, 0].sum(), weight, retain_graph=True)[0]
        expected_grad = torch.zeros_like(n) if options.get('centered') else n - (n * weight).sum(1, keepdim=True)
        torch.testing.assert_close(grad, expected_grad)


@pytest.mark.parametrize('backend', ['gaussian', 'bosonic'])
def test_double_thermal_overflow_preserves_reverse_and_forward_derivatives(backend):
    """The third moment overflows double precision, but its first two derivatives fit."""
    x = torch.tensor(1e150, dtype=torch.double, requires_grad=True)

    def read(n):
        cov = (1 + 2 * n) * torch.eye(2, dtype=n.dtype)
        mean = n.new_zeros(2, 1)
        powers = [(1,), (3,), (2,)]
        if backend == 'gaussian':
            return photon_number_moments_gaussian(cov, mean, [0], powers=powers)[0]
        return photon_number_moments_bosonic(
            cov.expand(2, -1, -1), mean.cdouble().expand(2, -1, -1), n.new_full((2,), 0.5), [0], powers=powers
        )[0]

    # Thermal third moment M_3 = 6 n^3 + 6 n^2 + n.
    y, tangent = torch.func.jvp(read, (x.detach(),), (torch.ones_like(x),))
    assert y[1].isposinf()
    torch.testing.assert_close(y[0], x)
    torch.testing.assert_close(y[2], 2 * x.square() + x)
    expected = torch.stack([torch.ones_like(x), 18 * x.square() + 12 * x + 1, 4 * x + 1])
    torch.testing.assert_close(tangent, expected)
    result = read(x)
    slope = torch.autograd.grad(result[1], x, create_graph=True)[0]
    torch.testing.assert_close(slope, expected[1])
    torch.testing.assert_close(torch.autograd.grad(slope, x)[0], 36 * x + 12)


def test_thermal_mixture_isolates_overflow_in_values_and_weight_tangents():
    """The sixth moment can overflow in the weight JVP even when the primal needs no scaling."""
    n = torch.tensor([1e9, 1.0], dtype=torch.double)
    cov = (1 + 2 * n[:, None, None]) * torch.eye(2, dtype=n.dtype)
    mean = torch.zeros(2, 2, 1, dtype=torch.cdouble)
    powers = [(k,) for k in range(1, 7)]

    def read(w):
        weights = torch.stack([w, torch.ones_like(w)])
        return photon_number_moments_bosonic(cov, mean, weights, [0], powers=powers, normalize=False)[0]

    bright, dim = torch.stack(_thermal_raw_moments(n, 6)[1:]).unbind(1)
    # At zero weight all values fit. The same scale as a weight or a
    # tangent makes only the sixth entry exceed double precision.
    scale = n.new_tensor(1e253)
    value, tangent = torch.func.jvp(read, (n.new_zeros(()),), (scale,))
    torch.testing.assert_close(value, dim)
    torch.testing.assert_close(tangent, scale * bright)
    torch.testing.assert_close(read(scale), scale * bright + dim)


def test_thermal_moment_with_stirling_coefficients_larger_than_double():
    # S(250, 60) exceeds float64. The dim sample's moment and the bright
    # sample's second-moment derivative both fit.
    n = torch.tensor([0.001, 1e307], dtype=torch.double, requires_grad=True)
    occupation = torch.stack([n, torch.zeros_like(n)], -1)
    vacuum = dqp.hbar / (4 * dqp.kappa**2)
    cov = vacuum * (1 + 2 * occupation[..., None, None]) * torch.eye(2, dtype=n.dtype)
    mean = torch.zeros(2, 2, 2, 1, dtype=torch.cdouble)
    weights = n.new_full((2, 2), 0.5)
    values = photon_number_moments_bosonic(cov, mean, weights, [0], powers=[(250,), (2,)])

    # Sum the geometric photon-count law in log space to avoid constructing m**250.
    m = torch.arange(1, 257, dtype=n.dtype)
    log_terms = 250 * m.log() + m * (n[0].log() - n[0].log1p())
    expected = 0.5 * log_terms.exp().sum() / (1 + n[0])
    torch.testing.assert_close(values[0, 0], expected, rtol=1e-10, atol=0)
    assert values[1].isposinf().all()
    grad = torch.autograd.grad(values[0, 0], n, retain_graph=True)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected.sum(), n)[0], rtol=1e-10, atol=0)
    torch.testing.assert_close(torch.autograd.grad(values[:, 1].sum(), n)[0], 2 * n + 0.5)


@pytest.mark.parametrize('device', _cpu_mps)
def test_thermal_second_moment_with_extreme_component_weights(device):
    """The second moment can fit even if a component overflows before weighting."""
    n = torch.tensor([[1e20, 1.0], [1e20, 1.0], [0.125, 1.0]], device=device, requires_grad=True)
    weights = n.new_tensor([[1e-6, 1.0], [0.0, 1.0], [1e-37, 1e-37]])
    cov = (1 + 2 * n[..., None, None]) * torch.eye(2, device=device)
    mean = torch.zeros(3, 2, 2, 1, dtype=torch.cfloat, device=device)
    cir = dq.QumodeCircuit(1, 'vac', backend='bosonic').to(device)
    cir(state=[cov, mean, weights])

    x = n.detach().cpu().double().requires_grad_()
    w = weights.cpu().double()
    w = w / w.sum(1, keepdim=True)
    first = (x * w).sum(1)
    factorial = (2 * x.square() * w).sum(1)
    for options, expected in [
        ({'centered': False}, factorial + first),
        ({'normal_ordered': True}, factorial),
        ({'centered': True}, factorial + first - first.square()),
    ]:
        second, actual_mean = cir.photon_number_moments(**options)
        torch.testing.assert_close(actual_mean[:, 0].cpu(), first.float())
        explicit = cir.photon_number_moments(powers=[(2,)], **options)
        slope = torch.autograd.grad(expected.sum(), x, retain_graph=True)[0]
        for value in (second[:, 0, 0], explicit[:, 0]):
            torch.testing.assert_close(value.cpu(), expected.float())
            grad = torch.autograd.grad(value.sum(), n, retain_graph=True)[0]
            torch.testing.assert_close(grad.cpu(), slope.float(), rtol=1e-5, atol=0)


def test_double_thermal_covariance_before_and_after_weighting():
    """The variance can fit when squaring the quadrature covariance would overflow."""
    n = torch.tensor([1e154, 1e200], dtype=torch.double, requires_grad=True)
    x = torch.stack([n, torch.ones_like(n)], 1)
    cov = (1 + 2 * x[..., None, None]) * torch.eye(2, dtype=n.dtype)
    mean = torch.zeros(2, 2, 2, 1, dtype=torch.cdouble)
    weights = n.new_tensor([[1.0, 0.0], [1e-250, 0.5]])
    variance, first = photon_number_moments_bosonic(cov, mean, weights, [0])
    # The second row is dominated by 2*w*n**2 / (w + 0.5), while its mean is close to one.
    torch.testing.assert_close(first[:, 0], n.new_tensor([1e154, 1.0]))
    torch.testing.assert_close(variance[:, 0, 0], n.new_tensor([1e308, 4e150]))
    slope = torch.autograd.grad(variance.sum(), n)[0]
    torch.testing.assert_close(slope, n.new_tensor([2e154, 8e-50]), rtol=1e-12, atol=0)


def test_double_thermal_batch_preserves_tiny_gradients():
    n = torch.tensor([1e200, 1e300], dtype=torch.double, requires_grad=True)
    cov = (1 + 2 * n[:, None, None, None]) * torch.eye(2, dtype=n.dtype)
    mean = torch.zeros(2, 1, 2, 1, dtype=torch.cdouble)
    weight = n.new_full((2, 1), 1e-30)
    result = photon_number_moments_bosonic(cov, mean, weight, [0], powers=[(1,), (3,)], normalize=False)
    torch.testing.assert_close(result[:, 0], weight[:, 0] * n)
    assert result[:, 1].isposinf().all()
    slope = torch.autograd.grad(result[:, 0].sum(), n)[0]
    torch.testing.assert_close(slope, weight[:, 0], rtol=1e-12, atol=0)


@pytest.mark.parametrize('device', _cpu_mps)
@pytest.mark.parametrize('backend', ['gaussian', 'bosonic'])
def test_thermal_second_moment_with_overflowing_higher_order(device, backend):
    n = torch.tensor(1e5, device=device, requires_grad=True)
    cir = dq.QumodeCircuit(1, 'vac', backend=backend)
    cir.thermal(0, n)
    cir.to(device)
    cir()
    for options, expected in [
        ({}, 2 * n**2 + n),
        ({'normal_ordered': True}, 2 * n**2),
        ({'centered': True}, n**2 + n),
    ]:
        result = cir.photon_number_moments(powers=[(12,), (2,)], **options)
        assert result[0, 0].isposinf()
        torch.testing.assert_close(result[0, 1], expected)
        grad = torch.autograd.grad(result[0, 1], n, retain_graph=True)[0]
        torch.testing.assert_close(grad, torch.autograd.grad(expected, n)[0])


@_requires_mps
def test_large_mps_mixture_preserves_weak_poisson_terms():
    # A vacuum component keeps the total weight near one. For a tiny coherent
    # component, w * alpha**4 can underflow before multiplication by S(20, 2).
    a = torch.tensor([2.0**-15, 0.125], device='mps').repeat(1024).requires_grad_()
    x = torch.stack([a, torch.zeros_like(a)], -1)
    cov = torch.eye(2, device='mps').expand(len(a), 2, 2, 2)
    mean = torch.stack([2 * x, torch.zeros_like(x)], -1).cfloat().unsqueeze(-1)
    cir = dq.QumodeCircuit(1, 'vac', backend='bosonic').to('mps')
    alpha = a.detach().cpu().double().requires_grad_()
    raw = torch.stack(_poisson_raw_moments(alpha.square(), 20)[1:], -1)
    slope = torch.autograd.grad(raw[:, -1].sum(), alpha)[0]
    for w in (0.5, 1e-20):
        cir(state=[cov, mean, a.new_tensor([w, 1 - w]).expand(len(a), -1)])
        value = cir.photon_number_moments(powers=[(k,) for k in range(1, 21)], normalize=False)
        grad = torch.autograd.grad(value[:, -1].sum(), a, retain_graph=True)[0]
        torch.testing.assert_close(value.cpu().double(), w * raw, rtol=1e-5, atol=0)
        torch.testing.assert_close(grad.cpu().double(), w * slope, rtol=1e-5, atol=0)


@pytest.mark.parametrize('device', _cpu_mps)
def test_weighted_raw_marginals_with_joint_products(device):
    """Preserve weak Poisson terms and their gradients when other powers share the request."""
    a = torch.tensor([2.0**-12, 2.0**-40], device=device, requires_grad=True)
    w = torch.tensor([1e-20, 0.0], device=device, requires_grad=True)
    x = torch.stack([a, torch.ones_like(a)], -1)
    cov = torch.eye(4, device=device).expand(2, 2, 4, 4)
    mean = torch.cat([2 * x, torch.zeros_like(x)], -1).cfloat()[:, None, :, None].expand(-1, 2, -1, -1)
    cir = dq.QumodeCircuit(2, 'vac', backend='bosonic').to(device)
    cir(state=[cov, mean, w[:, None].expand(-1, 2) / 2])

    alpha, weight = a.detach().cpu().double(), w.detach().cpu().double()
    lam = alpha.square()
    raw, following = _poisson_raw_moments(lam, 41)[-2:]
    slope = 2 * (following - lam * raw) / alpha
    for rows in [[(40, 0)], [(0, 1), (40, 0), (1, 1), (0, 0), (40, 0)]]:
        values = cir.photon_number_moments(powers=rows, normalize=False)
        expected = {(40, 0): weight * raw, (0, 1): weight, (1, 1): weight * lam, (0, 0): weight}
        torch.testing.assert_close(
            values.cpu().double(), torch.stack([expected[row] for row in rows], -1), rtol=4e-5, atol=0
        )
        da, dw = torch.autograd.grad(values[:, rows.index((40, 0))].sum(), (a, w), retain_graph=True)
        torch.testing.assert_close(da.cpu().double(), weight * slope, rtol=4e-5, atol=0)
        torch.testing.assert_close(dw.cpu().double(), raw, rtol=4e-5, atol=0)

    cir(state=[cov, mean, w.new_full((2, 2), 5e-31)])
    normalized = cir.photon_number_moments(powers=[(40, 0)])
    torch.testing.assert_close(normalized[:, 0].cpu().double(), raw, rtol=4e-5, atol=0)
    torch.testing.assert_close(torch.autograd.grad(normalized.sum(), a)[0].cpu().double(), slope, rtol=4e-5, atol=0)


@pytest.mark.parametrize('device', _cpu_mps)
def test_equal_bright_mixture_eighth_central_moment(device):
    alpha = torch.tensor(100.0, device=device, requires_grad=True)
    x = torch.stack([alpha, -alpha])
    mean = torch.stack([2 * x, torch.zeros_like(x)], -1).cfloat()[None, :, :, None]
    cov = torch.eye(2, device=device).expand(1, 2, 2, 2)
    cir = dq.QumodeCircuit(1, 'vac', backend='bosonic').to(device)
    cir(state=[cov, mean, torch.full((1, 2), 0.5, device=device)])
    result = cir.photon_number_moments(powers=[(8,)], centered=True, normalize=False)
    # Both components have the same Poisson photon distribution.
    lam = 100.0**2
    expected = 105 * lam**4 + 490 * lam**3 + 119 * lam**2 + lam
    slope = 200 * (420 * lam**3 + 1470 * lam**2 + 238 * lam + 1)
    assert result.item() == pytest.approx(expected, rel=1e-5)
    assert torch.autograd.grad(result.sum(), alpha)[0].item() == pytest.approx(slope, rel=1e-5)


@pytest.mark.parametrize('device', _cpu_mps)
def test_extreme_coherent_central_moments(device):
    """A Poisson variable's second and third central moments equal its mean."""
    alpha = torch.tensor(1e16, device=device, requires_grad=True)
    x = torch.stack([alpha, -alpha])
    cov = torch.eye(2, device=device).expand(1, 2, 2, 2)
    mean = torch.stack([2 * x, torch.zeros_like(x)], -1).cfloat()[None, :, :, None]
    cir = dq.QumodeCircuit(1, 'vac', backend='bosonic').to(device)
    cir(state=[cov, mean, alpha.new_full((1, 2), 0.5)])
    values = cir.photon_number_moments(powers=[(40,), (2,), (3,)], centered=True)
    assert values[0, 0].isposinf()
    torch.testing.assert_close(values[0, 1:], alpha.square().expand(2))
    torch.testing.assert_close(torch.autograd.grad(values[0, 1:].sum(), alpha)[0], 4 * alpha)


@pytest.mark.parametrize('device', _cpu_mps)
@pytest.mark.parametrize('normalize', [True, False])
def test_joint_centered_moment_of_unequal_coherent_components(device, normalize):
    alpha = torch.tensor([[100.0, 50.0], [-101.0, 50.5], [99.0, 49.0]], device=device, requires_grad=True)
    weight = torch.tensor([0.2, 0.55, 0.45], device=device, requires_grad=True)
    cov = torch.eye(4, device=device).expand(1, 3, 4, 4)
    mean = torch.cat([2 * alpha, torch.zeros_like(alpha)], -1).cfloat()[None, :, :, None]
    cir = dq.QumodeCircuit(2, 'vac', backend='bosonic').to(device)
    cir(state=[cov, mean, weight[None]])
    value = cir.photon_number_moments(powers=[(4, 4)], centered=True, normalize=normalize).sum()

    # Translate each independent Poisson variable's fourth moment to the mixture mean.
    a, w = (x.detach().cpu().double().requires_grad_() for x in (alpha, weight))
    lam = a.square()
    delta = lam - (lam * w[:, None]).sum(0) / w.sum()
    fourth = delta**4 + 6 * delta**2 * lam + 4 * delta * lam + 3 * lam**2 + lam
    expected = (fourth.prod(1) * w).sum()
    if normalize:
        expected = expected / w.sum()
    actual = (value, *torch.autograd.grad(value, (alpha, weight)))
    reference = (expected, *torch.autograd.grad(expected, (a, w)))
    for got, want in zip(actual, reference, strict=True):
        torch.testing.assert_close(got.cpu().double(), want, rtol=2e-5, atol=0)


@pytest.mark.parametrize('backend', ['bosonic', 'bargmann'])
@pytest.mark.parametrize('normal_ordered', [False, True])
@pytest.mark.parametrize('order', [2, 8])
def test_complex_coherent_superposition_moments_match_fock(backend, normal_ordered, order):
    from deepquantum.photonic.bargmann import BargmannPolyExp

    # A complex relative phase makes the off-diagonal components contribute to the real result.
    alpha = torch.tensor([1.1 + 0.23j, -0.68 + 0.4j], dtype=torch.complex128)
    phase = torch.tensor(0.35, dtype=torch.double, requires_grad=True)
    coeff = torch.stack([torch.ones_like(phase), 0.6 * torch.exp(1j * phase)]) * torch.exp(-0.5 * alpha.abs() ** 2)
    left = alpha[:, None].expand(2, 2).reshape(-1)
    right = alpha.conj()[None, :].expand(2, 2).reshape(-1)
    weight = (coeff[:, None] * coeff.conj()[None, :]).reshape(1, 4)
    if backend == 'bosonic':
        obj = dq.QumodeCircuit(1, 'vac', backend='bosonic')
        cov = torch.eye(2, dtype=torch.double).expand(1, 4, 2, 2)
        mean = torch.stack([left + right, -1j * (left - right)], -1).reshape(1, 4, 2, 1)
        obj(state=[cov, mean, weight * torch.exp(left * right)])
    else:
        mat = torch.zeros(1, 4, 2, 2, dtype=torch.complex128)
        vec = torch.stack([left, right], -1).reshape(1, 4, 2)
        obj = dq.BargmannState(BargmannPolyExp._from_tensors(mat, vec, weight), nmode=1, den_mat=True)
    if order == 2:
        value, _ = obj.photon_number_moments(normal_ordered=normal_ordered)
    else:
        value = obj.photon_number_moments(powers=[(order,)], normal_ordered=normal_ordered, centered=not normal_ordered)

    n = torch.arange(64, dtype=torch.double)
    ket = (coeff[:, None] * alpha[:, None] ** n).sum(0) * torch.exp(-0.5 * torch.lgamma(n + 1))
    prob = ket.abs().square()
    prob = prob / prob.sum()
    factor = math.prod(n - i for i in range(order)) if normal_ordered else (n - (n * prob).sum()) ** order
    expected = (prob * factor).sum()
    torch.testing.assert_close(value.sum(), expected, rtol=1e-9, atol=1e-10)
    grad = torch.autograd.grad(value.sum(), phase, retain_graph=True)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected, phase)[0], rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize('device', _cpu_mps)
def test_centered_mixture_zero_weight_direction_and_regular_batch(device):
    cov = torch.eye(2, device=device).expand(3, 2, 2, 2)
    x = torch.tensor([[100.0, -100.0], [100.0, 100.0], [100.0, -100.0]], device=device)
    mean = torch.stack([2 * x, torch.zeros_like(x)], -1).cfloat().unsqueeze(-1)

    def moments(t):
        # The first two rows have zero total mass at t=0, one by cancellation.
        weights = torch.stack([(t / 2).expand(2), torch.stack([torch.ones_like(t), t - 1]), t.new_full((2,), 0.5)])
        cir = dq.QumodeCircuit(1, 'vac', backend='bosonic').to(device)
        cir(state=[cov, mean, weights])
        return cir.photon_number_moments(powers=[(0,), (1,), (2,), (8,)], centered=True, normalize=False)

    zero = torch.tensor(0.0, device=device)
    value, tangent = torch.func.jvp(moments, (zero,), (torch.ones_like(zero),))
    lam = 100.0**2
    eighth = 105 * lam**4 + 490 * lam**3 + 119 * lam**2 + lam
    expected = torch.tensor([1.0, 0.0, lam, eighth], device=device)
    torch.testing.assert_close(value[:2], torch.zeros_like(value[:2]))
    torch.testing.assert_close(value[2], expected, rtol=1e-5, atol=0)
    torch.testing.assert_close(tangent[:2], expected.expand(2, -1), rtol=1e-5, atol=0)
    torch.testing.assert_close(tangent[2], torch.zeros_like(expected))


@pytest.mark.parametrize('device', _cpu_mps)
@pytest.mark.parametrize('count', [1, 2])
def test_weighted_factorial_amplitude_gradient(device, count):
    cov = torch.eye(2, device=device).expand(1, count, 2, 2)
    weights = torch.full((1, count), 1e-6 / count, device=device)

    def moment(alpha):
        mean = torch.stack([2 * alpha, torch.zeros_like(alpha)]).cfloat().expand(1, count, 2).unsqueeze(-1)
        cir = dq.QumodeCircuit(1, 'vac', backend='bosonic').to(device)
        cir(state=[cov, mean, weights])
        return cir.photon_number_moments(powers=[(20,)], normal_ordered=True, normalize=False).sum()

    alpha = torch.tensor(10.0, device=device, requires_grad=True)
    value, tangent = torch.func.jvp(moment, (alpha.detach(),), (torch.ones_like(alpha),))
    assert value.item() == pytest.approx(1e34, rel=1e-5)
    assert tangent.item() == pytest.approx(4e34, rel=1e-5)
    grad = torch.autograd.grad(moment(alpha), alpha, create_graph=True)[0]
    assert grad.item() == pytest.approx(4e34, rel=1e-5)
    assert torch.autograd.grad(grad, alpha)[0].item() == pytest.approx(1.56e35, rel=1e-5)


@pytest.mark.parametrize('device', _cpu_mps)
@pytest.mark.parametrize('backend', ['gaussian', 'bosonic'])
@pytest.mark.parametrize('normalize', [True, False])
@pytest.mark.parametrize('bright', [1e4, 1e6])
def test_factorial_moment_wire_permutation_and_gradient(device, backend, normalize, bright):
    alpha = torch.tensor([1 / bright, bright], device=device, requires_grad=True)
    cir = dq.QumodeCircuit(2, 'vac', backend=backend).to(device)
    cir.d(0, alpha[0], 0.0)
    cir.d(1, alpha[1], 0.0)
    cir()

    # A single mode's sixth factorial moment may overflow float32 while the product is finite.
    # Include unequal powers to check that exponents follow the wires when they are permuted.
    orders = [(6, 6), (1, 0), (5, 6), (6, 5), (1, 0)]
    a = alpha.detach().cpu().double()
    exponents = 2 * torch.tensor(orders)
    expected = (a**exponents).prod(1)
    for wires in ([0, 1], [1, 0]):
        powers = [tuple(row[i] for i in wires) for row in orders]
        values = cir.photon_number_moments(wires, powers=powers, normal_ordered=True, normalize=normalize)
        assert values.dtype == alpha.dtype
        torch.testing.assert_close(values[0].cpu().double(), expected, rtol=1e-5, atol=0)
        for j, value in enumerate(values[0]):
            grad = torch.autograd.grad(value, alpha, retain_graph=True)[0]
            torch.testing.assert_close(grad.cpu().double(), expected[j] * exponents[j] / a, rtol=1e-5, atol=0)


@pytest.mark.parametrize('device', _cpu_mps)
@pytest.mark.parametrize('backend', ['gaussian', 'bosonic'])
def test_joint_factorial_balances_factors_beyond_double_range(device, backend):
    """Each marginal scales as 2**(±1440), but the product and both derivatives fit float32."""
    alpha = torch.tensor([2.0**60, 2.0**-60], device=device, requires_grad=True)
    cir = dq.QumodeCircuit(2, 'vac', backend=backend).to(device)
    cir.d(0, alpha[0], 0.0)
    cir.d(1, alpha[1], 0.0)
    cir()
    value = cir.photon_number_moments(powers=[(12, 12)], normal_ordered=True)
    torch.testing.assert_close(value, torch.ones_like(value))
    grad = torch.autograd.grad(value.sum(), alpha)[0]
    torch.testing.assert_close(grad, 24 / alpha, rtol=1e-5, atol=0)


@pytest.mark.parametrize('device', _cpu_mps)
@pytest.mark.parametrize('backend', ['gaussian', 'bosonic'])
@pytest.mark.parametrize(('r', 'k'), [(0.22, 28), (0.24, 28), (0.1, 40)])
def test_squeezed_joint_factorial_permutation_and_gradient(device, backend, r, k):
    """Check the value and squeezing derivative against the common geometric photon count."""
    squeeze = torch.tensor(r, device=device, requires_grad=True)
    cir = dq.QumodeCircuit(2, 'vac', backend=backend).to(device)
    cir.s2([0, 1], squeeze, 0.0)
    cir()

    # The counts coincide and their common geometric distribution has kth factorial moment k! nbar**k.
    nbar = math.sinh(r) ** 2
    expected = math.factorial(k) * nbar**k * (k + (k + 1) * nbar)
    slope = expected * math.sinh(2 * r) * (k / nbar + (k + 1) / (k + (k + 1) * nbar))
    for wires, row in [([0, 1], (k, 1)), ([1, 0], (1, k))]:
        value = cir.photon_number_moments(wires, powers=[row], normal_ordered=True)
        assert value.item() == pytest.approx(expected, rel=2e-4, abs=0)
        grad = torch.autograd.grad(value.sum(), squeeze, retain_graph=True)[0]
        assert grad.item() == pytest.approx(slope, rel=2e-4, abs=0)
    together = cir.photon_number_moments(powers=[(k, 1), (1, k)], normal_ordered=True)
    torch.testing.assert_close(together, torch.full_like(together, expected), rtol=2e-4, atol=0)


@pytest.mark.parametrize('device', _cpu_mps)
def test_high_order_thermal_factorial_marginals(device):
    """Keep high-order single-mode factorial moments finite at low occupation."""
    thermal = dq.QumodeCircuit(1, 'vac', backend='gaussian')
    thermal.thermal(0, 1 / 32)
    thermal.to(device)
    thermal()
    value = thermal.photon_number_moments(powers=[(56,)], normal_ordered=True)
    assert value.item() == pytest.approx(math.factorial(56) * (1 / 32) ** 56, rel=2e-4, abs=0)

    squeezed = dq.QumodeCircuit(2, 'vac', backend='gaussian')
    squeezed.s2([0, 1], 0.1, 0.0)
    squeezed.to(device)
    squeezed()
    value = squeezed.photon_number_moments(powers=[(28, 0)], normal_ordered=True)
    assert value.item() == pytest.approx(math.factorial(28) * math.sinh(0.1) ** 56, rel=2e-4, abs=0)


@pytest.mark.parametrize('device', _cpu_mps)
def test_factorial_moments_on_separate_wires(device):
    """Preserve the cat moment when a thermal moment is added, reordered or repeated."""
    cir = dq.QumodeCircuit(2, 'vac', backend='bosonic')
    cir.cat(0, 3.0, 0.0, p=0)
    cir.thermal(1, 1.0)
    cir.to(device)
    cir()

    # Even factorial moments of the cat coincide with those of a coherent state of the same amplitude.
    single = cir.photon_number_moments(powers=[(4, 0)], normal_ordered=True)
    values = cir.photon_number_moments(powers=[(4, 0), (0, 32), (4, 0)], normal_ordered=True)
    assert single.item() == pytest.approx(3.0**8, rel=1e-5)
    expected = values.new_tensor([[3.0**8, float(math.factorial(32)), 3.0**8]])
    torch.testing.assert_close(values, expected, rtol=1e-5, atol=0)
    reverse = cir.photon_number_moments(powers=[(0, 32), (4, 0)], normal_ordered=True)
    torch.testing.assert_close(reverse, expected[:, 1:], rtol=1e-5, atol=0)


@pytest.mark.parametrize('device', _cpu_mps)
def test_factorial_amplitude_gradient_on_separate_wires(device):
    """Preserve the weighted amplitude derivative when a vacuum expectation is added."""
    alpha = torch.tensor(10.0, device=device, requires_grad=True)
    cir = dq.QumodeCircuit(2, 'vac', backend='bosonic').to(device)
    cov, mean, _ = cir()
    cir.d(0, alpha, 0.0)
    cir(state=[cov, mean, alpha.new_tensor([[1e-6]])])
    for powers in ([(20, 0)], [(20, 0), (0, 1)], [(0, 1), (20, 0)]):
        values = cir.photon_number_moments(powers=powers, normal_ordered=True, normalize=False)
        bright = values[0, powers.index((20, 0))]
        assert bright.item() == pytest.approx(1e34, rel=1e-5)
        grad = torch.autograd.grad(bright, alpha, retain_graph=True)[0]
        assert grad.item() == pytest.approx(4e34, rel=1e-5)


@pytest.mark.parametrize('device', _cpu_mps)
@pytest.mark.parametrize(
    ('k', 'samples'),
    [(12, [(1024, 1 / 32, 1e-6), (16384, 1 / 32, 1e-20), (1, 1 / 64, 1e-30)]), (16, [(32768, 1 / 8192, 1e-30)])],
)
def test_joint_thermal_factorial_marginal_scales(device, k, samples):
    """An individual thermal factor can overflow or underflow before the joint product is formed."""
    data = torch.tensor(samples, device=device)
    n = data[:, :2].contiguous().requires_grad_()
    alpha = torch.zeros_like(n, requires_grad=True)
    cov = (1 + 2 * n.repeat(1, 2)).diag_embed()[:, None]
    mean = torch.cat([2 * alpha, torch.zeros_like(alpha)], -1).cfloat()[:, None, :, None]
    cir = dq.QumodeCircuit(2, 'vac', backend='bosonic').to(device)
    cir(state=[cov, mean, data[:, 2:]])

    # Independent geometric counts have joint factorial moment w k! m! n0**k n1**m.
    m = 8
    ref = torch.tensor(samples, dtype=torch.double)
    expected = ref[:, 2] * math.factorial(k) * math.factorial(m) * ref[:, 0] ** k * ref[:, 1] ** m
    slope = expected[:, None] * torch.tensor([k, m]) / ref[:, :2]
    for wires, row in [([0, 1], (k, m)), ([1, 0], (m, k))]:
        y = cir.photon_number_moments(wires, powers=[row], normal_ordered=True, normalize=False)
        da, dn = torch.autograd.grad(y.sum(), (alpha, n), retain_graph=True)
        torch.testing.assert_close(y[:, 0].cpu().double(), expected, rtol=2e-4, atol=0)
        torch.testing.assert_close(dn.cpu().double(), slope, rtol=2e-4, atol=0)
        torch.testing.assert_close(da, torch.zeros_like(da), rtol=0, atol=0)


@pytest.mark.parametrize('device', _cpu_mps)
def test_weighted_joint_factorial_wire_permutation(device):
    alpha = torch.tensor([2.0**16, 2.0**-4], device=device, requires_grad=True)
    cov = torch.eye(4, device=device)[None, None]
    mean = torch.cat([2 * alpha, torch.zeros_like(alpha)]).cfloat().reshape(1, 1, 4, 1)
    cir = dq.QumodeCircuit(2, 'vac', backend='bosonic').to(device)
    cir(state=[cov, mean, alpha.new_tensor([[1e-6]])])

    # The first unweighted product is 2**128, but both weighted values and slopes fit float32.
    orders = [(5, 4), (1, 8)]
    expected = torch.tensor([2.0**128, 2.0**-32], dtype=torch.double) * 1e-6
    for wires in ([0, 1], [1, 0]):
        powers = [tuple(row[i] for i in wires) for row in orders]
        values = cir.photon_number_moments(wires, powers=powers, normal_ordered=True, normalize=False)
        torch.testing.assert_close(values[0].cpu().double(), expected, rtol=1e-5, atol=0)
        for j, value in enumerate(values[0]):
            grad = torch.autograd.grad(value, alpha, retain_graph=True)[0]
            slope = expected[j] * (2 * torch.tensor(orders[j])) / alpha.detach().cpu().double()
            torch.testing.assert_close(grad.cpu().double(), slope, rtol=1e-5, atol=0)


@pytest.mark.parametrize('device', _cpu_mps)
def test_weighted_factorial_bright_and_dim_orders_together(device):
    alpha = torch.tensor([2.8, 0.35], device=device, requires_grad=True)
    cov = torch.eye(4, device=device)[None, None]
    mean = torch.cat([2 * alpha, torch.zeros_like(alpha)]).cfloat().reshape(1, 1, 4, 1)
    cir = dq.QumodeCircuit(2, 'vac', backend='bosonic').to(device)
    cir(state=[cov, mean, torch.tensor([[0.5]], device=device)])
    values = cir.photon_number_moments(powers=[(40, 0), (0, 40)], normal_ordered=True, normalize=False)
    # Both moments fit float32 even though their ratio does not. Check the small one with zero absolute tolerance.
    expected = 0.5 * alpha.detach().cpu().double() ** 80
    torch.testing.assert_close(values[0].cpu().double(), expected, rtol=1e-5, atol=0)
    grad = torch.autograd.grad(values[0, 1], alpha)[0]
    assert grad[1].item() == pytest.approx(40 * alpha[1].item() ** 79, rel=1e-5, abs=0)


@pytest.mark.parametrize('device', _cpu_mps)
def test_dim_factorial_weight_gradient_at_zero(device):
    cov = torch.eye(2, device=device).expand(1, 2, 2, 2)
    mean = torch.tensor([0.2, 0.0], dtype=torch.complex64, device=device).expand(1, 2, 2).unsqueeze(-1)

    def moment(weight):
        cir = dq.QumodeCircuit(1, 'vac', backend='bosonic').to(device)
        cir(state=[cov, mean, weight.expand(1, 2) / 2])
        return cir.photon_number_moments(powers=[(12,)], normal_ordered=True, normalize=False).sum()

    zero = torch.tensor(0.0, device=device, requires_grad=True)
    value, tangent = torch.func.jvp(moment, (zero.detach(),), (torch.ones_like(zero),))
    assert value.item() == 0.0
    assert tangent.item() == pytest.approx(1e-24, rel=1e-5, abs=0)
    assert torch.autograd.grad(moment(zero), zero)[0].item() == pytest.approx(1e-24, rel=1e-5, abs=0)


@pytest.mark.parametrize('use_double', [False, True])
def test_bargmann_high_order_gradient_scaling(use_double):
    alpha = torch.tensor(5.0, requires_grad=True)
    rho = dq.BargmannState(torch.tensor([[1e-6]]), nmode=1, den_mat=True)
    cir = dq.QumodeCircuit(1, rho, backend='bargmann', den_mat=True)
    cir.d(0, alpha, 0.0)
    if use_double:
        cir.to(torch.float64)
    cir()
    value = cir.photon_number_moments(powers=[(28,)], normal_ordered=True, normalize=False)
    # For this displacement, the unscaled local kernel gradient exceeds the complex64 range.
    scale = 1.0 if use_double else 2.0**-48
    grad = torch.autograd.grad(value.sum() * scale, alpha)[0] / scale
    assert grad.item() == pytest.approx(56e-6 * 5.0**55, rel=1e-5)


@pytest.mark.parametrize('device', _cpu_mps)
def test_weighted_bright_coherent_moments_and_gradient(device):
    alpha = torch.tensor(10.0, device=device, requires_grad=True)
    cov = torch.eye(2, device=device)[None, None]
    mean = torch.stack([2 * alpha, torch.zeros_like(alpha)]).cfloat().reshape(1, 1, 2, 1)
    cir = dq.QumodeCircuit(1, 'vac', backend='bosonic').to(device)
    cir(state=[cov, mean, torch.tensor([[1e-6]], device=device)])
    # The Poisson raw moment is a polynomial in lambda = alpha**2.
    # Its derivative w.r.t. lambda is (M_{k+1} - lambda M_k) / lambda.
    moment, following = _poisson_raw_moments(100.0, 21)[-2:]
    slope = 0.2 * (following - 100 * moment)
    result = cir.photon_number_moments(powers=[(0,), (1,), (20,)], normalize=False)
    expected = torch.tensor([[1e-6, 1e-4, 1e-6 * moment]], device=device)
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=0)
    assert torch.autograd.grad(result[0, 2], alpha)[0].item() == pytest.approx(1e-6 * slope, rel=1e-5)
    factorial = cir.photon_number_moments(powers=[(20,)], normalize=False, normal_ordered=True)
    assert factorial.item() == pytest.approx(1e34, rel=1e-5)


@pytest.mark.parametrize(('backend', 'alpha', 'order'), [('bosonic', 10.0, 20), ('bargmann', 5.0, 28)])
def test_weighted_coherent_factorial_moments(backend, alpha, order):
    for weight in (1e-6, 0.0):
        cir = _weighted_coherent(backend, torch.tensor(weight), alpha)
        result = cir.photon_number_moments(powers=[(order,)], normal_ordered=True, normalize=False)
        assert result.item() == pytest.approx(weight * alpha ** (2 * order), rel=1e-5, abs=0)


@pytest.mark.parametrize(('backend', 'alpha', 'order'), [('bosonic', 10.0, 20), ('bargmann', 5.0, 26)])
def test_single_gaussian_weighted_moments_beyond_float32(backend, alpha, order):
    # The unweighted moment exceeds float32 but the weighted one fits, so the weight must be applied
    # before casting to the output dtype; a zero weight gives zero, not 0 * inf.
    expected = _poisson_raw_moments(alpha**2, order)[-1]
    assert expected > torch.finfo(torch.float32).max > 1e-6 * expected
    cir = _weighted_coherent(backend, torch.tensor(1e-6), alpha)
    got = cir.photon_number_moments(powers=[(order,)], normalize=False)
    torch.testing.assert_close(got.double(), torch.tensor([[1e-6 * expected]], dtype=torch.float64), rtol=1e-5, atol=0)
    cir = _weighted_coherent(backend, torch.tensor(0.0), alpha)
    assert cir.photon_number_moments(powers=[(order,)], normalize=False).item() == 0


@pytest.mark.parametrize('backend', ['bosonic', 'bargmann'])
def test_single_gaussian_normalized_moments_have_zero_weight_gradient(backend):
    # Normalized moments of one Gaussian component do not depend on its weight: the weight stays in the
    # graph, also for explicit powers, and its derivative is exactly zero instead of rounding noise.
    for weight in (1.0, 1e-6):
        w = torch.tensor(weight, requires_grad=True)
        cir = _weighted_coherent(backend, w, 5.0)
        explicit = cir.photon_number_moments(powers=[(1,), (2,)], centered=True)
        second, first = cir.photon_number_moments()
        factorial = cir.photon_number_moments(powers=[(1,)], normal_ordered=True)
        for value in (explicit.sum(), second.sum() + first.sum(), factorial.sum()):
            assert value.requires_grad
            assert torch.autograd.grad(value, w, retain_graph=True)[0].item() == 0


@pytest.mark.parametrize('backend, alpha', [('fock', 0.4), ('gaussian', 1e170), ('bosonic', 0.4), ('bargmann', 0.4)])
def test_first_central_moment_gradient(backend, alpha):
    """A higher-order column in the same query would hide a detached zero."""
    # The Gaussian raw mean overflows, but the first central moment remains exactly zero.
    r = torch.tensor(alpha, dtype=torch.double, requires_grad=True)
    cir = dq.QumodeCircuit(1, 'vac', backend=backend, cutoff=3, basis=False)
    cir.d(0, r, 0.0)
    cir()
    first = cir.photon_number_moments(powers=[(1,)], centered=True, normalize=False)
    assert first.item() == 0
    assert torch.autograd.grad(first, r)[0].item() == 0


@pytest.mark.parametrize('backend', ['fock', 'bargmann'])
@pytest.mark.parametrize(
    'diag_probs, expected_var_slope, expected_m4_slope', [([0.0, 1.0], 0.0, 0.0), ([0.5, 0.5], 0.25, 0.0625)]
)
def test_zero_weight_centered_moment_gradients(backend, diag_probs, expected_var_slope, expected_m4_slope):
    base = torch.diag(torch.tensor(diag_probs, dtype=torch.complex128))
    orders = [(0,), (1,), (2,), (4,)]

    def moments(weight, powers=None):
        cir = dq.QumodeCircuit(1, 'vac', backend=backend, cutoff=2, basis=False, den_mat=True).double()
        cir(state=weight.reshape(-1, 1, 1) * base)
        if powers is None:
            return cir.photon_number_moments(normalize=False)[0]
        return cir.photon_number_moments(powers=powers, centered=True, normalize=False)

    # At zero weight only the trace and first central moment have a unique gradient with respect to the state.
    t = torch.tensor(0.0, dtype=torch.double, requires_grad=True)
    var = moments(t).sum()
    assert var.item() == 0.0
    (g_var,) = torch.autograd.grad(var, t)
    assert torch.isnan(g_var)

    p_cen = moments(t, orders)
    assert torch.count_nonzero(p_cen) == 0
    (g0,) = torch.autograd.grad(p_cen[0, 0], t, retain_graph=True)
    (g1,) = torch.autograd.grad(moments(t, [(1,)]), t)
    (g2,) = torch.autograd.grad(p_cen[0, 2], t, retain_graph=True)
    (g4,) = torch.autograd.grad(p_cen[0, 3], t)
    torch.testing.assert_close(g0, torch.tensor(1.0, dtype=torch.double))
    torch.testing.assert_close(g1, torch.tensor(0.0, dtype=torch.double))
    assert torch.isnan(g2) and torch.isnan(g4)

    # Along rho(t) = t * base, the right derivative is the central moment of base.
    t0, dt = t.detach(), torch.ones_like(t)
    v_out, dv_out = torch.func.jvp(lambda x: moments(x).sum(), (t0,), (dt,))
    assert v_out.item() == 0.0
    torch.testing.assert_close(dv_out, torch.tensor(expected_var_slope, dtype=torch.double))

    p_out, dp_out = torch.func.jvp(lambda x: moments(x, orders), (t0,), (dt,))
    assert torch.count_nonzero(p_out) == 0
    torch.testing.assert_close(
        dp_out[0],
        torch.tensor([1.0, 0.0, expected_var_slope, expected_m4_slope], dtype=torch.double),
    )

    # The zero-weight row must not affect gradients of the other row.
    t_batch = torch.tensor([0.0, 0.4], dtype=torch.double, requires_grad=True)
    cov_b = moments(t_batch)
    (g_valid_only,) = torch.autograd.grad(cov_b[1].sum(), t_batch, retain_graph=True)
    torch.testing.assert_close(
        g_valid_only, torch.tensor([0.0, expected_var_slope], dtype=torch.double), atol=1e-12, rtol=1e-11
    )
    (g_all,) = torch.autograd.grad(cov_b.sum(), t_batch)
    assert torch.isnan(g_all[0])
    torch.testing.assert_close(g_all[1], torch.tensor(expected_var_slope, dtype=torch.double), atol=1e-12, rtol=1e-11)


def test_zero_weight_centered_bargmann_threshold_jvp_and_backward():
    cir = dq.QumodeCircuit(2, 'vac', backend='bargmann', den_mat=True)
    cir.s2([0, 1], encode=True)
    cir.d(1, torch.tensor(0.2, dtype=torch.double), torch.tensor(0.3, dtype=torch.double))
    cir.double()

    def eval_branch(r_val, *, centered):
        data = torch.stack([r_val, torch.zeros_like(r_val)]).unsqueeze(0)
        cir(data)
        branch, _ = cir.post_select(0, 1, detector='threshold', normalize=False)
        cov, _ = branch.photon_number_moments(centered=centered, normalize=False)
        return cov.sum()

    # At r = 0, threshold click branch has w(r) = O(r^2) -> zero tangent -> JVP right derivative is 0.
    r0 = torch.tensor(0.0, dtype=torch.double)
    dr = torch.tensor(1.0, dtype=torch.double)
    val_jvp, dval_jvp = torch.func.jvp(lambda x: eval_branch(x, centered=True), (r0,), (dr,))
    assert val_jvp.item() == 0.0 and dval_jvp.item() == 0.0

    # Reverse-mode on raw (centered=False) remains smooth (= 0), while centered=True flags NaN at w == 0.
    r_req = torch.tensor(0.0, dtype=torch.double, requires_grad=True)
    (g_raw,) = torch.autograd.grad(eval_branch(r_req, centered=False), r_req)
    torch.testing.assert_close(g_raw, torch.tensor(0.0, dtype=torch.double))
    (g_cen,) = torch.autograd.grad(eval_branch(r_req, centered=True), r_req)
    assert torch.isnan(g_cen)


@pytest.mark.parametrize('backend', ['gaussian', 'bargmann', 'fock'])
def test_photon_number_moments_loss_endpoint_gradients(backend):
    # Verify @_loss_readout preserves exact one-sided power slope at T = 0 for photon_number_moments.
    cir = dq.QumodeCircuit(1, 'vac', cutoff=12, backend=backend, basis=False, den_mat=True)
    cir.d(0, 0.5, 0.0)
    cir.loss_t(0, encode=True)
    cir.double()
    power = torch.tensor([[0.0], [0.5]], dtype=torch.double, requires_grad=True)
    cir(power)
    # Coherent state |alpha=0.5> under transmittance T has <n> = 0.25*T, Var(n) = 0.25*T, G^(2) = 0.0625*T^2.
    cov, mean = cir.photon_number_moments()
    g2, _ = cir.photon_number_moments(normal_ordered=True)
    (g_mean,) = torch.autograd.grad(mean.sum(), power, retain_graph=True)
    (g_cov,) = torch.autograd.grad(cov.sum(), power, retain_graph=True)
    (g_g2,) = torch.autograd.grad(g2.sum(), power)
    torch.testing.assert_close(g_mean[:, 0], torch.tensor([0.25, 0.25], dtype=torch.double), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(g_cov[:, 0], torch.tensor([0.25, 0.25], dtype=torch.double), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(g_g2[:, 0], torch.tensor([0.0, 0.0625], dtype=torch.double), atol=1e-6, rtol=1e-5)


def test_explicit_photon_powers_match_circuit_defaults():
    cir_f = dq.QumodeCircuit(1, [1], cutoff=2, basis=False)
    ket = cir_f()
    first = photon_number_moments_fock(ket, 1, 2, [0], powers=[(1,)])
    torch.testing.assert_close(first, cir_f.photon_number_moments(powers=[(1,)]))
    torch.testing.assert_close(first, torch.tensor([[1.0]]))

    cir_g = dq.QumodeCircuit(1, 'vac', backend='gaussian')
    cir_g.d(0, 0.5, 0.0)
    cov_g, mean_g = cir_g()
    torch.testing.assert_close(
        photon_number_moments_gaussian(cov_g, mean_g, [0], powers=[(1,)]),
        cir_g.photon_number_moments(powers=[(1,)]),
    )

    cir_b = dq.QumodeCircuit(1, 'vac', backend='bosonic')
    cir_b.d(0, 0.5, 0.0)
    cov_b, mean_b, weight_b = cir_b()
    torch.testing.assert_close(
        photon_number_moments_bosonic(cov_b, mean_b, weight_b, [0], powers=[(1,)]),
        cir_b.photon_number_moments(powers=[(1,)]),
    )


@pytest.mark.parametrize('backend', ['gaussian', 'bosonic'])
def test_quadrature_units_changed_after_forward_raises(backend, monkeypatch):
    cir = dq.QumodeCircuit(1, 'vac', backend=backend)
    cir()
    monkeypatch.setattr(dqp, 'hbar', 2 * dqp.hbar)
    with pytest.raises(RuntimeError, match='Quadrature units changed after forward'):
        cir.photon_number_moments()
