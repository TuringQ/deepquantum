import warnings

import numpy as np
import pytest
import scipy.linalg
import torch
from scipy.stats import unitary_group

import deepquantum as dq

# Listed here rather than imported, so that a method missing from the implementation fails instead of
# silently dropping its tests.
_METHODS = [
    'rssr',
    'rsdr',
    'rdsr',
    'rddr',
    'rssl',
    'rsdl',
    'rdsl',
    'rddl',
    'cssr',
    'csdr',
    'cdsr',
    'cddr',
    'cssl',
    'csdl',
    'cdsl',
    'cddl',
]
_CLEMENTS = [('cssr', True), ('cssl', False)]

# Global phase of the MZI matrix T for each arm configuration (middle two letters of the method).
_MZI_FACTOR = {
    'ss': lambda phi, theta: 1j * np.exp(0.5j * theta),
    'sd': lambda phi, theta: 1j,
    'ds': lambda phi, theta: 1j * np.exp(-0.5j * phi),
    'dd': lambda phi, theta: 1j * np.exp(0.5j * (theta - phi)),
}

_DEVICE_DTYPES = (
    [('cpu', torch.float32), ('cpu', torch.float64)]
    + ([('cuda', torch.float32), ('cuda', torch.float64)] if torch.cuda.is_available() else [])
    + ([('mps', torch.float32)] if torch.backends.mps.is_available() else [])
)


def _mzi_matrix_np(jj: int, ii: int, phi: float, theta: float, n_dim: int, method: str) -> np.ndarray:
    """Build the reference MZI matrix, transposed for left-ordered methods."""
    factor = _MZI_FACTOR[method[1:3]](phi, theta)
    c, s, ep = np.cos(theta / 2), np.sin(theta / 2), np.exp(1j * phi)
    mat = np.eye(n_dim, dtype=np.complex128)
    mat[jj, jj], mat[ii, ii] = factor * ep * s, -factor * s
    mat[jj, ii], mat[ii, jj] = factor * c, factor * ep * c
    return mat if method[-1] == 'r' else mat.T


def _value(angle, idx: int | None) -> float:
    if isinstance(angle, torch.Tensor):
        angle = angle.detach()
        return float(angle[idx] if idx is not None else angle)
    return float(angle)


def _reconstruct(info: dict, idx: int | None = None) -> np.ndarray:
    """Reconstruct the input from the MZI list and diagonal phases in the specified order."""
    n_dim, method = info['N'], info['method']
    phase = info['phase_angle']
    phase = phase.detach().cpu().numpy() if isinstance(phase, torch.Tensor) else np.asarray(phase)
    diag = np.diag(np.exp(1j * (phase[idx] if idx is not None else phase)))
    prod = np.eye(n_dim, dtype=np.complex128)
    for jj, ii, phi, theta in info['MZI_list']:
        gate = _mzi_matrix_np(jj, ii, _value(phi, idx), _value(theta, idx), n_dim, method)
        prod = gate @ prod if method[-1] == 'r' else prod @ gate
    return diag @ prod if method[-1] == 'r' else prod @ diag


def _random_unitary(nmode: int, seed: int) -> np.ndarray:
    if nmode == 1:
        return np.array([[np.exp(1j * (0.3 + seed))]])
    return unitary_group.rvs(nmode, random_state=seed)


def _make_input(nmode: int, seed: int, kind: str) -> tuple[np.ndarray | torch.Tensor, list[np.ndarray]]:
    """Return a decomposer input of the given kind and the unitaries it contains."""
    u1, u2 = _random_unitary(nmode, seed), _random_unitary(nmode, seed + 1)
    if kind == 'numpy':
        return u1, [u1]
    t1 = torch.tensor(u1, dtype=torch.cdouble)
    if kind == 'torch':
        return t1, [u1]
    if kind == 'torch_batch1':
        return t1[None], [u1]
    return torch.stack([t1, torch.tensor(u2, dtype=torch.cdouble)]), [u1, u2]


# Decomposition


def test_method_list_and_invalid_method():
    # Every listed method is decomposed in test_all_methods_reconstruct_unitary, so a missing one fails there.
    assert len(set(_METHODS)) == 16
    with pytest.raises(LookupError, match='Unsupported decomposition method'):
        dq.UnitaryDecomposer(np.eye(2), 'cssx').decomp()


@pytest.mark.parametrize('method', _METHODS)
@pytest.mark.parametrize('nmode', [4, 5])
@pytest.mark.parametrize('kind', ['numpy', 'torch', 'torch_batch2'])
def test_all_methods_reconstruct_unitary(method, nmode, kind):
    unitary, expected = _make_input(nmode, 100 + nmode, kind)
    info, dic_mzi, dic_pos = dq.UnitaryDecomposer(unitary, method).decomp()
    batched = kind == 'torch_batch2'
    for idx, u in enumerate(expected):
        np.testing.assert_allclose(_reconstruct(info, idx if batched else None), u, atol=1e-11)

    batch_shape = (len(expected),) if batched else ()
    assert len(info['MZI_list']) == nmode * (nmode - 1) // 2
    if kind == 'numpy':
        assert isinstance(info['phase_angle'], np.ndarray) and info['phase_angle'].shape == (nmode,)
        assert all(isinstance(item, list) and len(item) == 2 for items in dic_mzi.values() for item in items)
    else:
        assert info['phase_angle'].shape == (*batch_shape, nmode)
        assert all(item.shape == (*batch_shape, 2) for items in dic_mzi.values() for item in items)

    def values(angle):
        return torch.as_tensor(angle, dtype=torch.double).detach().reshape(-1).tolist()

    # dic_mzi groups MZI_list by mode pair in its order, as [phi, theta] for every method.
    grouped = {}
    for jj, ii, phi, theta in info['MZI_list']:
        grouped.setdefault((jj, ii), []).append([values(phi), values(theta)])
    pairs = {key: [torch.as_tensor(item, dtype=torch.double) for item in items] for key, items in dic_mzi.items()}
    assert {key: [[values(p[..., 0]), values(p[..., 1])] for p in items] for key, items in pairs.items()} == grouped

    if method in ('cssr', 'cssl'):
        assert len(dic_pos) == nmode * nmode
        for value in dic_pos.values():
            assert isinstance(value, float) if kind == 'numpy' else value.shape == batch_shape
        # Columns along the light path: phi_1, theta_1, ..., alpha for cssr and alpha, theta_K, phi_K, ... for cssl.
        for mode in range(nmode):
            angles = [angle for item in grouped.get((mode, mode + 1), []) for angle in item]
            alpha = values(info['phase_angle'][..., mode])
            column = [*angles, alpha] if method == 'cssr' else [alpha, *reversed(angles)]
            assert [values(dic_pos[(mode, k)]) for k in range(len(column))] == column
    else:
        assert dic_pos is None


def _boundary_unitaries(nmode: int) -> dict[str, np.ndarray]:
    """Unitaries whose angles land on 0 or a period, where rounding can push them onto the upper bound."""
    eye = np.eye(nmode, dtype=np.complex128)
    return {
        'identity': eye,
        'minus_identity': -eye,
        'cyclic_permutation': eye[np.roll(np.arange(nmode), 1)],
        'tiny_negative_phase': np.diag(np.exp(-1e-18j * np.ones(nmode))),
        'real_orthogonal': np.linalg.qr(np.random.default_rng(nmode).normal(size=(nmode, nmode)))[0].astype(complex),
    }


@pytest.mark.parametrize('method', _METHODS)
@pytest.mark.parametrize(
    'kind', ['numpy', 'torch64', 'torch32', 'torch64_batch2', 'torch32_batch2', 'torch64_grad', 'torch32_grad']
)
def test_angles_stay_in_period_range(method, kind):
    # Single matrices and batches may pick different equivalent angles at a boundary, so check each result by its
    # range in the output precision and by the rebuilt unitary. phi has period 4 * pi with double outer arms and
    # 2 * pi otherwise, theta = 2 * atan2(|a|, |b|) lies in [0, pi], and the diagonal phases in [0, 2 * pi).
    period_phi = 4 * np.pi if method[1] == 'd' else 2 * np.pi
    for nmode in (1, 2, 3, 4):
        for name, u in _boundary_unitaries(nmode).items():
            if kind == 'numpy':
                unitary, batch = u, None
            else:
                dtype = torch.cdouble if kind.startswith('torch64') else torch.cfloat
                unitary = torch.tensor(u, dtype=dtype)
                batch = 2 if kind.endswith('batch2') else None
                unitary = unitary.repeat(2, 1, 1) if batch else unitary.requires_grad_(kind.endswith('grad'))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')  # zero entries warn for inputs that require gradients
                info, _, dic_pos = dq.UnitaryDecomposer(unitary, method).decomp()

            def in_range(angle, upper, closed=False):
                angle = torch.as_tensor(angle).detach()
                upper = torch.tensor(upper, dtype=angle.dtype)
                return bool(((angle >= 0) & ((angle <= upper) if closed else (angle < upper))).all())

            msg = f'{name}, nmode={nmode}'
            for _, _, phi, theta in info['MZI_list']:
                assert in_range(phi, period_phi), msg
                assert in_range(theta, np.pi, closed=True), msg
            assert in_range(info['phase_angle'], 2 * np.pi), msg
            for value in (dic_pos or {}).values():
                assert in_range(value, 2 * np.pi), msg
            atol = 1e-5 if kind.startswith('torch32') else 1e-12
            for idx in range(batch) if batch else [None]:
                np.testing.assert_allclose(_reconstruct(info, idx), u, atol=atol, err_msg=msg)

    # Wrapping the phase of exp(-1e-18j) can round it up to exactly 2 * pi.
    phase = dq.UnitaryDecomposer(np.array([[np.exp(-1e-18j)]]), method).decomp()[0]['phase_angle'][0]
    assert 0 <= phase < 2 * np.pi


def _reference_unitary_4():
    # Deterministic 4x4 unitary that does not depend on a random number generator.
    j, k = np.meshgrid(np.arange(4), np.arange(4), indexing='ij')
    a = np.cos(1.3 * j + 0.7 * k) + 1j * np.sin(0.4 * j - 1.1 * k)
    return scipy.linalg.expm(1j * (a + a.conj().T) / 2)


# Angles verified against eb4e992, before batched decomposition. Reconstruction alone cannot
# distinguish equivalent MZI layouts or phase branches.
_REFERENCE_ANGLES = {
    'cssr': (
        [
            (0, 1, 3.726063098061, 1.694376800844),
            (2, 3, 5.768130063399, 1.76241549758),
            (1, 2, 3.979026729717, 0.491415034475),
            (0, 1, 5.454906396659, 0.660815402351),
            (2, 3, 1.596967384672, 1.414165694121),
            (1, 2, 2.388803730413, 2.070734591322),
        ],
        [0.369497343743, 3.155967373562, 1.670312139262, 2.385894392135],
    ),
    'cssl': (
        [
            (1, 2, 1.4856552343, 2.070734591322),
            (2, 3, 5.567603054306, 1.414165694121),
            (0, 1, 2.593566781248, 0.660815402351),
            (1, 2, 0.076254092867, 0.491415034475),
            (2, 3, 1.596967384672, 1.76241549758),
            (0, 1, 1.552133759809, 1.694376800844),
        ],
        [5.404766297406, 1.678703199345, 1.870839148355, 2.385894392135],
    ),
    'cdsr': (
        [
            (0, 1, 10.00924840524, 1.694376800844),
            (2, 3, 12.051315370579, 1.76241549758),
            (1, 2, 2.92397389868, 0.491415034475),
            (0, 1, 2.692159099044, 0.660815402351),
            (2, 3, 3.30466185125, 1.414165694121),
            (1, 2, 9.696756982182, 2.070734591322),
        ],
        [4.377359187918, 5.73962175272, 4.25396651842, 5.36898829172],
    ),
    'cddl': (
        [
            (1, 2, 1.4856552343, 2.070734591322),
            (2, 3, 0.027245364277, 1.414165694121),
            (0, 1, 1.850739164098, 0.660815402351),
            (1, 2, 1.730828609928, 0.491415034475),
            (2, 3, 2.462381689636, 1.76241549758),
            (0, 1, 8.624479279085, 1.694376800844),
        ],
        [4.312857616871, 0.586794518811, 3.115652675311, 3.630707919092],
    ),
    'rddl': (
        [
            (2, 3, 11.346913110198, 1.773216792434),
            (1, 3, 2.438917223912, 2.720828542198),
            (0, 3, 1.009355231606, 1.894958138519),
            (1, 2, 12.402864811451, 0.634231862736),
            (0, 2, 1.602518626344, 1.023844815536),
            (0, 1, 0.2954209691, 2.74789049159),
        ],
        [5.001120852348, 0.310364987986, 0.117222987958, 3.516256279473],
    ),
}


@pytest.mark.parametrize('method', sorted(_REFERENCE_ANGLES))
@pytest.mark.parametrize('kind', ['numpy', 'torch', 'torch_batch2'])
def test_decomposition_preserves_reference_angles(method, kind):
    u = _reference_unitary_4()
    unitary = {'numpy': u, 'torch': torch.tensor(u), 'torch_batch2': torch.tensor(u).repeat(2, 1, 1)}[kind]
    info = dq.UnitaryDecomposer(unitary, method).decomp()[0]
    mzi_ref, phase_ref = _REFERENCE_ANGLES[method]
    for entry, ref in zip(info['MZI_list'], mzi_ref, strict=True):
        assert (int(entry[0]), int(entry[1])) == ref[:2]
        f64 = torch.float64
        angles = torch.stack([torch.as_tensor(entry[2], dtype=f64), torch.as_tensor(entry[3], dtype=f64)], dim=-1)
        torch.testing.assert_close(angles, torch.tensor(ref[2:], dtype=f64).expand_as(angles), atol=1e-9, rtol=0)
    phase = torch.as_tensor(info['phase_angle'], dtype=torch.float64).reshape(-1, 4)
    torch.testing.assert_close(phase, torch.tensor(phase_ref, dtype=torch.float64).expand_as(phase), atol=1e-9, rtol=0)


# Clements circuit


@pytest.mark.parametrize('nmode', [1, 2, 5, 6])
@pytest.mark.parametrize(('method', 'phi_first'), _CLEMENTS)
@pytest.mark.parametrize('kind', ['numpy', 'torch', 'torch_batch1', 'torch_batch2'])
def test_clements_reconstructs_decomposed_unitary(nmode, method, phi_first, kind):
    unitary, expected = _make_input(nmode, 300 + nmode, kind)
    dic_pos = dq.UnitaryDecomposer(unitary, method).decomp()[2]
    cir = dq.Clements(nmode, [1] + [0] * (nmode - 1), cutoff=2, phi_first=phi_first).double()
    data = cir.dict2data(dic_pos, dtype=torch.double)
    # A batch of one keeps its batch axis.
    assert data.shape == ((len(expected), nmode**2) if kind.startswith('torch_batch') else (nmode**2,))
    assert data.dtype == torch.double
    assert cir.dict2data(dic_pos).dtype == torch.float
    target = torch.tensor(np.stack(expected) if kind.startswith('torch_batch') else expected[0])
    torch.testing.assert_close(cir(data=data), target, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize('nmode', [2, 3, 4, 5, 6])
def test_clements_phi_first_false_starts_with_phase_shifters(nmode):
    # Layers alternate (0, 1), (2, 3), ... and (1, 2), (3, 4), ..., starting with the first kind for any nmode.
    cir = dq.Clements(nmode, [1] + [0] * (nmode - 1), cutoff=2, phi_first=False)
    expected = [(w,) for w in range(nmode)]
    for layer in range(nmode):
        expected += [(w, w + 1) for w in range(layer % 2, nmode - 1, 2)]
    assert [tuple(op.wires) for op in cir.operators] == expected
    if nmode == 4:
        # The first MZI angle after the phase shifters routes the photon to wire 2.
        data = torch.zeros(16)
        data[4] = torch.pi
        torch.testing.assert_close(cir(data=data)[:, 0].abs().square(), torch.tensor([0.0, 0.0, 1.0, 0.0]))


@pytest.mark.parametrize(('method', 'phi_first'), _CLEMENTS)
def test_zero_entry_unitaries_reconstruct_without_nan(method, phi_first):
    nmode = 5
    u_eye = np.eye(nmode, dtype=np.complex128)
    u_flip = np.fliplr(u_eye).copy()
    u_block = np.eye(nmode, dtype=np.complex128)
    u_block[:2, :2] = unitary_group.rvs(2, random_state=11)
    u_block[2:4, 2:4] = unitary_group.rvs(2, random_state=12)
    batch = torch.tensor(np.stack([u_eye, u_flip, u_block]))

    cir = dq.Clements(nmode, [0] * nmode, cutoff=2, phi_first=phi_first).double()
    for unitary in (u_eye, u_flip, u_block, batch):
        data = cir.dict2data(dq.UnitaryDecomposer(unitary, method).decomp()[2], dtype=torch.double)
        assert torch.isfinite(data).all()
        torch.testing.assert_close(cir(data=data), torch.as_tensor(unitary), atol=1e-11, rtol=1e-11)


# QumodeCircuit.clements and GaussianBosonSampling


def _assert_same_output(out, ref):
    if isinstance(ref, dq.BargmannState):
        out, ref = [out.mat_a, out.vec_b, out.coeff_c], [ref.mat_a, ref.vec_b, ref.coeff_c]
    if isinstance(ref, dict):
        assert out.keys() == ref.keys()
        for key in ref:
            torch.testing.assert_close(out[key], ref[key], atol=1e-5, rtol=1e-5)
    elif isinstance(ref, (list, tuple)):
        for a, b in zip(out, ref, strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    else:
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ('backend', 'kwargs', 'init_state', 'angle_dtype'),
    [
        ('gaussian', {}, 'vac', torch.float32),
        ('bosonic', {}, 'vac', torch.float32),
        ('bargmann', {}, 'vac', torch.float32),
        ('fock', {'basis': False, 'cutoff': 3}, [(1.0, [1, 0, 0])], torch.float32),
        # A Fock basis state has no floating tensor to match, so the angles keep the unitary precision.
        ('fock', {'basis': True, 'cutoff': 2}, [1, 0, 0], torch.float64),
    ],
)
def test_clements_with_complex128_unitary_in_default_circuit(backend, kwargs, init_state, angle_dtype):
    u = torch.tensor(unitary_group.rvs(3, random_state=7), dtype=torch.cdouble)

    def build(add_interferometer):
        cir = dq.QumodeCircuit(3, init_state, backend=backend, **kwargs)
        if backend != 'fock':
            cir.s(0, 0.3)  # a float32 gate before the decomposition
        add_interferometer(cir)
        return cir

    cir = build(lambda c: c.clements(u))
    assert {t.dtype for name, t in cir.named_buffers() if name.startswith('operators')} == {angle_dtype}
    ref = build(lambda c: c.any(u.to(torch.cfloat if angle_dtype == torch.float32 else torch.cdouble)))
    _assert_same_output(cir(), ref())


@pytest.mark.parametrize('backend', ['gaussian', 'fock'])
def test_clements_ignores_hardware_parameter_dtype(backend):
    cir = dq.QumodeCircuit(2, 'vac', backend=backend, cutoff=2)
    model = dq.photonic.HardwareModel()
    model.input(0).loss(t=torch.tensor(0.9, dtype=torch.double), requires_grad=True)
    cir.set_hardware_model(model)
    if backend == 'fock':
        # The basis state is integral, so follow the existing optical gate.
        cir.ps(0, 0.2)
    cir.clements(torch.eye(2, dtype=torch.double))
    assert {angle.dtype for angle in cir.operators.buffers()} == {torch.float32}
    if backend == 'gaussian':
        assert cir()[0].dtype == torch.float32


def test_gbs_with_complex128_unitary_matches_any():
    u = torch.tensor(unitary_group.rvs(3, random_state=8), dtype=torch.cdouble)
    gbs = dq.GaussianBosonSampling(3, [0.1, 0.2, 0.3], u)
    ref = dq.QumodeCircuit(3, 'vac', backend='gaussian')
    for i, r in enumerate([0.1, 0.2, 0.3]):
        ref.s(i, r)
    ref.any(u.to(torch.cfloat))
    _assert_same_output(gbs(), ref())


@pytest.mark.parametrize(
    ('backend', 'init_state'), [('gaussian', 'vac'), ('fock', [1, 0, 0, 0])], ids=['gaussian', 'fock_basis']
)
@pytest.mark.parametrize('as_numpy', [True, False])
def test_clements_in_double_circuit_keeps_float64_precision(backend, init_state, as_numpy):
    u = unitary_group.rvs(4, random_state=99)
    unitary = u if as_numpy else torch.tensor(u, dtype=torch.cdouble)
    cir = dq.QumodeCircuit(4, init_state, cutoff=2, backend=backend).double()
    cir.clements(unitary)
    gate_dtypes = {t.dtype for name, t in cir.named_buffers() if name.startswith('operators')}
    if backend == 'fock' and as_numpy:
        # With no floating tensor to match, NumPy angles use the default float32 gate dtype.
        assert gate_dtypes == {torch.float32}
    else:
        assert gate_dtypes == {torch.float64}
        torch.testing.assert_close(cir.get_unitary(), torch.tensor(u), atol=1e-11, rtol=1e-11)
    cir()


def test_clements_angle_cast_keeps_gradient():
    theta = torch.tensor(0.4, dtype=torch.double, requires_grad=True)
    c, s = torch.cos(theta), torch.sin(theta)
    u = torch.stack([torch.stack([c, -s]), torch.stack([s, c])]).to(torch.cdouble)
    cir = dq.QumodeCircuit(2, 'vac', backend='gaussian')
    cir.clements(u)
    cir.get_unitary()[0, 1].real.backward()
    torch.testing.assert_close(theta.grad, -torch.cos(theta.detach()), atol=1e-5, rtol=1e-5)


# Gradients


def _rotation_3x3(theta):
    c, s = torch.cos(theta), torch.sin(theta)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    rows = [torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)]
    return torch.stack(rows, -2).to(torch.cdouble)


@pytest.mark.parametrize(('method', 'phi_first'), _CLEMENTS)
def test_autograd_through_decomposer_and_clements(method, phi_first):
    theta = torch.tensor([0.35, -0.55], dtype=torch.double, requires_grad=True)
    # Mode 2 is decoupled, so the elimination meets zero entries and warns. The rotation keeps that block
    # structure, so the gradient along this path is still exact: dU[0, 1] / dtheta = -cos(theta).
    with pytest.warns(UserWarning, match='zero entry during the decomposition'):
        _, _, dic = dq.UnitaryDecomposer(_rotation_3x3(theta), method).decomp()
    cir = dq.Clements(nmode=3, init_state=[0, 0, 0], cutoff=2, phi_first=phi_first).double()
    u_rec = cir(data=cir.dict2data(dic, dtype=torch.double))
    u_rec[:, 0, 1].real.sum().backward()
    torch.testing.assert_close(theta.grad, -torch.cos(theta.detach()), atol=1e-10, rtol=1e-10)


def _singular_warnings(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fn()
    return [w for w in caught if 'zero entry during the decomposition' in str(w.message)]


@pytest.mark.parametrize('method', ['cssr', 'cssl', 'rssr', 'cddl'])
def test_singular_gradient_warning(method):
    def warnings_of(unitary):
        return _singular_warnings(lambda: dq.UnitaryDecomposer(unitary, method).decomp())

    def angles(unitary):
        info = dq.UnitaryDecomposer(unitary, method).decomp()[0]
        return torch.stack([angle for entry in info['MZI_list'] for angle in entry[2:]])

    # Both a zero rotation and a permutation give singular angle gradients.
    theta = torch.tensor([0.0], dtype=torch.double, requires_grad=True)
    assert warnings_of(_rotation_3x3(theta))
    perm = torch.eye(4, dtype=torch.cdouble)[[2, 0, 3, 1]].requires_grad_()
    assert warnings_of(perm)

    # Forward-mode derivatives at zero entries warn as well: torch.func.jvp and forward-mode dual tensors.
    import torch.autograd.forward_ad as fwad

    perm, tangent = perm.detach(), torch.ones_like(perm)
    assert _singular_warnings(lambda: torch.func.jvp(angles, (perm,), (tangent,)))
    with fwad.dual_level():
        assert warnings_of(fwad.make_dual(perm, tangent))

    # No warning without gradients, under no_grad, for NumPy input, or for a generic unitary.
    assert not warnings_of(_rotation_3x3(theta.detach()))
    with torch.no_grad():
        assert not warnings_of(perm.requires_grad_())
    assert not warnings_of(perm.detach().numpy())
    u = torch.tensor(unitary_group.rvs(5, random_state=11), dtype=torch.cdouble)
    assert not warnings_of(u.requires_grad_())
    assert not _singular_warnings(lambda: torch.func.jvp(angles, (u.detach(),), (torch.ones_like(u),)))


def _coupler(t):
    zero = torch.zeros_like(t)
    c, s = torch.complex(t.cos(), zero), torch.complex(zero, t.sin())
    return torch.stack([c, s, s, c]).reshape(2, 2)


@pytest.mark.parametrize('method', _METHODS)
@pytest.mark.parametrize(('device', 'dtype'), _DEVICE_DTYPES)
@pytest.mark.parametrize('t0', [1e-20, 1e-30])
def test_weak_coupling_gradient_is_finite(method, device, dtype, t0):
    # Both entries of the eliminated pair are nonzero, but |a * conj(b)|**2 underflows in single precision.
    t = torch.tensor(t0, dtype=dtype, device=device, requires_grad=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # |b| is below the tolerance of the singular-gradient warning
        info = dq.UnitaryDecomposer(_coupler(t), method).decomp()[0]
    phi, theta = info['MZI_list'][0][2:]
    grads = [torch.autograd.grad(angle, t, retain_graph=True)[0] for angle in (phi, theta, *info['phase_angle'])]
    assert all(torch.isfinite(grad) for grad in grads)
    if method == 'cssr':
        # phi stays at 3 * pi / 2 near t0 and theta = pi - 2 * t for t > 0.
        torch.testing.assert_close(phi.detach(), torch.tensor(1.5 * np.pi, dtype=dtype, device=device))
        assert grads[0].item() == 0
        assert grads[1].item() == -2


@pytest.mark.parametrize('method', _METHODS)
@pytest.mark.parametrize(('device', 'dtype'), _DEVICE_DTYPES)
def test_theta_gradient_for_two_small_entries(method, device, dtype):
    # The first elimination sees (-sin(e) sin(t), sin(e) cos(t)), so theta = 2t
    # even when squaring both entries would underflow. Include a regular pair in the batch.
    eps = [1e-20, 1e-30] if dtype == torch.float32 else [1e-160, 1e-200]
    e = torch.tensor([*eps, 0.3], dtype=dtype, device=device)
    a, b = e.cos(), e.sin()

    def first_theta(t):
        s, c = t.sin(), t.cos()
        u = torch.stack([a * c, -a * s, -b, s, c, torch.zeros_like(t), b * c, -b * s, a], -1).reshape(-1, 3, 3)
        if method.startswith('r'):
            # Reck starts at the last column and transposes the input for left ordering.
            u = u[..., [2, 0, 1]]
            if method.endswith('l'):
                u = u.mT
        info = dq.UnitaryDecomposer(u, method).decomp()[0]
        # Left-ordered Clements moves the first elimination past the diagonal layer.
        index = -1 if method.startswith('c') and method.endswith('l') else 0
        return info['MZI_list'][index][3]

    t = torch.full_like(e, 0.4, requires_grad=True)
    with pytest.warns(UserWarning, match='zero entry during the decomposition'):
        theta = first_theta(t)
        _, tangent = torch.func.jvp(first_theta, (t.detach(),), (torch.ones_like(t),))
    torch.testing.assert_close(theta, 2 * t)
    torch.testing.assert_close(torch.autograd.grad(theta.sum(), t)[0], torch.full_like(t, 2))
    torch.testing.assert_close(tangent, torch.full_like(t, 2))


# NumPy fast path for single CPU tensors and the PyTorch path for anything differentiable


def _unitary_path(t):
    # Generic 3x3 unitary path without zero entries, so the decomposition is differentiable around t.
    k = torch.tensor(unitary_group.rvs(3, random_state=31), dtype=torch.cdouble)
    h = torch.tensor(unitary_group.rvs(3, random_state=32), dtype=torch.cdouble)
    return k @ torch.linalg.matrix_exp(1j * t * (h + h.mH) / 2)


def _angle_sum(t, method='cssr'):
    # Smooth scalar of the decomposed angles of an unbatched unitary.
    info = dq.UnitaryDecomposer(_unitary_path(t), method).decomp()[0]
    return (
        sum(torch.sin(phi) + torch.cos(theta) for _, _, phi, theta in info['MZI_list'])
        + torch.sin(info['phase_angle']).sum()
    )


@pytest.fixture
def numpy_path_calls(monkeypatch):
    from deepquantum.photonic import decompose

    calls = []

    class CountingNumpyWork(decompose._NumpyWork):
        def __init__(self, *args, **kwargs):
            calls.append(1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(decompose, '_NumpyWork', CountingNumpyWork)
    return calls


@pytest.mark.parametrize('dtype', [torch.cdouble, torch.cfloat])
@pytest.mark.parametrize('batched', [False, True])
def test_single_cpu_tensor_without_derivatives_uses_numpy_path(numpy_path_calls, dtype, batched):
    u = torch.tensor(unitary_group.rvs(5, random_state=33), dtype=dtype)
    u = u[None] if batched else u
    fast = dq.UnitaryDecomposer(u, 'cssl').decomp()
    assert numpy_path_calls == [1]
    reference = dq.UnitaryDecomposer(u.clone().requires_grad_(), 'cssl').decomp()  # PyTorch path
    assert numpy_path_calls == [1]
    for key in fast[2]:
        assert fast[2][key].shape == reference[2][key].shape and fast[2][key].dtype == reference[2][key].dtype
        tol = 1e-12 if dtype == torch.cdouble else 1e-4
        torch.testing.assert_close(fast[2][key], reference[2][key].detach(), atol=tol, rtol=0)


def test_batch_uses_pytorch_path(numpy_path_calls):
    dq.UnitaryDecomposer(_unitary_path(torch.tensor(0.3, dtype=torch.double)).repeat(2, 1, 1), 'cssr').decomp()
    assert not numpy_path_calls


@pytest.mark.parametrize('method', ['cssr', 'cssl', 'rddl'])
def test_gradients_of_single_tensor_through_all_ad_modes(numpy_path_calls, method):
    import torch.autograd.forward_ad as fwad

    t = torch.tensor(0.3, dtype=torch.double)
    h = 1e-6
    expected = (_angle_sum(t + h, method) - _angle_sum(t - h, method)) / (2 * h)
    # The finite difference itself runs on the NumPy path; every differentiable call below keeps the PyTorch path.
    assert len(numpy_path_calls) == 2

    t_grad = t.clone().requires_grad_()
    _angle_sum(t_grad, method).backward()
    with fwad.dual_level():
        dual = fwad.unpack_dual(_angle_sum(fwad.make_dual(t, torch.ones_like(t)), method)).tangent
    results = {
        'backward': t_grad.grad,
        'func.grad': torch.func.grad(lambda x: _angle_sum(x, method))(t),
        'func.jacrev': torch.func.jacrev(lambda x: _angle_sum(x, method))(t),
        'func.jvp': torch.func.jvp(lambda x: _angle_sum(x, method), (t,), (torch.ones_like(t),))[1],
        'forward_ad': dual,
    }
    assert len(numpy_path_calls) == 2
    for name, value in results.items():
        torch.testing.assert_close(value, expected, atol=1e-6, rtol=1e-6, msg=name)


# Input checks and resources


def _unitarity_warnings(unitary):
    """Unitarity warnings of decomposing ``unitary``, or of calling it when it is a function."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        unitary() if callable(unitary) else dq.UnitaryDecomposer(unitary)
    return [str(w.message) for w in caught if 'Make sure the input matrix is unitary' in str(w.message)]


@pytest.mark.parametrize('dtype', [torch.cfloat, torch.cdouble])
def test_batched_unitarity_check_per_matrix(dtype):
    # Check each matrix separately so the rest of the batch cannot hide a non-unitary matrix.
    u = torch.eye(16, dtype=dtype).repeat(8, 1, 1)
    u[0, 0, 0] = 0.99
    assert _unitarity_warnings(u[0]) == [
        'Make sure the input matrix is unitary, in case of an abnormal computation result.'
    ]
    messages = _unitarity_warnings(u)
    assert len(messages) == 1 and '(batch indices 0)' in messages[0]

    # The last matrix of a large batch is still detected, and a unitary batch does not warn.
    big = torch.eye(16, dtype=dtype).repeat(64, 1, 1)
    assert not _unitarity_warnings(big)
    big[-1, 3, 3] = 0.99
    messages = _unitarity_warnings(big)
    assert len(messages) == 1 and '(batch indices 63)' in messages[0]


def _decomposed_angles(unitary, method='cssr'):
    """All MZI angles followed by the diagonal phases, with a leading batch axis for a batch."""
    info = dq.UnitaryDecomposer(unitary, method).decomp()[0]
    angles = torch.stack([angle for entry in info['MZI_list'] for angle in entry[2:]], -1)
    return torch.cat([angles, info['phase_angle']], -1)


@pytest.mark.parametrize('scale', [1.0, 1.01])
def test_unitarity_check_under_torch_func_transforms(scale):
    # The check reads values back, which must work under grad, jvp and vmap on every supported PyTorch version.
    def angle_sum(t):
        return _decomposed_angles(scale * _unitary_path(t)).sum()

    t = torch.tensor(0.3, dtype=torch.double)
    n_expected = 0 if scale == 1.0 else 1
    assert len(_unitarity_warnings(lambda: torch.func.grad(angle_sum)(t))) == n_expected
    assert len(_unitarity_warnings(lambda: torch.func.jvp(angle_sum, (t,), (torch.ones_like(t),)))) == n_expected
    messages = _unitarity_warnings(lambda: torch.func.vmap(angle_sum)(torch.tensor([0.1, 0.2, 0.3])))
    assert len(messages) == n_expected
    assert all('batch indices' not in message for message in messages)  # no indices into the vmap layout


def test_vmap_matches_batched_decomposition():
    u = torch.stack([torch.tensor(unitary_group.rvs(4, random_state=s), dtype=torch.cdouble) for s in (42, 43, 44)])
    expected = _decomposed_angles(u, 'cssl')
    vmapped = torch.func.vmap(lambda x: _decomposed_angles(x, 'cssl'))
    torch.testing.assert_close(vmapped(u), expected, atol=1e-12, rtol=0)
    in_dims_2 = torch.func.vmap(lambda x: _decomposed_angles(x, 'cssl'), in_dims=2)
    torch.testing.assert_close(in_dims_2(u.permute(1, 2, 0)), expected, atol=1e-12, rtol=0)

    # Both batch axes must be removed before checking the individual matrices.
    grid = u.permute(1, 2, 0).unsqueeze(1).repeat(1, 2, 1, 1)
    nested = torch.func.vmap(in_dims_2, in_dims=1)
    assert not _unitarity_warnings(lambda: nested(grid))
    grid[0, 1, :, 2] *= 1.1
    assert len(_unitarity_warnings(lambda: nested(grid))) == 1

    # vmap(jacrev) through a singular rotation runs and matches the unbatched Jacobians. The singular-gradient
    # warning is skipped under vmap, where it cannot read the values back.
    theta = torch.tensor([0.0, 0.3], dtype=torch.double)
    jac = torch.func.jacrev(lambda x: _decomposed_angles(_rotation_3x3(x)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        unbatched = torch.stack([jac(x) for x in theta])
    assert not _singular_warnings(lambda: torch.testing.assert_close(torch.func.vmap(jac)(theta), unbatched))


def test_decomposer_validation_and_warnings():
    with pytest.raises(TypeError, match='numpy array or torch tensor'):
        dq.UnitaryDecomposer([[1, 0], [0, 1]])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match='square matrix'):
        dq.UnitaryDecomposer(np.zeros((2, 3)))
    with pytest.raises(TypeError, match=r'\(N, N\) or \(batch, N, N\)'):
        dq.UnitaryDecomposer(torch.zeros((2, 3)))
    with pytest.raises(TypeError, match=r'\(N, N\) or \(batch, N, N\)'):
        dq.UnitaryDecomposer(torch.zeros((2, 2, 2, 2)))
    with pytest.warns(UserWarning, match='unitary'):
        dq.UnitaryDecomposer(2.0 * np.eye(2))
    with pytest.warns(UserWarning, match='unitary'):
        dq.UnitaryDecomposer(2.0 * torch.eye(2))


@pytest.mark.parametrize('method', ['cssr', 'cssl', 'rssr', 'rssl'])
def test_decomposition_autograd_keeps_few_full_matrices(method):
    # Each elimination step updates two rows or columns. Autograd may keep one full matrix per anti-diagonal,
    # but not one per MZI, which would grow as O(batch * N^4).
    n = 12
    u = torch.tensor(unitary_group.rvs(n, random_state=12), dtype=torch.cdouble).repeat(2, 1, 1).requires_grad_()
    full_bytes = u.numel() * u.element_size()
    storages = {}

    def pack(t):
        storage = t.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        dq.UnitaryDecomposer(u, method).decomp()
    assert sum(nbytes >= full_bytes for nbytes in storages.values()) <= n


@pytest.mark.parametrize(('device', 'dtype'), _DEVICE_DTYPES)
@pytest.mark.parametrize(('method', 'phi_first'), _CLEMENTS)
def test_decomposer_and_clements_devices_and_dtypes(device, dtype, method, phi_first):
    cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    u_b = torch.tensor(np.stack([unitary_group.rvs(4, random_state=s) for s in (21, 22)]), dtype=cdtype).to(device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _, _, dic = dq.UnitaryDecomposer(u_b, method).decomp()
    assert not caught, [str(w.message) for w in caught]
    cir = dq.Clements(nmode=4, init_state=[0] * 4, cutoff=2, phi_first=phi_first).to(device=device, dtype=dtype)
    data = cir.dict2data(dic, dtype=dtype)
    assert (data.device.type, data.dtype, data.shape) == (device, dtype, (2, 16))
    tol = 1e-4 if dtype == torch.float32 else 1e-11
    torch.testing.assert_close(cir(data=data), u_b, atol=tol, rtol=tol)


@pytest.mark.parametrize('method', ['cssr', 'cssl', 'cddr'])
@pytest.mark.parametrize('kind', ['torch', 'torch_batch1', 'torch_batch2', 'torch_grad'])
def test_decomposed_angles_stay_on_input_device(method, kind):
    # Under another default device, every output follows the input instead, on the NumPy and PyTorch paths.
    u, _ = _make_input(3, 36, 'torch' if kind == 'torch_grad' else kind)
    u.requires_grad_(kind == 'torch_grad')
    with torch.device('meta'):
        info, dic_mzi, dic_pos = dq.UnitaryDecomposer(u, method).decomp()
    tensors = [angle for entry in info['MZI_list'] for angle in entry[2:]]
    tensors += [info['phase_angle'], info['phase_angle_ori'], *(item for items in dic_mzi.values() for item in items)]
    tensors += [] if dic_pos is None else list(dic_pos.values())
    assert {tensor.device for tensor in tensors} == {u.device}
    if dic_pos is not None:
        cir = dq.Clements(3, [1, 0, 0], phi_first=method == 'cssr')
        expected = cir.dict2data(dic_pos)
        with torch.device('meta'):
            data = cir.dict2data(dic_pos)
        torch.testing.assert_close(data, expected)
