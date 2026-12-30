"""Shared pytest fixtures for numerical settings, devices and photonic inputs."""

import numpy as np
import pytest
import torch


@pytest.fixture
def set_default_dtype():
    """Restore the caller's PyTorch default after the test, including on failure."""
    previous = torch.get_default_dtype()
    yield torch.set_default_dtype
    torch.set_default_dtype(previous)


@pytest.fixture
def double_precision(set_default_dtype):
    set_default_dtype(torch.float64)


@pytest.fixture
def set_photonic_units(monkeypatch):
    def set_units(hbar, kappa):
        monkeypatch.setattr('deepquantum.photonic.hbar', hbar)
        monkeypatch.setattr('deepquantum.photonic.kappa', kappa)

    return set_units


@pytest.fixture
def gkp_units(set_photonic_units):
    """Use the square GKP lattice with spacing sqrt(pi)."""
    set_photonic_units(1.0, 2**-0.5)


@pytest.fixture
def nondefault_photonic_units(set_photonic_units):
    """Exercise quadrature scaling with a vacuum variance different from one."""
    set_photonic_units(1.3, 0.8)


@pytest.fixture(params=['cpu', 'cuda', 'mps'])
def torch_device(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    if request.param == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    return request.param


@pytest.fixture
def require_complex_solve():
    """Probe complex solves only for tests that need them on MPS."""

    def check(device):
        if device != 'mps':
            return
        matrix = torch.eye(1, device=device, dtype=torch.complex64)
        try:
            torch.linalg.solve(matrix, matrix)
        except RuntimeError as error:
            if 'MPS only supports floats' not in str(error):
                raise
            pytest.skip('This PyTorch MPS backend requires a real matrix for torch.linalg.solve')

    return check


@pytest.fixture
def random_fock_circuit_input():
    """Draw a circuit size and distribute one photon per mode on average."""
    nmode = np.random.randint(2, 7)
    ndevice = np.random.randint(10, 100)
    weights = np.random.randn(nmode)
    weights -= weights.min()
    photons = np.round(weights / weights.sum() * nmode).astype(int)
    photons[photons.argmax()] += nmode - photons.sum()
    assert photons.min() >= 0 and photons.sum() == nmode
    return nmode, ndevice, photons.tolist()


@pytest.fixture
def make_fock_batch():
    """Build normalized Fock inputs and their density tensors for explicit sums."""

    def build(shape, den_mat, seed):
        ket = torch.randn(shape, dtype=torch.complex128, generator=torch.Generator().manual_seed(seed))
        vector = ket.flatten(1)
        vector = vector / vector.norm(dim=-1, keepdim=True)
        density = vector[:, :, None] * vector[:, None, :].conj()
        if den_mat:
            density = 0.65 * density + 0.35 * density.flip((-1, -2))
        density = density.reshape(*shape, *shape[1:])
        state = density if den_mat else vector.reshape(shape)
        return state, density

    return build
