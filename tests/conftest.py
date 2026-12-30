"""Opt-in fixtures for photonic tests."""

import pytest
import torch


@pytest.fixture
def photonic_double_precision():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


@pytest.fixture
def nondefault_photonic_units(monkeypatch):
    """Exercise quadrature scaling with a vacuum variance different from one."""
    monkeypatch.setattr('deepquantum.photonic.hbar', 1.3)
    monkeypatch.setattr('deepquantum.photonic.kappa', 0.8)


@pytest.fixture(params=['cpu', 'cuda', 'mps'])
def photonic_device(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    if request.param == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    return request.param
