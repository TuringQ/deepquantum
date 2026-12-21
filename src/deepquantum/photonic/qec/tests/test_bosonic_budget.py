"""Check Bosonic product budgets against native output buffers."""

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec import GKPResource, QECBosonicState


def test_product_rejects_before_native_allocation(monkeypatch):
    """Either input can veto a product regardless of the requested budget."""
    grid = GKPResource('qunaught', squeezing_db=10, backend='bosonic', max_memory='32KiB').state
    other = GKPResource('qunaught', squeezing_db=10, backend='bosonic').state
    # One shared real covariance and 373 squared complex means and weights.
    size = 4**2 * 8 + 373**2 * (4 + 1) * 16
    monkeypatch.setattr(dqp.BosonicState, 'tensor_product', lambda *args: pytest.fail('Unexpected native allocation'))
    for left, right in ((grid, other), (other, grid), (grid, grid)):
        with pytest.raises(MemoryError) as error:
            left.tensor_product(right, max_memory='16MiB')
        assert error.value.stage == 'bosonic.tensor_product'
        assert error.value.required_bytes == size
        assert error.value.budget_bytes == 32 * 1024
        assert error.value.excess_bytes == size - 32 * 1024
    assert other._max_memory is None


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
@pytest.mark.parametrize('shared_cov', [True, False])
def test_product_exact_budget_and_shared_buffers(device, shared_cov):
    """Use distinct storage axes, batches and native mixed-dtype promotion rules."""
    covs, means = (1, 3) if shared_cov else (3, 1)
    cov = torch.eye(2, dtype=torch.float32, device=device).expand(2, covs, 2, 2)
    mean = torch.zeros(2, means, 2, 1, dtype=torch.cfloat, device=device)
    weight = torch.full((1, 3), 1 / 3, dtype=torch.cfloat, device=device, requires_grad=True)
    left = QECBosonicState([cov, mean, weight])
    right = dqp.BosonicState(
        [
            torch.eye(4, dtype=torch.double, device=device).expand(2, 1, 4, 4),
            torch.zeros(2, 1, 4, 1, dtype=torch.cdouble, device=device),
            torch.full((1, 2), 0.5, dtype=torch.cdouble, device=device),
        ]
    )
    native = dqp.BosonicState.tensor_product(left, right)
    size = sum(t.numel() * t.element_size() for t in native.buffers())
    assert left.estimate_product_bytes(right) == size
    with pytest.raises(MemoryError) as error:
        left.tensor_product(right, max_memory=size - 1)
    assert error.value.excess_bytes == 1
    result = left.tensor_product(right, max_memory=size)
    assert result._max_memory == size and left._max_memory is None
    for actual, expected in zip(result.buffers(), native.buffers(), strict=True):
        torch.testing.assert_close(actual, expected)
    result.weight.real.sum().backward()
    torch.testing.assert_close(weight.grad, torch.ones_like(weight))
