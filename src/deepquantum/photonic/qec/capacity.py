"""Allocation-free estimates for dense QEC output tensors."""

import math
from collections.abc import Sequence

import torch


class QECMemoryError(MemoryError):
    """A dense QEC output exceeds its effective budget, before temporary storage.

    The failing operation is identified by ``stage``. Byte counts are Python
    integers. They do not include workspaces, cached data or autograd storage.
    """

    stage: str
    required_bytes: int
    budget_bytes: int
    excess_bytes: int


def check_memory(stage: str, size: int, limit: int | None, description: str) -> None:
    """Reject a known oversize result before its allocation."""
    if limit is not None and size > limit:
        error = QECMemoryError(
            f'{description} requires {size} bytes before temporaries, '
            f'exceeding max_memory={limit} by {size - limit} bytes'
        )
        error.stage = stage
        error.required_bytes = size
        error.budget_bytes = limit
        error.excess_bytes = size - limit
        raise error


def dense_kernel_bytes(batch: int, terms: int, variables: int, orders: int, width: int) -> int:
    """Count the logical bytes of A, b and c after broadcasts and promotions."""
    return batch * terms * (variables**2 + variables + orders) * width


def estimate_bargmann_bytes(
    nmode: int,
    components: int,
    *,
    batch: int = 1,
    dtype: torch.dtype = torch.complex128,
    aux_shape: Sequence[int] = (),
    den_mat: bool = False,
) -> int:
    """Estimate dense ket or outer-product storage from a ket specification alone.

    Args:
        nmode: Number of optical modes in the ket.
        components: Ket term count, multiplied across independent inputs.
        batch: Number of independent rows after broadcasting.
        dtype: Complex coefficient dtype after any precision promotion.
        aux_shape: Polynomial axis sizes of the ket, one per auxiliary variable.
        den_mat: Count all pairs of ket terms and duplicate all polynomial axes.

    Returns:
        Logical output bytes for three dense buffers, before any sharing or
        pruning. Peak memory and numerical feasibility require separate checks.
        For an existing mixed state use its own ``estimate_dm_bytes()``.

    Example:
        >>> estimate_bargmann_bytes(3, 15 * 121)
        377520
        >>> estimate_bargmann_bytes(3, 15 * 121, den_mat=True)
        2266426800
    """
    if not isinstance(aux_shape, Sequence) or isinstance(aux_shape, (str, bytes)):
        raise ValueError('aux_shape must be a sequence of positive integers')
    if any(type(n) is not int or n <= 0 for n in (nmode, components, batch, *aux_shape)):
        raise ValueError('Modes, components, batch and auxiliary dimensions must be positive integers')
    if dtype not in (torch.complex64, torch.complex128) or not isinstance(den_mat, bool):
        raise ValueError('Specify a complex64 or complex128 dtype and a boolean den_mat')
    copies = 2 if den_mat else 1
    # BargmannPolyExp removes variables with only a zeroth derivative.
    variables = nmode + sum(n > 1 for n in aux_shape)
    orders = math.prod(aux_shape) ** copies
    return dense_kernel_bytes(batch, components**copies, variables * copies, orders, dtype.itemsize)
