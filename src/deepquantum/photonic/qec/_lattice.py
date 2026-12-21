"""Native Wigner Gaussian sums for damped GKP states."""

import math
from functools import lru_cache

import torch

import deepquantum.photonic as dqp

from ..state import BosonicState
from ._grid import orthonormalize_basis
from ._kernel import _can_specialize
from ._state import QECBosonicState


@lru_cache(maxsize=12)
def _sites(radius2: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cache only integer geometry, never source parameters or an autograd graph."""
    with torch.inference_mode(False):
        n = math.isqrt(radius2)
        axis = torch.arange(-n, n + 1, device=device)
        k, j = torch.meshgrid(axis, axis, indexing='ij')
        k, j = k.flatten(), j.flatten()
        r2 = k.square() + j.square()
        inside = r2 <= radius2
        return k[inside], j[inside], r2[inside]


def _logical_weights(
    ket: torch.Tensor, k: torch.Tensor, j: torch.Tensor, envelope: torch.Tensor, orthonormalize: bool
) -> torch.Tensor:
    """Group the Wigner lattice by parity, using the I, Z, X, Y Bloch coefficients."""
    sign = 1 - 2 * (((k // 2) * (j % 2) + (j // 2) * (k % 2)) % 2)
    parity = (k % 2) * 2 + j % 2
    basis = sign * envelope
    if orthonormalize:
        # Traces of I, Z and X determine the real Gram matrix of the damped logical basis.
        a, z, x = (basis.masked_fill(parity != index, 0).sum() for index in range(3))
        gram = torch.stack([a + z, x, x, a - z]).reshape(2, 2)
        ket = orthonormalize_basis(ket, gram)
    u, v = ket.reshape(-1, 2).unbind(-1)
    # Keep the population curvature when one logical amplitude vanishes.
    pop0, pop1 = (ket.real.square() + ket.imag.square()).reshape(-1, 2).unbind(-1)
    coherence = 2 * u.conj() * v
    bloch = torch.stack([pop0 + pop1, pop0 - pop1, coherence.real, coherence.imag], -1)
    return bloch[:, parity] * basis


def bosonic_comb(
    ket: torch.Tensor | None,
    epsilon: torch.Tensor,
    amp_cutoff: float,
    cutoff: int | None,
    orthonormalize: bool,
    max_memory: int | None,
) -> BosonicState:
    """Prepare the Gaussian expansion directly, avoiding a ket outer product.

    Sites are at half the ideal position spacing. The Wigner envelope threshold
    is the square of the requested wave amplitude threshold. Filtering depends
    only on the damping, so logical rotations remain differentiable.
    """
    t = epsilon.tanh()
    pitch = math.sqrt(math.pi / (2 if ket is None else 4))
    radius2 = -2 * math.log(amp_cutoff) / (pitch**2 * t.detach().item())
    if not math.isfinite(radius2) or radius2 > 1000000:
        raise ValueError('Gaussian lattice too large for this damping and cutoff')
    n = math.isqrt(int(radius2))
    if n == 0:
        raise ValueError('amp_cutoff removes all noncentral lattice sites')
    # Generate only a bounded integer grid. Reject impossible requests before allocation.
    batch = 1 if ket is None else ket.reshape(-1, 2).shape[0]
    if max_memory is not None:
        # All even-even sites carry the identity component. An inscribed
        # square gives a lower bound before allocating a lattice on the GPU.
        step = 1 if ket is None else 2
        side = 2 * (math.isqrt(int(radius2) // 2) // step) + 1
        if (side**2 * 3 * 16 + 4 * 8) * batch > max_memory:
            raise MemoryError('Gaussian grid exceeds max_memory before normalization')
    k, j, r2 = _sites(int(radius2), t.device)
    envelope = (-t * pitch**2 * r2).exp()
    if ket is None:
        weights = ((1 - 2 * ((k * j) % 2)) * envelope)[None]
    else:
        weights = _logical_weights(ket, k, j, envelope, orthonormalize)
    if _can_specialize(weights):
        keep = weights.ne(0).any(0)
        k, j, weights = k[keep], j[keep], weights[:, keep]
    total = weights.sum(-1, keepdim=True)
    if not (total > torch.finfo(weights.dtype).eps).all():
        raise ValueError('Invalid Gaussian grid normalization. Tighten amp_cutoff')
    size = (weights.numel() * 3 * 16) + (batch * 4 * 8)
    if max_memory is not None and size > max_memory:
        raise MemoryError(f'Bosonic grid requires {size} bytes, exceeding max_memory={max_memory}')
    weights = (weights / total).to(torch.complex128)
    unit = math.sqrt(dqp.hbar / 2) / dqp.kappa
    centers = torch.stack([k, j], -1) * (unit * pitch / epsilon.cosh())
    mean = centers.to(weights.dtype).reshape(1, -1, 2, 1).expand(batch, -1, -1, -1).contiguous()
    cov = torch.eye(2, device=t.device, dtype=t.dtype) * (unit**2 * t / 2)
    cov = cov.expand(batch, 1, 2, 2).contiguous()
    return QECBosonicState([cov, mean, weights], cutoff=cutoff)
