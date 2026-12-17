"""Direct single-mode GKP diagnostics for Gaussian sums and lifted Fock densities."""

import math
from functools import lru_cache

import torch

import deepquantum.photonic as dqp

from ..qmath import photon_number_mean_var_cv, photon_number_mean_var_fock
from ..state import BargmannState, BosonicState


def bosonic_moments(state: BosonicState, freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate a normalized Gaussian sum in canonical units, retaining interference terms."""
    cov, mean, weight = state.cov, state.mean, state.weight
    if cov.is_complex():
        raise ValueError('Bosonic diagnostics require real covariance matrices')
    dtype = torch.promote_types(torch.promote_types(cov.dtype, mean.dtype), weight.dtype)
    dtype = torch.promote_types(dtype, torch.cfloat)
    mean, weight = mean.to(dtype), weight.to(dtype)
    cov = cov.to(mean.real.dtype)
    scale = 2 * dqp.kappa**2 / dqp.hbar
    v = cov.diagonal(dim1=-2, dim2=-1) * scale
    x = mean.squeeze(-1) * math.sqrt(scale)
    # Splitting the exponential lets a small weight compensate a large complex-mean factor.
    half = (0.5j * freq * x - freq.square() * v / 4).exp()
    stabilizers = (weight[..., None] * half * half).sum(1)
    batch = max(mean.shape[0], weight.shape[0])
    nterms = max(cov.shape[1], mean.shape[1], weight.shape[1])
    mu, var = photon_number_mean_var_cv(
        cov.expand(batch, nterms, 2, 2), mean.expand(batch, nterms, 2, 1), weight.expand(batch, nterms)
    )
    return stabilizers, mu[:, None], var[:, None]


def _displacements(size: int, freq: torch.Tensor) -> torch.Tensor:
    r"""Build the leading Fock blocks of D(i k_q / sqrt(2)) and D(-k_p / sqrt(2)).

    Advance the normalized associated Laguerre functions along all diagonals at once.
    This avoids cancellation between large terms of the normal-ordered matrix product.
    """
    delta = torch.arange(size, device=freq.device)
    k = delta.to(freq.dtype)
    r = freq[:, None] / math.sqrt(2)
    x = r.square()
    # Row n stores exp(-x/2) r^k sqrt(n!/(n+k)!) L_n^k(x) for k = |i-j|.
    first = (-x / 2 + k * r.log() - (k + 1).lgamma() / 2).exp()
    prev = torch.zeros_like(first)
    rows = [first]
    for n in range(1, size):
        a = (n * (n + k)).sqrt()
        b = ((n - 1) * (n - 1 + k)).sqrt()
        curr = ((2 * n - 1 + k - x) * rows[-1] - b * prev) / a
        prev = rows[-1]
        rows.append(curr)
    i, j = delta[:, None], delta[None, :]
    d = (i - j).abs()
    radial = torch.stack(rows, 1)[:, torch.minimum(i, j), d]
    q_phase = torch.tensor([1, 1j, -1, -1j], device=freq.device, dtype=torch.cdouble)[d % 4]
    p_phase = 1 - 2 * ((i - j).clamp_min(0) % 2)
    return torch.stack((radial[0] * q_phase, radial[1] * p_phase))


@lru_cache(maxsize=8)
def _fixed_displacements(
    size: int, freq: tuple[float, float], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Cache only constant operators, safe to reuse in subsequent differentiable readouts."""
    with torch.inference_mode(False):
        k = torch.tensor(freq, dtype=torch.double, device='cpu')
        return _displacements(size, k).to(dtype=dtype, device=device)


def fock_moments(state: BargmannState, freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Read a normalized, unevolved Fock density exactly. Return None for any other kernel."""
    size = state.cutoff
    if (
        not state.den_mat
        or state.nmode != 1
        or state.polyexp.aux_shape != (size, size)
        or state.mat_a.requires_grad
        or state.vec_b.requires_grad
        or getattr(state, '_loss_fields', None)
    ):
        return None
    # Test the exact lift, since the auxiliary dimensions alone survive optical evolution.
    exchange = torch.eye(4, dtype=state.mat_a.dtype, device=state.mat_a.device).roll(2, dims=0)
    if not torch.equal(state.mat_a, exchange.expand_as(state.mat_a)) or state.vec_b.count_nonzero():
        return None
    rho = state.coeff_c.sum(1)
    # Bound retained operator memory, and never detach a trainable frequency.
    if freq.requires_grad or size > 256:
        operators = _displacements(size, freq.double()).to(rho.dtype)
    else:
        operators = _fixed_displacements(size, tuple(freq.tolist()), rho.dtype, rho.device)
    stabilizers = torch.einsum('bij,kji->bk', rho, operators)
    mu, var = photon_number_mean_var_fock(rho, 1, size, [0], den_mat=True)
    return stabilizers, mu, var
