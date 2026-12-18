"""GKP frequency inputs and direct diagnostics for Gaussian sums and lifted Fock densities."""

import math
from functools import lru_cache

import torch

import deepquantum.photonic as dqp

from ..bargmann import BargmannPolyExp
from ..gradient import _can_specialize
from ..qmath import photon_number_mean_var_cv, photon_number_mean_var_fock
from ..state import BargmannState, BosonicState

_BOSONIC_BLOCK_BYTES = 64 << 20


def _xxpp_frequencies(values, device: torch.device) -> torch.Tensor:
    """Build real frequencies without converting trainable scalar tensors to Python numbers."""
    if isinstance(values, (tuple, list)) and any(isinstance(x, (torch.Tensor, tuple, list)) for x in values):
        return torch.stack([_xxpp_frequencies(x, device) for x in values])
    if torch.as_tensor(values).is_complex():
        raise ValueError('Expected real xxpp frequencies')
    return torch.as_tensor(values, dtype=torch.double, device=device)


def displaced_trace(dm: BargmannState, k: torch.Tensor) -> torch.Tensor:
    r"""Compute Tr[rho D(alpha)] by shifting the linear term of the trace integral.

    With alpha = (-p + i q) / sqrt(2), the antinormal form of D is
    exp(|alpha|²/2) exp(-alpha* a) exp(alpha a†). Combine the scalar
    exponent with the integral before exponentiating. No gate kernel or
    separately vanishing displacement coefficient is needed.
    """
    q, p = k.chunk(2)
    alpha = torch.complex(-p, q) / math.sqrt(2)
    delta = torch.cat((alpha, -alpha.conj()))
    if dm.polyexp.naux:
        delta = torch.nn.functional.pad(delta, (0, dm.polyexp.naux))
    pairs = [(i, i + dm.nmode) for i in range(dm.nmode)]
    log_scale = k.square().sum() / 4

    def trace(shift):
        kernel = BargmannPolyExp._from_tensors(dm.mat_a, dm.vec_b + shift, dm.coeff_c)
        return kernel.contract(pairs, log_scale=log_scale).evaluate()

    value = trace(delta)
    if torch.is_grad_enabled() and (dm.vec_b.requires_grad or dm.mat_a.requires_grad):
        # Enforce chi(-k) = conj(chi(k)) before reducing the field gradient,
        # also for signed-angle controls which carry no power metadata.
        # Roundoff in a vanishing linear term can mimic a singular power slope.
        value = (value + trace(-delta).conj()) / 2
    return value


def bosonic_characteristic(weight: torch.Tensor, phase: torch.Tensor, variance: torch.Tensor) -> torch.Tensor:
    """Evaluate a Gaussian sum, splitting large complex-mean factors around the weights."""
    half = (0.5j * phase - variance / 4).exp()
    value = (weight * half * half).sum(1)
    if phase.requires_grad and torch.is_grad_enabled():
        # As for displaced_trace, cancel spurious odd terms before backward.
        reverse = (-0.5j * phase - variance / 4).exp()
        value = (value + (weight * reverse * reverse).sum(1).conj()) / 2
    return value


def bosonic_moments(state: BosonicState, freq: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate a normalized Gaussian sum. Omit frequencies to skip the two stabilizers."""
    cov, mean, weight = state.cov, state.mean, state.weight
    if cov.is_complex():
        raise ValueError('Bosonic diagnostics require real covariance matrices')
    batch = max(mean.shape[0], weight.shape[0])
    nterms = max(cov.shape[1], mean.shape[1], weight.shape[1])
    # Budget about 12 complex temporaries per term. As with position grids,
    # at least one probe is processed and the estimate excludes autograd.
    element_size = 2 * max(4, cov.element_size(), mean.real.element_size(), weight.real.element_size())
    block = max(1, _BOSONIC_BLOCK_BYTES // (12 * element_size * nterms))
    if block >= batch:
        stabilizers, mu, var = _bosonic_block(cov, mean, weight, freq)
    else:
        arrays = [t.expand(batch, *t.shape[1:]).split(block) for t in (cov, mean, weight)]
        parts = [_bosonic_block(*tensors, freq) for tensors in zip(*arrays, strict=True)]
        stabilizers, mu, var = (torch.cat(values) for values in zip(*parts, strict=True))
    # Check both observables in a single host read, including all blocks.
    if not (torch.stack((mu, var)).imag.abs() <= 1e-6).all():
        raise ValueError('Bosonic photon moments must be real')
    return stabilizers, mu.real, var.real


def _bosonic_block(
    cov: torch.Tensor, mean: torch.Tensor, weight: torch.Tensor, freq: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute stabilizers and centered photon moments for a block of probes."""
    dtype = torch.promote_types(torch.promote_types(cov.dtype, mean.dtype), weight.dtype)
    dtype = torch.promote_types(dtype, torch.cfloat)
    mean, weight = mean.to(dtype), weight.to(dtype)
    cov = cov.to(mean.real.dtype)
    scale = 2 * dqp.kappa**2 / dqp.hbar
    v = cov * scale
    x = mean.squeeze(-1) * math.sqrt(scale)
    if freq is None:
        stabilizers = weight[:, :0]
    else:
        variance = freq.square() * v.diagonal(dim1=-2, dim2=-1)
        stabilizers = bosonic_characteristic(weight[..., None], freq * x, variance)
    if cov.shape[1] == 1:
        # Shared V: evaluate tr(V²)/2 - 1/4 + xᵀVx without repeating the matrix.
        # The complex interference means use a transpose, not a conjugate transpose.
        a, b, c, d = v.flatten(-2).unbind(-1)
        q, p = x.unbind(-1)
        q2, p2 = q.square(), p.square()
        number = (a + d - 1 + q2 + p2) / 2
        intrinsic = (a.square() + d.square()) / 2 + b * c - 0.25 + a * q2 + d * p2 + (b + c) * q * p
    else:
        shape = cov.shape[:2]
        number, intrinsic = photon_number_mean_var_cv(cov, mean.expand(*shape, 2, 1))
        number, intrinsic = number.reshape(shape), intrinsic.reshape(shape)
    mu = (weight * number).sum(-1, keepdim=True)
    # Center each term first to avoid cancellation for bright coherent states.
    var = (weight * (intrinsic + (number - mu).square())).sum(-1, keepdim=True)
    # Preserve the unnormalized moment convention and its weight derivatives.
    var = var + mu * ((1 - weight.sum(-1, keepdim=True)) * mu)
    return stabilizers, mu, var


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
        or getattr(state, '_loss_fields', None)
        or not state.polyexp._is_fock_lift((size, size))
    ):
        return None
    rho = state.coeff_c.sum(1)
    # Do not cache tensors constructed inside torch.func or call tolist on their wrappers.
    if size > 256 or torch._C._are_functorch_transforms_active() or not _can_specialize(freq):
        operators = _displacements(size, freq.double()).to(rho.dtype)
    else:
        operators = _fixed_displacements(size, tuple(freq.tolist()), rho.dtype, rho.device)
    stabilizers = torch.einsum('bij,kji->bk', rho, operators)
    mu, var = photon_number_mean_var_fock(rho, 1, size, [0], den_mat=True)
    return stabilizers, mu, var
