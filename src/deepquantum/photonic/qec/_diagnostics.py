"""GKP frequency inputs and direct diagnostics for Gaussian sums and lifted Fock densities."""

import math
from functools import lru_cache

import torch

import deepquantum.photonic as dqp

from ..bargmann import BargmannPolyExp, _check_work
from ..moments import check_moment_weight, photon_number_mean_var_cv
from ..state import BargmannState, BosonicState
from ._kernel import _can_specialize, _gaussian_contract_terms, _weighted_exp, scaled_contract
from ._state import QECBargmannState, _native_readout, as_qec

_BOSONIC_BLOCK_BYTES = 64 << 20


def _xxpp_frequencies(values, device: torch.device) -> torch.Tensor:
    """Build real frequencies without converting trainable scalar tensors to Python numbers."""
    if isinstance(values, (tuple, list)) and any(isinstance(x, (torch.Tensor, tuple, list)) for x in values):
        return torch.stack([_xxpp_frequencies(x, device) for x in values])
    if torch.as_tensor(values).is_complex():
        raise ValueError('Expected real xxpp frequencies')
    return torch.as_tensor(values, dtype=torch.double, device=device)


def _pair_coefficients(
    shape: tuple[int, int], linear: torch.Tensor, scale: torch.Tensor, matrix: torch.Tensor | None = None
) -> torch.Tensor:
    r"""Normalized Taylor coefficients of a two-variable exponential, with leading batch axes.

    For F = scale exp((u z² + v w²)/2 + a zw + x z + y w), use
    ∂z∂w F = [a(1 + z∂z + w∂w) + xy + uy z + vx w + (uv - a²)zw] F.
    At u = v = 0 this advances the associated Laguerre recurrence along each
    diagonal. Keeping u and v for a contracted kernel preserves gate derivatives
    even at zero squeezing. A displacement has u = v = 0 and a = 1 by construction.
    """
    m, n = shape
    _check_work(shape, scale.numel(), linear.element_size())
    indices = torch.arange(max(m, n), dtype=linear.real.dtype, device=linear.device)
    root = indices.sqrt()
    first = scale[..., None].expand_as(linear)
    if matrix is None:
        edges = torch.cat((first[..., None], linear[..., None] / root[1:]), -1).cumprod(-1)
        a, det = 1, -1
    else:
        diagonal = matrix.diagonal(dim1=-2, dim2=-1)
        terms = [first]
        for i in range(1, len(root)):
            edge = linear * terms[-1]
            if i > 1:
                edge = edge + diagonal * root[i - 1] * terms[-2]
            terms.append(edge / root[i])
        edges = torch.stack(terms, -1)
        a = matrix[..., 0, 1:2]
        u, v = diagonal.split(1, -1)
        det = u * v - a.square()
    if n == 1:
        return edges[..., 0, :m, None]
    x, y = linear.split(1, -1)
    xy = x * y
    if matrix is not None:
        uy, vx = u * y, v * x
    rows = [edges[..., 1, :n]]
    # Each row depends on the two previous rows. Advance all columns together.
    for i in range(1, m):
        prev = rows[-1][..., :-1]
        row = ((indices[1:n] + i - 1) * a + xy) * prev
        if matrix is not None:
            row = row + vx * root[: n - 1] * torch.nn.functional.pad(prev[..., :-1], (1, 0))
        if i > 1:
            older = rows[-2][..., :-1]
            row = row + det * root[i - 1] * root[: n - 1] * torch.nn.functional.pad(older[..., :-1], (1, 0))
            if matrix is not None:
                row = row + uy * root[i - 1] * older
        rows.append(torch.cat((edges[..., 0, i : i + 1], row / (root[i] * root[1:n])), -1))
    return torch.stack(rows, -2)


def _scaled_pair(
    shape: tuple[int, int],
    linear: torch.Tensor,
    exponent: torch.Tensor,
    matrix: torch.Tensor | None = None,
    prefactor: torch.Tensor | float = 1.0,
) -> torch.Tensor:
    """Keep the Gaussian seed representable even for high-order Fock harmonics."""
    m, n = shape
    degree = m + n - 2
    if degree > 512:
        # Evaluate exp(d*s) F(exp(-s) z, exp(-s) w), d = maximum total degree.
        # The coefficient correction exp((i+j-d)*s) is at most one. The scale
        # cancels identically, so it needs no gradient. Leave headroom in float64.
        shift = (-exponent.real.detach() - 512).clamp_min(0)
        rate = shift / degree
        ratio = (-rate).exp()
        exponent = exponent + shift
        if matrix is None:
            matrix = linear.new_tensor([[0, 1], [1, 0]])
        matrix = matrix * ratio.square()[..., None, None]
        linear = linear * ratio[..., None]
    half = (exponent / 2).exp()
    block = _pair_coefficients(shape, linear, prefactor * half * half, matrix)
    if degree > 512:
        index = torch.arange(max(m, n), device=linear.device)
        decay = (-rate[..., None] * index).exp()
        block = block * decay[..., :m].flip(-1)[..., None] * decay[..., :n].flip(-1)[..., None, :]
    return block


def _split_probes(shape: tuple[int, int], count: int, batch: int = 1) -> bool:
    """Keep a single probe available when combining directions would exceed the work limit."""
    if count > 1:
        try:
            _check_work(shape, batch * count, torch.cdouble.itemsize)
        except MemoryError:
            return True
    return False


def _pair_traces(
    dm: BargmannState, shifts: torch.Tensor, log_scale: torch.Tensor, pairs: list[tuple[int, int]]
) -> torch.Tensor:
    """Read several probes of a two-auxiliary kernel in one recurrence."""
    count = len(shifts)
    shape = dm.polyexp.aux_shape
    if _split_probes(shape, count, dm.mat_a.shape[0] * dm.mat_a.shape[1]):
        return torch.cat([_pair_traces(dm, x[None], s[None], pairs) for x, s in zip(shifts, log_scale, strict=True)])
    a = dm.mat_a.expand(count, *dm.mat_a.shape).flatten(0, 2).cdouble()
    b = (dm.vec_b + shifts[:, None, None]).flatten(0, 2)
    exponents = log_scale[:, None, None].expand(count, *dm.vec_b.shape[:2]).flatten()
    # Seed the recurrence with the Gaussian factor in double precision.
    # Multiplying it into c first can erase a high harmonic in complex64.
    a, b, factor, exponent, _ = _gaussian_contract_terms(a, b, pairs, exponents)
    block = _scaled_pair(shape, b, exponent, a, factor).reshape(count, *dm.coeff_c.shape)
    return (block * dm.coeff_c).sum((-3, -2, -1)).to(dm.coeff_c.dtype)


def precision_state(state: BargmannState) -> QECBargmannState:
    """Widen the kernel before an outer product, without converting the source module in place."""
    state = as_qec(state)
    if state.mat_a.dtype == torch.cdouble:
        return state
    return state._reindexed(state.polyexp.to(dtype=torch.cdouble))


def displaced_trace(state: BargmannState, k: torch.Tensor, *, normalize: bool = False) -> torch.Tensor:
    r"""Compute Tr[rho D(alpha)] by shifting the linear term of the trace integral.

    With alpha = (-p + i q) / sqrt(2), the antinormal form of D is
    exp(|alpha|²/2) exp(-alpha* a) exp(alpha a†). Combine the scalar
    exponent with the integral before exponentiating. No gate kernel or
    separately vanishing displacement coefficient is needed.
    """
    dtype, real_dtype = state.mat_a.dtype, state.mat_a.real.dtype
    state = precision_state(state)
    dm = state.to_dm()
    naux = dm.polyexp.naux
    probes = k.reshape(-1, 2 * dm.nmode).double()
    # Enforce chi(-k) = conj(chi(k)) before reducing field gradients. Roundoff
    # in a vanishing linear term can mimic a singular slope at complete loss.
    symmetrize = torch.is_grad_enabled() and (dm.vec_b.requires_grad or dm.mat_a.requires_grad)
    if symmetrize:
        probes = torch.cat((probes, -probes))
    if normalize:
        # The zero-frequency trace must use the same precision as the numerator.
        probes = torch.nn.functional.pad(probes, (0, 0, 0, 1))
    q, p = probes.chunk(2, -1)
    alpha = torch.complex(-p, q) / math.sqrt(2)
    delta = torch.cat((alpha, -alpha.conj()), -1)
    if naux:
        delta = torch.nn.functional.pad(delta, (0, naux))
    pairs = [(i, i + dm.nmode) for i in range(dm.nmode)]
    log_scale = probes.square().sum(-1) / 4
    if naux == 2:
        values = _pair_traces(dm, delta, log_scale, pairs)
    else:
        ket_coeff = state.coeff_c if not state.den_mat and not naux else None
        traces = []
        for shift, exponent in zip(delta, log_scale, strict=True):
            kernel = BargmannPolyExp._from_tensors(dm.mat_a, dm.vec_b + shift, dm.coeff_c)
            integral = scaled_contract(kernel, pairs, exponent, ket_coeff)
            traces.append(_native_readout(integral.evaluate) if naux else integral.coeff_c.sum(1))
        values = torch.stack(traces)
    if normalize:
        mass = dm._real_norm(values[-1], input_dtype=real_dtype)
        check_moment_weight(mass, normalize=True)
        values = values[:-1] / mass
    if symmetrize:
        forward, reverse = values.chunk(2)
        values = (forward + reverse.conj()) / 2
    values = values[0] if k.ndim == 1 else values.mT
    # Products accumulate in complex128, including many independent copies.
    return values if normalize else values.to(dtype)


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


def _displacements(size: int, vectors: torch.Tensor) -> torch.Tensor:
    """Build Fock blocks of D((-p + i q) / sqrt(2)) for arbitrary canonical directions."""
    q, p = vectors.double().unbind(-1)
    alpha = torch.complex(-p, q) / math.sqrt(2)
    linear = torch.stack((alpha, -alpha.conj()), -1)
    return _scaled_pair((size, size), linear, -(q.square() + p.square()) / 4)


@lru_cache(maxsize=8)
def _fixed_displacements(
    size: int, vectors: tuple[tuple[float, float], ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Cache only constant operators, safe to reuse in subsequent differentiable readouts."""
    with torch.inference_mode(False):
        k = torch.tensor(vectors, dtype=torch.double, device='cpu')
        return _displacements(size, k).to(dtype=dtype, device=device)


def _fock_trace(coeff: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    """Contract a batch of kets or densities with one or more displacement operators."""
    size = coeff.shape[-1]
    # Bound each cached block by the original two 256-level stabilizer matrices.
    # A long shared register should not keep a full set of operators on the GPU.
    if size <= 256:
        block = 2 * 256**2 // size**2
        if len(vectors) > block:
            return torch.cat([_fock_trace(coeff, chunk) for chunk in vectors.split(block)], -1)
    if _split_probes((size, size), len(vectors)):
        return torch.cat([_fock_trace(coeff, v[None]) for v in vectors], -1)
    # Do not cache tensors constructed inside torch.func or call tolist on their wrappers.
    if size > 256 or torch._C._are_functorch_transforms_active() or not _can_specialize(vectors):
        operators = _displacements(size, vectors).to(coeff.dtype)
    else:
        key = tuple(map(tuple, vectors.tolist()))
        operators = _fixed_displacements(size, key, coeff.dtype, coeff.device)
    if coeff.ndim == 2:
        return torch.einsum('bi,kij,bj->bk', coeff.conj(), operators, coeff)
    return torch.einsum('bij,kji->bk', coeff, operators)


def _fock_population(coeff: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unnormalized occupations and the squared norm or real density trace."""
    if coeff.ndim == 2:
        # The second derivative of abs(z)**2 through the complex modulus is lost at zero.
        prob = coeff.real.square() + coeff.imag.square()
        return prob, prob.sum(-1)
    diagonal = coeff.diagonal(dim1=-2, dim2=-1)
    return diagonal.real, QECBargmannState._real_norm(diagonal.sum(-1))


def _fock_number(coeff: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Center on the mean before summation to retain narrow high-occupation variances."""
    prob, mass = _fock_population(coeff)
    check_moment_weight(mass, normalize=True)
    prob = prob / mass[:, None]
    n = torch.arange(prob.shape[-1], dtype=prob.dtype, device=prob.device)
    mean = (prob * n).sum(-1, keepdim=True)
    return mean, (prob * (n - mean).square()).sum(-1, keepdim=True)


def _gaussian_number(state: QECBargmannState, input_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Read centered one-mode number moments of a Gaussian sum without raw fourth moments."""
    dm = state.to_dm()
    # The inverse of exchange - A gives the covariance of the trace integral.
    # The off-diagonal entry includes one vacuum contraction in antinormal order.
    a, b = dm.mat_a, dm.vec_b
    cross = 1 - a[..., 0, 1]
    det = cross.square() - a[..., 0, 0] * a[..., 1, 1]
    u, v, w = a[..., 1, 1] / det, cross / det, a[..., 0, 0] / det
    x, y = b.unbind(-1)
    left, right = u * x + v * y, v * x + w * y
    exponent = (left * x + right * y) / 2
    coeff = None if state.den_mat else state.coeff_c
    weight = _weighted_exp(dm.coeff_c, exponent, det.sqrt().reciprocal(), coeff)
    mass = dm._real_norm(weight.sum(-1, keepdim=True), input_dtype=input_dtype)
    check_moment_weight(mass, normalize=True)
    weight = weight / mass
    # Wick's rule within a component, then center the component means across the sum.
    local = (v - 1) + left * right
    spread = (v - 1) * v + u * w + left * right * (2 * v - 1) + u * right.square() + w * left.square()
    mean = (weight * local).sum(-1, keepdim=True).real
    variance = (weight * (spread + (local - mean).square())).sum(-1, keepdim=True).real
    return mean, variance


def evolved_number(state: QECBargmannState) -> tuple[torch.Tensor, torch.Tensor]:
    """Read a single evolved mode in double precision before subtracting large raw moments."""
    dtype = state.mat_a.real.dtype
    work = precision_state(state)
    if not work.polyexp.naux:
        mean, var = _gaussian_number(work, dtype)
    else:
        mean, var = _native_readout(work._photon_number_groups, [[0]])
    # Correct only cancellation noise near a number state. Keep the derivative
    # at the boundary, for example the loss slope at unit transmission.
    tolerance = 64 * torch.finfo(var.dtype).eps * (1 + mean.square())
    correction = torch.where((var < 0) & (var >= -tolerance), -var, 0)
    return mean.to(dtype), (var + correction.detach()).to(dtype)


def fock_characteristic(state: BargmannState, k: torch.Tensor) -> torch.Tensor | None:
    """Read a normalized displacement without forming the outer product of a Fock ket."""
    coeff = as_qec(state)._fock_input()
    if coeff is None:
        return None
    # Roundoff in each normalized overlap compounds across a long register.
    # Accumulate both the numerator and the mass at the product precision.
    input_dtype = coeff.real.dtype
    if k.ndim == 2:
        coeff = coeff.cdouble()
    if coeff.ndim == 3:
        # A CUDA complex64 outer product can have a small imaginary trace.
        # Validate it at the input precision, then divide by the same trace
        # as the zero-frequency operator so its phase cannot accumulate.
        mass = coeff.diagonal(dim1=-2, dim2=-1).sum(-1)
        QECBargmannState._real_norm(mass, input_dtype=input_dtype)
    else:
        _, mass = _fock_population(coeff)
    check_moment_weight(mass.real, normalize=True)
    if k.ndim == 2:
        return (_fock_trace(coeff, k) / mass[:, None]).prod(-1, dtype=torch.cdouble)
    return _fock_trace(coeff, k[None]).squeeze(-1) / mass


def fock_moments(state: BargmannState, freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Read a normalized Fock ket or density. Return None for any other kernel."""
    coeff = as_qec(state)._fock_input()
    if coeff is None:
        return None
    stabilizers = _fock_trace(coeff, freq.diag())
    return stabilizers, *_fock_number(coeff)
