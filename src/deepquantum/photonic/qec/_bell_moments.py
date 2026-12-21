"""Direct overlaps and number moments for two-mode GKP Bell kets with one shared quadratic form."""

import math

import torch

from ..state import BargmannState
from ._comb_sums import _bell_quadratures, _bell_statistics, _bell_transform
from ._grid import _translated_gram


def _gaussian_parameters(state: BargmannState):
    """Factor the common quadratic form once for all Gaussian components."""
    a = state.mat_a[0, 0]
    b, c = state.vec_b[0], state.coeff_c[0]
    # The Hermitian matrix I - A A† is positive definite for a physical ket.
    # Use its 2x2 adjugate instead of factoring one matrix per component pair.
    s = torch.eye(2, dtype=a.dtype, device=a.device) - a @ a.mH
    x, y = s.diagonal().real.unbind()
    z = s[0, 1]
    # Keep the curvature at z=0 when the input squeezings vary independently.
    det = x * y - (z.real.square() + z.imag.square())
    if not ((x > 0) & (det > 0)):
        raise ValueError('The Bell kernel must be normalizable')
    u = torch.stack([y, -z, -z.conj(), x]).reshape(2, 2) / det
    m = u @ a
    v, w = b @ u.mT, b @ m.mH
    return b, c, det, u, m, v, w


def _input_widths(a: torch.Tensor, controlled: bool) -> torch.Tensor:
    """Undo the optical map on the common real width without inverting a dense kernel."""
    x, y = a.diagonal().real.unbind()
    z = a[0, 1].real
    if controlled:
        # For Fourier + SUM the (0,0) position and (1,1) momentum
        # widths are the reciprocals of the original position widths.
        den = (1 + x) * (1 - y) + z.square()
        return (torch.stack(((1 - x) * (1 - y), (1 + x) * (1 + y))) - z.square()) / den
    source = (x + y) / 2 + torch.stack((z, -z))
    return (1 + source) / (1 - source)


def _gram(widths: torch.Tensor, size: int, pitch: float, photons: bool) -> torch.Tensor:
    """Both local Gram matrices on a common centered index range."""
    t = widths[:, None, None]
    grid = torch.arange(size, device=t.device, dtype=t.dtype) - size // 2
    delta = grid[:, None] - grid
    if not photons:
        return ((t - 1 / t) * (pitch**2 / 4) * delta.square()).exp()
    scale = pitch * (1 - t.square()).sqrt()
    delta = delta * scale
    overlap = (-delta.square() / (4 * t)).exp()
    q = (grid[:, None] + grid) * (scale / 2)
    ip = delta / (2 * t)
    vq, vp = t / 2, 0.5 / t
    q2, p2 = q.square() + vq, vp - ip.square()
    q4 = q2.square() + 2 * vq * (2 * q.square() + vq)
    p4 = p2.square() + 2 * vp * (vp - 2 * ip.square())
    return torch.stack(
        (overlap, overlap * q2, overlap * p2, overlap * q4, overlap * p4, overlap * q2 * p2, overlap * q * ip), dim=1
    )


def _source_packets(state: BargmannState):
    """Recover the two input axes and the coefficients of their joint support."""
    method, shape = state._bell_source[:2]
    controlled = method == 'controlled'
    b, c, det, _, _, v, w = _gaussian_parameters(state)
    coeff = c * ((b * (w + v.conj())).sum(-1) / 2).exp()
    if state._bell_mask is None:
        coeff = coeff.view(shape)
    else:
        coeff = coeff.new_zeros(shape).masked_scatter(state._bell_mask, coeff)
    widths = _input_widths(state.mat_a[0, 0], controlled)
    pitch = math.sqrt((4 if controlled else 2) * math.pi)
    return controlled, coeff, det, widths, pitch


def bell_characteristic(state: BargmannState, k: torch.Tensor) -> torch.Tensor:
    """Use displaced input Gram matrices on the actual, possibly masked support."""
    controlled, coeff, _, widths, pitch = _source_packets(state)
    q, p = (k @ _bell_transform(k, controlled)).chunk(2)
    matrices = []
    for n, t, kq, kp in zip(coeff.shape, widths, q, p, strict=True):
        centers = (torch.arange(n, device=t.device) - n // 2) * (pitch * (1 - t.square()).sqrt())
        matrices.append(_translated_gram(t, centers, kq, kp))
    overlap = ((matrices[0].T @ coeff @ matrices[1]) * coeff.conj()).sum()
    left, right = (_gram(t[None], n, pitch, False)[0] for t, n in zip(widths, coeff.shape, strict=True))
    norm = ((left.to(coeff.dtype) @ coeff @ right.T.to(coeff.dtype)) * coeff.conj()).sum()
    return (overlap / norm).reshape(1)


def _source_integrals(state: BargmannState, photons: bool):
    """Contract a fresh, possibly corner-truncated Bell state through its input Gram matrices.

    The two displacement directions are orthogonal in the Gaussian overlap
    metric because the same unitary acts on every term. Remove each packet's
    diagonal Gaussian normalization and phase from the Bargmann coefficients.
    The remaining pair overlap is G_left[i,k] G_right[j,l]. For n peaks per
    arm this requires O(n³) work and O(n²) space, including a joint mask.
    """
    controlled, coeff, det, widths, pitch = _source_packets(state)
    shape = coeff.shape
    size = max(shape)
    grams = _gram(widths, size, pitch, photons)
    offsets = [(size - n) // 2 for n in shape]
    left, right = (g[..., i : size - i, i : size - i] for g, i in zip(grams.unbind(), offsets, strict=True))
    if not photons:
        return ((left.to(coeff.dtype) @ coeff @ right.T.to(coeff.dtype)) * coeff.conj()).sum().reshape(1) * det.rsqrt()

    # Each input is even. Only even local monomials contribute. Keep the
    # q0 p0 q1 p1 term, which need not vanish after joint truncation.
    pairs = (coeff.T @ left.to(coeff.dtype) @ coeff.conj()).real.flatten(1) @ right.flatten(1).T
    mass = pairs[0, 0]
    if not (torch.isfinite(mass) & (mass > 0)):
        raise ValueError('Normalized moments require a finite positive state weight')
    joint = pairs / mass
    moments = torch.stack((joint[:6, 0], joint[0, :6]), 1)
    return moments, controlled, joint


def bell_number_moments(state: BargmannState) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the centered two-mode photon covariance and mean for a fresh Bell state."""
    return _bell_statistics(*_source_integrals(state, photons=True))


def bell_quadrature_moments(state: BargmannState) -> tuple[torch.Tensor, torch.Tensor]:
    """Read the two output modes without materializing their density."""
    moments, controlled, _ = _source_integrals(state, photons=True)
    return _bell_quadratures(moments, controlled)


def _bell_integrals(state: BargmannState, photons: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sum pairwise Gaussian overlaps and optional unnormalized factorial moments.

    Both preparation routes apply a common Gaussian unitary to the entire
    comb, hence the same complex symmetric A for every term. Recompute from
    the current coefficients, including any truncation of the joint support.
    """
    b, c, det, u, m, v, w = _gaussian_parameters(state)
    p = (b * w).sum(-1) / 2

    total = c.new_zeros(1)
    first = c.real.new_zeros(1, 2)
    second = c.real.new_zeros(1, 2)
    if photons:
        normal = u.diagonal().real - 1
        anomalous = m.diagonal()
        constant = 2 * normal.square() + anomalous.real.square() + anomalous.imag.square()

    # Bound the pairwise workspace, retaining at least one row. The estimate
    # excludes any intermediates saved for backward.
    limit = 32 << 20 if c.is_cuda else 2 << 20
    budget = min(limit, state._max_memory or limit)
    block = max(1, budget // ((20 if photons else 6) * c.element_size() * len(c)))
    for start in range(0, len(c), block):
        rows = slice(start, start + block)
        # The cross term b_j† U b_i is Hermitian. Split the exponential so
        # each small vacuum coefficient cancels half of the exponent first.
        if block >= len(c):
            # Enforce Hermitian symmetry before exponentiation, including
            # exactly real diagonal entries at strong squeezing.
            cross = v @ b.mH
            cross = (cross + cross.mH) / 2
        else:
            cross = (v[rows] @ b.mH + b[rows] @ v.mH) / 2
        half = ((p[rows, None] + p.conj()[None, :] + cross) / 2).exp()
        weight = (c[rows, None] * half) * (c.conj()[None, :] * half)
        total = total + weight.sum()
        if not photons:
            continue

        # Wick contractions for a†a and (a†)^2 a^2. The two means of a
        # cross term are generally not conjugates, including for controlled.
        alpha = v[rows, None, :] + w.conj()[None, :, :]
        beta = w[rows, None, :] + v.conj()[None, :, :]
        product = alpha * beta
        factorial = (
            product.square()
            + anomalous * beta.square()
            + anomalous.conj() * alpha.square()
            + 4 * normal * product
            + constant
        )
        first = first + (weight[..., None] * (product + normal)).real.sum((0, 1))
        second = second + (weight[..., None] * factorial).real.sum((0, 1))
    scale = det.rsqrt()
    return total * scale, first * scale, second * scale


def _prefer_gram(state: BargmannState) -> bool:
    """A single dense CUDA block is faster for small readouts without a memory limit."""
    return state._has_bell_source() and (not state.mat_a.is_cuda or state._max_memory is not None)


def bell_norm(state: BargmannState) -> torch.Tensor:
    """Return the squared overlap of one freshly prepared Bell ket, shape (1,)."""
    if _prefer_gram(state):
        return _source_integrals(state, photons=False)
    return _bell_integrals(state, photons=False)[0]


def bell_photon_moments(state: BargmannState) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized mean and variance in mode order, each with shape (1, 2)."""
    if _prefer_gram(state):
        cov, mean = bell_number_moments(state)
        return mean, cov.diagonal(dim1=-2, dim2=-1)
    norm, first, second = _bell_integrals(state, photons=True)
    if not (torch.isfinite(norm) & (norm.real > 0)):
        raise ValueError('Normalized moments require a finite positive state weight')
    mean = first / norm.real
    return mean, second / norm.real + mean - mean.square()
