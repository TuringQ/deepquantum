"""Direct overlaps and number moments for two-mode GKP Bell kets with one shared quadratic form."""

import torch

from ..state import BargmannState


def _bell_integrals(state: BargmannState, photons: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sum pairwise Gaussian overlaps and optional unnormalized factorial moments.

    Both preparation routes apply a common Gaussian unitary to the entire
    comb, hence the same complex symmetric A for every term. Recompute from
    the current coefficients, including any truncation of the joint support.
    """
    a = state.mat_a[0, 0]
    b, c = state.vec_b[0], state.coeff_c[0]
    # The Hermitian matrix I - A A† is positive definite for a physical ket.
    # Use its 2x2 adjugate instead of factoring one matrix per component pair.
    s = torch.eye(2, dtype=a.dtype, device=a.device) - a @ a.mH
    x, y = s.diagonal().real.unbind()
    z = s[0, 1]
    det = x * y - z.abs().square()
    if not ((x > 0) & (det > 0)):
        raise ValueError('The Bell kernel must be normalizable')
    u = torch.stack([y, -z, -z.conj(), x]).reshape(2, 2) / det
    m = u @ a
    v, w = b @ u.mT, b @ m.mH
    p = (b * w).sum(-1) / 2

    total = c.new_zeros(1)
    first = c.real.new_zeros(1, 2)
    second = c.real.new_zeros(1, 2)
    if photons:
        normal = u.diagonal().real - 1
        anomalous = m.diagonal()
        constant = 2 * normal.square() + anomalous.abs().square()

    # Bound the pairwise workspace, retaining at least one row. The estimate
    # excludes any intermediates saved for backward.
    limit = 32 << 20 if c.is_cuda else 2 << 20
    budget = min(limit, state._max_memory or limit)
    block = max(1, budget // ((20 if photons else 6) * c.element_size() * len(c)))
    for start in range(0, len(c), block):
        rows = slice(start, start + block)
        # The cross term b_j† U b_i is Hermitian. Split the exponential so
        # each small vacuum coefficient cancels half of the exponent first.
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


def bell_norm(state: BargmannState) -> torch.Tensor:
    """Return the squared overlap of one freshly prepared Bell ket, shape (1,)."""
    return _bell_integrals(state, photons=False)[0]


def bell_photon_moments(state: BargmannState) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized mean and variance in mode order, each with shape (1, 2)."""
    norm, first, second = _bell_integrals(state, photons=True)
    if not (torch.isfinite(norm) & (norm.real > 0)):
        raise ValueError('Normalized moments require a finite positive state weight')
    mean = first / norm.real
    return mean, second / norm.real + mean - mean.square()
