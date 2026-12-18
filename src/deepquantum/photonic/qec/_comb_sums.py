"""Position-space sums for the two even, real combs entering a GKP Bell source."""

import math

import torch

import deepquantum.photonic as dqp


def _prefix(values: torch.Tensor, radius: torch.Tensor | None) -> torch.Tensor:
    """Sum over |s| <= 2r - |d| with s and d of the same parity.

    The final axis contains nonnegative s with ± degeneracy already included.
    Group consecutive even and odd terms and accumulate them independently.
    """
    n = values.shape[-1]
    sums = torch.nn.functional.pad(values, (0, 1)).unflatten(-1, (-1, 2)).cumsum(-2).flatten(-2)
    if radius is None:
        # Equal supports have 2r = n - 1 on both arms. Drop the padding and read in reverse.
        return sums[..., :n].flip(-1)
    stop = 2 * radius[:, None] - torch.arange(n, device=values.device)
    return sums.gather(-1, stop.clamp_min(0).expand_as(values)) * (stop >= 0)


def _packet_factors(
    width: torch.Tensor, radius: torch.Tensor | None, pitch: float, size: int
) -> tuple[torch.Tensor, ...]:
    """Factor the normalized packet weights by midpoint and separation.

    For indices i,j let s=i+j and d=i-j. They have the same parity and
    |s|+|d| <= 2r. The physical envelope times the overlap is
    exp(-pitch² (t s² + d²/t)/4). No exponentially small vacuum amplitudes
    or inverse Gaussian exponentials enter this representation.
    """
    t = width[:, None]
    i = torch.arange(size, dtype=t.dtype, device=t.device)
    multiplicity = 1 + (i != 0).to(t.dtype)
    half = i * (pitch / 2)
    a = half.square()
    ws = multiplicity * (-t * a).exp()
    wd = multiplicity * (-a / t).exp()
    scale = (_prefix(ws, radius) * wd).sum(-1, keepdim=True).rsqrt()
    return (1 - t.square()).sqrt() * half, ws * scale, wd * scale


def _input_moments(
    width: torch.Tensor, radius: torch.Tensor | None, center: torch.Tensor, ws: torch.Tensor, wd: torch.Tensor
) -> torch.Tensor:
    """Sum mass and Weyl-ordered q², p², q⁴, p⁴, q²p² in linear time and space."""
    t = width[:, None]
    q = center.square()
    p = -q / t.square()
    vq, vp = t / 2, 0.5 / t
    q2, p2 = q + vq, p + vp
    q4 = q2.square() + 2 * vq * (2 * q + vq)
    p4 = p2.square() + 2 * vp * (2 * p + vp)
    z, x2, x4 = _prefix(torch.stack((ws, ws * q2, ws * q4)), radius).unbind()
    return torch.stack((z * wd, x2 * wd, z * wd * p2, x4 * wd, z * wd * p4, x2 * wd * p2)).sum(-1)


def _input_characteristic(
    width: torch.Tensor,
    radius: torch.Tensor | None,
    center: torch.Tensor,
    ws: torch.Tensor,
    kq: torch.Tensor,
    kp: torch.Tensor,
) -> torch.Tensor:
    """Evaluate both characteristic functions with translated overlaps."""
    t = width[:, None]
    kq, kp = kq[..., None], kp[..., None] / 2
    phase_sum = _prefix(ws * (kq * center).cos(), radius)
    # Restore the displacement inside the negative square before evaluating
    # the exponential. Both signs of d are represented, including d=0.
    shifted = ws * ((-(center - kp).square() / t).exp() + (-(center + kp).square() / t).exp()) / 2
    return (phase_sum * shifted).sum(-1) * (-width * kq.squeeze(-1).square() / 4).exp()


def _bell_statistics(
    moments: torch.Tensor, controlled: bool, joint: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return photon-number covariance and mean after the Bell gate, in mode order."""
    x, p, x4, p4, xp = moments[1:] / moments[:1]
    vx = x4 - x.square()
    vp = p4 - p.square()
    cross = xp - x * p
    energy = vx + vp + 2 * cross
    if joint is not None:
        # A joint support mask preserves input parity but introduces
        # correlations between squared quadratures. The last local observable
        # in the Gram table is i times the Weyl symbol of qp.
        mixed = joint[1:3, 1:3] - moments[1:3, 0, None] * moments[None, 1:3, 1]
        qpqp = -joint[6, 6]
    if controlled:
        # SUM after a Fourier transform of input 0:
        # q' = (-p0, q1-p0), p' = (q0-p1, p1).
        mean = (x + p + torch.stack((p[1], p[0])) - 1) / 2
        var = (energy + vp.flip(0) + 4 * x * p.flip(0) - 1) / 4
        corr = (vp + cross).sum() / 4
        if joint is not None:
            var = var + (mixed[1, 1] + 3 * torch.stack((mixed[0, 1], mixed[1, 0]))) / 2
            corr = corr + (mixed.sum() + mixed[1, 1] + 4 * qpqp) / 4
    else:
        mean = ((x + p).sum() / 4 - 0.5).expand(2)
        direct = energy.sum() / 16
        exchange = (x.prod() + p.prod()) / 4
        if joint is not None:
            direct = direct + mixed.sum() / 8
            exchange = exchange + (mixed.trace() + 2 * qpqp) / 4
        var = (direct + exchange - 0.25).expand(2)
        corr = direct - exchange
    cov = torch.stack((var[0], corr, corr, var[1])).reshape(1, 2, 2)
    return cov, mean[None]


def _bell_transform(ref: torch.Tensor, controlled: bool) -> torch.Tensor:
    """Symplectic map from input position combs to the two output modes."""
    if controlled:
        matrix = [[0, 0, -1, 0], [0, 1, -1, 0], [1, 0, 0, -1], [0, 0, 0, 1]]
        return torch.tensor(matrix, dtype=ref.dtype, device=ref.device)
    matrix = [[1, -1, 0, 0], [1, 1, 0, 0], [0, 0, 1, -1], [0, 0, 1, 1]]
    return torch.tensor(matrix, dtype=ref.dtype, device=ref.device) / math.sqrt(2)


def _bell_quadratures(moments: torch.Tensor, controlled: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Transport the parity-even input covariance in the active optical units."""
    s = _bell_transform(moments, controlled)
    inputs = (moments[1:3] / moments[0]).flatten()
    cov = (s * inputs) @ s.T * (dqp.hbar / (2 * dqp.kappa**2))
    # Parity fixes the mean to zero. Keep a zero derivative with respect to both source widths.
    return cov[None], (inputs * 0).reshape(1, 4, 1)
