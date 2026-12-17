"""Finite-energy square GKP combs in the Bargmann representation."""

import math
import warnings

import torch

from ..bargmann import BargmannPolyExp
from ..state import BargmannState

_LABELS = {'0': (1, 0), '1': (0, 1), '+': (1, 1), '-': (1, -1), '+i': (1, 1j), '-i': (1, -1j)}


def _scalar(value, device: torch.device | None = None) -> torch.Tensor:
    """Keep the computation graph of scalar source parameters."""
    if torch.as_tensor(value).is_complex():
        raise ValueError('Expected a real scalar parameter')
    x = torch.as_tensor(value, dtype=torch.float64, device=device)
    if x.ndim or not torch.isfinite(x):
        raise ValueError('Expected a finite scalar parameter')
    return x


def logical_ket(label: str | tuple, device: torch.device | None = None) -> torch.Tensor | None:
    """Use the phase convention of GKPState, returning None for a qunaught."""
    if isinstance(label, tuple) and len(label) == 2:
        theta = _scalar(label[0], device)
        phi = _scalar(label[1], theta.device)
        return torch.stack([(theta / 2).cos(), (-1j * phi).exp() * (theta / 2).sin()])
    if label == 'qunaught':
        return None
    if not isinstance(label, str) or label not in _LABELS:
        raise ValueError("Expected '0', '1', '+', '-', '+i', '-i', 'qunaught' or (theta, phi)")
    ket = torch.tensor(_LABELS[label], dtype=torch.complex128, device=device)
    return ket / torch.linalg.vector_norm(ket)


def damping(squeezing_db, epsilon, device: torch.device | None = None) -> torch.Tensor:
    """Resolve consistent dB and damping inputs without overriding either silently."""
    if epsilon is not None:
        epsilon = _scalar(epsilon, device)
        if epsilon <= 0:
            raise ValueError('epsilon must be positive')
    if squeezing_db is not None:
        db = _scalar(squeezing_db, device)
        t = 10 ** (-db / 10)
        if not 0 < t < 1:
            raise ValueError('squeezing_db must give a peak variance strictly between 0 and 1/2')
        if epsilon is not None and not torch.isclose(epsilon.tanh(), t, rtol=1e-6, atol=0):
            raise ValueError('Inconsistent squeezing_db and epsilon')
        if epsilon is None:
            epsilon = t.atanh()
    return epsilon


def _orthonormalize(ket: torch.Tensor, x: torch.Tensor, parity: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Apply the symmetric inverse square root of the two unnormalized combs' Gram matrix."""
    envelope = (-t * x.square() / 2).exp()
    peaks = torch.nn.functional.one_hot(parity, 2) * envelope[:, None]
    overlap = (-(1 - t.square()) * (x[:, None] - x).square() / (4 * t)).exp()
    gram = peaks.T @ overlap @ peaks
    # Closed form for a positive 2x2 matrix, including degenerate eigenvalues.
    root_det = torch.linalg.det(gram).sqrt()
    if not torch.isfinite(root_det) or root_det <= torch.finfo(t.dtype).eps * gram.trace():
        raise ValueError('GKP codewords are linearly dependent at this cutoff')
    shifted = gram + root_det * torch.eye(2, dtype=t.dtype, device=t.device)
    return (gram.trace() + 2 * root_det).sqrt() * torch.linalg.solve(shifted.to(ket.dtype), ket)


def damped_comb(
    ket: torch.Tensor | None,
    epsilon: torch.Tensor,
    amp_cutoff: float,
    cutoff: int | None,
    orthonormalize: bool,
) -> tuple[BargmannState, bool]:
    r"""Build a pure damped comb without a Fock expansion.

    Each position eigenket at x contributes a Bargmann kernel proportional to
    :math:`\exp[-x^2/2 + \sqrt{2}e^{-\epsilon}xz-e^{-2\epsilon}z^2/2]`.
    The corresponding position peak has amplitude envelope exp(-t x²/2)
    and probability variance t/2, where t = tanh(epsilon).
    """
    if not 0 < amp_cutoff < 1:
        raise ValueError('amp_cutoff must be strictly between zero and one')
    t = epsilon.tanh()
    pitch = math.sqrt(2 * math.pi if ket is None else math.pi)
    radius2 = -2 * math.log(amp_cutoff) / t.detach().item()
    # The native kernel forms outer products and exponentiates the Gaussian
    # integral separately. Do not let either intermediate overflow/underflow.
    safe = math.log(torch.finfo(t.dtype).max) - 8
    n = math.floor(math.sqrt(min(radius2, safe)) / pitch)
    limited = (n + 1) ** 2 * pitch**2 <= radius2
    if limited:
        warnings.warn(
            'Comb truncated by the double precision range of the Bargmann kernel', RuntimeWarning, stacklevel=3
        )
    if n == 0 and ket is not None and (ket.requires_grad or ket[1] != 0):
        raise ValueError('amp_cutoff removes the entire odd logical component')
    indices = torch.arange(-n, n + 1, device=t.device)
    x = indices.to(t.dtype) * pitch
    weights = (-x.square() / 2).exp().to(torch.complex128)
    if ket is not None:
        parity = indices.remainder(2)
        if orthonormalize:
            ket = _orthonormalize(ket, x, parity, t)
        weights = weights * ket[parity]
        # Preserve coefficients that vanish only at a particular trainable angle.
        if not ket.requires_grad:
            keep = ket[parity] != 0
            x, weights = x[keep], weights[keep]
    decay = (-epsilon).exp()
    a = -decay.square().to(weights.dtype).expand(1, len(x), 1, 1)
    b = (math.sqrt(2) * decay * x).to(weights.dtype).reshape(1, -1, 1)
    state = BargmannState(BargmannPolyExp(a, b, weights[None]), cutoff=cutoff)
    return state._normalize(state.norm()), limited
