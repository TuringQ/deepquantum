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


def orthonormalize_basis(ket: torch.Tensor, gram: torch.Tensor) -> torch.Tensor:
    """Apply a real symmetric 2x2 Gram inverse square root to one or more logical kets."""
    # Closed form avoids an eigendecomposition and works at coincident eigenvalues.
    root_det = (gram[0, 0] * gram[1, 1] - gram[0, 1] * gram[1, 0]).sqrt()
    trace = gram.trace()
    if not root_det > torch.finfo(gram.dtype).eps * trace:
        raise ValueError('GKP codewords are linearly dependent at this cutoff')
    adjugate = (trace + root_det) * torch.eye(2, dtype=gram.dtype, device=gram.device) - gram
    return (ket @ adjugate.to(ket.dtype)) / (root_det * (trace + 2 * root_det).sqrt())


def damped_comb(
    ket: torch.Tensor | None,
    epsilon: torch.Tensor,
    amp_cutoff: float,
    cutoff: int | None,
    orthonormalize: bool,
    *,
    warn: bool = True,
) -> tuple[BargmannState, bool]:
    r"""Build a pure damped comb without a Fock expansion.

    Each position eigenket at x contributes a Bargmann kernel proportional to
    :math:`\exp[-x^2/2 + \sqrt{2}e^{-\epsilon}xz-e^{-2\epsilon}z^2/2]`.
    The corresponding position peak has amplitude envelope exp(-t x²/2)
    and probability variance t/2, where t = tanh(epsilon). Logical kets
    of shape (batch, 2) share the same grid and Gram matrix.
    """
    if not 0 < amp_cutoff < 1:
        raise ValueError('amp_cutoff must be strictly between zero and one')
    t = epsilon.tanh()
    pitch = math.sqrt(2 * math.pi if ket is None else math.pi)
    width = t.detach().item()
    if width <= torch.finfo(t.dtype).eps:
        raise ValueError('Damping too small for a normalizable Bargmann comb at this precision')
    radius2 = -2 * math.log(amp_cutoff) / width
    # The native kernel forms outer products and exponentiates the Gaussian
    # integral separately. Do not let either intermediate overflow/underflow.
    safe = math.log(torch.finfo(t.dtype).max) - 8
    n = math.floor(math.sqrt(min(radius2, safe)) / pitch)
    limited = (n + 1) ** 2 * pitch**2 <= radius2
    if limited and warn:
        warnings.warn(
            'Comb truncated by the double precision range of the Bargmann kernel', RuntimeWarning, stacklevel=3
        )
    if n == 0 and ket is not None and (ket.requires_grad or (ket[..., 1] != 0).any()):
        raise ValueError('amp_cutoff removes the entire odd logical component')
    indices = torch.arange(-n, n + 1, device=t.device)
    x = indices.to(t.dtype) * pitch
    # Compute overlaps with the physical envelope while it is well scaled.
    # The common Bargmann norm factor 1/sqrt(1-exp(-4*epsilon)) is applied below.
    envelope = (-t * x.square() / 2).exp()
    overlap = (-(1 - t.square()) * (x[:, None] - x).square() / (4 * t)).exp()
    weights = (-x.square() / 2).exp().to(torch.complex128)[None]
    if ket is None:
        mass = (envelope @ overlap @ envelope).reshape(1)
    else:
        parity = indices.remainder(2)
        peaks = torch.stack((1 - parity, parity), dim=1) * envelope[:, None]
        gram = peaks.T @ overlap @ peaks
        ket = ket.reshape(-1, 2)
        if orthonormalize:
            ket = orthonormalize_basis(ket, gram)
        mass = ((ket @ gram.to(ket.dtype)) * ket.conj()).sum(-1).real
        weights = weights * ket[:, parity]
        # Preserve coefficients that vanish only at a particular trainable angle.
        if not ket.requires_grad and not orthonormalize and ket.shape[0] == 1:
            keep = ket[0, parity] != 0
            x, weights = x[keep], weights[:, keep]
    if not ((mass > 0) & torch.isfinite(mass)).all():
        raise ValueError('GKP comb has zero or nonfinite norm at this precision')
    decay = (-epsilon).exp()
    coeff = weights * ((1 - decay.pow(4)).sqrt() / mass).sqrt()[:, None]
    # Use writable buffers for state_dict restores, including the shared widths.
    a = (-decay.square()).to(weights.dtype).expand(*coeff.shape, 1, 1).contiguous()
    b = (math.sqrt(2) * decay * x).to(weights.dtype).expand_as(coeff).unsqueeze(-1).contiguous()
    state = BargmannState(BargmannPolyExp._from_tensors(a, b, coeff), cutoff=cutoff)
    state._gkp_finite = True
    state._gkp_grid = True
    return state, limited


def _position_grid(ket: BargmannState) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recover real peak centers and amplitudes of a freshly prepared damped comb."""
    a = ket.mat_a[:, 0, 0, 0].real[:, None]
    b = ket.vec_b[..., 0].real
    t = ((1 + a) / (1 - a)).unsqueeze(-1)
    y = math.sqrt(2) * b / (1 - a)
    # Weight of each peak in position space, up to one common scale per state.
    u = ket.coeff_c * (b.square() / (2 * (1 - a))).exp()
    return t, y, u


def _grid_pairs(t: torch.Tensor, y: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Return peak separations, amplitude products and weighted Gaussian overlaps."""
    delta = y[:, :, None] - y[:, None, :]
    pair = u[:, :, None] * u[:, None, :].conj()
    overlap = pair * (-delta.square() / (4 * t)).exp()
    return delta, pair, overlap


def component_gram(state: BargmannState) -> torch.Tensor:
    """Weighted pair overlaps for one pre-gate zero or qunaught with positive amplitudes."""
    gram = _grid_pairs(*_position_grid(state))[-1][0].real
    return gram / gram.sum()


def grid_norm(state: BargmannState) -> torch.Tensor:
    """Evaluate the unnormalized ket overlap without building a dense density kernel."""
    t, y, u = _position_grid(state)
    block = _block_size(u, state._max_memory)
    chunks = zip(t.split(block), y.split(block), u.split(block), strict=True)
    mass = torch.cat([_grid_pairs(*chunk)[-1].sum((-1, -2)) for chunk in chunks])
    return mass / (1 - state.mat_a[:, 0, 0, 0].real.square()).sqrt()


def _block_size(u: torch.Tensor, max_memory: int | None) -> int:
    """Bound simultaneous pair matrices while retaining at least one probe."""
    budget = min(max_memory or (64 << 20), 64 << 20)
    return max(1, budget // (12 * u.element_size() * u.shape[-1] ** 2))


def grid_moments(ket: BargmannState, freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Get complex stabilizers and photon moments of original real-width, real-center combs."""
    return position_moments(*_position_grid(ket), freq, max_memory=ket._max_memory)


def position_moments(
    t: torch.Tensor,
    y: torch.Tensor,
    u: torch.Tensor,
    freq: torch.Tensor,
    *,
    max_memory: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Diagnose position combs with amplitudes u (batch, n) and centers y (batch, n).

    The common peak variance t/2 has shape (batch, 1, 1). Both t and y may
    have a singleton batch dimension when all probes share the same grid.
    Split large batches to limit the pairwise intermediates. The working-set
    estimate excludes autograd and always allows at least one probe.
    """
    batch = u.shape[0]
    block = _block_size(u, max_memory)
    if block >= batch:
        return _grid_moments(t, y, u, freq)
    t, y = t.expand(batch, 1, 1), y.expand_as(u)
    chunks = zip(t.split(block), y.split(block), u.split(block), strict=True)
    results = [_grid_moments(*chunk, freq) for chunk in chunks]
    return tuple(torch.cat(items) for items in zip(*results, strict=True))


def _grid_moments(
    t: torch.Tensor, y: torch.Tensor, u: torch.Tensor, freq: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate one batch block without forming a density kernel.

    For a pair of Gaussian wave packets with separation d the q center is
    their midpoint and the complex p center is -i d / (2t). Evaluate
    the translated overlap directly to avoid multiplying tiny weights by
    exponentially large phase-space factors.
    """
    delta, pair, overlap = _grid_pairs(t, y, u)
    midpoint = (y[:, :, None] + y[:, None, :]) / 2
    total = overlap.real.sum((-1, -2))[:, None]
    q = (overlap * (1j * freq[0] * midpoint - freq[0].square() * t / 4).exp()).sum((-1, -2))
    p = (pair * (-(delta - freq[1]).square() / (4 * t)).exp()).sum((-1, -2))
    stabilizers = torch.stack((q, p), dim=-1) / total

    # Gaussian photon moments per pair, combined via the raw second moment.
    vq, vp = t / 2, 1 / (2 * t)
    q2, p2 = midpoint.square(), -(delta / (2 * t)).square()
    number = (q2 + p2 + vq + vp - 1) / 2
    var = (vq.square() + vp.square()) / 2 + vq * q2 + vp * p2 - 0.25
    mean = (overlap.real * number).sum((-1, -2))[:, None] / total
    second = (overlap.real * (var + number.square())).sum((-1, -2))[:, None] / total
    return stabilizers, mean, second - mean.square()
