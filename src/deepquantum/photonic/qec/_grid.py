"""Finite-energy square GKP combs in the Bargmann representation."""

import math
import warnings

import torch

import deepquantum.photonic as dqp

from ..bargmann import BargmannPolyExp
from ..moments import quadrature_moments_from_raw, quadrature_weight
from ..state import BargmannState
from ._kernel import _can_specialize
from ._state import QECBargmannState
from .capacity import check_memory, estimate_bargmann_bytes

_LABELS = {'0': (1, 0), '1': (0, 1), '+': (1, 1), '-': (1, -1), '+i': (1, 1j), '-i': (1, -1j)}


def _scalar(value, device: torch.device | None = None) -> torch.Tensor:
    """Keep the computation graph of scalar source parameters."""
    if torch.as_tensor(value).is_complex():
        raise ValueError('Expected a real scalar parameter')
    x = torch.as_tensor(value, dtype=torch.float64, device=device)
    if x.ndim or not torch.isfinite(x):
        raise ValueError('Expected a finite scalar parameter')
    return x


def _bloch(theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Encode Bloch angles with the phase convention of GKPState."""
    half = theta / 2
    return torch.stack([half.cos(), (-1j * phi).exp() * half.sin()], dim=-1)


def logical_batch(labels: list | torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
    """Prepare all angles or fixed labels in one operation, keeping mixed lists compatible."""
    if isinstance(labels, torch.Tensor):
        if labels.ndim != 2 or labels.shape[1] != 2 or not len(labels) or not labels.is_floating_point():
            raise ValueError('Expected a nonempty real floating-point tensor of Bloch angles with shape (batch, 2)')
        if not torch.isfinite(labels).all():
            raise ValueError('Bloch angles must be finite')
        return _bloch(*labels.double().unbind(-1))
    if not labels or 'qunaught' in labels:
        raise ValueError('A probe batch requires a nonempty list of qubit states')
    if all(isinstance(x, str) and x in _LABELS for x in labels):
        kets = torch.tensor([_LABELS[x] for x in labels], dtype=torch.complex128, device=device)
        return kets / torch.linalg.vector_norm(kets, dim=-1, keepdim=True)
    if all(isinstance(x, tuple) and len(x) == 2 for x in labels):
        if all(isinstance(a, (int, float)) for row in labels for a in row):
            return logical_batch(torch.tensor(labels, dtype=torch.double, device=device))
        if all(torch.is_tensor(a) and a.ndim == 0 and a.is_floating_point() for row in labels for a in row):
            return logical_batch(torch.stack([a for row in labels for a in row]).reshape(-1, 2))
    return torch.stack([logical_ket(x, device) for x in labels])


def logical_ket(label: str | tuple, device: torch.device | None = None) -> torch.Tensor | None:
    """Use the phase convention of GKPState, returning None for a qunaught."""
    if isinstance(label, tuple) and len(label) == 2:
        theta = _scalar(label[0], device)
        phi = _scalar(label[1], theta.device)
        return _bloch(theta, phi)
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
    max_memory: int | None = None,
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
    # The only omitted pair may have identically zero logical amplitude.
    # Keep both parities for trainable angles and for the orthonormalized basis.
    if (
        limited
        and (n + 2) ** 2 * pitch**2 > radius2
        and ket is not None
        and not orthonormalize
        and _can_specialize(ket)
    ):
        limited = bool(ket[..., (n + 1) % 2].ne(0).any())
    if limited and warn:
        warnings.warn(
            'Comb truncated by the double precision range of the Bargmann kernel', RuntimeWarning, stacklevel=3
        )
    if n == 0 and ket is not None and (not _can_specialize(ket) or (ket[..., 1] != 0).any()):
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
        # Preserve coefficients that vanish only at a particular trainable angle.
        if not orthonormalize and ket.shape[0] == 1 and _can_specialize(ket):
            keep = ket[0, parity] != 0
            x, weights, parity = x[keep], weights[:, keep], parity[keep]
    # The dense single-mode ket has one A, b and c per peak and probe.
    # Check the exact support before expanding the coefficient table.
    if max_memory is not None:
        size = estimate_bargmann_bytes(1, x.numel(), batch=mass.numel(), dtype=weights.dtype)
        check_memory('bargmann.prepare', size, max_memory, 'Bargmann grid')
    if not ((mass > 0) & torch.isfinite(mass)).all():
        raise ValueError('GKP comb has zero or nonfinite norm at this precision')
    if ket is not None:
        weights = weights * ket[:, parity]
    decay = (-epsilon).exp()
    coeff = weights * ((1 - decay.pow(4)).sqrt() / mass).sqrt()[:, None]
    # Use writable buffers for state_dict restores, including the shared widths.
    a = (-decay.square()).to(weights.dtype).expand(*coeff.shape, 1, 1).contiguous()
    b = (math.sqrt(2) * decay * x).to(weights.dtype).expand_as(coeff).unsqueeze(-1).contiguous()
    state = QECBargmannState(BargmannPolyExp._from_tensors(a, b, coeff), cutoff=cutoff)
    state._gkp_finite = True
    state._gkp_grid = True
    state._max_memory = max_memory
    state._prepared_grid_buffers = state._grid_buffer_versions()
    return state, limited


def _position_grid(ket: BargmannState) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recover real peak centers and amplitudes of a freshly prepared damped comb."""
    # The batch is generated from one physical grid. Public callers check
    # that the widths and centers still match before selecting this path.
    a = ket.mat_a[:1, 0, 0, 0].real[:, None]
    b = ket.vec_b[:1, :, 0].real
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


def _grid_mass(t: torch.Tensor, y: torch.Tensor, u: torch.Tensor, max_memory: int | None) -> torch.Tensor:
    """Overlap of the position packets before restoring the common Gaussian prefactor."""
    if len(u) == 1 or (u.is_cuda and len(u) <= _block_size(u, max_memory)):
        return _grid_pairs(t, y, u)[-1].sum((-1, -2))
    delta = y.T - y
    kernel = (-delta.square() / (4 * t[0])).exp().to(u.dtype)
    return ((u @ kernel) * u.conj()).sum(-1)


def grid_norm(state: BargmannState) -> torch.Tensor:
    """Evaluate the unnormalized ket overlap without building a dense density kernel."""
    mass = _grid_mass(*_position_grid(state), state._max_memory)
    return mass / (1 - state.mat_a[:, 0, 0, 0].real.square()).sqrt()


def _block_size(u: torch.Tensor, max_memory: int | None) -> int:
    """Bound simultaneous pair matrices while retaining at least one probe."""
    budget = min(max_memory or (64 << 20), 64 << 20)
    return max(1, budget // (12 * u.element_size() * u.shape[-1] ** 2))


def grid_moments(ket: BargmannState, freq: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Get stabilizers and photon moments. With no frequencies return the overlap weight instead."""
    return position_moments(*_position_grid(ket), freq, max_memory=ket._max_memory)


def position_moments(
    t: torch.Tensor,
    y: torch.Tensor,
    u: torch.Tensor,
    freq: torch.Tensor | None,
    *,
    max_memory: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Diagnose position combs with amplitudes u (batch, n) and centers y (batch, n).

    The common peak variance t/2 has shape (batch, 1, 1). Both t and y may
    have a singleton batch dimension when all probes share the same grid.
    Shared grids need only one matrix per observable. Split other batches
    to limit the pairwise intermediates. The working-set
    estimate excludes autograd and always allows at least one probe.
    """
    batch = u.shape[0]
    block = _block_size(u, max_memory)
    # A broadcast reduction needs fewer GPU launches for small pair tables.
    # On CPU, prefer matrix products once the table no longer fits comfortably
    # in cache. Switch on either device if the pair workspace would overflow.
    if len(t) == len(y) == 1 and batch >= 16 and (batch > block or (not u.is_cuda and batch >= 64)):
        # u @ K needs one row of length n per probe in place of n² products.
        block *= u.shape[-1]
        if block >= batch:
            return _grid_moments(t, y, u, freq, shared=True)
        chunks = [_grid_moments(t, y, chunk, freq, shared=True) for chunk in u.split(block)]
        return tuple(torch.cat(items) for items in zip(*chunks, strict=True))
    if block >= batch:
        return _grid_moments(t, y, u, freq)
    t, y = t.expand(batch, 1, 1), y.expand_as(u)
    chunks = zip(t.split(block), y.split(block), u.split(block), strict=True)
    results = [_grid_moments(*chunk, freq) for chunk in chunks]
    return tuple(torch.cat(items) for items in zip(*results, strict=True))


def _grid_moments(
    t: torch.Tensor, y: torch.Tensor, u: torch.Tensor, freq: torch.Tensor | None, *, shared: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate one batch block without forming a density kernel.

    For a pair of Gaussian wave packets with separation d the q center is
    their midpoint and the complex p center is -i d / (2t). Evaluate
    the translated overlap directly to avoid multiplying tiny weights by
    exponentially large phase-space factors.
    """
    if shared:
        delta = y[:, :, None] - y[:, None, :]
        overlap = (-delta.square() / (4 * t)).exp()
    else:
        delta, pair, overlap = _grid_pairs(t, y, u)

    def integrate(values):
        if shared:
            return ((u @ values[0].to(u.dtype)) * u.conj()).sum(-1)
        return values.sum((-1, -2))

    midpoint = (y[:, :, None] + y[:, None, :]) / 2
    total = integrate(overlap.real).real[:, None]
    if freq is None:
        stabilizers = total
    else:
        q = integrate(overlap * (1j * freq[0] * midpoint - freq[0].square() * t / 4).exp())
        shifted = (-(delta - freq[1]).square() / (4 * t)).exp()
        p = integrate(shifted if shared else pair * shifted)
        stabilizers = torch.stack((q, p), dim=-1) / total

    # Gaussian photon moments per pair, combined via the raw second moment.
    vq, vp = t / 2, 1 / (2 * t)
    q2, p2 = midpoint.square(), -(delta / (2 * t)).square()
    number = (q2 + p2 + vq + vp - 1) / 2
    var = (vq.square() + vp.square()) / 2 + vq * q2 + vp * p2 - 0.25
    mean = integrate(overlap.real * number).real[:, None] / total
    second = integrate(overlap.real * (var + number.square())).real[:, None] / total
    return stabilizers, mean, second - mean.square()


def _translated_gram(t: torch.Tensor, centers: torch.Tensor, kq: torch.Tensor, kp: torch.Tensor) -> torch.Tensor:
    """Pair integrals of exp(i k^T r) between equal-width position packets."""
    delta = centers[:, None] - centers
    midpoint = (centers[:, None] + centers) / 2
    return (1j * kq * midpoint - t * kq.square() / 4 - (delta - kp).square() / (4 * t)).exp()


def grid_characteristic(ket: BargmannState, k: torch.Tensor, max_memory: int | None = None) -> torch.Tensor:
    """Return a product of normalized displacements for independent copies of a common comb."""
    t, y, u = _position_grid(ket)
    # The common Gaussian prefactor cancels. Reuse the same recovered packets.
    mass = ket._real_norm(_grid_mass(t, y, u, max_memory))
    if k.ndim == 1:
        gram = _translated_gram(t[0], y[0], k[0], k[1])
        return ((u @ gram) * u.conj()).sum(-1) / mass
    # Each frequency needs an n x n Gram matrix and a batch x n contraction.
    # Reduce each block over copies only, keeping every batch row independent.
    block = max(1, _block_size(u, max_memory) * u.shape[-1] // max(u.shape))
    result = 1
    for chunk in k.reshape(-1, 2).split(block):
        q, p = chunk.unbind(-1)
        gram = _translated_gram(t[0], y[0], q[:, None, None], p[:, None, None])
        overlap = ((u @ gram) * u.conj()).sum(-1)
        result = result * (overlap / mass).prod(0, dtype=torch.cdouble)
    return result


def _grid_integrals(ket: BargmannState, *, second: bool) -> tuple[torch.Tensor, ...]:
    """Integrate the mass and selected quadrature kernels up to a common overlap scale."""
    t, y, u = _position_grid(ket)
    t = t[0]
    delta = y.T - y
    q, p = (y.T + y) / 2, -0.5j * delta / t
    h = (-delta.square() / (4 * t)).exp()
    kernels = [h, h * q, h * p]
    if second:
        kernels.extend((h * (q.square() + t / 2), h * q * p, h * (p.square() + 0.5 / t)))
    return ((u @ torch.stack(kernels)) * u.conj()).sum(-1).real.unbind()


def grid_quadrature_mean(ket: BargmannState, normalize: bool) -> torch.Tensor:
    """Evaluate first moments without computing second moments or promoting the ket."""
    mass, x, y = _grid_integrals(ket, second=False)
    weight = quadrature_weight(mass, normalize)
    if not normalize:
        # Restore the same Gaussian overlap prefactor as in grid_norm.
        weight = (1 - ket.mat_a[:, 0].real.square()).sqrt()
    return torch.stack((x, y), -1).unsqueeze(-1) * (math.sqrt(dqp.hbar / 2) / dqp.kappa) / weight


def grid_quadrature_moments(ket: BargmannState) -> tuple[torch.Tensor, torch.Tensor]:
    """Read the first and symmetrized second moments of the position comb."""
    mass, x, y, xx, xy, yy = _grid_integrals(ket, second=True)
    unit = math.sqrt(dqp.hbar / 2) / dqp.kappa
    mean = torch.stack((x, y), -1).unsqueeze(-1) * unit
    second = torch.stack((xx, xy, xy, yy), -1).reshape(-1, 2, 2) * unit**2
    return quadrature_moments_from_raw(second, mean, mass)
