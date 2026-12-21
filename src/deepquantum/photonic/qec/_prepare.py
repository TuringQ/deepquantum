"""Choose and validate finite-energy grid representations before circuit construction."""

import math
import warnings

import torch

from ..state import BargmannState, BosonicState
from ._diagnostics import bosonic_moments
from ._grid import damped_comb, grid_moments, orthonormalize_basis, position_moments
from ._lattice import bosonic_comb


def _error(moments: tuple, reference: tuple) -> float:
    """Largest absolute change in the two complex stabilizers, mean and variance."""
    return torch.stack([(x - y).abs().amax() for x, y in zip(moments, reference, strict=True)]).amax().item()


def _reference(ket, eps, freq, ortho, max_memory):
    """Evaluate a finer position comb without forming tiny vacuum coefficients."""
    t = eps.tanh()
    pitch = math.sqrt(2 * math.pi if ket is None else math.pi)
    # The first omitted amplitude is below 1e-15. This is a convergence
    # reference independent of the Bargmann coefficient range, not an error bound.
    n = math.ceil(math.sqrt(-2 * math.log(1e-15) / t.item()) / pitch)
    if n > 512:
        raise ValueError('Reference comb too large for this damping')
    indices = torch.arange(-n, n + 1, device=t.device)
    x = indices.to(t.dtype) * pitch
    y = x / eps.cosh()
    envelope = (-t * x.square() / 2).exp()
    if ket is None:
        u = envelope.to(torch.cdouble)[None]
    else:
        parity = indices.remainder(2)
        if ortho:
            peaks = torch.stack((1 - parity, parity), 1) * envelope[:, None]
            gram = peaks.T @ (-(y[:, None] - y).square() / (4 * t)).exp() @ peaks
            ket = orthonormalize_basis(ket, gram)
        u = ket.reshape(-1, 2)[:, parity] * envelope
    return position_moments(t.reshape(1, 1, 1), y[None], u, freq, max_memory=max_memory)


def prepare_grid(
    ket: torch.Tensor | None,
    eps: torch.Tensor,
    *,
    backend: str,
    task: str,
    amp_cutoff: float,
    cutoff: int | None,
    orthonormalize: bool,
    target_accuracy: float | None,
    max_memory: int | None,
    metadata: dict,
    strict_precision: bool = False,
) -> BargmannState | BosonicState:
    """Choose a native grid and tighten its support against a higher-resolution reference if requested."""
    if not 0 < amp_cutoff < 1:
        raise ValueError('amp_cutoff must be strictly between zero and one')
    if backend == 'auto':
        # Gaussian propagation and batched displacements operate directly on a
        # Wigner sum. Keep the compact ket for amplitudes or a tight memory limit.
        if task == 'fock':
            paths = ['bargmann']
        elif task in ('gaussian', 'characteristic'):
            paths = ['bosonic', 'bargmann']
        else:
            paths = ['bargmann', 'bosonic']
    else:
        paths = [backend]
    reference = None
    if target_accuracy is not None:
        if not math.isfinite(target_accuracy) or target_accuracy <= 0:
            raise ValueError('target_accuracy must be positive and finite')
        with torch.no_grad():
            if eps.tanh() <= torch.finfo(eps.dtype).eps:
                raise ValueError('Damping too small for a double precision reference')
            freq = torch.tensor(metadata['frequencies'], dtype=eps.dtype, device=eps.device)
            reference = _reference(ket, eps, freq, orthonormalize, max_memory)
            scale = max(1.0, torch.stack([x.abs().amax() for x in reference]).amax().item())
            if target_accuracy < 100 * torch.finfo(eps.dtype).eps * scale:
                raise ValueError('target_accuracy is below the double precision resolution of the reference')
            metadata['target_accuracy'] = target_accuracy
    failures = []
    memory_limited = False
    for path in paths:
        # An extremely loose starting threshold can remove a whole logical component.
        threshold = amp_cutoff if reference is None else min(amp_cutoff, 1e-4)
        while True:
            limited = False
            try:
                if path == 'bargmann':
                    # Auto can preserve the requested support in a native Wigner
                    # lattice when vacuum coefficients would lose physical peaks.
                    retry_bosonic = reference is None and paths[-1] == 'bosonic'
                    state, limited = damped_comb(
                        ket,
                        eps,
                        threshold,
                        cutoff,
                        orthonormalize,
                        warn=reference is None and not retry_bosonic and not strict_precision,
                        max_memory=max_memory,
                    )
                    if limited and (retry_bosonic or strict_precision):
                        failures.append('bargmann support exceeds double precision. Try the Bosonic representation')
                        break
                    count = state.polyexp.nlin
                else:
                    state = bosonic_comb(ket, eps, threshold, cutoff, orthonormalize, max_memory)
                    count = state.weight.shape[-1]
            except MemoryError as exc:
                if len(paths) == 1:
                    raise
                memory_limited = True
                failures.append(str(exc))
                break
            if reference is not None:
                with torch.no_grad():
                    fn = grid_moments if path == 'bargmann' else bosonic_moments
                    delta = _error(fn(state, freq), reference)
                if not math.isfinite(delta) or delta > target_accuracy:
                    if limited or threshold <= 1e-10:
                        failures.append(f'{path} could not meet target_accuracy (error {delta:.3g})')
                        break
                    threshold *= 0.01
                    continue
                if limited:
                    warnings.warn(
                        'Comb truncated by double precision within target_accuracy', RuntimeWarning, stacklevel=3
                    )
                metadata['estimated_error'] = delta
            metadata.update(components=count, precision_limited=limited, amp_cutoff=threshold)
            if failures:
                metadata['fallback'] = tuple(failures)
            return state
    message = '. '.join(failures)
    if memory_limited:
        raise MemoryError(message)
    raise ValueError(message)
