"""Finite-energy square GKP lattices in the native Bosonic representation."""

import math
from numbers import Real

import torch

import deepquantum.photonic as dqp

from ...state import BosonicState

_Scalar = float | torch.Tensor
_ANGLES = {
    '0': (0.0, 0.0),
    '1': (math.pi, 0.0),
    '+': (math.pi / 2, 0.0),
    '-': (math.pi / 2, math.pi),
    '+i': (math.pi / 2, -math.pi / 2),
    '-i': (math.pi / 2, math.pi / 2),
}


def _label_angles(label: str | tuple) -> tuple | None:
    if label == 'qunaught':
        return None
    if isinstance(label, str) and label in _ANGLES:
        return _ANGLES[label]
    if isinstance(label, tuple) and len(label) == 2:
        return label
    raise ValueError("Expected label '0', '1', '+', '-', '+i', '-i', 'qunaught' or Bloch angles (theta, phi)")


def _options(*values) -> dict:
    tensors = [x for x in values if isinstance(x, torch.Tensor)]
    devices = {x.device for x in tensors}
    if len(devices) > 1:
        raise ValueError('All GKP parameters must share a device')
    use_double = torch.get_default_dtype() == torch.double or any(x.dtype == torch.double for x in tensors)
    return {'dtype': torch.double if use_double else torch.float, 'device': next(iter(devices), None)}


def _scalar(value: _Scalar, name: str, options: dict) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        valid = value.ndim == 0 and not value.is_complex() and value.dtype != torch.bool
    else:
        valid = isinstance(value, Real) and not isinstance(value, bool)
    if not valid:
        raise ValueError(f'{name} must be a real scalar')
    x = torch.as_tensor(value, **options)
    if not torch.isfinite(x):
        raise ValueError(f'{name} must be finite')
    return x


def _resolve_epsilon(epsilon: _Scalar | None, squeezing_db: _Scalar | None, options: dict) -> torch.Tensor:
    if epsilon is None and squeezing_db is None:
        raise ValueError('Specify epsilon or squeezing_db for finite-energy GKP states')
    if epsilon is not None:
        epsilon = _scalar(epsilon, 'epsilon', options)
        if epsilon <= 0:
            raise ValueError('epsilon must be positive')
    if squeezing_db is not None:
        t = 10 ** (-_scalar(squeezing_db, 'squeezing_db', options) / 10)
        if not 0 < t < 1:
            raise ValueError('squeezing_db must give a relative variance strictly between zero and one')
        if epsilon is None:
            return t.atanh()
        if not torch.isclose(epsilon.tanh(), t, rtol=1e-6, atol=0):
            raise ValueError('Inconsistent epsilon and squeezing_db')
    return epsilon


def _bosonic_grid(
    angles: tuple[torch.Tensor, torch.Tensor] | None,
    epsilon: torch.Tensor,
    amp_cutoff: torch.Tensor,
    cutoff: int | None,
    radius: int,
) -> BosonicState:
    axis = torch.arange(-radius, radius + 1, device=epsilon.device)
    k, j = torch.meshgrid(axis, axis, indexing='ij')
    radius2 = (k.square() + j.square()).to(epsilon.dtype)
    decay = (-2 * epsilon).exp()
    if angles is None:
        coeff = 1 - 2 * ((k * j) % 2)
        weight = coeff * (-epsilon.tanh() * (math.pi / 2) * radius2).exp()
        scale = math.sqrt(math.pi * dqp.hbar)
    else:
        theta, phi = angles
        bloch = torch.stack([theta.new_ones(()), theta.cos(), theta.sin() * phi.cos(), -theta.sin() * phi.sin()])
        sign = 1 - 2 * (((k // 2) * j + (j // 2) * k) % 2)
        coeff = sign * bloch[2 * (k % 2) + j % 2]
        weight = coeff * (-0.25 * math.pi * radius2 * (1 - decay) / (1 + decay)).exp()
        scale = math.sqrt(math.pi * dqp.hbar / 2)
    keep = weight.abs() > amp_cutoff
    weight = weight[keep] + 0j
    total = weight.sum()
    if not torch.isfinite(total) or total.real <= torch.finfo(epsilon.dtype).eps:
        raise ValueError('Invalid GKP grid normalization. Reduce amp_cutoff')
    centers = torch.stack([k[keep], j[keep]], -1).to(epsilon.dtype)
    centers = centers * (-epsilon).exp() / (1 + decay) * scale / dqp.kappa
    cov = torch.eye(2, dtype=epsilon.dtype, device=epsilon.device) * (dqp.hbar / (4 * dqp.kappa**2))
    cov = cov * (1 - decay) / (1 + decay)
    state = BosonicState([cov, centers + 0j, weight / total], cutoff=cutoff)
    state._normalized_source = True
    return state
