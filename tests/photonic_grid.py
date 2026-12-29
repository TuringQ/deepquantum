"""Shared grid states for the photonic reference calculations."""

import math

import torch

import deepquantum as dq

# Bloch angles and amplitudes of |0> and |1>
LOGICAL = {
    '0': (0.0, 0.0, 1, 0),
    '1': (math.pi, 0.0, 0, 1),
    '+': (math.pi / 2, 0.0, 1, 1),
    '-': (math.pi / 2, math.pi, 1, -1),
    '+i': (math.pi / 2, -math.pi / 2, 1, 1j),
    '-i': (math.pi / 2, math.pi / 2, 1, -1j),
}


ANGLES = {name: values[:2] for name, values in LOGICAL.items()}
ANGLES['T'] = (0.7, 0.3)


def damping(squeezing_db):
    return torch.tensor(math.atanh(10 ** (-squeezing_db / 10)), dtype=torch.double)


def grid_state(name, epsilon=0.05, threshold=None, backend='bargmann', cutoff=None):
    """Build a reference state at the requested backend's truncation threshold."""
    angles = () if name == 'qunaught' else ANGLES[name]
    if backend == 'bargmann':
        cls = dq.GKPStateBargmann if angles else dq.QunaughtStateBargmann
        kwargs = {} if threshold is None else {'env_cutoff': threshold}
        return cls(*angles, epsilon=epsilon, cutoff=cutoff, **kwargs)
    cls = dq.GKPStateBosonic if angles else dq.QunaughtStateBosonic
    kwargs = {} if threshold is None else {'amp_cutoff': threshold}
    # Use double precision for the Gaussian means and covariance of the reference.
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.double)
    try:
        return cls(*angles, epsilon=epsilon, cutoff=cutoff, **kwargs)
    finally:
        torch.set_default_dtype(default)


def bell_pair(state):
    backend = 'bargmann' if isinstance(state, dq.BargmannState) else 'bosonic'
    cir = dq.QumodeCircuit(2, state.tensor_product(state), backend=backend)
    cir.bs([0, 1], torch.tensor([math.pi / 4, 0.0], dtype=torch.double))
    return cir() if backend == 'bargmann' else dq.BosonicState(cir())
