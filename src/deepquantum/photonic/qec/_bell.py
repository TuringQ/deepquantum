"""Optical two-mode Bell resources for GKP error correction."""

import math
import warnings

import torch

import deepquantum.photonic as dqp

from ..bargmann import BargmannPolyExp
from ..state import BargmannState
from ._grid import component_gram


def gkp_bell(
    squeezing_db: float | torch.Tensor | tuple,
    *,
    method: str = 'qunaught_bs',
    amp_cutoff: float = 1e-4,
    cutoff: int | None = None,
    max_memory: int | str | None = None,
) -> BargmannState:
    """Prepare a two-mode Bell resource using the native optical Bargmann gates.

    Args:
        squeezing_db: One nominal squeezing or a pair in input mode order.
        method: 'qunaught_bs' mixes two qunaughts on a balanced beam splitter.
            'controlled' prepares the plus state by a Fourier transform of zero
            and couples it to another zero with a unit-gain optical SUM.
        amp_cutoff: Relative peak threshold for each input comb. Joint peaks
            outside double precision are also removed with a warning.
        cutoff: Default Fock readout dimension per mode.
        max_memory: Maximum dense kernel size in bytes or e.g. '8GiB'.
            The bound applies before removing joint peaks and is retained on the result.

    Returns:
        A normalized two-mode Bargmann ket. The preparation circuits agree in
        the ideal limit but generally have different finite-energy envelopes.
    """
    from .resource import GKPResource

    if method not in ('qunaught_bs', 'controlled'):
        raise ValueError("Expected 'qunaught_bs' or 'controlled'")
    label = 'qunaught' if method == 'qunaught_bs' else '0'
    levels = squeezing_db if isinstance(squeezing_db, tuple) else (squeezing_db, squeezing_db)
    if len(levels) != 2 or any(db is None for db in levels):
        raise ValueError('Specify a squeezing level or a pair of squeezing levels')
    devices = {db.device for db in levels if isinstance(db, torch.Tensor)}
    if len(devices) > 1:
        raise ValueError('Bell inputs must share a device')
    device = next(iter(devices), None)

    def prepare(db: float | torch.Tensor) -> BargmannState:
        state = GKPResource(
            label, squeezing_db=db, amp_cutoff=amp_cutoff, cutoff=cutoff, force_bargmann=True, max_memory=max_memory
        ).state
        return state.to(device) if device is not None and state.mat_a.device != device else state

    # A scalar describes two copies of one preparation. Distinct parameters
    # in a tuple must retain independent derivatives even at equal values.
    left = prepare(levels[0])
    right = prepare(levels[1]) if isinstance(squeezing_db, tuple) else left
    pair = left.tensor_product(right, max_memory=max_memory)
    # The two individually representable combs may have unrepresentable corner
    # terms in their outer product. Both have real positive vacuum amplitudes.
    keep = pair.coeff_c[0].abs() > math.sqrt(torch.finfo(pair.vec_b.real.dtype).tiny) * 100
    if not keep.all():
        warnings.warn(
            f'Bell comb truncated by double precision. Kept {keep.sum().item()} of {keep.numel()} components',
            RuntimeWarning,
            stacklevel=2,
        )
        # Contract two small Gram matrices before the optical gates. For n
        # peaks per mode this costs O(n^3) and avoids an O(n^4) joint density.
        g1 = component_gram(left)
        g2 = component_gram(right) if right is not left else g1
        mask = keep.reshape(g1.shape[0], g2.shape[0]).to(g1.dtype)
        norm = (mask * (g1 @ mask @ g2.T)).sum()
        if not (torch.isfinite(norm) & (norm > 0)):
            raise ValueError('Invalid norm for the truncated Bell comb')
        terms = BargmannPolyExp._from_tensors(
            pair.mat_a[:, keep], pair.vec_b[:, keep], pair.coeff_c[:, keep] / norm.sqrt()
        )
        pair = pair._new(terms)
    circuit = dqp.QumodeCircuit(2, pair)
    zero = pair.vec_b.real.new_zeros(())
    if method == 'qunaught_bs':
        circuit.bs([0, 1], [zero + math.pi / 4, zero])
    else:
        # ControlledX's BS--squeezing--BS decomposition, retaining a pure ket.
        circuit.ps(0, zero + math.pi / 2)
        r = -torch.asinh(zero + 0.5)
        theta = torch.atan2(-1 / r.cosh(), -r.tanh()) / 2
        circuit.bs([0, 1], [theta, zero])
        circuit.s(0, r, zero)
        circuit.s(1, -r, zero)
        circuit.bs([0, 1], [theta + math.pi / 2, zero])
    state = circuit()
    state._gkp_finite = True
    state._gkp_bell = True
    state._prepared_grid_buffers = state._grid_buffer_versions()
    return state
