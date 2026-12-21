"""Optical two-mode Bell resources for GKP error correction."""

import math
import warnings

import torch

import deepquantum.photonic as dqp

from ..bargmann import BargmannPolyExp
from ..state import BargmannState
from ._grid import component_gram
from .factorized import FactorizedBell, _bell_inputs


def gkp_bell(
    squeezing_db: float | torch.Tensor | tuple,
    *,
    method: str = 'qunaught_bs',
    amp_cutoff: float = 1e-4,
    cutoff: int | None = None,
    max_memory: int | str | None = None,
    factorized: bool = False,
    target_accuracy: float | None = None,
    strict_precision: bool = False,
) -> BargmannState | FactorizedBell:
    """Prepare a two-mode Bell resource in a native kernel or a factored input basis.

    Args:
        squeezing_db: One nominal squeezing or a pair in input mode order.
        method: 'qunaught_bs' mixes two qunaughts on a balanced beam splitter.
            'controlled' prepares the plus state by a Fourier transform of zero
            and couples it to another zero with a unit-gain optical SUM.
        amp_cutoff: Relative peak threshold for each input comb. The default
            native kernel warns before removing peaks outside double precision.
        cutoff: Default Fock readout dimension per mode.
        max_memory: Maximum dense kernel size in bytes or e.g. '8GiB'.
            The bound applies before removing joint peaks and is retained on the result.
        factorized: Retain both input combs and the optical transformation for
            linear-cost source moments, including peaks outside the native range.
        target_accuracy: Convergence tolerance on source moments as for
            FactorizedBell. A native result must preserve the selected support.
        strict_precision: Reject a native kernel that would lose any selected
            peaks, even without a convergence target. Use factorized=True for
            source readout when those peaks exceed double precision.

    Returns:
        A normalized two-mode Bargmann ket, or a FactorizedBell if requested.
        The preparation circuits agree in the ideal limit but generally have
        different finite-energy envelopes.
    """
    from .resource import GKPResource

    if factorized or target_accuracy is not None or strict_precision:
        source = FactorizedBell(
            squeezing_db,
            method=method,
            amp_cutoff=amp_cutoff,
            cutoff=cutoff,
            max_memory=max_memory,
            target_accuracy=target_accuracy,
        )
        return source if factorized else source.to_bargmann()
    levels, device = _bell_inputs(squeezing_db, method)
    label = 'qunaught' if method == 'qunaught_bs' else '0'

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
            f'Bell comb truncated by double precision. Kept {keep.sum().item()} of {keep.numel()} components. '
            'Use factorized=True to retain the requested input combs.',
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
    # Preserve the input index map, never a computed moment or an autograd
    # graph. A checkpoint, edited coefficients or subsequent gate invalidate it.
    shape = left.polyexp.nlin, right.polyexp.nlin
    mask = None if state.polyexp.nlin == math.prod(shape) else keep.view(shape)
    state._set_bell_source(method, shape, mask)
    return state
