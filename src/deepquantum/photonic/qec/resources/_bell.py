"""Two-mode GKP Bell preparation with native optical gates."""

import math

import torch

from ...circuit import QumodeCircuit
from ...state import BosonicState
from ..states._grid import _Scalar, _options, _resolve_epsilon
from .product import _check_size, _uses_tf32, join_modes
from .resource import _DEFAULT_AMP_CUTOFF, prepare_gkp

_Levels = _Scalar | tuple[_Scalar, _Scalar]


def _bell_inputs(value: _Levels | None, name: str) -> tuple:
    if not isinstance(value, tuple):
        return value, value
    if len(value) != 2 or any(x is None for x in value):
        raise ValueError(f'{name} must be a scalar or a pair in Bell input order')
    return value


def gkp_bell(
    *,
    method: str = 'qunaught_bs',
    epsilon: _Levels | None = None,
    squeezing_db: _Levels | None = None,
    amp_cutoff: _Scalar = _DEFAULT_AMP_CUTOFF,
    cutoff: int | None = None,
    max_bytes: int | None = None,
) -> BosonicState:
    """Prepare a finite-energy GKP Bell pair in input order ``(A1, A2)``.

    Args:
        method: ``'qunaught_bs'`` (two qunaughts on a 50:50 beam splitter) or
            ``'controlled'`` (unit SUM from logical ``'+'`` to logical ``'0'``).
        epsilon: Positive damping as a scalar or ``(eps_1, eps_2)`` pair.
        squeezing_db: Peak squeezing in dB as a scalar or ``(db_1, db_2)`` pair.
        amp_cutoff: Unnormalized Wigner weight cutoff for each input.
        cutoff: Optional Fock readout truncation.
        max_bytes: Optional bound on each input grid and the expanded two-mode product.

    Returns:
        A two-mode ``BosonicState``.
    """
    if method not in ('qunaught_bs', 'controlled'):
        raise ValueError("Expected method 'qunaught_bs' or 'controlled'")
    eps = _bell_inputs(epsilon, 'epsilon')
    db = _bell_inputs(squeezing_db, 'squeezing_db')
    params = dict(amp_cutoff=amp_cutoff, cutoff=cutoff, max_bytes=max_bytes)
    # Equal-valued tensors can have independent gradients. Reuse only identical inputs.
    if method == 'qunaught_bs' and eps[0] is eps[1] and db[0] is db[1]:
        source = prepare_gkp('qunaught', epsilon=eps[0], squeezing_db=db[0], **params)
        sources = [source, source]
    else:
        options = _options(*eps, *db, amp_cutoff)
        widths = [_resolve_epsilon(e, s, options) for e, s in zip(eps, db, strict=True)]
        labels = ('qunaught', 'qunaught') if method == 'qunaught_bs' else ('+', '0')
        sources = [prepare_gkp(label, epsilon=width, **params) for label, width in zip(labels, widths, strict=True)]
    pair = join_modes(*sources, max_bytes=max_bytes)
    # Avoid TF32 rounding in the optical transform while preserving the grid dtype.
    promote = pair.cov.dtype == torch.float32 and _uses_tf32(pair.cov.device)
    if promote:
        _check_size(2, pair.weight.shape[1], torch.cdouble, max_bytes)
        pair.double()
    circuit = QumodeCircuit(2, pair)
    if method == 'qunaught_bs':
        circuit.bs([0, 1], inputs=pair.cov.new_tensor([math.pi / 4, 0.0]))
    else:
        circuit.cx([0, 1], inputs=pair.cov.new_tensor(1.0))
    with torch.autocast(pair.cov.device.type, enabled=False):
        out = BosonicState(circuit(), cutoff=pair.cutoff)
    # Both input grids have unit trace and the optical gates preserve it.
    out._normalized_source = True
    return out.float() if promote else out
