"""Finite-energy GKP Bell states in a product basis before the entangling gate."""

import math
import warnings

import torch
from torch import nn

from ..moments import moment_wires, project_quadrature_moments
from ..state import BargmannState
from ._checkpoint import check_buffers, prepare_buffers
from ._comb_sums import (
    _bell_quadratures,
    _bell_statistics,
    _bell_transform,
    _input_characteristic,
    _input_moments,
    _packet_factors,
    _prefix,
)
from ._diagnostics import _xxpp_frequencies
from ._grid import damping
from ._state import _memory_bytes, _min_memory
from .capacity import check_memory, estimate_bargmann_bytes


def _bell_inputs(squeezing_db, method):
    """Resolve both source parameters without conflating equal trainable tensors."""
    if method not in ('qunaught_bs', 'controlled'):
        raise ValueError("Expected 'qunaught_bs' or 'controlled'")
    levels = squeezing_db if isinstance(squeezing_db, tuple) else (squeezing_db, squeezing_db)
    if len(levels) != 2 or any(db is None for db in levels):
        raise ValueError('Specify a squeezing level or a pair of squeezing levels')
    devices = {db.device for db in levels if torch.is_tensor(db)}
    if len(devices) > 1:
        raise ValueError('Bell inputs must share a device')
    return levels, next(iter(devices), None)


def _input_pitch(method: str) -> float:
    return math.sqrt((2 if method == 'qunaught_bs' else 4) * math.pi)


def _comb_radii(width: torch.Tensor, threshold: float, pitch: float) -> tuple[int, ...]:
    """Validate both input supports without allocating packets or changing a receiver."""
    if not 0 < threshold < 1:
        raise ValueError('amp_cutoff must be strictly between zero and one')
    values = tuple(t.item() for t in width.detach().cpu().unbind())
    if not width.is_floating_point() or not all(0 < t < 1 for t in values):
        raise ValueError('Invalid physical widths for a finite comb')
    scale = -2 * math.log(threshold)
    if scale / min(values) >= (pitch * (1 << 19)) ** 2:
        raise ValueError('Position comb too large for this damping and cutoff')
    return tuple(math.floor(math.sqrt(scale / t) / pitch) for t in values)


class FactorizedBell(nn.Module):
    r"""Retain a pair of finite position combs and their exact optical transformation.

    The **input** combs are independent. Output modes remain entangled. Equal
    squeezing is optional. Normalized Gaussian packets and their physical
    overlaps replace exponentially small Bargmann vacuum coefficients.

    Args:
        squeezing_db: A scalar or two nominal squeezing levels in input order.
        method: 'qunaught_bs' for a 50:50 beam splitter, or 'controlled' for
            Fourier on the first logical zero followed by a unit-gain SUM.
        amp_cutoff: Amplitude threshold applied separately to the input combs.
        target_accuracy: Optional absolute tolerance on the change of photon
            means, photon covariance and canonical input quadrature variances
            against a finer comb. Does not bound errors after subsequent gates.
        cutoff: Default Fock readout dimension on explicit materialization.
        max_memory: Optional dense kernel limit in bytes or e.g. '1GiB'.

    Note:
        This representation provides source observables. Use 'to_bargmann()'
        for a native circuit input when all retained peaks can be represented.
        Rebuild the source after changing a trainable squeezing parameter.
    """

    nmode = 2

    def __init__(
        self,
        squeezing_db: float | torch.Tensor | tuple,
        *,
        method: str = 'qunaught_bs',
        amp_cutoff: float = 1e-4,
        target_accuracy: float | None = None,
        cutoff: int | None = None,
        max_memory: int | str | None = None,
    ) -> None:
        super().__init__()
        levels, device = _bell_inputs(squeezing_db, method)
        if not 0 < amp_cutoff < 1:
            raise ValueError('amp_cutoff must be strictly between zero and one')
        if cutoff is not None and (not isinstance(cutoff, int) or cutoff < 1):
            raise ValueError('cutoff must be a positive integer')
        left = damping(levels[0], None, device).tanh()
        right = damping(levels[1], None, device).tanh() if isinstance(squeezing_db, tuple) else left
        self.method = method
        self.amp_cutoff = float(amp_cutoff)
        self.cutoff = cutoff
        self.max_memory = _memory_bytes(max_memory)
        self.register_buffer('width', torch.stack((left, right)))
        self.target_accuracy = target_accuracy
        self.estimated_error = None
        if target_accuracy is not None:
            self.amp_cutoff, self.estimated_error = self._converge(target_accuracy)
        self._set_support()

    def _support(self, threshold: float):
        pitch = _input_pitch(self.method)
        radii = _comb_radii(self.width, threshold, pitch)
        radius = None if radii[0] == radii[1] else torch.tensor(radii, dtype=torch.long, device=self.width.device)
        counts = tuple(2 * n + 1 for n in radii)
        return counts, radius, _packet_factors(self.width, radius, pitch, max(counts))

    @torch.no_grad()
    def _converge(self, target: float) -> tuple[float, float]:
        """Select a finite support before building the differentiable source."""
        if not math.isfinite(target) or target <= 0:
            raise ValueError('target_accuracy must be positive and finite')

        def observables(threshold):
            _, radius, factors = self._support(threshold)
            moments = _input_moments(self.width, radius, *factors)
            cov, mean = _bell_statistics(moments, self.method == 'controlled')
            return torch.cat((mean.flatten(), cov.flatten(), (moments[1:3] / moments[0]).flatten()))

        reference = observables(1e-15)
        if target < 100 * torch.finfo(self.width.dtype).eps * max(1.0, reference.abs().amax().item()):
            raise ValueError('target_accuracy is below the double precision resolution of the reference')
        threshold = min(self.amp_cutoff, 1e-4)
        while True:
            error = (observables(threshold) - reference).abs().amax().item()
            if error <= target:
                return threshold, error
            if threshold <= 1e-12:
                raise ValueError(f'Bell comb could not meet target_accuracy (error {error:.3g})')
            threshold *= 0.01

    def _set_support(self):
        self.input_components, radius, factors = self._support(self.amp_cutoff)
        self.register_buffer('_radius', radius, persistent=False)
        for name, value in zip(('_center', '_envelope', '_overlap'), factors, strict=True):
            self.register_buffer(name, value, persistent=False)

    def _check_cast(self, fn):
        if fn(self.width.new_empty(0)).dtype != torch.double:
            raise ValueError('Factorized Bell states require double precision')

    def _apply(self, fn):
        self._check_cast(fn)
        return super()._apply(fn)

    def get_extra_state(self) -> dict:
        """Preserve the gate, support convention and dense memory budget."""
        return dict(
            method=self.method,
            amp_cutoff=self.amp_cutoff,
            cutoff=self.cutoff,
            max_memory=self.max_memory,
            target_accuracy=self.target_accuracy,
            estimated_error=self.estimated_error,
        )

    def set_extra_state(self, record: dict) -> None:
        """Rebuild the integer support after loading the physical widths."""
        self.method = record['method']
        self.amp_cutoff = record['amp_cutoff']
        self.cutoff = record['cutoff']
        self.max_memory = _min_memory(self.max_memory, record['max_memory'])
        self.target_accuracy = record['target_accuracy']
        self.estimated_error = record['estimated_error']
        self._set_support()

    def _check_checkpoint(self, state_dict, prefix, assign):
        record = state_dict.get(prefix + '_extra_state')
        if record is not None and record.get('method') not in ('qunaught_bs', 'controlled'):
            raise ValueError('Incompatible factorized Bell checkpoint')
        check_buffers(self, state_dict, prefix, assign)
        width = state_dict.get(prefix + 'width', self.width)
        if assign and width.dtype != torch.double:
            raise ValueError('Factorized Bell states require double precision')
        method = self.method if record is None else record['method']
        threshold = self.amp_cutoff if record is None else record['amp_cutoff']
        _comb_radii(width, threshold, _input_pitch(method))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        assign = local_metadata.get('assign_to_params_buffers', False)
        self._check_checkpoint(state_dict, prefix, assign)
        prepare_buffers(self, state_dict, prefix, assign)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)
        has_width = prefix + 'width' in state_dict
        if has_width != (prefix + '_extra_state' in state_dict):
            # A width-only restore bypasses set_extra_state. The receiving method
            # and threshold still apply. Neither partial restore certifies accuracy.
            if has_width:
                self._set_support()
            self.target_accuracy = self.estimated_error = None

    def _moments(self):
        return _input_moments(self.width, self._radius, self._center, self._envelope, self._overlap)

    def characteristic(self, frequencies: torch.Tensor | list) -> torch.Tensor:
        r"""Return :math:`\langle \exp(i k^T r)\rangle` for canonical xxpp frequencies of shape (..., 4).

        The result has shape (...) and is real by inversion symmetry. Joint
        frequencies probe both output modes, including nonlocal grid correlations.
        """
        k = _xxpp_frequencies(frequencies, self.width.device)
        if not k.ndim or k.shape[-1] != 4 or not torch.isfinite(k).all():
            raise ValueError('Expected finite xxpp frequencies with shape (..., 4)')
        size = max(self.input_components)
        block = max(1, min(self.max_memory or (64 << 20), 64 << 20) // (24 * size * self.width.element_size()))
        transformed = k.reshape(-1, 4) @ _bell_transform(self.width, self.method == 'controlled')
        result = []
        for chunk in transformed.split(block):
            q, p = chunk.split(2, dim=-1)
            raw = _input_characteristic(self.width, self._radius, self._center, self._envelope, q, p)
            result.append(raw.prod(-1))
        return torch.cat(result).reshape(k.shape[:-1])

    def norm(self) -> torch.Tensor:
        """Evaluate the normalized two-input overlap at zero displacement."""
        return (_prefix(self._envelope, self._radius) * self._overlap).sum(-1).prod().reshape(1)

    def quadrature_moments(self, wires: int | list[int] | None = None, phi=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return covariance and mean in xxpp order or along selected quadrature angles."""
        cov, mean = _bell_quadratures(self._moments(), self.method == 'controlled')
        if wires is not None:
            wires = moment_wires(wires, self.nmode)
            select = wires + [w + 2 for w in wires]
            cov, mean = cov[:, select][:, :, select], mean[:, select]
        return (cov, mean) if phi is None else project_quadrature_moments(cov, mean, phi)

    def photon_number_moments(self, wires: int | list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return photon-number covariance and mean in requested output mode order."""
        cov, mean = _bell_statistics(self._moments(), self.method == 'controlled')
        if wires is None:
            return cov, mean
        wires = moment_wires(wires, self.nmode)
        return cov[:, wires][:, :, wires], mean[:, wires]

    def photon_number_mean_var(self, wires: int | list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the photon-number mean and variance of each selected output."""
        cov, mean = self.photon_number_moments(wires)
        return mean, cov.diagonal(dim1=-2, dim2=-1)

    @torch.no_grad()
    def schmidt(self, tail_tolerance: float = 1e-9, *, max_rank: int | None = None) -> dict:
        r"""Factor the finite, equally damped beam-splitter output in the physical inner product.

        This optional analysis uses a dense Gram matrix and symmetric eigensolve. Source
        readouts do not require a decomposition. Rank selection and singular
        vectors at degeneracies are not differentiated.

        Args:
            tail_tolerance: Maximum discarded squared Schmidt weight in [0, 1).
            max_rank: Optional cap. Raise if the requested accuracy would be lost.

        Returns:
            'left' and 'right' contain columns of local Schmidt vectors in the
            basis of normalized packets centered at 'centers', each of position
            variance 'width'/2. 'singular_values' are the retained coefficients
            before renormalization, 'weights' the full normalized spectrum, and
            'tail_weight' the discarded probability. The input state is unchanged.
        """
        if self.method != 'qunaught_bs' or not torch.equal(self.width[:1], self.width[1:]):
            raise ValueError('This Schmidt basis requires equally damped qunaughts and a balanced beam splitter')
        if not 0 <= tail_tolerance < 1 or (max_rank is not None and (type(max_rank) is not int or max_rank < 1)):
            raise ValueError('Expected tail_tolerance in [0, 1) and a positive max_rank')
        n = self.input_components[0] - 1
        # The output lattice indices are i-j and i+j. A finite input square
        # becomes a diamond with equal parity. Each sign pair appears with
        # equal amplitude, so only the even combinations enter the eigensolve.
        size = (n + 1) ** 2 * self.width.element_size()
        if size > (self.max_memory or (1 << 30)):
            raise MemoryError('Schmidt Gram matrix too large. Keep the factorized Bell representation')
        t = self.width[0]
        index = torch.arange(n + 1, device=t.device)
        x = index.to(t.dtype) * math.sqrt(math.pi)
        centers = x * (1 - t.square()).sqrt()
        total = index[:, None] + index
        support = (total <= n) & (total % 2 == 0)
        envelope = (-t * x.square() / 2).exp()
        kernel = envelope[:, None] * envelope * support
        # Local basis F_0 = |0>, F_k = |k> + |-k> for k > 0. Include
        # both direct and reflected overlaps in its physical Gram matrix.
        multiplicity = 1 + (index != 0).to(t.dtype)
        gram = (-(centers[:, None] - centers).square() / (4 * t)).exp()
        gram = gram + (-(centers[:, None] + centers).square() / (4 * t)).exp()
        gram = gram * (multiplicity[:, None] * multiplicity / 2)
        chol, info = torch.linalg.cholesky_ex(gram)
        if info.any():
            raise ValueError('Ill-conditioned packet overlap. Keep the factorized Bell representation')
        # If G = L L^T, the orthonormal coefficient matrix is L^T C L.
        # Exchange symmetry makes this real matrix symmetric. Its singular
        # values are absolute eigenvalues. Keep the eigenvalue sign in the
        # right packet coefficients to preserve the physical relative phase.
        matrix = chol.T @ kernel @ chol
        eigenvalues, basis = torch.linalg.eigh((matrix + matrix.T) / 2)
        s, order = eigenvalues.abs().sort(descending=True)
        s = s / torch.linalg.vector_norm(s)
        weights = s.square()
        tail = torch.nn.functional.pad(weights.flip(0).cumsum(0).flip(0)[1:], (0, 1))
        rank = int((tail > tail_tolerance).sum().item()) + 1
        if max_rank is not None and rank > max_rank:
            raise ValueError(f'Need rank {rank} to meet tail_tolerance. Keep the factorized Bell representation')
        selected = order[:rank]
        vectors = torch.linalg.solve_triangular(chol.T, basis[:, selected], upper=True)
        vectors = torch.cat((vectors[1:].flip(0), vectors))
        return {
            'centers': torch.cat((-centers[1:].flip(0), centers)),
            'width': t.clone(),
            'rank': rank,
            'weights': torch.nn.functional.pad(weights, (0, n)),
            'tail_weight': tail[rank - 1].item(),
            'singular_values': s[:rank],
            'left': vectors,
            'right': vectors * eigenvalues[selected].sign(),
        }

    def estimate_dm_bytes(self) -> int:
        """Count a hypothetical dense double precision density before any range clipping."""
        return estimate_bargmann_bytes(2, math.prod(self.input_components), den_mat=True)

    def to_bargmann(self, *, max_memory: int | str | None = None) -> BargmannState:
        """Materialize a native ket, rejecting any further truncation by the kernel dtype."""
        from ._bell import gkp_bell

        budget = _min_memory(self.max_memory, _memory_bytes(max_memory))
        size = estimate_bargmann_bytes(2, math.prod(self.input_components))
        check_memory('bell.to_bargmann', size, budget, 'Bell ket')
        radius2 = _input_pitch(self.method) ** 2 * sum((n // 2) ** 2 for n in self.input_components)
        if radius2 > -math.log(torch.finfo(self.width.dtype).tiny):
            raise ValueError('This Bell support exceeds double precision. Keep the factorized state')
        levels = tuple((-10 * self.width.log10()).unbind())
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings('error', message='(Bell comb|Comb) truncated by .*double precision')
                state = gkp_bell(
                    levels, method=self.method, amp_cutoff=self.amp_cutoff, cutoff=self.cutoff, max_memory=budget
                )
        except RuntimeWarning as exc:
            raise ValueError('This Bell support exceeds double precision. Keep the factorized state') from exc
        if state.polyexp.nlin != math.prod(self.input_components):
            raise ValueError('The native Bell kernel would change the selected support')
        return state
