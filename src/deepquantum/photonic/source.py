"""Photonic input preparations and coefficients in an orthogonal basis."""

import math
from typing import Any, TYPE_CHECKING

import torch
from torch import nn

import deepquantum.photonic as dqp

from ..qmath import partial_trace
from .bargmann import BargmannPolyExp, _gaussian_bargmann
from .qmath import _normalize_coefficients
from .state import BargmannState, GKPStateBargmann, QunaughtStateBargmann, _cat_overlap

if TYPE_CHECKING:
    from .hardware import _HardwareRun


def _register_real_components(module: nn.Module, value: torch.Tensor, requires_grad: bool) -> None:
    """Store complex amplitudes as real components so .to(dtype) preserves their phase."""
    if not value.is_complex():
        value = torch.complex(value, torch.zeros_like(value))
    components = torch.view_as_real(value.resolve_conj()).clone()
    if requires_grad:
        module.register_parameter('components', nn.Parameter(components))
    else:
        module.register_buffer('components', components)


def _replace_fock_modes(state: torch.Tensor, density: torch.Tensor, wires: tuple[int, ...], nmode: int) -> torch.Tensor:
    """Trace out selected modes and insert an independent density matrix in their place."""
    if not isinstance(state, torch.Tensor) or state.ndim != 2 * nmode + 1:
        raise NotImplementedError('Source preparation requires Fock density matrices (basis=False, den_mat=True).')
    cutoff = state.shape[-1]
    rest = [wire for wire in range(nmode) if wire not in wires]
    reduced = partial_trace(state.reshape(-1, cutoff**nmode, cutoff**nmode), nmode, list(wires), cutoff)
    reduced = reduced.reshape(-1, cutoff ** len(rest), cutoff ** len(rest))
    density = density.to(device=state.device, dtype=state.dtype)
    combined = torch.einsum('bij,kl->bikjl', reduced, density).reshape([-1] + [cutoff] * (2 * nmode))
    order = rest + list(wires)
    row = [order.index(wire) + 1 for wire in range(nmode)]
    return combined.permute([0] + row + [wire + nmode for wire in row])


class Submodes(nn.Module):
    """Mode coefficients and squeezing ratios in a common orthogonal basis.

    The basis may describe temporal, spectral, polarization or transverse modes.
    Calibration data are fixed buffers. The first addressed mode sets the reference squeezing :math:`r`.
    Mode :math:`k` has :math:`r_k=r q_k`, where :math:`q_k` is ``relative_r[k]``.
    See https://arxiv.org/pdf/1012.0262v2 Eq.(5)-(7).

    Args:
        coefficients: A coefficient vector or matrix with orthogonal rows, normalized internally.
            Default: ``None`` (the common orthogonal basis)
        relative_r: Nonnegative squeezing ratios with a positive first entry, normalized by that entry.
            One entry per coefficient row, or per basis mode when coefficients are omitted.
            Required for multiple rows. Default: ``None``
    """

    def __init__(self, coefficients: Any = None, *, relative_r: Any = None) -> None:
        super().__init__()
        if coefficients is None and relative_r is None:
            raise ValueError('Specify coefficients or relative_r.')
        if relative_r is not None:
            relative_r = torch.as_tensor(relative_r)
            if not relative_r.is_floating_point():
                if relative_r.is_complex():
                    raise ValueError('relative_r must be real.')
                relative_r = relative_r.to(torch.get_default_dtype())
            if (
                relative_r.ndim != 1
                or not len(relative_r)
                or not torch.isfinite(relative_r).all()
                or (relative_r < 0).any()
                or relative_r[0] <= 0
            ):
                raise ValueError('relative_r must be finite, nonnegative and start with a positive reference.')
            relative_r = relative_r / relative_r[0]
            if not torch.isfinite(relative_r).all():
                raise ValueError('Squeezing ratios to the reference mode must be finite.')
        if coefficients is None:
            self.register_buffer('components', None)
        else:
            values = torch.as_tensor(coefficients)
            if not values.is_floating_point() and not values.is_complex():
                values = values.to(torch.get_default_dtype())
            if values.ndim == 1:
                values = values.unsqueeze(0)
            if values.ndim != 2 or min(values.shape) == 0 or not torch.isfinite(values).all():
                raise ValueError('coefficients must be a finite vector or matrix of orthogonal rows.')
            if (values.abs().amax(dim=-1) == 0).any():
                raise ValueError('Coefficient rows must be nonzero.')
            values = _normalize_coefficients(values)
            tol = 100 * torch.finfo(values.real.dtype).eps
            identity = torch.eye(len(values), dtype=values.dtype, device=values.device)
            if not torch.allclose(values @ values.mH, identity, atol=tol, rtol=tol):
                raise ValueError('Coefficient rows must be orthogonal before normalization.')
            if relative_r is None:
                if len(values) != 1:
                    raise ValueError('Specify relative_r for multiple coefficient rows.')
                relative_r = values.real.new_ones(1)
            if len(relative_r) != len(values):
                raise ValueError('relative_r must match the number of coefficient rows.')
            _register_real_components(self, values.detach(), False)
        self.register_buffer('relative_r', relative_r.detach().clone())
        # Fixed calibration topology is Python metadata, also usable inside vmap.
        self.supports = (
            tuple((k,) for k in range(len(relative_r)))
            if coefficients is None
            else tuple(tuple(row.nonzero().flatten().tolist()) for row in values.abs() != 0)
        )

    @classmethod
    def from_nbar(cls, nbar: Any, coefficients: Any = None) -> 'Submodes':
        r"""Infer squeezing ratios from absolute vacuum-seeded photon numbers corrected for loss.

        Vacuum input gives :math:`\bar n_k=\sinh^2 r_k`. The circuit sets the reference squeezing separately.
        See https://arxiv.org/pdf/1012.0262v2 Eq.(6) and Eq.(B.6).
        """
        nbar = torch.as_tensor(nbar)
        if nbar.is_complex() or nbar.ndim != 1 or not len(nbar) or not torch.isfinite(nbar).all():
            raise ValueError('nbar must be a finite real vector.')
        if (nbar < 0).any() or nbar[0] <= 0:
            raise ValueError('nbar must be nonnegative with a nonzero reference mode.')
        r = nbar.sqrt().asinh()
        return cls(coefficients, relative_r=r)

    @property
    def coefficients(self) -> torch.Tensor:
        """Normalized coefficient rows in the common orthogonal basis."""
        if self.components is None:
            eye = torch.eye(len(self.relative_r), device=self.relative_r.device, dtype=self.relative_r.dtype)
            return torch.complex(eye, torch.zeros_like(eye))
        return torch.view_as_complex(self.components.contiguous())

    @property
    def nsubmode(self) -> int:
        """Number of common orthogonal basis modes per spatial mode."""
        return len(self.relative_r) if self.components is None else self.components.shape[1]

    def mean_photon_weights(self, r: Any) -> torch.Tensor:
        r"""Return vacuum-generated photon fractions, including their zero-gain limit.

        See https://arxiv.org/pdf/1012.0262v2 Eq.(6) and Eq.(18).
        For modal squeezings :math:`r_k`, the fractions are :math:`p_k=\sinh^2 r_k/\sum_j\sinh^2 r_j`.
        """
        r = torch.as_tensor(r, device=self.relative_r.device, dtype=self.relative_r.dtype).unsqueeze(-1)
        denominator = torch.where(r == 0, torch.ones_like(r), r.sinh())
        amplitudes = torch.where(r == 0, self.relative_r, (r * self.relative_r).sinh() / denominator)
        photons = amplitudes.square()
        return photons / photons.sum(-1, keepdim=True)

    def effective_mode_number(self, r: Any) -> torch.Tensor:
        """Return the inverse squared photon-fraction sum at reference squeezing :math:`r`.

        See https://arxiv.org/pdf/1012.0262v2 Eq.(17)-(19).
        This finite-gain intensity mode number approaches the Schmidt number at low gain.
        """
        return self.mean_photon_weights(r).square().sum(-1).reciprocal()


class _CatSource(nn.Module):
    """Build the two coherent components of a Bargmann cat on each pass."""

    def __init__(self, r: Any, theta: Any, p: Any) -> None:
        super().__init__()
        for name, value in [('r', r), ('theta', theta), ('p', p)]:
            if value is None:
                value = torch.rand(()) * (1 if name == 'r' else 2 * torch.pi)
            value = torch.as_tensor(value)
            if value.numel() != 1 or value.is_complex() or not bool(torch.isfinite(value).all()):
                raise ValueError(f'{name} must be a finite real scalar.')
            if isinstance(value, nn.Parameter):
                self.register_parameter(name, value)
            else:
                self.register_buffer(name, value)

    def forward(self, state: BargmannState) -> BargmannState:
        """Prepare a normalized ket at the circuit precision, keeping trainable controls live."""
        r, theta, p = (x.to(state.mat_a.real).reshape(()) for x in (self.r, self.theta, self.p))
        alpha = torch.complex(r * theta.cos(), r * theta.sin())
        phase, _, norm = _cat_overlap(r.square(), p)
        # Normalized coherent components of a weak odd cat cancel to order 1/norm.
        if bool(norm < math.sqrt(torch.finfo(r.dtype).eps)):
            raise ValueError(
                'Cat coherence cancellation exceeds the kernel precision. Use a larger r or higher precision.'
            )
        if bool(r.square() / 2 >= -math.log(torch.finfo(r.dtype).tiny)):
            raise ValueError('Cat displacement exceeds the kernel precision. Use a smaller r or higher precision.')
        c = torch.stack([alpha.new_ones(()), phase.conj()]) * ((-r.square() / 2).exp() / (2 * norm).sqrt())
        b = torch.stack([alpha, -alpha])
        kernel = BargmannPolyExp._from_tensors(alpha.new_zeros(1, 2, 1, 1), b[None, :, None], c[None])
        return BargmannState(kernel, cutoff=state.cutoff)


class _GridSource(nn.Module):
    """Rebuild a differentiable grid ket from its controls on each circuit pass."""

    def __init__(self, angles: tuple | None, epsilon: Any, env_cutoff: float | None) -> None:
        super().__init__()
        self.options = {} if env_cutoff is None else {'env_cutoff': env_cutoff}
        controls = {'epsilon': epsilon}
        if angles is not None:
            controls['theta'], controls['phi'] = angles
        for name, value in controls.items():
            if value is None and name != 'epsilon':
                # Circuit angles are sampled once, including when only damping is trained.
                value = torch.rand(()) * 2 * torch.pi
            if isinstance(value, nn.Parameter):
                self.register_parameter(name, value)
            else:
                if not isinstance(value, torch.Tensor):
                    value = torch.as_tensor(value, dtype=torch.double)
                self.register_buffer(name, value)
        # The grid constructors default to double even when their controls are float.
        self.register_buffer('_precision', torch.ones((), dtype=torch.double), persistent=False)

    def _apply(self, fn: Any, recurse: bool = True) -> '_GridSource':
        # Match GKPStateBargmann(...).float(): round the prepared ket, keeping external
        # controls at their input precision. Optimizer parameters follow normal module casts.
        controls = [value for name, value in self.named_buffers() if name != '_precision']
        device = fn(self._precision.new_empty(0, dtype=torch.float)).device

        def convert(value: torch.Tensor) -> torch.Tensor:
            if device.type == 'mps' and value.dtype == torch.double:
                return fn(value.float())
            if any(value is control for control in controls):
                return value.to(device)
            return fn(value)

        return super()._apply(convert, recurse)

    def forward(self, state: BargmannState) -> BargmannState:
        """Prepare a fresh ket with the input state's readout cutoff."""
        return self.build(state.cutoff)

    def build(self, cutoff: int) -> BargmannState:
        """Apply the standalone constructor at the requested output precision."""
        device = self._precision.device
        if device.type == 'mps':
            device = torch.device('cpu')
        epsilon = self.epsilon.to(device)
        if hasattr(self, 'theta'):
            grid = GKPStateBargmann(self.theta.to(device), self.phi.to(device), epsilon, cutoff=cutoff, **self.options)
        else:
            grid = QunaughtStateBargmann(epsilon, cutoff=cutoff, **self.options)
        return grid.to(self._precision)


class _TrainableGrid(BargmannState):
    """Initial ket for validating a trainable grid and inspecting its precision before source registration."""

    def __init__(self, *angles: Any, epsilon: Any, cutoff: int, env_cutoff: float | None = None) -> None:
        source = _GridSource(angles or None, epsilon, env_cutoff)
        with torch.no_grad():
            super().__init__(source.build(cutoff), cutoff=cutoff)
        self.source = source


class ThermalSource(nn.Module):
    r"""Thermal input preparation.

    Each selected input is replaced by an independent thermal state before all gates.
    For mean photon number :math:`\bar n`, its covariance is :math:`(2\bar n+1)\hbar I/(4\kappa^2)`.
    ``HardwareModel.input().submodes()`` selects the occupied mode. Other basis modes remain vacuum.
    Fock preparation requires density matrices and retains the unnormalized cutoff projection,
    with trace :math:`1-[\bar n/(1+\bar n)]^C` per mode at cutoff :math:`C`.
    The internal parameter is :math:`\sqrt{\bar n}`.
    Bargmann preparation uses the kernel of the thermal density operator with ``den_mat=True``.
    See https://arxiv.org/pdf/1110.3234v1 Eq.(27).

    Args:
        nbar: The mean thermal photon number. Specify exactly one of ``nbar`` and ``purity``. Default: ``None``
        purity: The single-mode purity :math:`1/(2\bar n+1)` in :math:`(0,1]`. Default: ``None``
        requires_grad: Whether the parameter is ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        nbar: float | torch.Tensor | None = None,
        *,
        purity: float | torch.Tensor | None = None,
        requires_grad: bool = False,
    ) -> None:
        super().__init__()
        if (nbar is None) == (purity is None):
            raise ValueError('Specify exactly one of nbar and purity.')
        value = torch.as_tensor(nbar if purity is None else purity)
        if not value.is_floating_point():
            if value.is_complex():
                raise ValueError('Thermal source parameters must be real.')
            value = value.to(torch.get_default_dtype())
        if value.numel() != 1 or not torch.isfinite(value).all():
            raise ValueError('Thermal source parameters must be finite scalars.')
        if purity is not None:
            if (value <= 0).any() or (value > 1).any():
                raise ValueError('purity must be in (0, 1].')
            value = (value.reciprocal() - 1) / 2
        elif (value < 0).any():
            raise ValueError('nbar must be nonnegative.')
        amplitude = value.reshape(()).sqrt()
        if requires_grad:
            self.register_parameter('amplitude', nn.Parameter(amplitude))
        else:
            self.register_buffer('amplitude', amplitude)

    @property
    def nbar(self) -> torch.Tensor:
        """Mean thermal photon number before Fock truncation."""
        return self.amplitude.square()

    @property
    def purity(self) -> torch.Tensor:
        """Single-mode purity before Fock truncation."""
        return (2 * self.nbar + 1).reciprocal()

    def forward(self, state: Any, run: '_HardwareRun') -> Any:
        """Reset selected modes to independent thermal states."""
        if run.backend == 'bargmann':
            nbar = self.nbar.to(state.mat_a.real)
            q = (nbar / (1 + nbar)).reshape(()) + 0j
            zero = torch.zeros_like(q)
            mat_a = torch.stack([zero, q, q, zero]).reshape(2, 2)
            kernel = _gaussian_bargmann(mat_a, mat_a.new_zeros(2), (1 + nbar).reciprocal().to(q.dtype))
            thermal = BargmannState(kernel, den_mat=True, cutoff=state.cutoff)
            for wire in run.wires:
                state = state._replace_modes([wire], thermal)
            return state
        if run.backend in ('gaussian', 'bosonic'):
            cov, mean = state[:2]
            nmode = cov.shape[-1] // 2
            mask = cov.new_ones(2 * nmode)
            mask[list(run.wires) + [wire + nmode for wire in run.wires]] = 0
            vacuum = dqp.hbar / (4 * dqp.kappa**2)
            noise = torch.diag((1 - mask) * vacuum * (2 * self.nbar.to(cov) + 1))
            return [cov * mask[:, None] * mask[None, :] + noise, mean * mask[:, None]] + state[2:]
        if run.backend != 'fock' or run.basis:
            raise NotImplementedError(
                'ThermalSource supports Gaussian and Bosonic states, Fock density matrices and '
                'Bargmann kernels of density operators.'
            )
        cutoff = state.shape[-1]
        nbar = self.nbar.to(state.real)
        q = nbar / (1 + nbar)
        density = torch.diag(q ** torch.arange(cutoff, device=state.device) / (1 + nbar))
        for wire in run.wires:
            state = _replace_fock_modes(state, density, (wire,), run.nmode)
        return state


class SinglePhotonSource(nn.Module):
    r"""Pure or mixed single-photon input in an orthogonal basis.

    ``QumodeCircuit.single_photon`` prepares independent spatial inputs before all gates.
    A mixed single photon requires ``den_mat=True`` (and ``basis=False`` on Fock).
    For a Fock density matrix or the Bargmann kernel of a density operator, preparation traces out the
    selected modes and inserts the single photon. Fock ket tensors and Bargmann kets require vacuum there.
    Specify at most one of ``coefficients``, ``density_matrix`` and ``factor``.
    Trainable parameters are the real and imaginary components of the coefficients or factor.
    A supplied density matrix is first factorized.
    See https://arxiv.org/pdf/1909.04294v2 Eq.(1)-(2) for the corresponding spectral representation.

    Args:
        density_matrix: The trace-one density matrix with shape ``(nsubmode, nsubmode)``. Default: ``None``
        coefficients: The coefficient vector in the common orthogonal basis, normalized internally.
            Default: ``None`` (the first basis mode when no state is specified)
        factor: A nonzero matrix :math:`F` of shape ``(nsubmode, rank)`` defining
            :math:`\rho=FF^\dagger/\operatorname{Tr}(FF^\dagger)`. Default: ``None``
        requires_grad: Whether the parameters are ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
    """

    def __init__(
        self,
        density_matrix: Any = None,
        *,
        coefficients: Any = None,
        factor: Any = None,
        requires_grad: bool = False,
    ) -> None:
        super().__init__()
        if sum(value is not None for value in (density_matrix, coefficients, factor)) > 1:
            raise ValueError('Specify only one of coefficients, density_matrix and factor.')
        self.is_pure = density_matrix is None and factor is None
        if self.is_pure:
            coefficients = torch.as_tensor([1.0] if coefficients is None else coefficients)
            if coefficients.ndim != 1:
                raise ValueError('coefficients must be a nonzero vector.')
            factor = coefficients[:, None]
        values = torch.as_tensor(density_matrix if factor is None else factor)
        if not values.is_floating_point() and not values.is_complex():
            values = values.to(torch.get_default_dtype())
        if values.ndim != 2 or min(values.shape) == 0 or not torch.isfinite(values).all():
            raise ValueError('The single-photon state must be a finite nonempty matrix.')
        if factor is None:
            if values.requires_grad:
                raise ValueError('Use factor for differentiable mixed inputs, or requires_grad=True to train a source.')
            tol = 100 * torch.finfo(values.real.dtype).eps
            if values.shape[0] != values.shape[1] or not torch.allclose(values, values.mH, atol=tol, rtol=tol):
                raise ValueError('density_matrix must be Hermitian.')
            eigenvalues, eigenvectors = torch.linalg.eigh(values)
            if (eigenvalues < -tol).any() or not torch.allclose(
                values.trace().real, values.real.new_tensor(1), atol=tol, rtol=tol
            ):
                raise ValueError('density_matrix must be positive semidefinite with trace one.')
            values = eigenvectors * eigenvalues.clamp_min(0).sqrt()
        if not values.norm() > 0:
            raise ValueError('factor must be nonzero.')
        _register_real_components(self, values, requires_grad)

    @property
    def coefficients(self) -> torch.Tensor:
        """Normalized coefficients of a pure single photon in the common orthogonal basis."""
        if not self.is_pure:
            raise ValueError('A mixed single-photon state has no single coefficient vector.')
        vector = torch.view_as_complex(self.components.contiguous())[:, 0]
        return _normalize_coefficients(vector)

    @property
    def density_matrix(self) -> torch.Tensor:
        """Normalized density matrix on the single-photon orthogonal basis."""
        factor = torch.view_as_complex(self.components.contiguous())
        factor = _normalize_coefficients(factor.flatten()).reshape_as(factor)
        return factor @ factor.mH

    @property
    def purity(self) -> torch.Tensor:
        r"""Single-photon purity, equal to HOM visibility for two independent identical sources.

        See https://arxiv.org/pdf/1909.04294v2 Eq.(3). Integrating over frequencies and mixing the inputs gives
        :math:`P_{\rm coinc}=[1-\operatorname{Tr}(\rho_a\rho_b)]/2` for an ideal balanced beam splitter.
        """
        density = self.density_matrix
        return (density @ density).diagonal().sum().real

    def forward(self, state: Any, run: '_HardwareRun') -> Any:
        """Prepare one photon in the specified state across the selected orthogonal basis modes."""
        if run.backend == 'bargmann':
            # One derivative produces sum_k u_k z_k. Each column of a mixed factor
            # contributes the outer product of that ket and its conjugate.
            factor = torch.view_as_complex(self.components.contiguous())
            factor = _normalize_coefficients(factor.flatten()).reshape_as(factor).to(state.mat_a)
            nmode, rank = len(run.wires), factor.shape[1]
            if factor.shape[0] > nmode or not state.den_mat and not self.is_pure:
                raise ValueError('The Bargmann input needs the full source basis and den_mat=True for mixed photons.')
            naux = 2 if state.den_mat else 1
            nfree = nmode * naux
            cross = factor.new_zeros(rank, nfree, naux)
            cross[:, : factor.shape[0], 0] = factor.mT
            if state.den_mat:
                cross[:, nmode : nmode + factor.shape[0], 1] = factor.mH
            matrix = factor.new_zeros(1, rank, nfree + naux, nfree + naux)
            matrix[..., :nfree, nfree:] = cross
            matrix[..., nfree:, :nfree] = cross.mT
            coeff = factor.new_zeros(1, rank, *([2] * naux))
            coeff[(...,) + (1,) * naux] = 1
            photon = state._new(BargmannPolyExp._from_tensors(matrix, torch.zeros_like(matrix[..., 0]), coeff))
            return state._replace_modes(list(run.wires), photon)
        if run.backend != 'fock' or run.basis:
            raise NotImplementedError('SinglePhotonSource requires Fock density matrices (basis=False, den_mat=True).')
        density = self.density_matrix
        if len(run.wires) < density.shape[-1]:
            raise ValueError('The selected wire group must contain the single-photon submode basis.')
        cutoff = state.shape[-1]
        if cutoff < 2:
            raise ValueError('A single-photon source requires cutoff >= 2.')
        nsubmode = len(run.wires)
        # Occupations |1_k> have these flattened indices; all other submodes stay in vacuum.
        indices = torch.tensor([cutoff ** (nsubmode - i - 1) for i in range(len(density))], device=density.device)
        fock_density = density.new_zeros(cutoff**nsubmode, cutoff**nsubmode)
        fock_density = fock_density.index_put((indices[:, None], indices[None, :]), density)
        return _replace_fock_modes(state, fock_density, run.wires, run.nmode)
