"""Photonic measurements"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.special import factorial
from torch import nn, vmap
from torch.distributions.multivariate_normal import MultivariateNormal
from torch.utils._pytree import tree_iter

import deepquantum.photonic as dqp

from ..utils import _as_real_tensor, _default_complex_dtype, _tensor_from_values
from .bargmann import _project_homodyne
from .channel import PhotonLoss
from .gate import Displacement, PhaseShift
from .operation import Operation, evolve_den_mat, evolve_state
from .qmath import sample_homodyne_fock, sample_reject_bosonic
from .state import BargmannState, FockStateBosonic
from .utils import _basis_wires, _chunk_capacity


def _quadrature_records(samples: Any, dtype: torch.dtype) -> torch.Tensor:
    """Keep Python readings at circuit precision and tensor entries on the autograd graph."""
    # Validate before a real cast, which can silently drop imaginary parts of NumPy scalars.
    if any(x.is_complex() if isinstance(x, torch.Tensor) else np.iscomplexobj(x) for x in tree_iter(samples)):
        raise ValueError('samples must contain real quadrature outcomes.')
    if isinstance(samples, (list, tuple, float)):
        return _tensor_from_values(samples, dtype)
    return torch.as_tensor(samples)


class Generaldyne(Operation):
    r"""General-dyne measurement.

    A finite seed covariance specifies a Gaussian POVM with x and p outcomes.
    ``cov_m=None`` selects the ideal x-homodyne limit, with one outcome per mode.

    Args:
        cov_m: The seed covariance in ``xxpp`` order and the input state's quadrature units.
            The vacuum seed is :math:`\hbar I/(4\kappa^2)`. Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        name: The name of the measurement. Default: ``'Generaldyne'``
    """

    def __init__(
        self,
        cov_m: Any = None,
        nmode: int = 1,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        name: str = 'Generaldyne',
    ) -> None:
        self.nmode = nmode
        if wires is None:
            wires = list(range(nmode))
        wires = self._convert_indices(wires)
        nwire = len(wires)
        if cutoff is None:
            cutoff = 2
        super().__init__(name=name, nmode=nmode, wires=wires, cutoff=cutoff, den_mat=den_mat)
        if cov_m is not None:
            if not isinstance(cov_m, torch.Tensor):
                cov_m = _as_real_tensor(cov_m).reshape(2 * nwire, 2 * nwire)
            assert cov_m.shape[-2] == cov_m.shape[-1] == 2 * nwire, 'The size of cov_m does not match the wires'
        self.register_buffer('cov_m', cov_m)
        self.samples = None

    @staticmethod
    def _format_samples(samples: Any, reference: torch.Tensor, nobs: int) -> torch.Tensor:
        """Validate one row of real quadrature outcomes per batch item."""
        values = _quadrature_records(samples, reference.real.dtype)
        batch = reference.shape[0]
        shape = (batch, nobs)
        valid = values.shape == shape
        if values.ndim < 2:
            valid = (batch == 1 or nobs == 1) and values.numel() == batch * nobs
        if not valid:
            raise ValueError(f'samples must have shape {shape}, got {tuple(values.shape)}.')
        return values.to(reference.real).reshape(shape)

    def _condition(
        self, x: list[torch.Tensor], observed: list[int], noise_cov: Any, samples: Any = None
    ) -> list[torch.Tensor]:
        """Condition Gaussian components on the observed quadratures."""
        cov, mean = x[:2]
        wires = torch.tensor(self.wires, device=cov.device)
        mode_indices = torch.cat([wires, wires + self.nmode])
        indices = torch.arange(2 * self.nmode, device=cov.device)
        rest = indices[~torch.isin(indices, mode_indices)]
        observed = torch.tensor(observed, device=cov.device)
        nobs = len(observed)
        cov_b = cov[..., observed[:, None], observed]
        cov_ab = cov[..., rest[:, None], observed]
        mean_b = mean[..., observed, :]
        cov_t = cov_b + noise_cov
        if nobs == 1:
            gain = cov_ab / cov_t
        else:
            factor = torch.linalg.cholesky(cov_t)
            gain = torch.cholesky_solve(cov_ab.mT, factor).mT
        conditional_cov = cov[..., rest[:, None], rest] - gain @ cov_ab.mT
        if samples is None:
            if len(x) == 2:
                samples = MultivariateNormal(mean_b.squeeze(-1), cov_t).sample()
            else:
                samples = sample_reject_bosonic(cov_b, mean_b, x[2], noise_cov, 1)[:, 0]
        else:
            samples = self._format_samples(samples, mean, nobs)
        self.samples = samples
        outcome = samples.unsqueeze(-1)
        if len(x) == 3:
            outcome = outcome.unsqueeze(-3)
        delta = outcome - mean_b
        conditional_mean = mean[..., rest, :] + gain.to(mean.dtype) @ delta
        vacuum = dqp.hbar / (4 * dqp.kappa**2)
        cov_out = conditional_cov.new_ones(cov.shape[:-1]).diag_embed() * vacuum
        cov_out[..., rest[:, None], rest] = conditional_cov
        mean_out = conditional_mean.new_zeros(mean.shape)
        mean_out[..., rest, :] = conditional_mean
        if len(x) == 2:
            return [cov_out, mean_out]
        # Complex Gaussian likelihoods include the interference between components.
        if nobs == 1:
            exponent = delta.square() / cov_t
            logdet = cov_t.squeeze(-2, -1).log()
        else:
            standardized_delta = torch.linalg.solve_triangular(factor.to(mean.dtype), delta, upper=False)
            exponent = standardized_delta.square().sum(-2, keepdim=True)
            logdet = 2 * factor.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        likelihood = torch.exp(-(exponent.squeeze(-2, -1) + logdet) / 2)
        weight = x[2] * likelihood
        weight = weight / weight.sum(-1, keepdim=True)
        return [cov_out, mean_out, weight]

    def forward(self, x: list[torch.Tensor], samples: Any = None) -> list[torch.Tensor]:
        """Perform a forward pass for Gaussian (Bosonic) states.

        See Quantum Continuous Variables: A Primer of Theoretical Methods (2024)
        by Alessio Serafini Eq.(5.143) and Eq.(5.144) in page 121

        For Bosonic state, see https://arxiv.org/abs/2103.05530 Eq.(35-37)

        Args:
            x: The Gaussian (Bosonic) state.
            samples: The measurement outcomes with one row per batch item, in ``xxpp`` order.
                With ``cov_m=None``, each row contains only x outcomes. Default: ``None``
        """
        if self.cov_m is None:
            observed = self.wires
            noise_cov = x[0].new_zeros(len(observed), len(observed))
        else:
            observed = self.wires + [wire + self.nmode for wire in self.wires]
            noise_cov = self.cov_m
        return self._condition(x, observed, noise_cov, samples)


@torch.no_grad()
def _sample_bargmann_quadrature(
    state: BargmannState, wire: int, coefficients: torch.Tensor, phi: torch.Tensor, shots: int
) -> torch.Tensor:
    """Draw a quadrature of one LO mode without a Fock or position cutoff, in shot-major order."""
    from .submode import SubmodeResult, _bargmann_lo_state

    d = coefficients.numel()
    ports = SubmodeResult(state, state.nmode // d, d, 'bargmann', state.den_mat, False)
    marginal = _bargmann_lo_state(ports, [wire], coefficients)
    cov, mean = marginal.quadrature_moments(phi=phi)
    center = mean.flatten()
    if marginal.polyexp.nlin == 1 and marginal.polyexp.naux == 0:
        return torch.normal(center.repeat(shots), cov.flatten().sqrt().repeat(shots))

    # For a normalized position density f and [q,p]=2iv, Cauchy-Schwarz on the
    # wavefunction derivative gives integral |f'| <= sigma_p/v = 2H. Thus f <= H.
    # On the outward tail, the same bound includes sqrt(tail mass). Markov's
    # inequality gives f(mu+t) <= 2H sqrt(E[(q-mu)^4]) / t^2. These bounds also
    # hold for mixed states, by applying Cauchy-Schwarz to a purification.
    v = dqp.hbar / (4 * dqp.kappa**2)
    conjugate, _ = marginal.quadrature_moments(phi=phi + torch.pi / 2)
    height = conjugate.flatten().sqrt() / (2 * v)
    fourth = marginal.quadrature_moments(phi=phi, powers=[(4,)], centered=True)
    radius = (4 * fourth.flatten()).pow(0.25)
    if not bool(((height > 0) & (radius > 0) & torch.isfinite(height * radius)).all()):
        raise ValueError('Invalid quadrature moments for Homodyne sampling.')
    phase = torch.complex(phi.cos(), -phi.sin()).reshape(1)
    normalized = marginal.to_dm()._normalize(marginal.norm())
    pdf, exponent = _project_homodyne(normalized.polyexp, [0], phase, center.new_tensor(v**0.5), True)
    item_bytes = sum(x[0].numel() * x.element_size() for x in (pdf.mat_a, pdf.vec_b, pdf.coeff_c))
    capacity = _chunk_capacity(center.device, 4 * item_bytes)
    # Equal masses in a uniform core and reciprocal tails. Keep the first
    # accepted draw for each pending shot, including repeated batch rows.
    batch = center.numel()
    result = center.new_empty(shots * batch)
    pending = torch.arange(len(result), device=center.device)
    for _ in range(4096):
        width = max(1, min(16, capacity // len(pending)))
        rows = (pending % batch).repeat_interleave(width)
        u, choice, accept = torch.rand((3, len(rows)), dtype=center.dtype, device=center.device)
        u = 1 - u
        tail = choice >= 0.5
        sign = torch.where(choice.remainder(0.5) < 0.25, -1, 1)
        trial = center[rows] + radius[rows] * sign * torch.where(tail, u.reciprocal(), u)
        bound = height[rows] * torch.where(tail, u.square(), 1.0)
        density = torch.cat(
            [
                pdf._substitute_last(trial[s : s + capacity] / v**0.5, exponent, rows[s : s + capacity]).evaluate().real
                for s in range(0, len(rows), capacity)
            ]
        )
        density = density.to(center)
        tol = 200 * torch.finfo(center.dtype).eps * height[rows]
        if not bool(((density >= -tol) & (density <= bound + tol)).all()):
            raise ValueError('Invalid quadrature density for Homodyne sampling. Check the state and precision.')
        valid = (accept * bound < density).reshape(-1, width)
        found, first = valid.int().max(-1)
        found = found.bool()
        result[pending[found]] = trial.reshape(-1, width)[found, first[found]]
        pending = pending[~found]
        if not len(pending):
            return result
    raise RuntimeError('Homodyne rejection sampling did not converge.')


@dataclass(frozen=True)
class _HomodyneSettings:
    """One calibrated quadrature angle and affine Gaussian readout per spatial port."""

    phi: torch.Tensor
    scale: torch.Tensor
    bias: torch.Tensor
    variance: torch.Tensor

    def _lo_rows(self, coefficients: torch.Tensor) -> torch.Tensor:
        """Complex annihilation coefficients for the rotated and scaled LO quadratures."""
        phase = torch.complex(self.phi.cos(), -self.phi.sin())
        return coefficients.conj() * (phase * self.scale)[:, None]

    def measure_bargmann(
        self,
        state: BargmannState,
        wires: list[int],
        coefficients: torch.Tensor,
        samples: torch.Tensor | None,
        *,
        shots: int = 1,
        conditional: bool = True,
    ) -> tuple[BargmannState | None, torch.Tensor]:
        """Sample or condition on calibrated records, removing each measured port and its basis modes."""
        d = coefficients.shape[1]
        vacuum = dqp.hbar / (4 * dqp.kappa**2)
        std = (self.scale.square() * vacuum + self.variance).sqrt()
        u = self._lo_rows(coefficients) * (vacuum**0.5 / std)[:, None]
        mixed = d > 1 or self.variance.requires_grad or bool((self.variance != 0).any())
        remaining = list(range(state.nmode // d))
        records = []
        for i, wire in enumerate(wires):
            position = remaining.index(wire)
            remaining.remove(wire)
            if samples is None:
                with torch.no_grad():
                    q = _sample_bargmann_quadrature(state, position, coefficients[i], self.phi[i], shots)
                    value = self.scale[i] * q + self.bias[i]
                    if bool(self.variance[i] > 0):
                        value += torch.randn_like(q) * self.variance[i].sqrt()
                records.append(value)
                if not conditional and i == len(wires) - 1:
                    return None, torch.stack(records, -1)
                if shots > 1:
                    state = state._select_batch(
                        torch.arange(state.polyexp.batch_size, device=state.device).repeat(shots)
                    )
                    shots = 1
            else:
                value = samples[:, i]
            if mixed:
                state = state.to_dm()
            modes = list(range(position * d, (position + 1) * d))
            source = state.polyexp
            projected, exponent = _project_homodyne(source, modes, u[i], std[i], state.den_mat)
            conditioned = projected._substitute_last(
                (value - self.bias[i]) / std[i], exponent, keep_scale=source.log_scale is not None
            )
            state = state._new(conditioned.to(dtype=state.dtype).to(device=state.device))
        return state, torch.stack(records, -1) if samples is None else samples

    def measure_gaussian(
        self,
        state: list[torch.Tensor],
        wires: list[int],
        coefficients: torch.Tensor,
        samples: torch.Tensor | None,
        *,
        shots: int = 1,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Regress on a joint LO measurement, resetting every measured spatial port to vacuum."""
        cov, mean = state
        d = coefficients.shape[-1]
        n = cov.shape[-1] // 2
        rows = coefficients.new_zeros(len(wires), n)
        modes = _basis_wires(wires, d)
        rows[:, modes] = torch.block_diag(*self._lo_rows(coefficients).unbind())
        projection = torch.cat([rows.real, -rows.imag], -1)
        cross = cov @ projection.mT
        var = projection @ cross + self.variance.diag()
        center = (projection @ mean).squeeze(-1) + self.bias
        distribution = MultivariateNormal(center, var)
        if samples is None:
            samples = distribution.sample((shots,)).flatten(0, 1)
        records = samples.reshape(shots, -1, len(wires))
        density = distribution.log_prob(records).exp().flatten()
        regression = torch.cholesky_solve(cross.mT, distribution.scale_tril).mT
        cov = cov - regression @ cross.mT
        mean = mean + regression @ (records - center)[..., None]
        reset = torch.zeros(2 * n, dtype=torch.bool, device=cov.device)
        reset[modes + [m + n for m in modes]] = True
        cov = cov.masked_fill(reset[:, None] | reset[None], 0) + torch.diag(
            reset.to(cov) * (dqp.hbar / (4 * dqp.kappa**2))
        )
        mean = mean.masked_fill(reset[:, None], 0)
        return [cov.repeat(shots, 1, 1), mean.flatten(0, 1)], samples, density


class Homodyne(Generaldyne):
    r"""Homodyne measurement of :math:`x\cos\phi+p\sin\phi`.

    This is the infinitely squeezed limit of general-dyne measurement.
    Only the measured quadrature conditions the remaining state.
    See https://arxiv.org/pdf/1110.3234 Eq.(63-64).

    Args:
        phi: The homodyne measurement angle. Default: ``None``
        nmode: The number of modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        den_mat: Whether to use density matrix representation. Default: ``False``
        requires_grad: Whether the parameter is ``nn.Parameter`` or ``buffer``.
            Default: ``False`` (which means ``buffer``)
        name: The name of the measurement. Default: ``'Homodyne'``
    """

    def __init__(
        self,
        phi: Any = None,
        nmode: int = 1,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
        name: str = 'Homodyne',
    ) -> None:
        self.nmode = nmode
        if wires is None:
            wires = [0]
        wires = self._convert_indices(wires)
        super().__init__(cov_m=None, name=name, nmode=nmode, wires=wires, cutoff=cutoff, den_mat=den_mat)
        assert len(self.wires) == 1, f'{self.name} must act on one mode'
        self.requires_grad = requires_grad
        self.init_para(inputs=phi)
        self.npara = 1

    def inputs_to_tensor(self, inputs: Any = None) -> torch.Tensor:
        """Convert inputs to torch.Tensor."""
        if inputs is None:
            inputs = torch.rand(len(self.wires)) * 2 * torch.pi
        inputs = _as_real_tensor(inputs).reshape(-1)
        assert len(inputs) == len(self.wires)
        return inputs

    def init_para(self, inputs: Any = None) -> None:
        """Initialize the parameters."""
        phi = self.inputs_to_tensor(inputs)
        if self.requires_grad:
            self.phi = nn.Parameter(phi)
        else:
            self.register_buffer('phi', phi)

    def op_fock(self, x: torch.Tensor, samples: Any = None) -> torch.Tensor:
        """Perform a forward pass for Fock state tensors."""
        r = PhaseShift(inputs=-self.phi, nmode=self.nmode, wires=self.wires, cutoff=self.cutoff, den_mat=self.den_mat)
        if samples is None:
            # (batch, 1, 1)
            samples = sample_homodyne_fock(r(x), self.wires[0], self.nmode, self.cutoff, 1, self.den_mat)
        else:
            samples = self._format_samples(samples, x, 1).unsqueeze(-2)
        self.samples = samples.squeeze(-2)  # with dimension \sqrt{m\omega\hbar}
        # projection operator as single gate
        vac_state = x.new_zeros(self.cutoff)  # (cutoff)
        vac_state[0] = 1
        inf_sqz_vac = torch.zeros_like(vac_state)  # (cutoff)
        orders = torch.arange(np.ceil(self.cutoff / 2), dtype=x.real.dtype, device=x.device)
        orders_cpu = orders.cpu()
        fac_2n = torch.tensor(factorial(2 * orders_cpu), dtype=orders.dtype, device=orders.device)
        fac_n = torch.tensor(factorial(orders_cpu), dtype=orders.dtype, device=orders.device)
        inf_sqz_vac[::2] = (-0.5) ** orders * fac_2n**0.5 / fac_n  # unnormalized
        alpha = self.samples * dqp.kappa / dqp.hbar**0.5
        d = Displacement(cutoff=self.cutoff)
        d_mat = vmap(d.get_matrix_state, in_dims=(0, None))(alpha, 0)  # (batch, cutoff, cutoff)
        r = PhaseShift(inputs=self.phi, nmode=1, wires=0, cutoff=self.cutoff)
        eigenstate = r(evolve_state(inf_sqz_vac.unsqueeze(0), d_mat, 1, [0], self.cutoff))  # (batch, cutoff)
        project_op = vmap(torch.outer, in_dims=(None, 0))(vac_state, eigenstate.conj())  # (batch, cutoff, cutoff)
        if self.den_mat:  # (batch, 1, [cutoff] * 2 * nmode)
            evolve = vmap(evolve_den_mat, in_dims=(0, 0, None, None, None))
        else:  # (batch, 1, [cutoff] * nmode)
            evolve = vmap(evolve_state, in_dims=(0, 0, None, None, None))
        x = evolve(x.unsqueeze(1), project_op, self.nmode, self.wires, self.cutoff).squeeze(1)
        # normalization
        if self.den_mat:
            norm = vmap(torch.trace)(x.reshape(-1, self.cutoff**self.nmode, self.cutoff**self.nmode))  # (batch)
            x = x / norm.reshape([-1] + [1] * 2 * self.nmode)
        else:
            norm = (x.reshape(-1, self.cutoff**self.nmode).abs() ** 2).sum(-1) ** 0.5  # (batch)
            x = x / norm.reshape([-1] + [1] * self.nmode)
        return x

    def op_cv(self, x: list[torch.Tensor], samples: Any = None, noise_var: Any = None) -> list[torch.Tensor]:
        """Perform a forward pass for Gaussian (Bosonic) states."""
        r = PhaseShift(inputs=-self.phi, nmode=self.nmode, wires=self.wires, cutoff=self.cutoff)
        cov, mean = x[:2]
        cov, mean = r([cov, mean])
        noise_cov = cov.new_zeros(1, 1) if noise_var is None else noise_var
        return self._condition([cov, mean] + x[2:], self.wires, noise_cov, samples)

    def forward(
        self, x: torch.Tensor | list[torch.Tensor], samples: Any = None, *, noise_var: Any = None
    ) -> torch.Tensor | list[torch.Tensor]:
        """Perform a forward pass conditioned on a quadrature outcome.

        Gaussian noise convolves the quadrature POVM. For Fock states this requires
        ``den_mat=True`` and uses equivalent loss followed by outcome rescaling.
        See https://arxiv.org/pdf/quant-ph/0610116v2 Eq.(12).

        Args:
            x: The Fock state tensor or Gaussian (Bosonic) state.
            samples: The measured quadrature values with shape ``(batch, 1)``, before readout gain and bias.
                A scalar is also accepted for a single batch item. Default: ``None``
            noise_var: The Gaussian noise variance in quadrature units squared. Default: ``None``
        """
        if isinstance(x, torch.Tensor):
            if noise_var is not None:
                if not self.den_mat:
                    raise NotImplementedError('Noisy conditional Fock homodyne requires den_mat=True.')
                noise_var = torch.as_tensor(noise_var, dtype=x.real.dtype, device=x.device)
                vacuum = dqp.hbar / (4 * dqp.kappa**2)
                t = vacuum / (vacuum + noise_var)
                loss = PhotonLoss(t, self.nmode, self.wires, self.cutoff, convention='t')
                scaled = None if samples is None else self._format_samples(samples, x, 1) * t.sqrt()
                result = self.op_fock(loss(x), scaled)
                self.samples = self.samples / t.sqrt()
                return result
            return self.op_fock(x, samples)
        elif isinstance(x, list):
            return self.op_cv(x, samples, noise_var)

    def extra_repr(self) -> str:
        return f'wires={self.wires}, phi={self.phi.item()}'


class GeneralBosonic(Operation):
    """General Bosonic measurement.

    Args:
        cov: The covariance matrices for the general Bosonic measurement.
        weight: The weights for the general Bosonic measurement.
        nmode: The number of modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        name: The name of the measurement. Default: ``'GeneralBosonic'``
    """

    def __init__(
        self,
        cov: Any,
        weight: Any,
        nmode: int = 1,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        name: str = 'GeneralBosonic',
    ) -> None:
        self.nmode = nmode
        if wires is None:
            wires = list(range(nmode))
        wires = self._convert_indices(wires)
        nwire = len(wires)
        if cutoff is None:
            cutoff = 2
        super().__init__(name=name, nmode=nmode, wires=wires, cutoff=cutoff)
        cov = _as_real_tensor(cov)
        if not isinstance(weight, torch.Tensor):
            weight = torch.tensor(weight, dtype=_default_complex_dtype())
        cov = cov.reshape(-1, 2 * nwire, 2 * nwire)
        weight = weight.reshape(-1)
        ncomb = weight.shape[-1]
        assert cov.shape[-2] == cov.shape[-1] == 2 * nwire, 'The size does not match the wires'
        assert cov.shape[0] in (1, ncomb)
        self.register_buffer('cov', cov)
        self.register_buffer('weight', weight)
        self.samples = None

    def forward(self, x: list[torch.Tensor], samples: Any = None) -> list[torch.Tensor]:
        """Perform a forward pass for Gaussian (Bosonic) states.

        See https://arxiv.org/abs/2103.05530 Eq.(30-31) and Eq.(35-37)
        """
        cov, mean = x[:2]
        size = cov.size()
        wires = torch.tensor(self.wires)
        idx = torch.cat([wires, wires + self.nmode])  # xxpp order
        idx_all = torch.arange(2 * self.nmode)
        mask = ~torch.isin(idx_all, idx)
        idx_rest = idx_all[mask]

        # for ncomb_j of the measurement
        if len(x) == 2:  # Gaussian
            cov = cov.unsqueeze(-3).unsqueeze(-3)
            mean = mean.unsqueeze(-3).unsqueeze(-3) + 0j
            weight = mean.new_ones(size[0], 1, 1)
        elif len(x) == 3:  # Bosonic
            cov = cov.unsqueeze(-3)
            mean = mean.unsqueeze(-3) + 0j
            weight = x[2].unsqueeze(-1)
        cov_a = cov[..., idx_rest[:, None], idx_rest]
        cov_b = cov[..., idx[:, None], idx]
        cov_ab = cov[..., idx_rest[:, None], idx]
        mean_a = mean[..., idx_rest, :]
        mean_b = mean[..., idx, :]

        ncomb_j = self.weight.shape[-1]
        # (batch, ncomb, ncomb_j, 2 * nwire, 2 * nwire)
        cov_t = cov_b + self.cov.expand(ncomb_j, -1, -1) if self.cov.shape[0] == 1 else cov_b + self.cov
        cov_new = cov_t.flatten(-4, -3)  # (batch, ncomb_new, 2 * nwire, 2 * nwire)
        mean_new = mean_b.expand(-1, -1, ncomb_j, -1, -1).flatten(-4, -3)
        weight_new = (weight * self.weight).flatten(-2, -1)
        size_out = cov_new.size()[:-2] + size[-2:]  # (batch, ncomb_new, 2 * nmode, 2 * nmode)
        # (batch, ncomb, ncomb_j, 2 * nwire_rest, 2 * nwire_rest)
        cov_a = cov_a - cov_ab @ torch.linalg.solve(cov_t, cov_ab.mT)  # update the unmeasured part
        cov_out = cov.new_ones(size_out[:-1].numel()).reshape(size_out[:-1]).diag_embed()
        cov_out[..., idx_rest[:, None], idx_rest] = cov_a.flatten(-4, -3)  # update the total cov mat
        if samples is None:
            # (batch, 2 * nwire)
            mean_m = sample_reject_bosonic(cov_new, mean_new, weight_new, cov_new.new_zeros(1), 1)[:, 0]
        else:
            if not isinstance(samples, torch.Tensor):
                samples = torch.tensor(samples, dtype=cov.dtype, device=cov.device)
            mean_m = samples.reshape(-1, 2 * len(self.wires))
        # (batch, ncomb_new)
        exp_real = torch.exp(mean_new.imag.mT @ torch.linalg.solve(cov_new, mean_new.imag) / 2).squeeze(-2, -1)
        gaus_b = MultivariateNormal(mean_new.squeeze(-1).real, cov_new)  # (batch, ncomb_new, 2 * nwire)
        prob_g = gaus_b.log_prob(mean_m.unsqueeze(-2)).exp()  # (batch, ncomb_new, 2 * nwire) -> (batch, ncomb_new)
        rm = mean_m.unsqueeze(-1).unsqueeze(-3)  # (batch, 2 * nwire) -> (batch, 1, 2 * nwire, 1)
        # (batch, ncomb_new)
        exp_imag = torch.exp((rm - mean_new.real).mT @ torch.linalg.solve(cov_new, mean_new.imag) * 1j).squeeze(-2, -1)
        weight_out = weight_new * exp_real * prob_g * exp_imag
        weight_out /= weight_out.sum(dim=-1, keepdim=True)
        # (batch, ncomb, ncomb_j, 2 * nwire_rest, 1)
        mean_a = mean_a + cov_ab.to(mean.dtype) @ torch.linalg.solve(cov_t.to(mean.dtype), rm.unsqueeze(-3) - mean_b)
        mean_out = mean.new_zeros(size_out[:-1]).unsqueeze(-1)
        mean_out[..., idx_rest, :] = mean_a.flatten(-4, -3)

        self.samples = mean_m  # xxpp order
        return [cov_out, mean_out, weight_out]


class PhotonNumberResolvingBosonic(GeneralBosonic):
    """Photon-number-resolving measurement for Bosonic state.

    Args:
        n: Photon number.
        r: The quality parameter for the approximation. Default: 0.05
        nmode: The number of modes that the quantum operation acts on. Default: 1
        wires: The indices of the modes that the quantum operation acts on. Default: ``None``
        cutoff: The Fock space truncation. Default: ``None``
        name: The name of the measurement. Default: ``'PhotonNumberResolvingBosonic'``
    """

    def __init__(
        self,
        n: int,
        r: Any = 0.05,
        nmode: int = 1,
        wires: int | list[int] | None = None,
        cutoff: int | None = None,
        name: str = 'PhotonNumberResolvingBosonic',
    ) -> None:
        self.nmode = nmode
        if wires is None:
            wires = [0]
        state = FockStateBosonic(n, r, cutoff)
        cov = state.cov
        weight = state.weight
        if cutoff is None:
            cutoff = state.cutoff
        super().__init__(cov=cov, weight=weight, nmode=nmode, wires=wires, cutoff=cutoff, name=name)
        assert len(self.wires) == 1, f'{self.name} must act on one mode'

    def forward(self, x: list[torch.Tensor]) -> list[torch.Tensor]:
        cov = x[0]
        batch = cov.shape[0]
        return super().forward(x, cov.new_zeros(batch, 2))
