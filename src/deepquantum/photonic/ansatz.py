"""Ansatze: various photonic quantum circuits"""

import copy
import itertools
import json
import math
from operator import index
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
from numpy.typing import ArrayLike
from scipy.optimize import root

import deepquantum.photonic as dqp

from ..qmath import is_unitary
from ..utils import _default_complex_dtype, _snapshot_tensor
from .bargmann import _characteristic_function, _pair_sums
from .circuit import QumodeCircuit, _ACTIVE, _PASSIVE, _ZERO_MEAN_PRESERVING_OPS
from .gate import Barrier, MZI
from .gradient import _loss_readout
from .hardware import HardwareModel, Loss
from .operation import Channel
from .qmath import quadrature_to_ladder, sort_dict_fock_basis, takagi
from .state import BargmannState, FockState, GKPStateBargmann, GaussianState, _check_grid_params, _grid_ket


def _clements_layout(nmode: int) -> list[tuple[int, int]]:
    """List the wires of the nearest-neighbor MZIs of a Clements mesh in circuit order."""
    return [(wire, wire + 1) for layer in range(nmode) for wire in range(layer % 2, nmode - 1, 2)]


class Clements(QumodeCircuit):
    """Build a Clements interferometer with encoded MZI angles and diagonal phases.

    Use ``phi_first=True`` with the ``'cssr'`` decomposition and ``False`` with ``'cssl'``.
    Pass the phase positions from :meth:`~deepquantum.photonic.decompose.UnitaryDecomposer.decomp`
    to :meth:`dict2data` to obtain the circuit input.
    """

    def __init__(
        self, nmode: int, init_state: Any, cutoff: int | None = None, basis: bool = True, phi_first: bool = True
    ) -> None:
        super().__init__(nmode=nmode, init_state=init_state, cutoff=cutoff, basis=basis, name='Clements')
        self.phi_first = phi_first
        for kind, wire in self._layout():
            if kind == 'ps':
                self.ps(wire, encode=True)
            else:
                self.mzi([wire, wire + 1], phi_first=phi_first, encode=True)

    def _layout(self) -> list[tuple[str, int]]:
        """List phase shifters and nearest-neighbor MZIs in the order used by the encoder."""
        mzis = [('mzi', wire) for wire, _ in _clements_layout(self.nmode)]
        shifters = [('ps', wire) for wire in range(self.nmode)]
        return mzis + shifters if self.phi_first else shifters + mzis

    def dict2data(self, angle_dict: dict, dtype: torch.dtype = torch.float) -> torch.Tensor:
        """Pack the phase positions of a Clements decomposition in circuit order.

        Args:
            angle_dict: The ``dic_pos`` mapping from ``(mode, column)`` to scalar or batched angles in radians.
            dtype: Output dtype. Tensor angles keep their device. Default: ``torch.float``

        Returns:
            A tensor of shape ``(nmode**2,)`` or ``(batch, nmode**2)`` with each MZI encoded as ``(theta, phi)``.
        """
        angles = {
            key: angle.to(dtype=dtype) if isinstance(angle, torch.Tensor) else torch.as_tensor(angle, dtype=dtype)
            for key, angle in angle_dict.items()
        }
        columns = [0] * self.nmode
        data = []
        for kind, wire in self._layout():
            if kind == 'ps':
                data.append(angles[(wire, columns[wire])])
                columns[wire] += 1
            else:
                first, second = angles[(wire, columns[wire])], angles[(wire, columns[wire] + 1)]
                # 'cssr' lists (phi, theta) for each MZI and 'cssl' lists (theta, phi); the circuit takes (theta, phi).
                data += [second, first] if self.phi_first else [first, second]
                columns[wire] += 2
        return torch.stack(data, dim=-1)


class GaussianBosonSampling(QumodeCircuit):
    """Gaussian Boson Sampling circuit."""

    def __init__(
        self,
        nmode: int,
        squeezing: Any,
        unitary: Any,
        cutoff: int | None = None,
        backend: str = 'gaussian',
        basis: bool = True,
        detector: str = 'pnrd',
    ) -> None:
        if not isinstance(squeezing, torch.Tensor):
            squeezing = torch.tensor(squeezing).reshape(-1)
        if not isinstance(unitary, torch.Tensor):
            unitary = torch.tensor(unitary, dtype=_default_complex_dtype()).reshape(-1, nmode)
        assert unitary.dtype in (torch.cfloat, torch.cdouble)
        assert unitary.shape[-1] == unitary.shape[-2] == nmode
        assert is_unitary(unitary)
        if cutoff is None:
            cutoff = 3
        super().__init__(
            nmode=nmode, init_state='vac', cutoff=cutoff, backend=backend, basis=basis, detector=detector, name='GBS'
        )
        for i in range(self.nmode):
            self.s(i, squeezing[i])
        self.clements(unitary)


class GraphGBS(GaussianBosonSampling):
    """Simulate Gaussian Boson Sampling for graph problems."""

    def __init__(
        self, adj_mat: Any, cutoff: int | None = None, mean_photon_num: int | None = None, detector: str = 'pnrd'
    ) -> None:
        if not isinstance(adj_mat, torch.Tensor):
            adj_mat = torch.tensor(adj_mat)
        assert torch.allclose(adj_mat, adj_mat.mT)
        self.adj_mat = adj_mat
        nmode = self.adj_mat.size()[-1]
        if mean_photon_num is None:
            mean_photon_num = nmode
        unitary, lambd = takagi(adj_mat)
        c = self.norm_factor_c(mean_photon_num, lambd)[0]
        self.c = c
        lambda_c = lambd * c
        squeezing = np.arctanh(lambda_c)
        super().__init__(
            nmode=nmode,
            squeezing=squeezing,
            unitary=unitary,
            cutoff=cutoff,
            backend='gaussian',
            basis=False,
            detector=detector,
        )
        self.name = 'GraphGBS'
        self.to(adj_mat.dtype)

    @staticmethod
    def norm_factor_c(n_num: float, lambd: ArrayLike | torch.Tensor, trials: int = 20) -> list[float]:
        """Get the normalization factor c of squeezing parameters for given total mean photon numbers."""
        lambd = np.array(lambd)

        def f(c: np.ndarray, lambd: np.ndarray, n_num: float) -> float:
            ave_n = (lambd * c) ** 2 / (1 - (lambd * c) ** 2)
            return sum(ave_n) - n_num

        sol_re = []
        for _ in range(trials):
            x_0 = np.random.uniform(0, 1 / max(lambd), 1)[0]
            re = root(f, x_0, (lambd, n_num))
            if 0 < re.x < 1 / max(lambd):
                sol_re.append(re.x[0])
        return sol_re

    @staticmethod
    def postselect(samples: dict, nodes_list: list) -> list:
        """Postselect the results with the fixed node subgraph."""
        dic_list = [{} for _ in range(len(nodes_list))]
        for key in samples:
            temp = sum(key.state.tolist()) if isinstance(key, FockState) else sum(key)
            if temp in nodes_list:
                temp_idx = nodes_list.index(temp)
                dic_list[temp_idx][key] = samples[key]
        return dic_list

    @staticmethod
    def graph_density(graph: nx.Graph, samples: dict) -> dict:
        """Get all subgraph densities."""
        samples_ = copy.deepcopy(samples)
        for key in samples_:
            temp_prob = copy.deepcopy(samples_[key])
            if isinstance(key, FockState):
                idx = torch.nonzero(key.state).squeeze()
            else:
                idx = torch.nonzero(torch.tensor(key)).squeeze()
            density = nx.density(graph.subgraph(idx.tolist()))
            samples_[key] = [temp_prob, density]
        sort_samples = sort_dict_fock_basis(samples_, 1)
        return sort_samples


class HeraldedGKP(QumodeCircuit):
    r"""Prepare approximate square-lattice GKP states by photon counting on a Gaussian Boson Sampling circuit.

    By default each mode starts in vacuum and passes a squeezer, a Clements mesh and a final phase shifter.
    Detecting ``photons`` on all modes but the last heralds a non-Gaussian state on the last mode.

    With vacuum input and no loss, the detected total fixes the parity of the output and
    the state it can approximate. An even total gives :math:`\ket{0}_{gkp}`. An odd total gives
    :math:`\ket{1}_{gkp}` on a lattice shifted by half a spacing along p, a known offset that
    a later correction has to include.

    See https://arxiv.org/abs/1902.02323

    Args:
        nmode: The number of modes, at least 2.
        photons: The photon numbers to detect on modes ``0`` to ``nmode - 2``.
        epsilon: The finite energy damping parameter of the target state, as in ``GKPStateBargmann``.
            It does not affect the circuit. A squeezing of ``s`` dB corresponds to
            ``math.atanh(10 ** (-s / 10))``. Default: 0.05 (about 13 dB)
        cutoff: The Fock space truncation for readout. It does not truncate the simulation. Default: ``None``

    Note:
        The input ``data`` has shape ``(nmode**2 + 2 * nmode,)`` or ``(batch, nmode**2 + 2 * nmode)``. It holds
        ``(r, theta)`` of each squeezer, ``(theta, phi)`` of each MZI in the order of ``Clements`` with
        ``phi_first=True``, then the final phases. Use double precision. Without ``data``, the circuit keeps
        its current parameters, which are random at first.

        Optical loss can be added after construction, for example with ``cir.loss_t(wire, 0.98)``.
        Use ``set_init_state()`` to change the Gaussian input or pass ``state`` to override it for one run.
        The target still follows the parity of the detected total.
        The direct Bargmann density kernel uses double precision internally, including for hardware
        models with only built-in optical loss. On MPS this calculation runs on CPU and the result
        returns to MPS in single precision.

    Examples:
        Evaluate a stored set of parameters:

        >>> cir, data = HeraldedGKP.from_preset('4m_333')
        >>> _ = cir(data=data)
        >>> state, prob = cir.herald()
        >>> info = cir.evaluate(state)
        >>> print(f'{info["fidelity"].item():.3f} {prob.item():.5f}')
        0.958 0.00104

        The probability, fidelity and squeezing are differentiable, so any PyTorch optimizer can tune ``data``.
        The result depends on the starting point and squeezing is not bounded unless the loss includes it:

        >>> data = data.requires_grad_()
        >>> optimizer = torch.optim.Adam([data], lr=0.001)
        >>> for _ in range(3):
        ...     optimizer.zero_grad()
        ...     _ = cir(data=data)
        ...     state, prob = cir.herald()
        ...     loss = -(cir.evaluate(state)['fidelity'] + 0.02 * prob.log10()).sum()
        ...     loss.backward()
        ...     _ = optimizer.step()
    """

    def __init__(self, nmode: int, photons: Any, epsilon: Any = 0.05, cutoff: int | None = None) -> None:
        if nmode < 2:
            raise ValueError('HeraldedGKP requires at least 2 modes')
        try:
            values = tuple(photons.tolist() if isinstance(photons, torch.Tensor) else photons)
            if any(isinstance(n, bool) for n in values):
                raise TypeError
            counts = tuple(index(n) for n in values)
        except TypeError as exc:
            raise ValueError('photons must be a sequence of integers') from exc
        if len(counts) != nmode - 1 or min(counts) < 0:
            raise ValueError(f'photons must contain {nmode - 1} nonnegative integers, one for each mode but the last')
        _check_grid_params(epsilon, 0.5, 'env_cutoff')
        super().__init__(nmode=nmode, init_state='vac', cutoff=cutoff, backend='gaussian', name='HeraldedGKP')
        self.photons = counts
        self.epsilon = epsilon
        for wire in range(nmode):
            self.s(wire, encode=True)
        for wires in _clements_layout(nmode):
            self.mzi(list(wires), encode=True)
        for wire in range(nmode):
            self.ps(wire, encode=True)

    @staticmethod
    def _load_presets() -> dict[str, dict[str, Any]]:
        """Read the stored parameter sets."""
        path = Path(__file__).parent / 'presets' / 'heralded_gkp.json'
        return json.loads(path.read_text(encoding='utf-8'))

    @classmethod
    def presets(cls) -> dict[str, dict[str, Any]]:
        """Describe the stored parameter sets by name.

        Each entry gives ``nmode``, ``photons`` and ``epsilon`` with the lossless ``fidelity``, ``probability``,
        effective ``squeezing_db`` along q and p, and the largest squeezing at the input, ``input_squeezing_db``.
        They are good solutions found by numerical search, not proven optima.
        """
        return {name: {k: v for k, v in entry.items() if k != 'data'} for name, entry in cls._load_presets().items()}

    @classmethod
    def from_preset(cls, name: str) -> tuple['HeraldedGKP', torch.Tensor]:
        """Build the circuit of a stored parameter set and return it with its double-precision ``data``.

        Args:
            name: A key of :meth:`presets`.
        """
        entries = cls._load_presets()
        if name not in entries:
            raise ValueError(f'Unknown preset {name!r}. Available presets: {", ".join(entries)}')
        entry = entries[name]
        cir = cls(entry['nmode'], entry['photons'], epsilon=entry['epsilon'])
        return cir, torch.tensor(entry['data'], dtype=torch.double)

    @property
    def target(self) -> BargmannState:
        """Get the finite-energy GKP ket with the parity of the detected photon number."""
        if sum(self.photons) % 2 == 0:
            return GKPStateBargmann(0, 0, epsilon=self.epsilon, cutoff=self.cutoff)
        # Displace the ideal lattice before damping. The peaks of |1> at odd multiples of sqrt(pi) then
        # alternate in sign, and the damped state keeps its odd parity.
        amplitudes = torch.tensor([0, 1, 0, -1], dtype=torch.cdouble)
        return BargmannState(_grid_ket(math.pi**0.5, amplitudes, self.epsilon, 1e-4), cutoff=self.cutoff)

    def forward(self, data: torch.Tensor | None = None, state: Any = None, *args: Any, **kwargs: Any) -> Any:
        """Run the circuit and return the Gaussian state ``[cov, mean]`` of all modes before detection.

        See :meth:`~deepquantum.photonic.circuit.QumodeCircuit.forward` for the other arguments.
        """
        if data is not None and (data.ndim not in (1, 2) or data.shape[-1] != self.ndata):
            raise ValueError(
                f'data must have shape ({self.ndata},) or (batch, {self.ndata}), but got {tuple(data.shape)}'
            )
        # Use the same preparation for both evolutions, including a one-run override.
        standard = (
            self.backend == 'gaussian'
            and not self.sources
            and not self._uses_submodes
            and all(type(op) in (*_PASSIVE, *_ACTIVE, Barrier) for op in self.operators)
        )
        if standard and state is not None and not isinstance(state, GaussianState):
            state = GaussianState(state, nmode=self.nmode, cutoff=self.cutoff)
        initial = self.init_state if state is None else state
        bound = None
        if (
            standard
            and any(self.photons)
            and (
                bool(initial.mean.detach().any())
                or any(type(op) not in _ZERO_MEAN_PRESERVING_OPS for op in self.operators)
            )
        ):
            bound = self._displacement_bound(data, initial.mean)
        result = super().forward(data, state, *args, **kwargs)
        self._mean_bound = bound
        # Only deterministic loss can be replayed without drawing a second realization of control noise.
        model = self.hardware_model
        if standard and (
            model is None
            or (type(model) is HardwareModel and all(type(b.plugin) is Loss for b in model.bindings.values()))
        ):
            # States are modules. Keep these execution results out of the registered module tree.
            self.__dict__['_kernel'], self.__dict__['_pure_kernel'] = self._evolve_kernels(data, initial)
            # A readout can use either evolution, each with its own fields at complete loss.
            self._loss_fields = [*self._loss_fields, *getattr(self._kernel, '_loss_fields', ())]
        return result

    @staticmethod
    @torch.no_grad()
    def _input_purity(cov: torch.Tensor, input_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Test V Omega V^T = Omega in vacuum units.

        Returns:
            Per-mode masks of pure and unresolved components, shared by all modes in each connected component.
        """
        n = cov.shape[-1] // 2
        eye = torch.eye(2 * n, dtype=cov.dtype, device=cov.device)
        q, p = eye.chunk(2, dim=-1)
        omega = torch.cat([-p, q], dim=-1)
        v = cov * (4 * dqp.kappa**2 / dqp.hbar)
        x, y = v.chunk(2, dim=-1)
        product = x @ y.mT
        # Large terms can cancel for a rotated squeezed state. Bound each entry separately
        # so that a large variance cannot hide a thermal population in another mode.
        size = x.abs() @ y.mT.abs()
        # Forming a squeezed quadrature can already lose precision in cosh(r) - sinh(r).
        # Include the conjugate variance for a squeezed mode, but keep the tighter bound
        # for a phase-insensitive input where a small excess variance can be thermal.
        vq, vp = v.diagonal(dim1=-2, dim2=-1).chunk(2, dim=-1)
        squeezed = (vq != vp) | (y[..., :n, :].diagonal(dim1=-2, dim2=-1) != 0)
        local = torch.where(squeezed, vq + vp, 0).repeat(1, 2)
        bound = 3 * (size + size.mT) + (local.unsqueeze(-1) + local.unsqueeze(-2))
        error = (product - product.mT - omega).abs() / torch.finfo(input_dtype).eps
        # A thermal spectator must not change the precision test on an independent squeezed input.
        linked = HeraldedGKP._linked_modes(cov, n)

        def resolved_within(tolerance: float | torch.Tensor) -> torch.Tensor:
            failed = (error > tolerance).any(-1).reshape(-1, 2, n).any(1)
            return ~(linked & failed[:, None, :]).any(-1)

        pure = resolved_within(3)
        if input_dtype == torch.double:
            # cir.double() may have promoted an already rounded single-precision vacuum.
            vacuum = eye.float() * dqp.hbar / (4 * dqp.kappa**2)
            pure |= (cov == vacuum).all(-1).reshape(-1, 2, n).all(1)
        return pure, ~pure & resolved_within(bound)

    def _input_kernels(self, initial: GaussianState) -> tuple[BargmannState, BargmannState | None]:
        """Convert the input, and also its closest pure state if the moments cannot tell whether it is pure."""
        cov, mean = initial.cov, initial.mean
        den_mat = not self._known_pure_gaussian_output()
        displaced = (
            mean.requires_grad or torch.autograd.forward_ad.unpack_dual(mean).tangent is not None or bool(mean.any())
        )
        if den_mat:
            # Promote before the cancelling products in the purity test and the Gaussian inverse.
            # A sample must use the same precision regardless of its batch companions.
            if cov.device.type == 'mps':
                cov, mean = cov.cpu(), mean.cpu()
            cov, mean = cov.double(), mean.double()
            pure, uncertain = self._input_purity(cov, initial.cov.dtype)
        # Convert the centered input first, keeping the displacement exponent separate.
        centered = [cov, torch.zeros_like(mean) if displaced else mean]
        states = [BargmannState(centered, cutoff=self.cutoff, den_mat=den_mat)]
        if den_mat:
            if bool(uncertain.any()):
                with torch.no_grad():
                    states.append(self._remove_mixing(states[0], pure | uncertain))
            states[0] = self._remove_mixing(states[0], pure)
        if displaced:
            if not bool(torch.isfinite(mean).all()):
                raise ValueError('Gaussian moments must be finite')
            states = [self._displace(state, mean) for state in states]
        return states[0], states[1] if len(states) > 1 else None

    def _remove_mixing(self, state: BargmannState, modes: torch.Tensor) -> BargmannState:
        """Remove the ket-bra coupling, which vanishes for a pure state, while keeping its derivatives."""
        n = self.nmode
        a = state.mat_a
        residue = torch.where(modes[:, None, :, None], a[..., :n, n:].detach(), 0)
        if not bool(residue.any()):
            return state
        a = a.clone()
        a[..., :n, n:] -= residue
        a[..., n:, :n] -= residue.mT
        state = state._with_tensors(a, state.vec_b, state.coeff_c)
        return state._normalize(torch.where(modes.any(-1), state.norm(), 1))

    @staticmethod
    def _displace(state: BargmannState, mean: torch.Tensor) -> BargmannState:
        """Displace a centered Gaussian kernel."""
        # Displacing a centered Gaussian gives b = beta - A beta* and multiplies its
        # coefficient by exp(-Re(beta^dagger b)/2). For a density kernel beta holds both halves.
        a = state.mat_a
        beta = quadrature_to_ladder(mean)[:, None, : a.shape[-1]]
        b = (beta - a @ beta.conj()).squeeze(-1)
        exponent = -(beta.squeeze(-1).conj() * b).sum(-1).real / 2
        kernel = state._with_tensors(a, b, state.coeff_c).polyexp
        return state._new(kernel._scaled_exponential(exponent, torch.ones_like(exponent)))

    def _evolve_kernels(
        self, data: torch.Tensor | None, initial: GaussianState
    ) -> tuple[BargmannState, BargmannState | None]:
        """Evolve the Bargmann kernel through the operations of the circuit.

        Converting the covariance matrix amplifies its rounding errors by the antisqueezed variance. With loss,
        they enter the event probability in first order. The entries of the kernel itself are bounded by one.

        Returns:
            The kernel of the given input, and that of the closest pure input if both agree within rounding errors.
        """

        def evolve(state: BargmannState) -> BargmannState:
            cir = QumodeCircuit(self.nmode, state, cutoff=self.cutoff, backend='bargmann', den_mat=state.den_mat)
            cir.operators, cir.encoders, cir.ndata = self.operators, self.encoders, self.ndata
            if self.hardware_model is not None:
                cir.set_hardware_model(self.hardware_model)
            if not promote:
                return cir(data=data)
            # Move controls to CPU before widening on Metal. Include fixed gates and loss calibrations
            # without changing the original parameters or breaking their autograd connections.
            device = state.mat_a.device
            tensors = itertools.chain(cir.named_parameters(), cir.named_buffers())
            controls = {
                name: value.to(device).to(torch.cdouble if value.is_complex() else torch.double)
                for name, value in tensors
                if value.dtype in (torch.float32, torch.cfloat)
            }
            with self._preserve_encoders():
                inputs = data.to(device).double() if data is not None else None
                return torch.func.functional_call(cir, controls, (inputs,))

        given, pure = self._input_kernels(initial)
        promote = initial.cov.dtype == torch.float32 and given.mat_a.dtype == torch.cdouble
        if pure is not None:
            with torch.no_grad():
                pure = evolve(pure)
        return evolve(given), pure

    @torch.no_grad()
    def _displacement_bound(self, data: torch.Tensor | None, mean: torch.Tensor) -> torch.Tensor:
        """Propagate absolute contributions to each output amplitude before destructive interference."""

        def bound(controls: torch.Tensor | None, values: torch.Tensor) -> torch.Tensor:
            self.encode(controls)
            values = values.abs()
            for op in self.operators:
                if isinstance(op, Barrier):
                    continue
                if isinstance(op, Channel):
                    matrix, _, shift = op.update_transform_xyd()
                else:
                    matrix, shift = op.update_transform_xp()
                wires = op.wires + [w + self.nmode for w in op.wires]
                inputs = values[:, wires]
                local = matrix.abs().to(values) @ inputs
                if isinstance(op, MZI):
                    # A rounded angle can leave a residual cos(theta/2) even at complete extinction.
                    # The error scale of either splitting amplitude is at most |theta|/2 times unit roundoff.
                    local = torch.maximum(local, op.theta.abs().to(values) / 2 * inputs.amax(-2, keepdim=True))
                if shift is not None:
                    local = local + shift.abs().to(values)
                values[:, wires] = local
            return quadrature_to_ladder(values).squeeze(-1).abs()

        if data is None or data.ndim == 1:
            return bound(data, mean)
        samples = mean.expand(len(data), -1, -1)
        return torch.cat([bound(row, sample[None]) for row, sample in zip(data, samples, strict=True)])

    def _invalidate_state(self) -> None:
        super()._invalidate_state()
        self.__dict__['_kernel'] = self.__dict__['_pure_kernel'] = None
        self._mean_bound = None

    def __deepcopy__(self, memo: dict[int, Any]) -> 'HeraldedGKP':
        """Copy the circuit with its latest result as an independent snapshot."""
        if self._kernel is not None:
            for buffer in self._kernel.buffers():
                _snapshot_tensor(buffer, memo)
            memo.setdefault(id(getattr(self._kernel, '_loss_fields', None)), [])
        return super().__deepcopy__(memo)

    @_loss_readout
    def herald(self) -> tuple[BargmannState, torch.Tensor]:
        """Condition the latest forward pass on detecting ``photons``.

        Returns:
            The normalized state of the last mode and the probability of the photon pattern, with shape
            ``(batch,)``. Pure inputs can retain a ket without loss. Mixed inputs and loss use a density operator.

        Raises:
            ValueError: If the pattern cannot occur, its probability is lost in rounding errors, or an
                unresolved Gaussian input produces a nonpositive density kernel in any batch entry.
        """
        self._get_output_state()
        wires = list(range(self.nmode - 1))
        if self._kernel is None:
            state, probability = self.post_select(wires, self.photons, detector='pnrd', normalize=False)
        else:
            if self._state_units != (dqp.hbar, dqp.kappa):
                raise RuntimeError('Quadrature units changed after forward; recreate the circuit with consistent units')
            state = self._kernel._condition_on_counts([[wire] for wire in wires], self.photons, 'pnrd')
            probability = state.norm()
            if self._pure_kernel is not None:
                # Rounded moments of a pure state can violate the uncertainty relation.
                probability = probability.clamp_min(0)
            probability = self._event_weight(probability)
        # Include underflow in the output precision, but normalize rare events in the kernel precision.
        output = probability
        if self._kernel is not None and state.den_mat:
            cov = self._moments()[0]
            output = probability.to(dtype=cov.dtype).to(device=cov.device)
        if lost := self._unresolved_events(probability, output):
            raise ValueError(
                f'The photon pattern has zero probability within the numerical precision in batch entries {lost}'
            )
        if self._pure_kernel is not None:
            # A rounded input may already violate the uncertainty relation. A Gaussian density kernel
            # must have a positive semidefinite ket-bra block even when the event weight is accurate.
            cross = self._kernel.mat_a.detach()[..., : self.nmode, self.nmode :]
            tolerance = max(100 * torch.finfo(output.dtype).eps, torch.finfo(torch.double).eps ** 0.5)
            if bool((torch.linalg.eigvalsh(cross) < -tolerance).any()):
                raise ValueError('Gaussian kernel is not positive. Check the input covariance and numerical precision.')
        state = state._normalize(probability)
        if output.dtype != probability.dtype:
            kernel = state.polyexp.to(dtype=torch.cfloat)
            # A subnormal probability may fit in FP32 even when its reciprocal does not.
            if not bool(torch.isfinite(kernel.coeff_c).all()):
                raise ValueError(
                    'Normalized coefficients exceed single precision. Use double precision on CPU or CUDA.'
                )
            state = state._new(kernel.to(device=output.device))
        return state, output

    @torch.no_grad()
    def _unresolved_events(self, probability: torch.Tensor, output: torch.Tensor) -> list[int]:
        """Find small event probabilities that consist of rounding errors.

        Repeat the readout after changes of the size of the rounding errors. A rare but possible event keeps
        its probability, while that of a forbidden one changes by orders of magnitude.
        """
        eps = self._rounding_error(output)
        if self._kernel is not None:
            # Direct kernel entries are bounded by one. Probe at unit roundoff so the perturbation
            # itself does not overwhelm the small amplitude left by nearly destructive interference.
            limit, perturbed, scale = 1, self._perturbed_kernel, eps / 2
        else:
            # The moments accumulate the errors of all gates before their conversion amplifies them.
            limit, perturbed, scale = self._largest_variance(), self._perturbed_moments, 8 * eps
        lost = (output == 0).to(device=probability.device)

        def compare(state: BargmannState, group: int, rows: torch.Tensor | slice) -> None:
            groups = [list(range(wire * group, (wire + 1) * group)) for wire in range(self.nmode - 1)]
            value = state._condition_on_counts(groups, self.photons, 'pnrd').norm()
            lost[rows] |= ~((value - probability[rows]).abs() <= 0.1 * probability[rows])

        if self._pure_kernel is not None:
            # The event must not depend on whether the rounded moments of the input describe a pure state.
            compare(self._pure_kernel, 1, slice(None))
        rows = (~lost & (probability < eps**0.5 * limit)).nonzero().flatten()
        generator = torch.Generator().manual_seed(0)
        for _ in range(2 if len(rows) else 0):
            compare(*perturbed(rows, scale, generator), rows)
        return lost.nonzero().flatten().tolist()

    @staticmethod
    def _linked_modes(matrix: torch.Tensor, nmode: int) -> torch.Tensor:
        """Return the connected components of a covariance matrix or a Bargmann kernel."""
        shape = (matrix.shape[-1] // nmode, nmode)
        coupled = (matrix != 0).unflatten(-1, shape).any(-2).unflatten(-2, shape).any(-3)
        linked = coupled | torch.eye(nmode, dtype=torch.bool, device=matrix.device)
        for _ in range(nmode.bit_length()):
            linked = (linked.float() @ linked.float()) > 0
        return linked

    @staticmethod
    def _error_blocks(matrix: torch.Tensor, exact: torch.Tensor | float, nmode: int) -> torch.Tensor:
        """Find the entries of a matrix over ``nmode`` modes, repeated in blocks, that can contain rounding errors.

        Errors spread only between modes linked by a chain of nonzero entries. Independent modes have exact zeros
        instead, and an independent mode with the values ``exact`` has not gone through any inexact operation.
        """
        shape = (matrix.shape[-1] // nmode, nmode)
        changed = (matrix != exact).unflatten(-1, shape).any(-2).unflatten(-2, shape).any(-3)
        linked = HeraldedGKP._linked_modes(matrix, nmode) & changed.any(-1, keepdim=True)
        return linked.repeat(*[1] * (matrix.ndim - 2), shape[0], shape[0])

    def _rounding_error(self, result: torch.Tensor) -> float:
        """Get the lowest relative precision of the latest forward pass.

        A double-precision loss promotes the result, but not the rounding errors of single-precision gates before it.
        """
        gates = (op for op in self.operators if not isinstance(op, Channel))
        tensors = (x for op in gates for x in itertools.chain(op.parameters(), op.buffers()))
        dtypes = {x.dtype for x in tensors if x.is_floating_point() or x.is_complex()}
        return max(torch.finfo(dtype).eps for dtype in {result.dtype, *dtypes})

    @staticmethod
    def _symmetric_noise(size: int, like: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """Draw a real symmetric random matrix for the device and precision of a tensor."""
        noise = torch.randn(size, size, generator=generator, dtype=torch.double).to(like.real)
        return noise + noise.mT

    def _perturbed_kernel(
        self, rows: torch.Tensor, scale: float, generator: torch.Generator
    ) -> tuple[BargmannState, int]:
        """Change the entries of the evolved kernel."""
        state, n = self._kernel._select_batch(rows), self.nmode
        noise = scale * self._symmetric_noise(n, state.mat_a, generator)
        # Probe magnitudes along each entry's phase. Output phase shifts cannot change PNR probabilities.
        noise = noise * torch.exp(1j * state.mat_a[..., :n, :n].angle())
        if state.den_mat:
            cross = state.mat_a[..., :n, n:]
            # Terminal loss scales entries independently. Earlier loss can spread across the block.
            ops = [isinstance(op, Channel) for op in self.operators if not isinstance(op, Barrier)]
            if self.hardware_model is not None and self.hardware_model.bindings:
                if all(b.where == 'output' for b in self.hardware_model.bindings.values()):
                    ops.append(True)
                else:
                    ops.insert(0, True)
            mixed = True not in ops or False in ops[ops.index(True) :]
            size = cross.abs().amax((-2, -1), keepdim=True) if mixed else cross
            cross = scale * size * self._symmetric_noise(n, state.mat_a, generator)
            noise = torch.cat([torch.cat([noise, cross], -1), torch.cat([cross.mT, noise.conj()], -1)], -2)
        # The matrix vanishes for vacuum and coherent states.
        noise = noise * self._error_blocks(state.mat_a, 0, n)
        b = state.vec_b
        if self._mean_bound is not None:
            # A coherent port is encoded entirely in b. Test a dark port against exact vacuum only
            # when its amplitude is at roundoff relative to the contributions reaching that port.
            bound = self._mean_bound.to(device=b.device).expand(self._kernel.mat_a.shape[0], -1)
            bound = bound[rows, None, : b.shape[-1]]
            coherent = (state.mat_a == 0).all(-1)
            b = b.masked_fill(coherent & (b.abs() <= 4 * scale * bound), 0)
        return state._with_tensors(state.mat_a + noise, b, state.coeff_c), 1

    def _moments(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the joint covariance matrix and mean of the latest forward pass."""
        source = self._get_output_state()
        return source if isinstance(source, (list, tuple)) else source.to_joint()

    def _largest_variance(self) -> torch.Tensor:
        """Get the largest quadrature variance in units of the vacuum variance, at least one."""
        cov = self._moments()[0]
        return (4 * dqp.kappa**2 / dqp.hbar * cov.abs().amax((-2, -1))).clamp_min(1)

    def _perturbed_moments(
        self, rows: torch.Tensor, scale: float, generator: torch.Generator
    ) -> tuple[BargmannState, int]:
        """Change the covariance matrix before its conversion.

        The errors are proportional to the largest variance among coupled modes, so that antisqueezing
        of an independent mode does not affect the others. An independent vacuum or coherent state is exact.
        """
        cov, mean = self._moments()
        size = cov.shape[-1]
        vacuum = torch.eye(size, dtype=cov.dtype, device=cov.device) * dqp.hbar / (4 * dqp.kappa**2)
        blocks = self._error_blocks(cov, vacuum, size // 2)
        largest = (blocks * cov.abs()).amax(-1, keepdim=True)
        largest = (blocks * largest.mT).amax(-1, keepdim=True)
        noise = scale * largest * blocks * self._symmetric_noise(size, cov, generator)
        batch = max(len(cov), len(mean))
        cov, mean = (x.expand(batch, -1, -1)[rows] for x in (cov + noise, mean))
        if self._mean_bound is not None:
            bound = self._mean_bound.expand(batch, -1)[rows]
            amplitude = quadrature_to_ladder(mean).squeeze(-1).abs()
            mean = mean.masked_fill((amplitude <= scale * bound).unsqueeze(-1), 0)
        return BargmannState([cov, mean], den_mat=True), cov.shape[-1] // (2 * self.nmode)

    def evaluate(self, state: BargmannState) -> dict[str, torch.Tensor]:
        r"""Compare a single-mode state with the finite-energy GKP target.

        For :math:`[\hat{q},\hat{p}]=i`, the effective squeezing follows from the stabilizers
        :math:`S_q=e^{2i\sqrt{\pi}\hat{q}}` and :math:`S_p=e^{-2i\sqrt{\pi}\hat{p}}`:

        .. math::

            \Delta^2 = -\frac{\ln|\langle S\rangle|}{\pi}, \qquad s = -10\log_{10}\Delta^2.

        It is 0 dB for the vacuum. The phases of the stabilizers give the offset of the lattice.
        Neither depends on the target. No Fock truncation is involved.

        Args:
            state: A single-mode ket or density operator, normally from :meth:`herald`.

        Returns:
            Double-precision tensors with the following keys:

            - ``fidelity``: The overlap with :attr:`target`, with shape ``(batch,)``.
            - ``squeezing_db``: The effective squeezing along q and p, with shape ``(batch, 2)``.
            - ``offset``: The lattice offset along q and p in units of the spacing :math:`\sqrt{\pi}`,
              in :math:`(-0.5, 0.5]` with shape ``(batch, 2)``. It is 0 or 0.5 unless displacements are added.
        """
        if not isinstance(state, BargmannState):
            raise TypeError(f'state must be a BargmannState, but got {type(state).__name__}')
        if state.nmode != 1:
            raise ValueError(f'state must have a single mode, but got {state.nmode}')
        device, kernel = state.mat_a.device, state.polyexp
        if device.type == 'mps':
            kernel = kernel.to(device='cpu')
        info = _gkp_metrics(
            state._new(kernel.to(dtype=torch.cdouble)), self.target.to(kernel.device), state.mat_a.real.dtype
        )
        return {key: value.float().to(device) for key, value in info.items()} if device.type == 'mps' else info


@_loss_readout
def _gkp_metrics(state: BargmannState, target: BargmannState, input_dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Evaluate the fidelity, effective squeezing and lattice offset of a single-mode state."""
    info = _read_gkp_metrics(state, target, input_dtype)
    if torch.is_grad_enabled() and getattr(state, '_loss_fields', None):
        # At complete loss the transmitted field vanishes. Fidelity with a parity eigenstate and the
        # stabilizer magnitudes are even in that field. Average the two signs before differentiation:
        # even a tiny residual linear term would be singular in power. The offset retains its sign.
        sign = torch.ones_like(state.vec_b)
        sign[..., : state.polyexp.nfree] = -1
        reflected = state._with_tensors(
            sign.unsqueeze(-1) * state.mat_a * sign.unsqueeze(-2), sign * state.vec_b, state.coeff_c
        )
        mirror = _read_gkp_metrics(reflected, target, input_dtype)
        for name in ('fidelity', 'squeezing_db'):
            info[name] = (info[name] + mirror[name]) / 2
    return info


def _read_gkp_metrics(state: BargmannState, target: BargmannState, input_dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Compute the observables for one orientation of the output mode."""
    # Promoting the kernel for readout preserves roundoff from the original density operator.
    weight = state._norm(input_dtype=input_dtype)
    if bool((weight <= 0).any()):
        raise ValueError('GKP metrics require a positive state weight')
    # The stabilizers S_q = exp(2i sqrt(pi) q) and S_p = exp(-2i sqrt(pi) p).
    points = 2 * math.pi**0.5 * torch.diag(weight.new_tensor([1, -1]))
    log_scale, factor = _characteristic_function(state.polyexp, state.den_mat, points)
    # A stabilizer along an antisqueezed quadrature can be too small to store, but its logarithm is not.
    log_size = log_scale + factor.abs().log() - weight.log().unsqueeze(-1)
    offset = factor.angle() / (2 * math.pi) * weight.new_tensor([1, -1])
    # Half a spacing in either direction is the same offset. Rounding would otherwise choose the sign.
    offset = torch.where(offset < -0.5 + 1e-6, 0.5, offset)
    return {
        'fidelity': _ket_overlap(state, target) / weight,
        'squeezing_db': -10 * torch.log10(-log_size / math.pi),
        'offset': offset,
    }


def _ket_overlap(state: BargmannState, target: BargmannState) -> torch.Tensor:
    r"""Evaluate :math:`\langle t|\rho|t\rangle` for a single-mode target ket."""
    if not state.den_mat:
        kernel, log_scale = state.polyexp._projector(target.polyexp)
        return kernel._contract([(0, 1)], log_scale).evaluate().abs() ** 2
    projector, log_scale = target.polyexp._projector()
    polyexp = state.polyexp
    kernel = polyexp.tensor_product(projector)
    log_scale = _pair_sums(log_scale.new_zeros(1, polyexp.nlin), log_scale)
    # The ket variable of one operator meets the bra variable of the other.
    return kernel._contract([(0, 3), (1, 2)], log_scale).evaluate().real
