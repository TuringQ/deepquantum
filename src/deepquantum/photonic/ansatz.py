"""Ansatze: various photonic quantum circuits"""

import copy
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

from ..qmath import is_unitary
from ..utils import _default_complex_dtype
from .bargmann import BargmannPolyExp, _moment_kernel, _pair_sums
from .circuit import QumodeCircuit
from .gradient import _loss_readout
from .qmath import sort_dict_fock_basis, takagi
from .state import BargmannState, FockState, GKPState, _check_grid_params, _grid_ket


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

    Each mode starts in vacuum and passes a squeezer, a Clements mesh and a final phase shifter.
    Detecting ``photons`` on all modes but the last heralds a non-Gaussian state on the last mode.

    The circuit conserves photon-number parity, so the detected total fixes the parity of the output and
    the state it can approximate. An even total gives :math:`\ket{0}_{gkp}`. An odd total gives
    :math:`\ket{1}_{gkp}` on a lattice shifted by half a spacing along p, a known offset that
    a later correction has to include.

    See https://arxiv.org/abs/1902.02323

    Args:
        nmode: The number of modes, at least 2.
        photons: The photon numbers to detect on modes ``0`` to ``nmode - 2``.
        epsilon: The finite energy damping parameter of the target state, as in ``GKPState``.
            It does not affect the circuit. A squeezing of ``s`` dB corresponds to
            ``math.atanh(10 ** (-s / 10))``. Default: 0.05 (about 13 dB)
        cutoff: The Fock space truncation for readout. It does not truncate the simulation. Default: ``None``

    Note:
        The input ``data`` has shape ``(nmode**2 + 2 * nmode,)`` or ``(batch, nmode**2 + 2 * nmode)``. It holds
        ``(r, theta)`` of each squeezer, ``(theta, phi)`` of each MZI in the order of ``Clements`` with
        ``phi_first=True``, then the final phases. Use double precision. Without ``data``, the circuit keeps
        its current parameters, which are random at first.

        Optical loss can be added after construction, for example with ``cir.loss_t(wire, 0.98)``.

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
            counts = tuple(index(n) for n in photons)
        except TypeError as exc:
            raise ValueError('photons must be a sequence of integers') from exc
        if len(counts) != nmode - 1 or min(counts) < 0:
            raise ValueError(f'photons must contain {nmode - 1} nonnegative integers, one for each mode but the last')
        _check_grid_params(epsilon, 0.5)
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
            return GKPState(0, 0, epsilon=self.epsilon, cutoff=self.cutoff, backend='bargmann')
        # Displace the ideal lattice before damping. The peaks of |1> at odd multiples of sqrt(pi) then
        # alternate in sign, and the damped state keeps its odd parity.
        amplitudes = torch.tensor([0, 1, 0, -1], dtype=torch.cdouble)
        return _grid_ket(math.pi**0.5, amplitudes, self.epsilon, 1e-4, self.cutoff)

    def forward(self, data: torch.Tensor | None = None, *args: Any, **kwargs: Any) -> Any:
        """Run the circuit and return the Gaussian state ``[cov, mean]`` of all modes before detection.

        See :meth:`~deepquantum.photonic.circuit.QumodeCircuit.forward` for the other arguments.
        """
        if data is not None and (data.ndim not in (1, 2) or data.shape[-1] != self.ndata):
            raise ValueError(
                f'data must have shape ({self.ndata},) or (batch, {self.ndata}), but got {tuple(data.shape)}'
            )
        return super().forward(data, *args, **kwargs)

    def herald(self) -> tuple[BargmannState, torch.Tensor]:
        """Condition the latest forward pass on detecting ``photons``.

        Returns:
            The normalized state of the last mode and the probability of the photon pattern, with shape
            ``(batch,)``. The state is a ket for a lossless circuit and a density operator with loss.

        Raises:
            ValueError: If the pattern cannot occur or its probability is lost in rounding errors.
        """
        wires = list(range(self.nmode - 1))
        state, probability = self.post_select(wires, self.photons, detector='pnrd')
        if not self._is_resolved(probability):
            raise ValueError('The photon pattern has zero probability within the numerical precision')
        return state, probability

    @torch.no_grad()
    def _is_resolved(self, probability: torch.Tensor) -> bool:
        """Check that small event probabilities do not consist of rounding errors.

        A forbidden pattern gets a tiny probability from kernel entries that should vanish or cancel.
        Changing the kernel at the rounding level then changes the probability by orders of magnitude,
        whereas a rare but possible event keeps its value.
        """
        eps = torch.finfo(probability.dtype).eps
        if not bool((probability < eps**0.5).any()):
            return True
        source = self._state_for_photon_counting('pnrd')
        if not isinstance(source, BargmannState):
            return True
        n = source.nmode
        generator = torch.Generator().manual_seed(0)
        noise = torch.rand(2, n, n, generator=generator, dtype=torch.double)
        same, cross = noise + noise.mT
        if source.den_mat:
            same = torch.cat([torch.cat([same, cross], -1), torch.cat([cross, same], -1)], -2)
        mat_a = source.mat_a + 64 * eps * same.to(source.mat_a)
        shifted = source._with_tensors(mat_a, source.vec_b, source.coeff_c)
        shifted = shifted._condition_on_counts([[w] for w in range(n - 1)], self.photons, 'pnrd').norm()
        return bool(((shifted - probability).abs() <= 0.5 * probability).all())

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
        tensors = (tensor.to(torch.cdouble) for tensor in (state.mat_a, state.vec_b, state.coeff_c))
        return _gkp_metrics(state._with_tensors(*tensors), self.target.to(state.mat_a.device))


@_loss_readout
def _gkp_metrics(state: BargmannState, target: BargmannState) -> dict[str, torch.Tensor]:
    """Evaluate the fidelity, effective squeezing and lattice offset of a single-mode state."""
    weight = state.norm()
    if bool((weight <= 0).any()):
        raise ValueError('GKP metrics require a positive state weight')
    period = 2 * math.pi**0.5
    # S_q translates p by one period and S_p translates q by one period.
    stabilizers = torch.stack([_displacement_mean(state, q, p) for q, p in ((0, period), (period, 0))], dim=-1)
    stabilizers = stabilizers / weight[:, None]
    offset = stabilizers.angle() / (2 * math.pi) * weight.new_tensor([1, -1])
    # Half a spacing in either direction is the same offset. Rounding would otherwise choose the sign.
    offset = torch.where(offset < -0.5 + 1e-6, 0.5, offset)
    return {
        'fidelity': _ket_overlap(state, target) / weight,
        'squeezing_db': -10 * torch.log10(-stabilizers.abs().log() / math.pi),
        'offset': offset,
    }


def _displacement_mean(state: BargmannState, q: float, p: float) -> torch.Tensor:
    r"""Evaluate :math:`\operatorname{Tr}(\rho D)` for a phase-space translation by ``(q, p)`` with :math:`\hbar=1`.

    Substituting :math:`(\alpha,-\alpha^*)` for the sources of the normally ordered generating function
    before the integration adds its exponent to that of each term. The separate factors overflow
    for highly squeezed grid states.
    """
    alpha = complex(q, p) / 2**0.5
    polyexp, log_scale = state._density_terms()
    kernel = _moment_kernel(polyexp, [0])
    sources = torch.tensor([alpha, -alpha.conjugate()], dtype=kernel.dtype, device=kernel.device)
    coupling = (kernel.mat_a[..., :2] * sources).sum(-1)
    exponent = ((kernel.vec_b[..., :2] + coupling[..., :2] / 2) * sources).sum(-1) - abs(alpha) ** 2 / 2
    if log_scale is not None:
        exponent = exponent + log_scale
    shifted = BargmannPolyExp._from_tensors(
        kernel.mat_a[..., 2:, 2:], kernel.vec_b[..., 2:] + coupling[..., 2:], kernel.coeff_c, kernel.aux_sizes
    )
    return shifted._contract([(0, 1)], exponent).evaluate()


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
