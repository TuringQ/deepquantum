"""Ansatze: various photonic quantum circuits"""

import copy
import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
from numpy.typing import ArrayLike
from scipy.optimize import root
from torch import nn

from ..qmath import is_unitary
from ..utils import dtype_map
from .circuit import QumodeCircuit
from .operation import Gate
from .qmath import sort_dict_fock_basis, takagi
from .state import BargmannState, FockState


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
        mzis = [('mzi', wire) for layer in range(self.nmode) for wire in range(layer % 2, self.nmode - 1, 2)]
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


def _read_preset(name: str) -> dict[str, list]:
    """Read the photon counts and gate parameters of a stored GBS circuit."""
    path = Path(__file__).parent / 'presets' / 'gbs.json'
    presets = json.loads(path.read_text(encoding='utf-8'))
    if name not in presets:
        raise ValueError(f'Unknown preset {name!r}. Available presets: {", ".join(presets)}')
    return presets[name]


class GaussianBosonSampling(QumodeCircuit):
    """Gaussian Boson Sampling circuit.

    Each mode starts in vacuum and passes a squeezer. A Clements interferometer with a final phase shifter on
    each mode follows. Specify the circuit by ``squeezing`` and ``unitary``, or by the name of a ``preset``.

    The presets are reference circuits whose last mode approximates a square-lattice GKP state after detecting
    the photon numbers below on the other modes, in wire order. They come from numerical searches and are not
    proven optimal. The success probabilities are for a lossless circuit.

    =================  ===================  ===================
    Preset             Photon numbers       Success probability
    =================  ===================  ===================
    ``4m_333``         3, 3, 3              1.04e-3
    ``4m_333_lowsq``   3, 3, 3              3.25e-4
    ``5m_2222``        2, 2, 2, 2           3.94e-4
    ``5m_2222_lowsq``  2, 2, 2, 2           2.67e-5
    ``6m_22222``       2, 2, 2, 2, 2        2.96e-5
    ``8m_1111111``     1, 1, 1, 1, 1, 1, 1  1.50e-5
    =================  ===================  ===================

    The names with ``lowsq`` need less squeezing at the input. An even total approximates logical 0 and an odd
    total approximates logical 1 on a lattice shifted by half a spacing along p.

    Args:
        nmode: The number of modes. Default: ``None`` (the length of ``squeezing`` or that of the preset)
        squeezing: The squeezing magnitude of each mode. A double-precision tensor gives a double-precision
            circuit. Other inputs follow the default floating-point dtype. The circuit uses the device of
            a non-CPU squeezing tensor, otherwise that of the unitary tensor. MPS uses single precision.
        unitary: The unitary matrix of the interferometer.
        cutoff: The Fock space truncation. Default: ``None`` (which means 3)
        backend: The simulation backend. In single precision, rounding errors of the covariance matrix can exceed
            the probability of a rare photon pattern. Use ``'bargmann'`` for such patterns, which evolves the
            state without a covariance matrix. Default: ``'gaussian'``
        basis: Whether to use Fock basis states with the Fock backend. Default: ``True``
        detector: The photon detector, ``'pnrd'``, ``'threshold'`` or ``'click'``. Default: ``'pnrd'``
        preset: The name of a stored circuit. It replaces ``nmode``, ``squeezing`` and ``unitary``. The gate
            parameters use the default dtype. Default: ``None``
        den_mat: Whether to use density matrix representation. The Bargmann backend requires it for circuits
            with photon loss. Default: ``False``
        requires_grad: Whether the squeezing, MZI and phase shifter parameters are independent
            ``nn.Parameter`` objects, initialized with the given circuit. Default: ``False``

    Examples:
        Optimize the success probability of a preset with any PyTorch optimizer:

        >>> cir = GaussianBosonSampling(preset='5m_2222', backend='bargmann', requires_grad=True)
        >>> optimizer = torch.optim.Adam(cir.parameters(), lr=1e-3)
        >>> _ = cir()
        >>> state, prob = cir.post_select([0, 1, 2, 3], [2, 2, 2, 2])
        >>> (-prob.log()).sum().backward()
        >>> optimizer.step()
    """

    def __init__(
        self,
        nmode: int | None = None,
        squeezing: Any = None,
        unitary: Any = None,
        cutoff: int | None = None,
        backend: str = 'gaussian',
        basis: bool = True,
        detector: str = 'pnrd',
        *,
        preset: str | None = None,
        den_mat: bool = False,
        requires_grad: bool = False,
    ) -> None:
        if preset is not None:
            if any(x is not None for x in (nmode, squeezing, unitary)):
                raise ValueError('Specify either a preset or nmode, squeezing and unitary, but not both')
            values = _read_preset(preset)
            nmode = len(values['squeezing'])
        else:
            if squeezing is None or unitary is None:
                raise ValueError('Specify squeezing and unitary, or a preset')
            if not isinstance(squeezing, torch.Tensor):
                squeezing = torch.tensor(squeezing).reshape(-1)
            if nmode is None:
                nmode = len(squeezing)
            # Use floating controls even for integer zeros, so training and preset reloads retain fractions.
            device = squeezing.device
            if device.type == 'cpu' and isinstance(unitary, torch.Tensor):
                device = unitary.device
            dtype = torch.double if squeezing.dtype == torch.double else torch.get_default_dtype()
            # Cast on the source device before transfer. Otherwise backward can request FP64 on Metal.
            if device.type == 'mps':
                dtype = torch.float32
                if isinstance(unitary, torch.Tensor) and unitary.dtype == torch.cdouble:
                    unitary = unitary.to(torch.cfloat)
            squeezing = squeezing.to(dtype).to(device)
            if not isinstance(unitary, torch.Tensor):
                unitary = torch.tensor(unitary, dtype=dtype_map.get(dtype, torch.cfloat)).reshape(-1, nmode)
            assert unitary.dtype in (torch.cfloat, torch.cdouble)
            assert unitary.shape[-1] == unitary.shape[-2] == nmode
            assert is_unitary(unitary)
        if cutoff is None:
            cutoff = 3
        super().__init__(
            nmode=nmode,
            init_state='vac',
            cutoff=cutoff,
            backend=backend,
            basis=basis,
            den_mat=den_mat,
            detector=detector,
            name='GBS',
        )
        if preset is not None:
            for wire, inputs in enumerate(values['squeezing']):
                self.s(wire, *inputs)
            # The MZI layers of a Clements mesh, in the order used by clements().
            wires = [wire for layer in range(nmode) for wire in range(layer % 2, nmode - 1, 2)]
            for wire, inputs in zip(wires, values['mzi'], strict=True):
                self.mzi([wire, wire + 1], inputs)
            for wire, phase in enumerate(values['phase']):
                self.ps(wire, phase)
        else:
            # Clements follows the initial state. The initially zero phases must also be able
            # to hold the full precision of any angles supplied by load_preset.
            self.to(squeezing)
            for i in range(self.nmode):
                self.s(i, squeezing[i], squeezing.new_zeros(()))
            self.clements(unitary)
        if requires_grad:
            for gate, names in self._gbs_gates():
                gate.requires_grad = True
                # Optimizers update parameters in place, which must not change the tensors given by the caller.
                gate.init_para([getattr(gate, name).detach().clone() for name in names])

    def _gbs_gates(self) -> list[tuple[Gate, tuple[str, ...]]]:
        """List the squeezers, MZIs and phase shifters built with the circuit and the names of their parameters."""
        names = [('r', 'theta')] * self.nmode + [('theta', 'phi')] * (self.nmode * (self.nmode - 1) // 2)
        names += [('theta',)] * self.nmode
        # Later gates are always appended.
        return list(zip(self.operators[: len(names)], names, strict=True))

    def load_preset(self, name: str) -> None:
        """Reset the squeezers and the interferometer to a preset with the same number of modes.

        The parameter objects, their device and precision, and all gates added after construction are kept.
        The result of the last run is discarded. Gradients and optimizer states are not changed.

        Args:
            name: The name of the preset, as listed in :class:`GaussianBosonSampling`.
        """
        values = _read_preset(name)
        if len(values['squeezing']) != self.nmode:
            raise ValueError(f'Preset {name!r} has {len(values["squeezing"])} modes, but the circuit has {self.nmode}')
        self._invalidate_state()
        inputs = [*values['squeezing'], *values['mzi'], *([phase] for phase in values['phase'])]
        with torch.no_grad():
            for (gate, names), row in zip(self._gbs_gates(), inputs, strict=True):
                for key, value in zip(names, row, strict=True):
                    current = getattr(gate, key)
                    if isinstance(current, nn.Parameter):
                        current.fill_(value)
                    else:
                        # A buffer can be a view of a tensor given by the caller.
                        setattr(gate, key, torch.full_like(current, value))
                gate.update_matrix()
                gate.update_transform_xp()


def gkp_from_gbs(
    *,
    preset: str | None = None,
    squeezing: Any = None,
    unitary: Any = None,
    photons: Any = None,
    keep: int | torch.Tensor | None = None,
    cutoff: int = 50,
) -> tuple[BargmannState, torch.Tensor]:
    """Prepare an approximate GKP state by photon counting on an ideal Gaussian Boson Sampling circuit.

    Specify the circuit by a ``preset`` or by ``squeezing`` and ``unitary``, as in :class:`GaussianBosonSampling`.
    All modes but one are detected. To change the optics, add loss or optimize the parameters, build the circuit
    with ``GaussianBosonSampling(..., backend='bargmann')`` and call ``post_select()`` instead.
    A preset follows the default dtype. Use ``torch.set_default_dtype(torch.float64)`` for double precision.
    For manual circuits the state and probability follow the circuit device, including MPS.

    See https://arxiv.org/abs/1902.02323

    Args:
        preset: The name of a stored circuit. Default: ``None``
        squeezing: The squeezing magnitude of each mode. Default: ``None``
        unitary: The unitary matrix of the interferometer. Default: ``None``
        photons: The photon number detected on each mode except ``keep``, in ascending wire order.
            Default: ``None`` (the photon numbers of the preset, which require the last mode to be kept)
        keep: The integer index of the output mode, optionally a scalar tensor. Default: ``None`` (the last mode)
        cutoff: The default Fock space truncation of ``state.to_fock()``. It does not truncate the simulation.
            The populations beyond the default are about 1e-6 or less for all presets. Default: 50

    Returns:
        The normalized single-mode state and the success probability with shape ``(1,)``.

    Examples:
        >>> state, prob = gkp_from_gbs(preset='5m_2222')
        >>> print(f'{prob.item():.3e}')
        3.942e-04
    """
    cir = GaussianBosonSampling(squeezing=squeezing, unitary=unitary, backend='bargmann', preset=preset)
    last = cir.nmode - 1
    if keep is None:
        keep = last
    if isinstance(keep, torch.Tensor) and keep.ndim == 0:
        keep = keep.item()
    if isinstance(keep, bool) or not isinstance(keep, (int, np.integer)) or not 0 <= keep <= last:
        raise ValueError(f'keep must be a mode index from 0 to {last}, but got {keep}')
    if photons is None:
        if preset is None:
            raise ValueError('photons is required without a preset')
        if keep != last:
            raise ValueError(f'The photon numbers of a preset apply to keep={last}. Specify photons for another mode')
        photons = _read_preset(preset)['photons']
    cir()
    return cir.post_select([wire for wire in range(cir.nmode) if wire != keep], photons, cutoff=cutoff)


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

    def load_preset(self, name: str) -> None:
        """Reject presets, because the graph defines the circuit."""
        raise NotImplementedError('GraphGBS does not support presets. Use GaussianBosonSampling instead.')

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
