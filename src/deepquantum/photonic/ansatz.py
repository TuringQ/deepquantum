"""Ansatze: various photonic quantum circuits"""

import copy
from typing import Any

import networkx as nx
import numpy as np
import torch
from numpy.typing import ArrayLike
from scipy.optimize import root

from ..qmath import is_unitary
from .circuit import QumodeCircuit
from .qmath import sort_dict_fock_basis, takagi
from .state import FockState


class Clements(QumodeCircuit):
    """Clements circuit."""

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
        """List the gates in circuit order as ``('ps', wire)`` or ``('mzi', wire)`` acting on ``(wire, wire + 1)``.

        The MZI layers alternate between the pairs ``(0, 1), (2, 3), ...`` and ``(1, 2), (3, 4), ...``, starting
        with the first kind. The phase shifters come after the MZIs if ``phi_first`` and before them otherwise.
        """
        mzis = [('mzi', wire) for layer in range(self.nmode) for wire in range(layer % 2, self.nmode - 1, 2)]
        shifters = [('ps', wire) for wire in range(self.nmode)]
        return mzis + shifters if self.phi_first else shifters + mzis

    def dict2data(self, angle_dict: dict, dtype: torch.dtype = torch.float) -> torch.Tensor:
        """Convert the phase-shifter dictionary of a decomposition to the input data for the circuit.

        Use the ``dic_pos`` returned by :meth:`~deepquantum.photonic.decompose.UnitaryDecomposer.decomp` with
        ``'cssr'`` for ``phi_first=True`` or ``'cssl'`` for ``phi_first=False``.

        Args:
            angle_dict: Mapping from ``(mode, column)`` to an angle, where column ``k`` is the ``k``-th phase
                shifter on that mode. Angles can be numbers or tensors of shape ``()`` or ``(batch,)``.
            dtype: The dtype of the returned data. Tensor angles keep their device even when
                the default device differs. Default: ``torch.float``

        Returns:
            A tensor of shape ``(nmode**2,)`` for scalar angles or ``(batch, nmode**2)`` for angles of shape
            ``(batch,)``, ordered like the encoded gates of the circuit with ``(theta, phi)`` for each MZI.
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
            unitary = torch.tensor(unitary, dtype=torch.cfloat).reshape(-1, nmode)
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
