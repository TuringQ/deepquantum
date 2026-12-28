"""Time domain multiplexing"""

from collections.abc import Sequence
from typing import Any

import torch

from ..utils import _tensor_from_values
from .circuit import QumodeCircuit
from .gradient import _record_loss_fields
from .state import BargmannState, GaussianState
from .submode import SubmodeResult


class QumodeCircuitTDM(QumodeCircuit):
    r"""Time-domain-multiplexed photonic quantum circuit.

    Note:
        Use double precision for large squeezing to reduce cancellation in conditional covariances.
        Homodyne uses the exact single-quadrature update without a finite-squeezing approximation.

    Args:
        nmode: The number of spatial modes in the circuit.
        init_state: The initial state of the circuit. It can be a vacuum state with ``'vac'``.
            For Gaussian backend, it can be arbitrary Gaussian states with ``[cov, mean]``.
            Use ``xxpp`` convention and :math:`\hbar=2` by default.
        cutoff: The Fock space truncation. Default: ``None``
        backend: One of ``'gaussian'``, ``'bosonic'`` or ``'bargmann'``. Default: ``'gaussian'``
        name: The name of the circuit. Default: ``None``
        den_mat: Use density kernels on the Bargmann backend. Set to ``False`` for pure trajectories
            with ideal single-mode detectors. Default: ``True``
    """

    def __init__(
        self,
        nmode: int,
        init_state: Any,
        cutoff: int | None = None,
        backend: str = 'gaussian',
        name: str | None = None,
        *,
        den_mat: bool = True,
    ) -> None:
        assert backend in ('gaussian', 'bosonic', 'bargmann')
        if isinstance(init_state, BargmannState):
            backend = 'bargmann'
            if den_mat:
                init_state = init_state.to_dm()
        super().__init__(
            nmode=nmode,
            init_state=init_state,
            cutoff=cutoff,
            backend=backend,
            basis=False,
            den_mat=backend == 'bargmann' and den_mat,
            detector='pnrd',
            name=name,
            mps=False,
            chi=None,
        )
        self.samples = None
        self.densities = None

    def forward(
        self,
        data: torch.Tensor | None = None,
        state: Any = None,
        nstep: int | None = None,
        *,
        memory: GaussianState | Sequence[torch.Tensor] | BargmannState | None = None,
        samples: Any = None,
        lo: Any = None,
    ) -> list[torch.Tensor] | BargmannState | SubmodeResult:
        r"""Perform a forward pass of the TDM photonic quantum circuit and return the final state.

        Args:
            data: The input data for the ``encoders`` with the shape of
                :math:`(\text{batch}, \text{ntimes}, \text{nfeat})`. Default: ``None``
            state: Initial spatial or full concurrent state. Mutually exclusive with
                ``memory`` and registered sources. Default: ``None``
            nstep: Number of steps. Defaults to the supplied record length, data length or one.
            memory: Gaussian or Bargmann loop modes in next-step order. With explicit memory, prepare
                fresh spatial inputs from ``init_state`` on every step. Otherwise an initial spatial
                state enters on the first step only. Registered sources prepare each step. Default: ``None``
            samples: Fixed Homodyne records in instrument units, in measurement registration order.
                Supply shape ``(batch, nwire, nstep)``. The first two axes can be omitted when singleton.
                Supported on Gaussian and Bargmann circuits. Default: ``None`` (sample sequentially)
            lo: A shared LO profile or one per measurement in the common orthogonal basis.
                Default: ``None`` (first basis mode)

        Returns:
            The full Homodyne-conditioned state after the last step. Measured ports are reset to
            vacuum. Use ``tdm_memory(state)`` on Gaussian and Bargmann circuits for continuation.
            ``self.samples`` stores the records with singleton batch and wire axes squeezed.
            For fixed records, ``self.densities`` has shape ``(batch, nstep)``. Each entry is the
            joint density of that step's readings given the preceding records, multiplied by any
            input weight entering that step. Their product gives the sequence density.
        """
        assert self._with_delay, 'No delay loop.'
        for i in range(self.nmode):
            assert i in self.wires_homodyne
        if self.backend == 'bosonic' and (memory is not None or samples is not None or lo is not None):
            raise NotImplementedError('TDM memory, fixed records and LO profiles require Gaussian or Bargmann states.')
        if samples is not None:
            if isinstance(samples, (list, tuple)):
                # Keep Python records at circuit precision and tensor entries on the autograd graph.
                try:
                    samples = _tensor_from_values(samples, self.measurements[0].phi.dtype)
                except TypeError as exc:
                    raise ValueError('samples must contain real quadrature outcomes.') from exc
            else:
                samples = torch.as_tensor(samples)
            if not 1 <= samples.ndim <= 3 or (nstep is not None and nstep != samples.shape[-1]):
                raise ValueError('samples must have a trailing axis of length nstep.')
            nstep = samples.shape[-1]
        if data is not None:
            assert data.ndim == 3
            if nstep is None:
                nstep = data.shape[1]
        if nstep is None:
            nstep = 1
        if type(nstep) is not int or nstep < 1:
            raise ValueError('nstep must be a positive integer.')
        if lo is not None and not self._uses_submodes:
            raise ValueError('Configure orthogonal basis modes before specifying local-oscillator coefficients.')
        result, self.densities = self._run_steps(data, state, nstep, memory, samples, lo)
        return result

    @_record_loss_fields
    def _run_steps(
        self, data: torch.Tensor | None, state: Any, nstep: int, memory: Any, samples: torch.Tensor | None, lo: Any
    ) -> tuple[list[torch.Tensor] | BargmannState | SubmodeResult, torch.Tensor | None]:
        """Collect detector derivatives across the whole trajectory before attaching them to outputs."""
        fresh_each_step = memory is not None or bool(self.sources)
        records, densities = [], []
        for i in range(nstep):
            data_i = None if data is None else data[:, i % data.shape[1], :]
            if isinstance(state, SubmodeResult):
                if state.backend != self.backend or not self._uses_submodes:
                    raise ValueError('The supplied concurrent state does not match the submode circuit.')
                state = state.to_joint()
            super().forward(data_i, state=state, memory=memory)
            if samples is None:
                record = self.measure_homodyne(shots=1, lo=lo)
            else:
                record, density = self._measure_native_homodyne(samples=samples[..., i], lo=lo)
                densities.append(density)
            records.append(record)
            self.__dict__['state'] = self.state_measured
            if i + 1 < nstep:
                state = None if fresh_each_step else self.state
                memory = self.tdm_memory(self.state) if fresh_each_step else None
        self.samples = torch.stack(records, dim=-1)
        return self.state, torch.stack(densities, dim=-1) if densities else None

    def get_samples(self, wires: int | list[int] | None = None) -> torch.Tensor:
        """Get the measured samples in increasing spatial wire order, retaining the wire axis."""
        if wires is None:
            wires = self.wires
        wires = sorted(self._convert_indices(wires))
        positions = [self.wires_homodyne.index(w) for w in wires]
        samples = self.samples.unsqueeze(-2) if self.nmode == 1 else self.samples
        return samples[..., positions, :]
