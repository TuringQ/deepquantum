"""Photonic quantum circuit"""

import itertools
import math
import warnings
from collections import Counter, defaultdict
from collections.abc import Generator, Sequence
from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
from dataclasses import replace
from functools import cache, partial
from operator import index as operator_index
from typing import Any, TYPE_CHECKING, overload

import numpy as np
import torch
from svgwrite import Drawing
from torch import nn, vmap
from torch.distributions.multivariate_normal import MultivariateNormal

import deepquantum.photonic as dqp

from ..qmath import block_sample, get_prob_mps, inner_product_mps, is_positive_definite, sample_sc_mcmc
from ..state import MatrixProductState
from ..utils import _copy_circuit, _default_complex_dtype, _promote_pair, _snapshot_tensor
from .bargmann import _total_photon_probabilities
from .channel import DisplacementChannel, OPA, PhotonLoss, _CalibratedLossChannel
from .decompose import UnitaryDecomposer
from .distributed import measure_dist
from .draw import DrawCircuit
from .gate import (
    Barrier,
    BeamSplitter,
    BeamSplitterPhi,
    BeamSplitterSingle,
    BeamSplitterTheta,
    ControlledX,
    ControlledZ,
    CrossKerr,
    CubicPhase,
    DelayBS,
    DelayMZI,
    Displacement,
    DisplacementMomentum,
    DisplacementPosition,
    Kerr,
    MZI,
    PhaseShift,
    QuadraticPhase,
    Squeezing,
    Squeezing2,
    UAnyGate,
)
from .gradient import _attach, _loss_readout, _physical_probability, _record_loss_fields, _resume, _resume_moments
from .hafnian_ import hafnian
from .hardware import HardwareModel, Loss, _HardwareRun
from .kensingtonian_ import kensingtonian
from .measurement import Generaldyne, Homodyne, _HomodyneSettings
from .moments import (
    first_order_indices,
    gaussian_marginal,
    moment_powers,
    moment_wires,
    photon_number_mean_var_cv,
    photon_number_mean_var_fock,
    photon_number_moments_bosonic,
    photon_number_moments_fock,
    photon_number_moments_gaussian,
    project_quadrature_mean,
    project_quadrature_moments,
    quadrature_angles,
    quadrature_mean_fock,
    quadrature_moments_fock,
    quadrature_moments_from_raw,
    quadrature_weight,
    resolve_photon_centering,
    wick_moments,
)
from .operation import Channel, Delay, Gate, Operation
from .qmath import (
    align_shape,
    fock_combinations,
    measure_fock_tensor,
    permanent,
    product_factorial,
    quadrature_to_ladder,
    sample_homodyne_fock,
    sample_reject_bosonic,
    shift_func,
    sort_dict_fock_basis,
    sub_matrix,
    williamson,
)
from .source import SinglePhotonSource, Submodes, ThermalSource, _CatSource, _GridSource
from .state import (
    BargmannState,
    BosonicState,
    CatState,
    DistributedFockState,
    FockState,
    GKPStateBargmann,
    GKPStateBosonic,
    GaussianState,
    QunaughtStateBargmann,
    QunaughtStateBosonic,
    combine_bosonic_states,
)
from .torontonian_ import torontonian
from .utils import _basis_wires, _chunk_capacity

if TYPE_CHECKING:
    from .submode import _SubmodeBlocks, _SubmodeCircuit


# The logical |1> amplitude uses exp(-i * phi).
_GKP_ANGLES = {
    '0': (0.0, 0.0),
    '1': (math.pi, 0.0),
    '+': (math.pi / 2, 0.0),
    '-': (math.pi / 2, math.pi),
    '+i': (math.pi / 2, -math.pi / 2),
    '-i': (math.pi / 2, math.pi / 2),
}

_PASSIVE = (
    PhaseShift,
    BeamSplitter,
    BeamSplitterPhi,
    BeamSplitterTheta,
    BeamSplitterSingle,
    MZI,
    UAnyGate,
    PhotonLoss,
)
_SHEARS = (QuadraticPhase, ControlledX, ControlledZ)
_ACTIVE = (
    Squeezing,
    Squeezing2,
    Displacement,
    DisplacementPosition,
    DisplacementMomentum,
    OPA,
    DisplacementChannel,
    *_SHEARS,
)

# These operations transform first moments as X @ mean at every control setting.
# Exact types let custom affine gates with an added displacement use the general formula.
_ZERO_MEAN_PRESERVING_OPS = {
    *_PASSIVE,
    Barrier,
    Squeezing,
    Squeezing2,
    *_SHEARS,
    OPA,
}


class QumodeCircuit(Operation):
    r"""Photonic quantum circuit.

    Args:
        nmode: The number of modes in the circuit.
        init_state: The initial state of the circuit. It can be a vacuum state with ``'vac'`` or ``'zeros'``.
            For Fock backend, it can be a Fock basis state, e.g., ``[1,0,0]``, or a Fock state tensor,
            e.g., ``[(1/2**0.5, [1,0]), (1/2**0.5, [0,1])]``. Alternatively, it can be a tensor representation.
            For Gaussian backend, it can be arbitrary Gaussian states with ``[cov, mean]``.
            For Bosonic backend, it can be arbitrary linear combinations of Gaussian states
            with ``[cov, mean, weight]``, or a list of local Bosonic states.
            For Bargmann backend, it can be any input accepted by ``BargmannState``.
            Use ``xxpp`` convention and :math:`\hbar=2` by default.
        cutoff: The Fock space truncation. For Bargmann backend, it only controls Fock readout.
            Default: ``None``
        backend: Use ``'fock'`` for Fock backend, ``'gaussian'`` for Gaussian backend,
            ``'bosonic'`` for Bosonic backend or ``'bargmann'`` for Bargmann backend. Default: ``'fock'``
        basis: Whether to use the representation of Fock basis state for the initial state. Default: ``True``
        den_mat: Whether to use density matrix representation. Fock state tensors store the matrix elements
            and Bargmann states store the analytic kernel of the density operator. Gaussian evolution uses
            covariance and mean. For Gaussian photon-count conditioning, ``True`` selects a Bargmann density
            kernel. With ``False``, resolved PNR counts on a pure Gaussian output can retain a Bargmann ket.
            Threshold post-selection always returns a density operator.
            Default: ``False``
        detector: Use ``'pnrd'`` for the photon-number-resolving detector,
            ``'threshold'`` for the threshold detector, or ``'click'`` for the click-counting detector.
            Each forward pass uses this circuit default unless it specifies a detector for its output.
            Changing ``cir.detector`` after a forward pass sets the default for future runs.
            Ordinary Gaussian probabilities and sampling support all three. Photon-counting post-selection
            on Fock, Gaussian and Bargmann backends supports ``'pnrd'`` and ``'threshold'``.
            For ``'click'``, each mode has ``cutoff - 1`` threshold detectors and ``cutoff`` possible outcomes.
            Default: ``'pnrd'``
        name: The name of the circuit. Default: ``None``
        mps: Whether to use matrix product state representation. Default: ``False``
        chi: The bond dimension for matrix product state representation. Default: ``None``

    Note:
        Set ``torch.set_default_dtype(torch.float64)`` before constructing the circuit and its gates
        to use double precision for Python inputs. An explicit control tensor retains its own precision.

        ``copy.deepcopy(cir)`` keeps the latest output readable as an independent snapshot.
        Run the copy again to differentiate its output with respect to new data or its own parameters.
        Parameters shared by several gates remain shared within the copy.
    """

    wires: list[int]

    def __init__(
        self,
        nmode: int,
        init_state: Any,
        cutoff: int | None = None,
        backend: str = 'fock',
        basis: bool = True,
        den_mat: bool = False,
        detector: str = 'pnrd',
        name: str | None = None,
        mps: bool = False,
        chi: int | None = None,
    ) -> None:
        super().__init__(name=name, nmode=nmode, wires=list(range(nmode)), cutoff=cutoff, den_mat=den_mat)
        self.backend = backend.lower()
        self.basis = basis
        self.detector = self._normalize_detector(detector)
        self.mps = mps
        self.chi = chi
        self.set_init_state(init_state)
        self.operators = nn.Sequential()
        self.encoders = []
        self.measurements = nn.ModuleList()
        self.wires_homodyne = []
        self.ndata = 0
        self.depth = np.array([0] * nmode)

        self._lossy = False
        self._nloss = 0
        # Fock basis state
        self._has_batch_padding_mode = False  # an uncoupled mode equalizes photon totals in a batch
        self._init_state_forward = None  # includes any loss-environment modes and batch padding mode
        self._out_fock_basis = None  # the output Fock basis states
        self._reset_fock_basis = True  # whether to recompute the output Fock basis states in forward()
        self._init_state_sample = None  # for _sample_mcmc_fock()
        # TDM
        self._with_delay = False
        self._nmode_tdm = self.nmode
        self._ntau_dict = defaultdict(list)  # {wire: [tau1, tau2, ...]}
        self._unroll_dict = None  # {wire_space: [wires_delay_n, ..., wires_delay_1, wire_space_concurrent]}
        self._tdm_structure = None
        self._tdm_gate_map = []  # (operation location, source gate, spatial wires, optional loop wires)
        self._tdm_measurement_map = []
        self.hardware_model: HardwareModel | None = None
        self.sources = nn.ModuleDict()

    @property
    def _uses_submodes(self) -> bool:
        """Whether the configured hardware or single-photon sources require evolution in an orthogonal mode basis."""
        return (
            self.hardware_model is not None
            and self.hardware_model._has_submodes
            or any(
                isinstance(source, SinglePhotonSource) and (self.backend == 'fock' or source.components.shape[0] > 1)
                for source in self.sources.values()
            )
        )

    def set_hardware_model(self, model: HardwareModel | None) -> None:
        """Attach a hardware model before creating the optimizer, or pass ``None`` to remove it."""
        if model is not None:
            self._validate_hardware_model(model)
        self.hardware_model = model
        self._invalidate_state()

    def _validate_hardware_model(self, model: HardwareModel) -> None:
        if not isinstance(model, HardwareModel):
            raise TypeError('model must be a HardwareModel or None.')
        if self.backend == 'fock':
            if not self.basis and (not self.den_mat or self.mps) and any(isinstance(m, Loss) for m in model.modules()):
                raise NotImplementedError('Fock state tensor loss requires a density matrix (den_mat=True).')
            if self.basis and any(
                b.where is not None and not isinstance(b.plugin, (Loss, Submodes)) for b in model.bindings.values()
            ):
                raise NotImplementedError(
                    'Fock basis state plugins support loss and orthogonal-basis coefficients only.'
                )
        if (
            self.backend == 'bargmann'
            and not self.den_mat
            and any(isinstance(b.plugin, Loss) and b.op_types != (Homodyne,) for b in model.bindings.values())
        ):
            raise NotImplementedError('Bargmann hardware loss requires den_mat=True')
        gates = [gate for op in self.operators for gate in (op.gates if isinstance(op, Delay) else [op])]
        for op in gates:
            if not isinstance(op, (Gate, Channel)):
                raise NotImplementedError('HardwareModel requires gates and channels.')
            if (
                self.backend in ('gaussian', 'bosonic')
                and isinstance(op, Gate)
                and not isinstance(op, Barrier)
                # Gates such as UAnyGate build matrix_xp lazily in their own transform.
                and type(op).update_transform_xp is Gate.update_transform_xp
                and not hasattr(op, 'matrix_xp')
            ):
                raise NotImplementedError(f'{op.name} has no Gaussian transformation.')
        model._validate(list(self.operators) + list(self.measurements), self.nmode)
        for binding, wires in model._io_bindings(self.wires, 'input'):
            if isinstance(binding.plugin, Submodes) and any(
                isinstance(self.sources[str(wire)], SinglePhotonSource) for wire in wires if str(wire) in self.sources
            ):
                raise ValueError('single_photon() already defines its submodes; do not also set input().submodes().')

    def set_init_state(self, init_state: Any, *, wires: int | list[int] | None = None) -> None:
        """Set the circuit's base state or register an independent one-mode input.

        Args:
            init_state: A full input state, or a one-mode ``BargmannState`` when ``wires`` is given.
                A density operator requires a circuit with ``den_mat=True``, which also accepts kets.
            wires: A single Bargmann input wire. It must be vacuum in the base state to avoid
                discarding correlations. Replaces only the source on this wire, keeping other
                sources and all gates. Omit to replace the whole input, superseding earlier
                local assignments while retaining sources registered by optical operations.
        """
        if wires is not None:
            if self.backend != 'bargmann':
                raise NotImplementedError('Local state inputs require the Bargmann backend')
            if not isinstance(init_state, BargmannState) or init_state.nmode != 1:
                raise ValueError('Expected a one-mode BargmannState')
            if init_state.den_mat and not self.den_mat:
                raise ValueError('A density operator requires den_mat=True')
            selected = moment_wires(wires, self.nmode)
            if len(selected) != 1:
                raise ValueError('Expected a single input wire')
            self.init_state._remove_vacuum(selected)
            # A device or precision change on the circuit must not move the caller's state.
            local = init_state._new(init_state.polyexp)
            local._local_input = True
            self._set_local_state(selected[0], local)
            return
        self._invalidate_state()
        if self.backend == 'bargmann' and not isinstance(init_state, BargmannState):
            assert not self.mps, 'MPS is not supported by the Bargmann backend'
            init_state = BargmannState(init_state, nmode=self.nmode, cutoff=self.cutoff, den_mat=self.den_mat)
        if isinstance(init_state, BargmannState):
            assert self.nmode == init_state.nmode
            # A stale input would trace out part of a new joint density operator.
            for wire, source in list(getattr(self, 'sources', {}).items()):
                if getattr(source, '_local_input', False):
                    del self.sources[wire]
            self.backend = 'bargmann'
            self.mps = False
            self.den_mat = init_state.den_mat
            self.cutoff = init_state.cutoff
            self.init_state = init_state
            return
        if isinstance(init_state, (FockState, GaussianState, BosonicState, MatrixProductState)):
            if isinstance(init_state, MatrixProductState):
                assert self.nmode == init_state.nsite
                assert self.backend == 'fock' and not self.basis, (
                    'Only support MPS for Fock backend with Fock state tensor.'
                )
                self.mps = True
                self.chi = init_state.chi
                self.cutoff = init_state.qudit  # if self.cutoff is changed, the operators should be reset
            else:
                assert self.nmode == init_state.nmode
                self.mps = False
                self.cutoff = init_state.cutoff  # if self.cutoff is changed, the operators should be reset
                if isinstance(init_state, FockState):
                    self.backend = 'fock'
                    self.basis = init_state.basis
                    self.den_mat = init_state.den_mat
                elif isinstance(init_state, GaussianState):
                    self.backend = 'gaussian'
                elif isinstance(init_state, BosonicState):
                    self.backend = 'bosonic'
            self.init_state = init_state
        else:
            if self.mps:
                assert self.backend == 'fock' and not self.basis, (
                    'Only support MPS for Fock backend with Fock state tensor.'
                )
                assert self.cutoff is not None, 'Please set the cutoff.'
                self.init_state = MatrixProductState(
                    nsite=self.nmode, state=init_state, chi=self.chi, qudit=self.cutoff, normalize=False
                )
            else:
                if self.backend == 'fock':
                    self.init_state = FockState(
                        state=init_state, nmode=self.nmode, cutoff=self.cutoff, basis=self.basis, den_mat=self.den_mat
                    )
                elif self.backend == 'gaussian':
                    self.init_state = GaussianState(state=init_state, nmode=self.nmode, cutoff=self.cutoff)
                elif self.backend == 'bosonic':
                    if isinstance(init_state, list) and all(isinstance(s, BosonicState) for s in init_state):
                        self.init_state = combine_bosonic_states(states=init_state, cutoff=self.cutoff)
                        if self.init_state.nmode < self.nmode:
                            nmode = self.nmode - self.init_state.nmode
                            vac = BosonicState(state='vac', nmode=nmode, cutoff=self.cutoff)
                            self.init_state.tensor_product(vac)
                        assert self.init_state.nmode == self.nmode
                    else:
                        self.init_state = BosonicState(state=init_state, nmode=self.nmode, cutoff=self.cutoff)
                self.cutoff = self.init_state.cutoff

    def _invalidate_state(self) -> None:
        """Discard execution results after a circuit, state or device change."""
        self.__dict__['state'] = None
        self._state_raw = None
        self._state_detector = None
        self._state_units = None
        self._state_gaussian_ket = False
        self._prepared_bosonic_weight = None
        self._pnr_input_cov = None
        self._count_input_displaced = None
        self.state_measured = None
        self.__dict__['_submode_circuit'] = None

    @staticmethod
    def _normalize_detector(detector: str) -> str:
        """Return the canonical photon-counting detector name."""
        if not isinstance(detector, str) or detector.lower() not in ('pnrd', 'threshold', 'click'):
            raise ValueError('detector must be pnrd, threshold or click')
        return detector.lower()

    def _readout_detector(self, detector: str | None = None) -> str:
        """Resolve a readout override against the latest output or the circuit default."""
        if detector is None:
            detector = self._state_detector or self.detector
        return self._normalize_detector(detector)

    def _apply(self, fn: Any, recurse: bool = True) -> 'QumodeCircuit':
        self._invalidate_state()
        return super()._apply(fn, recurse=recurse)

    def __deepcopy__(self, memo: dict[int, Any]) -> 'QumodeCircuit':
        """Copy circuit bindings and saved values without carrying over the original autograd graph."""
        for module in self.modules():
            # Endpoint derivatives belong to the old graph and may also be shared with a Bargmann state.
            if fields := getattr(module, '_loss_fields', None):
                memo.setdefault(id(fields), {})
            if isinstance(module, DistributedFockState):
                # Reset reads the original amplitude list in addition to the registered buffers.
                for amplitude, _ in module.state:
                    if isinstance(amplitude, torch.Tensor):
                        _snapshot_tensor(amplitude, memo, keep_grad=True)
        outputs = tuple(vars(self).get(name) for name in ('state', '_state_raw', 'state_measured'))
        return _copy_circuit(self, memo, outputs)

    def __add__(self, rhs: 'QumodeCircuit') -> 'QumodeCircuit':
        """Addition of the ``QumodeCircuit``.

        The combined circuit inherits the first circuit's initial state and source objects.
        Registering or replacing a source on either circuit leaves the other circuit's registrations unchanged.
        """
        if self.hardware_model is not None or rhs.hardware_model is not None:
            raise ValueError('Compose ideal circuits before attaching HardwareModel.')
        assert self.nmode == rhs.nmode
        cir = QumodeCircuit(
            nmode=self.nmode,
            init_state=self.init_state,
            cutoff=self.cutoff,
            backend=self.backend,
            basis=self.basis,
            den_mat=self.den_mat,
            detector=self.detector,
            name=self.name,
            mps=self.mps,
            chi=self.chi,
        )
        cir.operators = self.operators + rhs.operators
        cir.encoders = self.encoders + rhs.encoders
        cir.measurements = rhs.measurements
        cir.wires_homodyne = rhs.wires_homodyne
        cir.npara = self.npara + rhs.npara
        cir.ndata = self.ndata + rhs.ndata
        cir.depth = self.depth + rhs.depth

        cir._lossy = self._lossy or rhs._lossy
        cir._nloss = self._nloss + rhs._nloss
        cir.sources = nn.ModuleDict(self.sources)

        cir._with_delay = self._with_delay or rhs._with_delay
        cir._nmode_tdm = self._nmode_tdm + rhs._nmode_tdm - self.nmode
        cir._ntau_dict = defaultdict(list)
        for key, value in self._ntau_dict.items():
            cir._ntau_dict[key].extend(value)
        for key, value in rhs._ntau_dict.items():
            cir._ntau_dict[key].extend(value)
        return cir

    def _prepare_double(self) -> list[torch.Tensor]:
        """Evaluate the preparation in FP64 without changing global TF32 settings."""
        overrides, promoted = {}, {}
        seen = set()
        for path, module in self.named_modules():
            # add(..., wires=...) shallow-copies gates. Swapping a shared registry
            # twice would restore the temporary tensor instead of the original one.
            for fields in (module._parameters, module._buffers):
                if id(fields) in seen:
                    continue
                seen.add(id(fields))
                for name, t in fields.items():
                    if t is not None and t.dtype in (torch.float32, torch.complex64):
                        if t not in promoted:
                            promoted[t] = t.cdouble() if t.is_complex() else t.double()
                        if name == 'loss_theta' and isinstance(module, _CalibratedLossChannel):
                            module._restore_full_loss(promoted[t], t == torch.pi)
                        overrides[f'{path}.{name}' if path else name] = promoted[t]
        return torch.func.functional_call(self, overrides, (), tie_weights=False)

    @_record_loss_fields
    def forward(
        self,
        data: torch.Tensor | None = None,
        state: Any = None,
        is_prob: bool | None = None,
        detector: str | None = None,
        sort: bool = True,
        stepwise: bool = False,
        *,
        memory: GaussianState | Sequence[torch.Tensor] | BargmannState | None = None,
    ) -> 'torch.Tensor | dict | list[torch.Tensor] | BargmannState | dqp.SubmodeResult':
        """Perform a forward pass of the photonic quantum circuit and return the final-state-related result.

        Args:
            data: The input data for the ``encoders``. Default: ``None``
            state: Overrides inputs prepared by ``gkp``, ``qunaught``, ``gkp_bell``, ``cat`` or
                ``set_init_state(..., wires=...)`` for this forward pass.
                Mutually exclusive with ``memory`` and physical sources such as ``thermal`` and ``single_photon``.
                On a delay circuit it may include the entire concurrent state, including the spatial inputs.
                With submodes, supply a spatial input or a native concurrent state in the circuit's common
                orthogonal basis. Default: ``None``
            is_prob: For Fock backend, whether to return probabilities or amplitudes.
                With ``basis=True``, set ``None`` to return the unitary matrix.
                For Gaussian (Bosonic) backend, whether to return probabilities or the final Gaussian (Bosonic) state.
                Bargmann returns a native state or a ``SubmodeResult`` when orthogonal basis modes are configured.
                It supports state evolution with ``is_prob=None``. Default: ``None``
            detector: Use ``'pnrd'`` for the photon-number-resolving detector,
                ``'threshold'`` for the threshold detector, or ``'click'`` for the click-counting detector.
                Sets the detector for this output and its subsequent readouts, for both states and probability
                tables. Each new forward pass defaults to ``self.detector``. Fock probability tables and
                spatial probability tables with submodes support ``'pnrd'``. Default: ``None``
            sort: Whether to sort dictionary of Fock basis states in the descending order of probabilities.
                Default: ``True``
            stepwise: Whether to use the forward function of each operator for Gaussian backend. Default: ``False``
            memory: The state of the modes in the delay loops, in increasing concurrent wire order.
                With submodes, include all orthogonal basis modes of each loop position in basis order.
                The joint state retains correlations and its original weight across steps.
                Gaussian accepts ``[cov, mean]`` or ``GaussianState``. Bargmann accepts a ``BargmannState``
                and uses the circuit's default Fock readout cutoff. Supply memory on the same device as
                the fresh spatial inputs. Gaussian requires the same dtype. Bargmann promotes their precision.
                Default: ``None`` (vacuum loop modes when only spatial inputs are given)

        Returns:
            The result of the photonic quantum circuit after applying the ``operators``.
            On a delay circuit, the joint state contains the spatial outputs and the modes still in the loops.
            The loop modes are already ordered for the next time step. Measurements are applied separately.
            With orthogonal basis modes, return ``SubmodeResult`` describing the joint or factorized layout.
            On Gaussian and Fock backends, ``is_prob=True`` instead returns spatial photon-count probabilities.
        """
        detector = self._normalize_detector(self.detector if detector is None else detector)
        use_submodes = self._uses_submodes
        if is_prob and detector != 'pnrd' and (self.backend == 'fock' or (use_submodes and self.backend == 'gaussian')):
            raise NotImplementedError('Fock and spatial submode probability tables support only PNR detection.')
        self._invalidate_state()
        self._prepare_unroll_dict()
        if self.hardware_model is not None:
            self._validate_hardware_model(self.hardware_model)
        if memory is not None:
            if state is not None:
                raise ValueError('Supply either state or memory, not both.')
            if not self._with_delay or self.backend not in ('gaussian', 'bargmann'):
                raise ValueError('memory requires a Gaussian or Bargmann circuit with delay loops.')
        # A forward state overrides local input states. Physical sources still require their own preparation.
        has_sources = any(isinstance(s, (ThermalSource, SinglePhotonSource)) for s in self.sources.values())
        if has_sources and state is not None:
            raise ValueError('Use either source preparations or a forward state override.')
        if self.sources and state is None:
            if has_sources and self._with_delay and self.backend not in ('gaussian', 'bargmann'):
                raise NotImplementedError('Unroll source preparations with global_circuit() before execution.')
            state = self._prepare_sources(defer_photons=use_submodes)
        if self.backend != 'fock':
            state = _resume(state, self.init_state)
            if memory is not None:
                memory = _resume(memory, moments=True)
        if use_submodes:
            from .submode import _build_submode_circuit

            if is_prob:
                self._reject_unsupported_bargmann_readout('is_prob=True')
            if self._with_delay:
                if self.backend not in ('gaussian', 'bargmann'):
                    raise NotImplementedError('Use global_circuit() for delay circuits with submodes on this backend.')
                submode_circuit, result = self._forward_tdm_submodes(data, state, memory)
            else:
                submode_circuit = _build_submode_circuit(self, state)
                if self.backend == 'fock' and self.basis:
                    if is_prob is False:
                        raise ValueError(
                            'Readout without resolving orthogonal basis modes sums probabilities; use is_prob=True.'
                        )
                    submode_circuit(data, is_prob=is_prob, sort=sort)
                else:
                    submode_circuit(data)
                result = submode_circuit.result()
            # Keep this execution result out of the registered/trainable module tree.
            self.__dict__['_submode_circuit'] = submode_circuit
            if is_prob:
                self._state_raw = result
                result = self._spatial_submode_readout().spatial_probabilities(detector)
            self.state = result
        else:
            if memory is not None:
                state = self._join_tdm_memory(memory, self.init_state if state is None else state)
            if self.backend == 'fock':
                result = self._forward_fock(data, state, is_prob, sort)
            elif self.backend in ('gaussian', 'bosonic'):
                result = self._forward_cv(data, state, is_prob, detector, stepwise or has_sources)
            else:
                result = self._forward_bargmann(data, state, is_prob)
        if self.backend in ('gaussian', 'bosonic'):
            self._state_units = (dqp.hbar, dqp.kappa)
        self._state_detector = detector
        return result

    def _forward_fock(
        self, data: torch.Tensor | None = None, state: Any = None, is_prob: bool | None = None, sort: bool = True
    ) -> torch.Tensor | dict | list[torch.Tensor]:
        """Perform a forward pass based on the Fock backend.

        Args:
            data: The input data for the ``encoders``. Default: ``None``
            state: The initial state for the photonic quantum circuit. Default: ``None``
            is_prob: Whether to return probabilities or amplitudes. When ``basis=True``, set ``None`` to
                return the unitary matrix. Default: ``None``
            sort: Whether to sort dictionary of Fock basis states in the descending order of probabilities.
                Default: ``True``

        Returns:
            Unitary matrix, Fock state tensor, a dictionary of probabilities or amplitudes, or
            a list of tensors for MPS.
        """
        randomness = 'same' if self.hardware_model is not None else 'error'
        if self._with_delay:
            raise NotImplementedError('Use global_circuit() for Fock simulation of delay loops.')
        if self.mps:
            assert not is_prob
        if state is None:
            state = self.init_state
        if isinstance(state, MatrixProductState):
            assert not self.basis
            state = state.tensors
        elif isinstance(state, FockState):
            state = state.state
        elif not isinstance(state, torch.Tensor):
            state = FockState(state, self.nmode, self.cutoff, self.basis, self.den_mat).state
        if not self.basis and isinstance(state, torch.Tensor) and state.device.type == 'mps':
            max_mps_dim = 16
            mps_dim = 2 * self.nmode + 1 if self.den_mat else self.nmode + 1
            if mps_dim > max_mps_dim:
                warnings.warn(
                    f'Apple Silicon MPS limit ({max_mps_dim} dims) exceeded. Auto-falling back to CPU.',
                    UserWarning,
                    stacklevel=4,
                )
                self.cpu()
                state = state.cpu()
                if isinstance(data, torch.Tensor):
                    data = data.cpu()
        # preprocessing of batched initial states
        if self.basis:
            self._has_batch_padding_mode = False  # reset
            state = self._prepare_init_state(state, reset_fock_basis=self._reset_fock_basis)
            self._init_state_forward = state
        if self.ndata == 0:
            data = None
        if data is None or data.ndim == 1:
            if self.basis:
                assert state.ndim in (1, 2)
                if state.ndim == 1:
                    self.state = self._forward_helper_basis(data, state, is_prob)
                elif state.ndim == 2:
                    self.state = vmap(self._forward_helper_basis, in_dims=(None, 0, None), randomness=randomness)(
                        data, state, is_prob
                    )
            else:
                self.state = self._forward_helper_tensor(data, state)
                if not self.mps and self.state.ndim == self.nmode:
                    self.state = self.state.unsqueeze(0)
        else:
            assert data.ndim == 2
            if self.basis:
                assert state.ndim in (1, 2)
                if state.ndim == 1:
                    self.state = vmap(self._forward_helper_basis, in_dims=(0, None, None), randomness=randomness)(
                        data, state, is_prob
                    )
                elif state.ndim == 2:
                    if data.shape[0] == 1:
                        self.state = vmap(self._forward_helper_basis, in_dims=(None, 0, None), randomness=randomness)(
                            data[0], state, is_prob
                        )
                    else:
                        self.state = vmap(self._forward_helper_basis, in_dims=(0, 0, None), randomness=randomness)(
                            data, state, is_prob
                        )
            else:
                if self.mps:
                    assert state[0].ndim in (3, 4)
                    if state[0].ndim == 3:
                        self.state = vmap(self._forward_helper_tensor, in_dims=(0, None), randomness=randomness)(
                            data, state
                        )
                    elif state[0].ndim == 4:
                        self.state = vmap(self._forward_helper_tensor, in_dims=(0, 0), randomness=randomness)(
                            data, state
                        )
                else:
                    if state.shape[0] == 1:
                        self.state = vmap(self._forward_helper_tensor, in_dims=(0, None), randomness=randomness)(
                            data, state
                        )
                    else:
                        self.state = vmap(self._forward_helper_tensor, in_dims=(0, 0), randomness=randomness)(
                            data, state
                        )
            # for plotting the last data
            self.encode(data[-1])
        if not self.basis and not self.mps:
            rank = 2 * self.nmode if self.den_mat else self.nmode
            # Factorized submode states have separate batch and orthogonal-basis axes.
            # Ordinary Fock states need one batch axis even for an unbatched input.
            leading = self.state.shape[:-rank] if getattr(self, 'factorized', False) else (-1,)
            self.state = self.state.reshape(*leading, *([self.cutoff] * rank))
            leading = self.state.shape[:-rank]
            if is_prob:
                self._state_raw = self.state
                if self.den_mat:
                    matrix = self.state.reshape(*leading, self.cutoff**self.nmode, self.cutoff**self.nmode)
                    probabilities = _physical_probability(matrix.diagonal(dim1=-2, dim2=-1))
                    self.state = probabilities.reshape(*leading, *([self.cutoff] * self.nmode))
                else:
                    self.state = (self.state.conj() * self.state).real
        if sort and self.basis and is_prob is not None:
            self.state = sort_dict_fock_basis(self.state)
        return self.state

    def _forward_helper_basis(
        self, data: torch.Tensor | None = None, state: torch.Tensor | None = None, is_prob: bool | None = None
    ) -> torch.Tensor | dict:
        """Perform a forward pass for one sample if the input is a Fock basis state."""
        self.encode(data)
        unitary = self._get_unitary(self.operators, self.hardware_model)
        if is_prob is None:
            return unitary
        return self._get_fock_basis_results(unitary, state, is_prob)

    def _get_fock_basis_results(
        self, unitary: torch.Tensor, state: torch.Tensor | None, is_prob: bool
    ) -> dict[FockState, torch.Tensor]:
        """Compute Fock basis amplitudes or probabilities from a mode unitary."""
        if state is None:
            state = self.init_state.state
        out_dict = defaultdict(float)
        final_states = self._out_fock_basis
        assert final_states.shape[-1] == state.shape[-1], (
            'Output Fock basis no longer matches the circuit. Call set_fock_basis() again.'
        )
        if self._has_batch_padding_mode:
            unitary = torch.block_diag(unitary, torch.eye(1, dtype=unitary.dtype, device=unitary.device))
        nphoton = int(final_states[0].sum())
        sub_mats = vmap(sub_matrix, in_dims=(None, None, 0))(unitary, state, final_states, nphoton=nphoton)
        per_norms = self._get_permanent_norms(state, final_states).to(unitary.dtype)
        if is_prob:
            rst = vmap(self._get_prob_fock_vmap)(sub_mats, per_norms)
        else:
            rst = vmap(self._get_amplitude_fock_vmap)(sub_mats, per_norms)
        for i in range(len(final_states)):
            final_state = FockState(state=final_states[i], nmode=self.nmode, cutoff=self.cutoff, basis=self.basis)
            if not is_prob:
                assert final_state not in out_dict, (
                    'Amplitudes of reduced states can not be added, please set "is_prob" to be True.'
                )
            out_dict[final_state] += rst[i]
        return dict(out_dict)

    def _forward_helper_tensor(
        self,
        data: torch.Tensor | None = None,
        state: torch.Tensor | list[torch.Tensor] | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Perform a forward pass for one sample if the input is a Fock state tensor."""
        self.encode(data)
        if state is None:
            state = self.init_state
        if self.mps:
            if not isinstance(state, MatrixProductState):
                state = MatrixProductState(
                    nsite=self.nmode, state=state, chi=self.chi, qudit=self.cutoff, normalize=self.init_state.normalize
                )
            state = (
                self.hardware_model(state, self.operators, self.backend, self.wires)
                if self.hardware_model is not None
                else self.operators(state)
            )
            return state.tensors
        else:
            if isinstance(state, FockState):
                state = state.state
            state = self.tensor_rep(state)
            x = (
                self.hardware_model(state, self.operators, self.backend, self.wires)
                if self.hardware_model is not None
                else self.operators(state)
            ).squeeze(0)
            return x

    def _forward_cv(
        self,
        data: torch.Tensor | None = None,
        state: Any = None,
        is_prob: bool | None = None,
        detector: str | None = None,
        stepwise: bool = False,
    ) -> list[torch.Tensor] | dict:
        """Perform a forward pass based on the Gaussian (Bosonic) backend.

        Args:
            data: The input data for the ``encoders``. Default: ``None``
            state: The initial state for the photonic quantum circuit. Default: ``None``
            is_prob: Whether to return probabilities or the final Gaussian (Bosonic) state. Default: ``None``
            detector: Use ``'pnrd'`` for the photon-number-resolving detector,
                ``'threshold'`` for the threshold detector, or ``'click'`` for the click-counting detector.
                Used for this output's probability table. Default: ``None`` (use the circuit default)
            stepwise: Whether to use the forward function of each operator. Default: ``False``

        Returns:
            The final Gaussian (Bosonic) state or a dictionary of probabilities.
        """
        if state is None:
            state = self.init_state
        elif not isinstance(state, (GaussianState, BosonicState)):
            nmode = self.nmode
            is_list_of_tensors = isinstance(state, list) and state and isinstance(state[0], torch.Tensor)
            if is_list_of_tensors and state[0].shape[-1] == 2 * self._nmode_tdm:
                nmode = self._nmode_tdm
            if self.backend == 'gaussian':
                state = GaussianState(state=state, nmode=nmode, cutoff=self.cutoff)
            elif self.backend == 'bosonic':
                state = BosonicState(state=state, nmode=nmode, cutoff=self.cutoff)
        cov, mean = state.cov, state.mean
        if (
            self.backend == 'gaussian'
            and self.hardware_model is None
            and torch.is_grad_enabled()
            and not mean.requires_grad
            and all(type(op) in _ZERO_MEAN_PRESERVING_OPS for op in self.operators)
        ):
            # Snapshot the preparation before loss or interference can make a nonzero mean vanish.
            self._count_input_displaced = mean.ne(0).any()
        if (
            self.backend == 'gaussian'
            and not (self.den_mat or self.sources or self.hardware_model is not None or cov.requires_grad)
            and state.is_pure
            and not any(isinstance(op, Channel) for op in self.operators.modules())
        ):
            # PNR needs the preparation before gate roundoff or later edits to the caller's covariance.
            self._pnr_input_cov = cov.clone()
        weight = state.weight if self.backend == 'bosonic' else None
        # Gaussian evolution preserves the trace and common covariance of built-in sources.
        if weight is not None and state._normalized_source and weight.shape[-1] > 1 and cov.shape[1] == 1:
            self._prepared_bosonic_weight = weight
        if self._with_delay:
            cov, mean = self._unroll_init_state([cov, mean])
        if data is None or data.ndim == 1:
            cov, mean = self._forward_helper_gaussian(data, [cov, mean], stepwise)
            if cov.ndim < state.cov.ndim:
                cov = cov.unsqueeze(0)
            if mean.ndim < state.mean.ndim:
                mean = mean.unsqueeze(0)
        else:
            assert data.ndim == 2
            randomness = 'same' if self.hardware_model is not None else 'error'
            if cov.shape[0] == 1:
                cov, mean = vmap(self._forward_helper_gaussian, in_dims=(0, None, None), randomness=randomness)(
                    data, [cov, mean], stepwise
                )
            else:
                cov, mean = vmap(self._forward_helper_gaussian, in_dims=(0, 0, None), randomness=randomness)(
                    data, [cov, mean], stepwise
                )
            self.encode(data[-1])
        if self._with_delay:
            cov, mean = self._shift_state([cov, mean])
        if is_prob:
            self.state = self._forward_cv_prob(cov, mean, weight, detector, circuit_output=True)
            self._state_raw = (cov, mean)
        else:
            if self.backend == 'gaussian':
                self.state = [cov, mean]
            elif self.backend == 'bosonic':
                self.state = [cov, mean, weight]
        return self.state

    def _forward_helper_gaussian(
        self, data: torch.Tensor | None = None, state: list[torch.Tensor] | None = None, stepwise: bool = False
    ) -> list[torch.Tensor]:
        """Perform a forward pass for one sample if the input is a Gaussian state."""
        self.encode(data)
        operators = self._unroll_operators()
        if any(isinstance(op, Channel) for op in operators):
            stepwise = True
        cov, mean = (self.init_state.cov, self.init_state.mean) if state is None else state
        if self.backend == 'bosonic' and cov.ndim == 3:
            cov = cov.unsqueeze(0)
        if self.hardware_model is not None:
            wires = self._concurrent_wires(self.wires)
            cov, mean = self.hardware_model([cov, mean], operators, self.backend, wires, self.operators)
        elif stepwise:
            cov, mean = operators([cov, mean])
        else:
            if not operators:
                # An identity matmul spreads an overflowing diagonal adjoint to
                # unrelated entries through 0 * inf. Keep the output independent.
                cov = cov.clone()
            else:
                sp_mat, cov = _promote_pair(self._get_symplectic(operators, cov), cov)
                cov = sp_mat @ cov @ sp_mat.mT
            mean = self._get_displacement(mean, operators)
        return [cov.squeeze(0), mean.squeeze(0)]

    def _forward_bargmann(
        self, data: torch.Tensor | None = None, state: Any = None, is_prob: bool | None = None
    ) -> BargmannState:
        """Perform a forward pass based on the Bargmann backend.

        Gates and channels act on the Bargmann kernel by Gaussian integration.
        Evolution does not use Fock truncation. Get the Fock state tensor with ``state.to_fock(cutoff)``.

        Args:
            data: The input data for the ``encoders``. Default: ``None``
            state: The initial state for the photonic quantum circuit. It can be a ``BargmannState``
                or any input accepted by it. Default: ``None``
            is_prob: Whether to return probabilities. True is not supported by the Bargmann backend.
                Use ``state.to_fock(cutoff)`` to compute probabilities in Fock space. Default: ``None``

        Returns:
            The final ``BargmannState`` (not normalized).
        """
        if is_prob:
            raise NotImplementedError(
                'is_prob=True is not supported by the Bargmann backend; '
                'run state = cir(), then convert with state.to_fock(cutoff) to calculate probabilities in Fock space'
            )
        if self.mps or isinstance(self, DistributedQumodeCircuit):
            raise NotImplementedError('The Bargmann backend does not support MPS or distributed circuits')
        if state is None:
            state = self.init_state
        elif not isinstance(state, BargmannState):
            state = BargmannState(state, nmode=self.nmode, cutoff=self.cutoff, den_mat=self.den_mat)
        if self._with_delay and state.nmode == self.nmode:
            nloop = self._nmode_tdm - self.nmode
            state = self._join_tdm_memory(self._tdm_vacuum(nloop, state), state)
        if state.nmode != (self._nmode_tdm if self._with_delay else self.nmode):
            raise ValueError('The number of modes of the state does not match the circuit')
        if state.den_mat != self.den_mat:
            if not self.den_mat:
                raise ValueError('A Bargmann kernel representing a density operator requires den_mat=True')
            state = state.to_dm()
        spatial = self._concurrent_wires(self.wires)
        result = self._evolve_mapped_modes(state, data if self.ndata else None, spatial, state.nmode)
        if self._with_delay:
            result = self._shift_state(result)
        # A forward result must not be registered as a circuit submodule.
        self.__dict__['state'] = result
        return result

    def _forward_tdm_submodes(
        self,
        data: torch.Tensor | None,
        state: Any,
        memory: GaussianState | Sequence[torch.Tensor] | BargmannState | None,
    ) -> 'tuple[_SubmodeCircuit | _SubmodeBlocks, dqp.SubmodeResult]':
        """Evolve one TDM step, keeping any supplied joint memory in its common orthogonal basis."""
        from .submode import _build_submode_circuit, _tdm_submode_inputs

        if self.backend == 'gaussian' and isinstance(state, (list, tuple)):
            state = GaussianState(list(state), cutoff=self.cutoff)
        concurrent = isinstance(state, (GaussianState, BargmannState)) and state.nmode != self.nmode
        plan = _build_submode_circuit(self, None if concurrent else state, joint=memory is not None or concurrent)
        nmode = self._nmode_tdm
        if concurrent:
            if state.nmode != nmode * plan.nsubmode:
                raise ValueError(f'A concurrent state must contain all {nmode * plan.nsubmode} orthogonal basis modes.')
            if self.backend == 'bargmann':
                if isinstance(state, BargmannState) and self.den_mat:
                    state = state.to_dm()
                joint = BargmannState(state, den_mat=self.den_mat, cutoff=self.cutoff)
            elif isinstance(state, GaussianState):
                joint = [state.cov, state.mean]
            else:
                raise ValueError('A Gaussian circuit requires Gaussian moments for the concurrent state.')
            inputs = [(tuple(range(plan.nsubmode)), plan, joint)]
        else:
            inputs = []
            for block, view, fresh in _tdm_submode_inputs(plan):
                loops = memory
                if loops is None:
                    like = fresh if isinstance(fresh, BargmannState) else view.init_state
                    loops = self._tdm_vacuum((nmode - self.nmode) * len(block), like)
                inputs.append((block, view, self._join_tdm_memory(loops, fresh, len(block))))
        spatial = self._concurrent_wires(self.wires)
        run = self.hardware_model._new_run(self.backend, spatial) if self.hardware_model is not None else None
        states, blocks = [], []
        for block, view, joint in inputs:
            joint = self._evolve_mapped_modes(
                joint, data if self.ndata else None, spatial, nmode, submodes=view, run=run
            )
            states.append(self._shift_state(joint, nsubmode=len(block)))
            blocks.append(block)
        if data is not None and self.ndata and data.ndim == 2:
            self.encode(data[-1])
        if self.backend == 'bargmann':
            states = BargmannState._common_dtype(states)
        return plan, dqp.SubmodeResult._from_blocks(states, tuple(blocks), nmode, self.backend, self.den_mat)

    def _spatial_submode_readout(self) -> '_SubmodeCircuit | _SubmodeBlocks | None':
        """Return the spatial readout circuit, tracing out TDM loop modes on the first readout."""
        plan = self._submode_circuit
        if plan is not None and self._with_delay and plan.state is None:
            result = self._get_output_state()
            spatial = self._concurrent_wires(self.wires)
            states = tuple(
                self._tdm_marginal(state, _basis_wires(spatial, len(block))) for block, state in result._factors()
            )
            if result.factorized:
                plan.state = states
                for view, state in zip(plan.circuits, states, strict=True):
                    view.__dict__['state'] = state
            else:
                plan.__dict__['state'] = states[0]
        return plan

    def _tdm_vacuum(
        self, nmode: int, like: GaussianState | BargmannState | None = None
    ) -> list[torch.Tensor] | BargmannState:
        """Create vacuum moments or a Bargmann vacuum in the input's units, dtype and device."""
        like = self.init_state if like is None else like
        if isinstance(like, BargmannState):
            return BargmannState('vac', nmode=nmode, den_mat=self.den_mat, cutoff=self.cutoff).to(like.mat_a.real)
        ref = like.cov
        cov = torch.eye(2 * nmode, dtype=ref.dtype, device=ref.device) * (dqp.hbar / (4 * dqp.kappa**2))
        return [cov.unsqueeze(0), ref.new_zeros(1, 2 * nmode, 1)]

    def _join_tdm_memory(
        self,
        memory: GaussianState | Sequence[torch.Tensor] | BargmannState,
        inputs: GaussianState | list[torch.Tensor] | BargmannState,
        nsubmode: int = 1,
    ) -> list[torch.Tensor] | BargmannState:
        """Place the loop memory and independent spatial inputs in concurrent wire order."""
        nloop = (self._nmode_tdm - self.nmode) * nsubmode
        spatial = self._concurrent_wires(self.wires)
        loops = list(self._tdm_loop_map())
        if nsubmode > 1:
            spatial, loops = _basis_wires(spatial, nsubmode), _basis_wires(loops, nsubmode)
        if self.backend == 'bargmann':
            if not isinstance(memory, BargmannState) or memory.nmode != nloop:
                raise ValueError(f'memory must be a BargmannState containing only the {nloop} delay modes.')
            order = spatial + loops
            if memory.den_mat and not self.den_mat:
                raise ValueError('A Bargmann kernel representing a density operator requires den_mat=True')
            inputs, memory = BargmannState._common_dtype((inputs, memory))
            return inputs._tensor_product(memory, [order.index(w) for w in range(len(order))])
        memory = self._tdm_gaussian_moments(
            memory, nloop, f'memory must contain Gaussian moments of the {nloop} delay modes only.'
        )
        if isinstance(inputs, GaussianState):
            inputs = [inputs.cov, inputs.mean]
        if any(x.dtype != inputs[0].dtype or x.device != inputs[0].device for x in memory):
            raise ValueError('memory must have the same dtype and device as the spatial inputs.')
        return self._join_gaussian_modes(memory, inputs, loops, spatial)

    def tdm_memory(
        self, state: 'GaussianState | Sequence[torch.Tensor] | BargmannState | dqp.SubmodeResult'
    ) -> list[torch.Tensor] | BargmannState:
        """Extract the delay modes from a complete one-step state in next-step order.

        Pass the full Gaussian or Bargmann output for unconditional memory, or the
        Homodyne-conditioned full state for the memory of that measurement record.
        With submodes, pass the complete ``SubmodeResult``. Each loop position retains
        its orthogonal modes in basis order. Pass the returned moments or kernel as
        ``memory`` to the next step. Tracing an entangled output requires a density
        kernel and continuation with ``den_mat=True``.
        """
        if self.backend not in ('gaussian', 'bargmann') or not self._with_delay:
            raise NotImplementedError('tdm_memory requires a Gaussian or Bargmann delay circuit.')
        self._prepare_unroll_dict()
        loops = list(self._tdm_loop_map())
        nmode = self._nmode_tdm
        if self._uses_submodes:
            if (
                not isinstance(state, dqp.SubmodeResult)
                or state.backend != self.backend
                or state.nmode != nmode
                or self._submode_circuit is not None
                and state.nsubmode != self._submode_circuit.nsubmode
            ):
                raise ValueError('Pass the full concurrent SubmodeResult in the circuit basis.')
            loops = _basis_wires(loops, state.nsubmode)
            nmode *= state.nsubmode
            state = state.to_joint()
        if self.backend == 'bargmann':
            if not isinstance(state, BargmannState) or state.nmode != nmode:
                raise ValueError(f'Pass the full Bargmann state of all {nmode} concurrent modes.')
            if getattr(state, '_homodyne_retained', None) == tuple(loops):
                # Only reset vacuum modes are removed, including for records from earlier calls.
                return state._transform_modes(torch.eye(nmode, dtype=state.dtype, device=state.device)[loops])
            return state._marginal(loops)
        moments = self._tdm_gaussian_moments(
            state, nmode, f'Pass the full Gaussian state of all {nmode} concurrent modes.'
        )
        moments, fields = _resume_moments(moments)
        memory = gaussian_marginal(moments, loops)
        if not fields:
            # A continuation only needs to inspect feedback added since this step.
            for tensor in memory:
                if tensor.grad_fn is not None:
                    tensor.grad_fn.metadata['dq_tdm_memory'] = True
        return _attach(memory, fields)

    @staticmethod
    def _tdm_gaussian_moments(
        state: GaussianState | Sequence[torch.Tensor], nmode: int, error: str
    ) -> list[torch.Tensor]:
        """Read batched or unbatched xxpp moments of the expected number of modes."""
        if isinstance(state, GaussianState):
            state = [state.cov, state.mean]
        size = 2 * nmode
        if not (
            isinstance(state, Sequence)
            and len(state) == 2
            and all(isinstance(x, torch.Tensor) and x.ndim in (2, 3) and x.is_floating_point() for x in state)
            and state[0].shape[-2:] == (size, size)
            and state[1].shape[-2:] == (size, 1)
        ):
            raise ValueError(error)
        return [state[0], state[1]]

    @staticmethod
    def _join_gaussian_modes(
        first: Sequence[torch.Tensor], second: Sequence[torch.Tensor], first_wires: list[int], second_wires: list[int]
    ) -> list[torch.Tensor]:
        """Embed two independent sets of Gaussian moments on disjoint wires in ``xxpp`` order."""
        nmode = len(first_wires) + len(second_wires)
        batch = torch.broadcast_shapes(*(x.shape[:-2] for x in (*first, *second)))
        cov = first[0].new_zeros(*batch, 2 * nmode, 2 * nmode)
        mean = first[1].new_zeros(*batch, 2 * nmode, 1)
        for (v, m), wires in ((first, first_wires), (second, second_wires)):
            idx = torch.tensor(wires + [w + nmode for w in wires], device=cov.device)
            cov[..., idx[:, None], idx] = v
            mean[..., idx, :] = m
        return [cov, mean]

    def _forward_cv_prob(
        self,
        cov: torch.Tensor,
        mean: torch.Tensor,
        weight: torch.Tensor | None = None,
        detector: str | None = None,
        *,
        circuit_output: bool = False,
    ) -> dict:
        """Get the probabilities of all possible final states for Gaussian (Bosonic) backend by different detectors.

        Args:
            cov: The covariance matrices of the Gaussian states.
            mean: The displacement vectors of the Gaussian states.
            weight: The weights of the Gaussian states. Default: ``None``
            detector: Use ``'pnrd'`` for the photon-number-resolving detector,
                ``'threshold'`` for the threshold detector, or ``'click'`` for the click-counting detector.
                Used for this probability table. Default: ``None`` (use the output's detector)
            circuit_output: Whether these are the complete moments of the current circuit execution
        """
        assert weight is None, 'Currently Fock probability is not supported in Bosonic backend'
        shape_cov = cov.shape
        shape_mean = mean.shape
        if shape_cov[1] == 1:
            cov = cov.expand(-1, shape_mean[1], -1, -1)
        if shape_mean[1] == 1:
            mean = mean.expand(-1, shape_cov[1], -1, -1)
        cov = cov.reshape(-1, *shape_cov[-2:])
        mean = mean.reshape(-1, *shape_mean[-2:])
        detector = self._readout_detector(detector)
        basis = self._get_odd_even_fock_basis(detector=detector)
        patterns = torch.cat([*basis[1], *basis[0]] if detector == 'pnrd' else basis)
        probs = self._get_prob_gaussian(patterns, (cov, mean), detector, circuit_output=circuit_output)
        keys = map(FockState, patterns.tolist())
        return dict(zip(keys, probs.reshape(len(cov), -1).mT, strict=True))

    def set_fock_basis(self, state: Any = None, reset_in_forward: bool = False) -> None:
        """Set the output Fock basis states.

        By default it will generate all Fock basis states according to the inital state.

        Args:
            state: The output Fock basis states. Default: ``None``
            reset_in_forward: Whether to recompute the output Fock basis states in the forward pass.
                Default: ``False``
        """
        assert self.basis
        assert self.init_state.state.ndim == 1, 'Manual setting for batched initial states is not allowed.'
        self._prepare_init_state(self.init_state.state, reset_fock_basis=state is None and not reset_in_forward)
        if state is not None:
            state = FockState(state).state
            if state.ndim == 1:
                state = state.unsqueeze(0)
            assert torch.all(state.sum(dim=-1) == state[0].sum(dim=-1)), (
                'The number of photons must be the same and equal to initial states.'
            )
            assert state.shape[-1] == self.nmode + self._nloss, (
                'Please fill in the right number of modes (including all ancilla modes in lossy case.)'
            )
            self._out_fock_basis = state
        self._reset_fock_basis = reset_in_forward

    def get_fock_basis(self) -> torch.Tensor:
        """Get the output Fock basis states according to the current settings."""
        if self._out_fock_basis is None:
            self._prepare_init_state(self.init_state.state, reset_fock_basis=True)
        return self._out_fock_basis

    def _get_all_fock_basis(self, init_state: torch.Tensor) -> torch.Tensor:
        """Calculate all possible Fock basis states according to the initial state."""
        nphoton = torch.max(torch.sum(init_state, dim=-1))
        nmode = len(init_state)
        nancilla = nmode - self._nmode_tdm if self._with_delay else nmode - self.nmode
        states = torch.tensor(
            fock_combinations(nmode, nphoton, self.cutoff, nancilla=nancilla),
            dtype=torch.long,
            device=init_state.device,
        )
        return states

    def _get_odd_even_fock_basis(
        self, detector: str
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]] | list[torch.Tensor]:
        """Split the Fock basis into the odd and even photon number parts."""
        nmode = self._nmode_tdm if self._with_delay else self.nmode
        if detector == 'pnrd':
            max_photon = nmode * (self.cutoff - 1)
            odd_lst = []
            even_lst = []
            for i in range(0, max_photon + 1):
                state_tmp = torch.tensor([i] + [0] * (nmode - 1))
                temp_basis = self._get_all_fock_basis(state_tmp)
                if i % 2 == 0:
                    even_lst.append(temp_basis)
                else:
                    odd_lst.append(temp_basis)
            return odd_lst, even_lst
        elif detector in ('threshold', 'click'):
            cutoff = 2 if detector == 'threshold' else self.cutoff
            final_states = torch.tensor(list(itertools.product(range(cutoff), repeat=nmode)))
            keys = torch.sum(final_states, dim=1)
            return [final_states[keys == key] for key in keys.unique()]

    def _prepare_init_state(
        self, state: torch.Tensor, reset_fock_basis: bool = False, nloss: int | None = None
    ) -> torch.Tensor:
        """Append vacuum modes for loss and a padding mode for unequal photon totals in a batch."""
        if nloss is None:
            self._nloss = sum(isinstance(op, PhotonLoss) for op in self.operators)
            if self.hardware_model is not None:
                self._nloss += self.hardware_model._loss_count(self.operators, self.wires)
            self._lossy = self._nloss > 0
            nloss = self._nloss
        if state.ndim == 1:
            if nloss:
                state = torch.cat([state, state.new_zeros(nloss)], dim=-1)
            if reset_fock_basis:
                self._out_fock_basis = self._get_all_fock_basis(state)
        elif state.ndim == 2:
            if nloss:
                state = torch.cat([state, state.new_zeros(state.shape[0], nloss)], dim=-1)
            nphotons = torch.sum(state, dim=-1, keepdim=True)
            max_photon = torch.max(nphotons).item()
            if any(nphoton < max_photon for nphoton in nphotons):
                state = torch.cat([state, max_photon - nphotons], dim=-1)
                self._has_batch_padding_mode = True
            if reset_fock_basis:
                self._out_fock_basis = self._get_all_fock_basis(state[0])
        return state

    def _concurrent_wires(self, wires: list[int]) -> list[int]:
        """Map spatial ports to this step's output modes in the requested order."""
        if not self._with_delay:
            return wires
        return [self._unroll_dict[wire][-1] for wire in wires]

    def _prepare_unroll_dict(self) -> dict[int, list]:
        """Reuse TDM mappings while operation identities and wiring remain unchanged."""
        structure = (
            self.nmode,
            tuple(self.wires),
            tuple(
                (
                    op,
                    tuple(op.wires),
                    (op.ntau, tuple((gate, tuple(gate.wires)) for gate in op.gates)) if isinstance(op, Delay) else None,
                )
                for op in self.operators
            ),
            tuple((op, tuple(op.wires)) for op in self.measurements),
        )
        if structure == self._tdm_structure:
            return self._unroll_dict
        self._tdm_structure = None  # An interrupted rebuild must not leave a valid cache key.
        delays = defaultdict(list)
        for op in self.operators:
            if isinstance(op, Delay):
                delays[op.wires[0]].append(op.ntau)
        self._ntau_dict = delays
        self._with_delay = bool(delays)
        self._nmode_tdm = self.nmode + sum(sum(values) for values in delays.values())
        self._nloss = sum(
            isinstance(gate, PhotonLoss)
            for op in self.operators
            for gate in (op.gates if isinstance(op, Delay) else [op])
        )
        self._lossy = self._nloss > 0
        self._unroll_dict = defaultdict(list)
        start = 0
        for wire in self.wires:
            for ntau in reversed(delays[wire]):
                self._unroll_dict[wire].append(list(range(start, start + ntau)))
                start += ntau
            self._unroll_dict[wire].append(start)
            start += 1
        self._tdm_gate_map = []
        delays_seen = [0] * self.nmode
        for index, op in enumerate(self.operators):
            if isinstance(op, Delay):
                wire = op.wires[0]
                delays_seen[wire] += 1
                loop_wires = self._unroll_dict[wire][-delays_seen[wire] - 1]
                for j, gate in enumerate(op.gates):
                    self._tdm_gate_map.append(((index, j), gate, (wire,) if j == 0 else (), loop_wires))
            else:
                self._tdm_gate_map.append(((index,), op, tuple(op.wires), None))
        self._tdm_measurement_map = [(op, tuple(self._concurrent_wires(op.wires))) for op in self.measurements]
        self._tdm_structure = structure
        return self._unroll_dict

    def _unroll_init_state(self, state: list[torch.Tensor]) -> list[torch.Tensor]:
        """Unroll the initial state from spatial modes to concurrent modes."""
        idx = torch.tensor([value[-1] for value in self._unroll_dict.values()])
        idx = torch.cat([idx, idx + self._nmode_tdm])
        cov, mean = state
        size = cov.size()
        size_tdm = 2 * self._nmode_tdm
        if size[-1] == size_tdm:
            return state
        else:
            cov_tdm = cov.new_full((*size[:-2], size_tdm), dqp.hbar / (4 * dqp.kappa**2)).diag_embed()
            # Bosonic states can share one covariance across multiple complex means.
            mean_tdm = mean.new_zeros(*mean.shape[:-2], size_tdm, 1)
            cov_tdm[..., idx[:, None], idx] = cov
            mean_tdm[..., idx, :] = mean
            return [cov_tdm, mean_tdm]

    def _unroll_operators(
        self,
        spatial_wires: list[int] | None = None,
        nmode: int | None = None,
        step: int = 0,
        loop_wire_map: dict[int, int] | None = None,
    ) -> nn.Sequential:
        """Map current gates using the prepared mode map without caching the copies."""
        if not self._with_delay:
            return self.operators
        if spatial_wires is None:
            spatial_wires = self._concurrent_wires(self.wires)
        nmode = self._nmode_tdm if nmode is None else nmode
        operators = nn.Sequential()
        for _, gate, wires in self._mapped_gates(spatial_wires, step, loop_wire_map):
            mapped = copy(gate)
            mapped.nmode, mapped.wires = nmode, wires
            operators.append(mapped)
        return operators

    def _unroll_measurements(self) -> nn.ModuleList:
        """Map current measurements using the prepared mode map."""
        if not self._with_delay:
            return self.measurements
        measurements = nn.ModuleList()
        for op, wires in self._tdm_measurement_map:
            mapped = copy(op)
            mapped.nmode = self._nmode_tdm
            mapped.wires = list(wires)
            measurements.append(mapped)
        return measurements

    def tdm_output_wires(self, nstep: int) -> torch.Tensor:
        """Get output wires for each time step without building the global circuit.

        Args:
            nstep: The number of time steps.

        Returns:
            The wire indices of the spatial outputs in the unrolled circuit, with shape ``(nstep, nmode)``.
            For ``nstep=1``, the row also indexes the spatial outputs in a single-step joint state.
        """
        self._prepare_unroll_dict()
        if not self._with_delay:
            raise ValueError('tdm_output_wires() requires at least one delay loop')
        if not isinstance(nstep, int) or isinstance(nstep, bool) or nstep < 1:
            raise ValueError('nstep must be a positive integer')
        first = torch.tensor(self._concurrent_wires(list(range(self.nmode))), dtype=torch.long)
        if nstep == 1:
            return first.unsqueeze(0)
        later = torch.arange(
            self._nmode_tdm,
            self._nmode_tdm + (nstep - 1) * self.nmode,
            dtype=torch.long,
        ).reshape(nstep - 1, self.nmode)
        return torch.cat([first.unsqueeze(0), later], dim=0)

    @overload
    def tdm_substate(
        self,
        time_steps: int | slice | list[int] | torch.Tensor,
        wires: int | list[int] | torch.Tensor | None = None,
        data: torch.Tensor | None = None,
        *,
        window: None = None,
    ) -> 'list[torch.Tensor] | BargmannState | dqp.SubmodeResult': ...

    @overload
    def tdm_substate(
        self,
        time_steps: int | slice | list[int] | torch.Tensor,
        wires: int | list[int] | torch.Tensor | None = None,
        data: torch.Tensor | None = None,
        *,
        window: int,
    ) -> 'Generator[list[torch.Tensor] | BargmannState | dqp.SubmodeResult, None, None]': ...

    def tdm_substate(
        self,
        time_steps: int | slice | list[int] | torch.Tensor,
        wires: int | list[int] | torch.Tensor | None = None,
        data: torch.Tensor | None = None,
        *,
        window: int | None = None,
    ) -> (
        'list[torch.Tensor] | BargmannState | dqp.SubmodeResult '
        '| Generator[list[torch.Tensor] | BargmannState | dqp.SubmodeResult, None, None]'
    ):
        r"""Get a joint TDM output state or iterate over windows on a Gaussian or Bargmann circuit.

        With ``window=None``, return the joint state in the supplied time and wire
        order. Otherwise, yield one window ending at each selected time step in a
        single forward traversal. A window contains the most recent consecutive
        steps, including steps not listed in ``time_steps``.

        Evolution stops after the largest selected time step. Encoded data repeat
        cyclically when the selected outputs extend beyond the input sequence.
        As in ``global_circuit``, the loop modes and incoming spatial modes start in vacuum,
        irrespective of ``init_state``. Declared sources prepare fresh spatial inputs at every step.

        Window iteration retains the delay modes and recent outputs with their
        cross correlations. Readout does not condition the circulating memory.
        Each new iterator restarts, while a paused iterator continues from its
        current step. Keep circuit structure and parameters fixed during iteration.
        Use ``torch.no_grad()`` when gradients are not needed, since autograd
        retains the history required for backward.

        Args:
            time_steps: The distinct nonnegative time steps, in output order.
                Window iteration requires ascending order.
                A slice must have an explicit stop and a positive step.
            wires: The selected spatial wires, in output order. Default: ``None`` (all wires)
            data: Encoded data with shape ``(ntimes, ndata)`` or
                ``(batch, ntimes, ndata)``, repeated cyclically. Default: ``None``
            window: The maximum number of consecutive output steps in each window.
                At time ``t`` a window contains steps ``max(0, t - window + 1)``
                through ``t``. Default: ``None`` (return one joint state)

        Returns:
            With :math:`K` selected modes, Gaussian returns ``[cov, mean]`` with shapes
            :math:`(B, 2K, 2K)` and :math:`(B, 2K, 1)` in ``xxpp`` order, where :math:`B` is the batch size.
            Bargmann returns a :class:`BargmannState` representing the reduced density operator.
            With orthogonal basis modes, return a ``SubmodeResult`` with one spatial output per
            selected (time, wire) pair. Its ``to_joint()`` orders modes by time, wire, then basis index.
            Window iteration yields the same type at each selected time, with chronological times in each window.
        """
        if isinstance(time_steps, slice):
            start = 0 if time_steps.start is None else time_steps.start
            step = 1 if time_steps.step is None else time_steps.step
            if time_steps.stop is None or start < 0 or time_steps.stop < 0 or step <= 0:
                raise ValueError('time_steps slices require nonnegative bounds, an explicit stop and a positive step')
            time_indices = range(start, time_steps.stop, step)
            if len(time_indices) == 0:
                raise ValueError('time_steps must not be empty')
        else:
            time_indices = torch.as_tensor(time_steps)
            if (
                time_indices.ndim > 1
                or time_indices.dtype == torch.bool
                or time_indices.is_floating_point()
                or time_indices.is_complex()
            ):
                raise ValueError('time_steps must contain integers')
            time_indices = time_indices.reshape(-1).to(dtype=torch.long, device='cpu')
            if time_indices.numel() == 0 or bool((time_indices < 0).any()):
                raise ValueError('time_steps must contain nonnegative indices')
            if torch.unique(time_indices).numel() != time_indices.numel():
                raise ValueError('time_steps must be unique')
        if window is not None:
            if not isinstance(window, int) or isinstance(window, bool) or window < 1:
                raise ValueError('window must be a positive integer')
            if isinstance(time_indices, torch.Tensor) and bool((time_indices[1:] < time_indices[:-1]).any()):
                raise ValueError('time_steps must be ascending for window iteration')
        wires, data = self._prepare_tdm_readout(wires, data)
        stream = self._tdm_substates(time_indices, wires, data, window)
        return next(stream) if window is None else stream

    def _tdm_substates(
        self, time_steps: range | torch.Tensor, wires: list[int], data: torch.Tensor | None, window: int | None
    ) -> 'Generator[list[torch.Tensor] | BargmannState | dqp.SubmodeResult, None, None]':
        """Propagate the loop modes and retained outputs, with one state per independent basis block."""
        from .submode import _build_submode_circuit, _tdm_submode_inputs

        loop_map = self._tdm_loop_map()
        nloop = len(loop_map)
        use_submodes = self._uses_submodes
        fresh = self._tdm_vacuum(self.nmode)
        if self.sources:
            fresh = self._prepare_sources(fresh, defer_photons=use_submodes)
        inputs = (
            _tdm_submode_inputs(_build_submode_circuit(self, fresh, batch_blocks=self.backend == 'gaussian'))
            if use_submodes
            else [((0,), None, fresh)]
        )
        blocks = tuple(block for block, _, _ in inputs)
        widths = [1 if view is not None and view.factorized else len(block) for block, view, _ in inputs]
        states = [self._tdm_vacuum(nloop * width) for width in widths]

        def marginal(keep: list[int]) -> list[list[torch.Tensor] | BargmannState]:
            """Retain the same spatial outputs, in the same order, in every block."""
            return [
                self._tdm_marginal(state, keep if width == 1 else _basis_wires(keep, width))
                for state, width in zip(states, widths, strict=True)
            ]

        def output(keep: list[int]) -> 'list[torch.Tensor] | BargmannState | dqp.SubmodeResult':
            """Package the requested reduced states with their basis layout."""
            values = marginal(keep)
            if not use_submodes:
                return values[0]
            if inputs[0][1].factorized:
                moments = [x.transpose(0, 1) for x in values[0]]
                return dqp.SubmodeResult(moments, len(keep), len(blocks[0]), self.backend, self.den_mat, True)
            if self.backend == 'bargmann':
                values = BargmannState._common_dtype(values)
            return dqp.SubmodeResult._from_blocks(values, blocks, len(keep), self.backend, self.den_mat)

        times = time_steps if isinstance(time_steps, range) else time_steps.tolist()
        selected = times if isinstance(times, range) else set(times)
        last = times[-1] if isinstance(times, range) else max(times)
        nretained = 0
        for step in range(last + 1):
            # Each block stores loop modes, retained outputs, then new spatial inputs.
            if window is not None and nretained == window * len(wires):
                states = marginal(list(range(nloop)) + list(range(nloop + len(wires), nloop + nretained)))
                nretained -= len(wires)
            old_nmode = nloop + nretained
            spatial = list(range(old_nmode, old_nmode + self.nmode))
            controls = None if data is None else data[:, step % data.shape[1]]
            run = self.hardware_model._new_run(self.backend, spatial) if self.hardware_model is not None else None
            with self._preserve_encoders() if controls is not None else nullcontext():
                for i, (_, view, spatial_input) in enumerate(inputs):
                    joint = self._append_tdm_inputs(states[i], spatial_input)
                    states[i] = self._evolve_mapped_modes(
                        joint, controls, spatial, old_nmode + self.nmode, step, loop_map, submodes=view, run=run
                    )
            keep = list(range(old_nmode))
            if window is not None or step in selected:
                keep.extend(spatial[w] for w in wires)
                nretained += len(wires)
            states = marginal(keep)
            if window is not None and step in selected:
                yield output(list(range(nloop, nloop + nretained)))
        if window is None:
            offsets = {time: nloop + i * len(wires) for i, time in enumerate(sorted(times))}
            yield output([offsets[t] + i for t in times for i in range(len(wires))])

    @staticmethod
    def _append_tdm_inputs(
        state: list[torch.Tensor] | BargmannState, fresh: list[torch.Tensor] | BargmannState
    ) -> list[torch.Tensor] | BargmannState:
        """Append fresh independent inputs after the loop modes and retained outputs in a basis block."""
        if isinstance(state, BargmannState):
            if state.mat_a.dtype != fresh.mat_a.dtype:
                state, fresh = BargmannState._common_dtype((state, fresh))
            return state.tensor_product(fresh)
        previous = state[0].shape[-1] // 2
        total = previous + fresh[0].shape[-1] // 2
        return QumodeCircuit._join_gaussian_modes(state, fresh, list(range(previous)), list(range(previous, total)))

    @staticmethod
    def _tdm_marginal(state: list[torch.Tensor] | BargmannState, keep: list[int]) -> list[torch.Tensor] | BargmannState:
        """Trace out the complement of ``keep`` and restore the requested mode order."""
        if isinstance(state, BargmannState):
            return state._marginal(keep)
        return gaussian_marginal(state, keep)

    def _prepare_tdm_readout(
        self,
        wires: int | list[int] | torch.Tensor | None,
        data: torch.Tensor | None,
    ) -> tuple[list[int], torch.Tensor | None]:
        """Prepare the wiring, spatial selection and encoded sequence for TDM readout."""
        self._prepare_unroll_dict()
        if self.hardware_model is not None:
            self._validate_hardware_model(self.hardware_model)
        if self.backend not in ('gaussian', 'bargmann') or not self._with_delay:
            raise ValueError('tdm_substate requires a Gaussian or Bargmann circuit with delay loops.')
        if wires is None:
            wires = self.wires
        else:
            indices = torch.as_tensor(wires)
            if indices.ndim > 1 or indices.dtype == torch.bool or indices.is_floating_point() or indices.is_complex():
                raise ValueError('wires must contain integer spatial indices')
            wires = indices.reshape(-1).tolist()
            if not wires or min(wires) < 0 or max(wires) >= self.nmode or len(set(wires)) != len(wires):
                raise ValueError('wires must contain distinct valid spatial indices')

        if self.ndata == 0:
            if data is not None:
                raise ValueError('data must be None when the circuit has no encoders')
        else:
            if not isinstance(data, torch.Tensor):
                raise ValueError('data is required when the circuit has encoders')
            if data.ndim == 2:
                data = data.unsqueeze(0)
            if data.ndim != 3 or data.shape[-1] != self.ndata or data.shape[0] == 0 or data.shape[1] == 0:
                raise ValueError(
                    f'data must have nonempty shape (ntimes, {self.ndata}) or (batch, ntimes, {self.ndata})'
                )
        return wires, data

    def _tdm_loop_map(self) -> dict[int, int]:
        """Map the loop wires of the unrolled circuit to local mode indices in the propagated state."""
        loop_wires = []
        for values in self._unroll_dict.values():
            for value in values:
                if isinstance(value, list):
                    loop_wires.extend(value)
        return {wire: local_index for local_index, wire in enumerate(loop_wires)}

    def _evolve_mapped_modes(
        self,
        state: list[torch.Tensor] | BargmannState,
        data: torch.Tensor | None,
        spatial: list[int],
        nmode: int,
        step: int = 0,
        loop_map: dict[int, int] | None = None,
        *,
        submodes: '_SubmodeCircuit | None' = None,
        run: _HardwareRun | None = None,
    ) -> list[torch.Tensor] | BargmannState:
        """Apply the optical circuit at the mapped wires, sharing hardware samples across a data batch."""
        model = self.hardware_model if submodes is None else submodes.hardware_model
        if model is not None and run is None:
            run = model._new_run(self.backend, spatial)
        if submodes is not None:
            run = replace(run, nmode=nmode if submodes.factorized else nmode * submodes.nsubmode)

        def evolve(
            controls: torch.Tensor | None, sample: list[torch.Tensor] | BargmannState
        ) -> list[torch.Tensor] | BargmannState:
            self.encode(controls)
            if submodes is not None:
                if not self._with_delay:
                    return submodes._apply_optics(sample, run, spatial, ((op, op) for op in self.operators))
                from .submode import _clone_operation

                gates = (
                    (op, _clone_operation(op, wires, nmode))
                    for _, op, wires in self._mapped_gates(spatial, step, loop_map)
                )
                return submodes._apply_optics(sample, run, spatial, gates)
            operators = self._unroll_operators(spatial, nmode, step, loop_map)
            if model is None:
                return operators(sample)
            if self._with_delay:
                return model(sample, operators, self.backend, spatial, self.operators, _run=run)
            return model(sample, operators, self.backend, spatial, _run=run)

        if submodes is not None and submodes.factorized:
            # Keep independent basis modes on the leading axis and pair only the physical batch with data.
            if data is None or data.ndim == 1:
                result = evolve(data, submodes._flatten_blocks(state))
                return submodes._reshape_blocks(result, state[0].shape[1])
            moments = [x.expand(-1, len(data), -1, -1).transpose(0, 1) for x in state]
            return [x.transpose(0, 1) for x in vmap(evolve, randomness='same')(data, moments)]
        if data is None or data.ndim == 1:
            return evolve(data, state)
        if data.ndim != 2 or not len(data):
            raise ValueError('Expected a nonempty batch of encoded controls for one step.')
        if isinstance(state, BargmannState):
            batch = state.mat_a.shape[0]
            if batch not in (1, len(data)):
                raise ValueError('The batch sizes of data and state do not match')
            if len(data) == 1:
                return evolve(data[0], state)
            # User operations can branch on scalar controls or change the kernel representation.
            # A scaled kernel has an extra per-term buffer that also evolves with each row.
            if (
                state._log_scale is not None
                or (model is not None and (type(model) is not HardwareModel or model._has_custom_plugins))
                or any(type(op) not in _PASSIVE + _ACTIVE + (Barrier,) for _, op, _, _ in self._tdm_gate_map)
            ):
                return BargmannState._cat_batch(
                    [evolve(row, state if batch == 1 else state._select_batch(i)) for i, row in enumerate(data)]
                )

            def evolve_kernel(
                controls: torch.Tensor, tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            ) -> tuple[torch.Tensor, ...]:
                sample = state._with_tensors(*tensors)
                output = evolve(controls, sample)
                values = output.mat_a[0], output.vec_b[0], output.coeff_c[0]
                # A controlled gate can introduce scales even for an unscaled input.
                return values if output._log_scale is None else (*values, output._log_scale[0])

            # Each mapped kernel keeps its singleton batch axis, distinct from the superposition terms.
            inputs = (state.mat_a, state.vec_b, state.coeff_c)
            if batch > 1:
                inputs = tuple(x.unsqueeze(1) for x in inputs)
            with self._preserve_encoders():
                result = vmap(evolve_kernel, in_dims=(0, None if batch == 1 else 0), randomness='same')(data, inputs)
            self.encode(data[-1])
            return state._with_tensors(*result)
        moments = [x.expand(len(data), -1, -1) for x in state]
        return vmap(evolve, randomness='same')(data, moments)

    def _mapped_gates(
        self, spatial_wires: list[int], step: int = 0, loop_wire_map: dict[int, int] | None = None
    ) -> Generator[tuple[tuple[int, ...], Operation, list[int]], None, None]:
        """Yield operation locations, source gates and execution wires from the cached wiring."""
        for op_location, gate, wires, loop_wires in self._tdm_gate_map:
            gate_wires = [spatial_wires[wire] for wire in wires]
            if loop_wires is not None:
                loop_wire = loop_wires[step % len(loop_wires)]
                if loop_wire_map is not None:
                    loop_wire = loop_wire_map[loop_wire]
                gate_wires.insert(0, loop_wire)
            yield op_location, gate, gate_wires

    def global_circuit(self, nstep: int, use_deepcopy: bool = False) -> 'QumodeCircuit':
        """Unroll the delay loops into a circuit spanning ``nstep`` time steps.

        Note:
            The initial state of the global circuit is always the vacuum state.
            Homodyne angles are shared by default. With ``use_deepcopy=True``, each step has
            an independent angle and starts without previous measurement samples.
            Hardware plugins and input sources are copied once with ``use_deepcopy`` and remain shared
            across time steps. Copied source buffers are independent leaves, detached from the original inputs.
        """
        if self.hardware_model is not None:
            self._validate_hardware_model(self.hardware_model)
        self._prepare_unroll_dict()
        nmode = self._nmode_tdm + (nstep - 1) * self.nmode
        cir = QumodeCircuit(
            nmode,
            init_state=self._tdm_vacuum(nmode) if self.backend in ('gaussian', 'bargmann') else 'vac',
            cutoff=self.cutoff,
            backend=self.backend,
            basis=self.basis,
            den_mat=self.den_mat,
            detector=self.detector,
            name=self.name,
            mps=self.mps,
            chi=self.chi,
        )
        operation_map = defaultdict(list)
        wire_map = []
        for i in range(nstep):
            spatial_wires = (
                self._concurrent_wires(self.wires)
                if i == 0
                else [self._nmode_tdm + self.nmode * (i - 1) + wire for wire in self.wires]
            )
            wire_map.append(spatial_wires)
            for op_location, gate, gate_wires in self._mapped_gates(spatial_wires, i):
                encode = self.operators[op_location[0]] in self.encoders
                if use_deepcopy or encode:
                    # Encoded buffers may be views of differentiable data. Tensor deepcopy only accepts leaves.
                    memo = {id(buf): buf.clone() for buf in gate.buffers() if not buf.is_leaf}
                    op_tdm = deepcopy(gate, memo)
                else:
                    op_tdm = copy(gate)
                op_tdm.nmode, op_tdm.wires = nmode, gate_wires
                if isinstance(gate, PhotonLoss):
                    cir._lossy = True
                    cir._nloss += 1
                cir.add(op_tdm, encode=encode)
                operation_map[op_location].append(op_tdm)
            for j, op_m in enumerate(self.measurements):
                if use_deepcopy:
                    memo = {}
                    for buffer in op_m.buffers():
                        _snapshot_tensor(buffer, memo, keep_grad=True)
                    if op_m.samples is not None:
                        memo[id(op_m.samples)] = None
                    op_m_tdm = deepcopy(op_m, memo)
                else:
                    op_m_tdm = copy(op_m)
                op_m_tdm.nmode = nmode
                op_m_tdm.wires = [spatial_wires[wire] for wire in op_m.wires]
                cir.add(op_m_tdm)
                operation_map[(len(self.operators) + j,)].append(op_m_tdm)
            cir.barrier()
        if self.hardware_model is not None:
            sources = list(self.operators) + list(self.measurements)
            cir.set_hardware_model(self.hardware_model._unroll(sources, operation_map, wire_map, use_deepcopy))
        # Snapshot generated buffers and tensor attributes once, sharing each source across time steps.
        preparations = _copy_circuit(self.sources, {}) if use_deepcopy else self.sources
        for spatial_wires in wire_map:
            for wire, preparation in preparations.items():
                cir.sources[str(spatial_wires[int(wire)])] = preparation
        return cir

    def _shift_state(
        self, state: list[torch.Tensor] | BargmannState, nstep: int = 1, reverse: bool = False, *, nsubmode: int = 1
    ) -> list[torch.Tensor] | BargmannState:
        """Shift the state according to ``nstep``, which is equivalent to shifting the TDM circuit."""
        idx_shift = []
        for wire in self._unroll_dict:
            for idx in self._unroll_dict[wire]:
                if isinstance(idx, int):
                    idx_shift.append(idx)
                elif isinstance(idx, list):
                    if reverse:
                        idx_shift.extend(shift_func(idx, -nstep))
                    else:
                        idx_shift.extend(shift_func(idx, nstep))
        if nsubmode > 1:
            idx_shift = _basis_wires(idx_shift, nsubmode)
        if isinstance(state, BargmannState):
            return state.reorder(idx_shift)
        cov, mean = state
        idx_shift = torch.tensor(idx_shift, device=cov.device)
        idx_shift = torch.cat([idx_shift, idx_shift + cov.shape[-1] // 2])
        cov = cov[..., idx_shift[:, None], idx_shift]
        mean = mean[..., idx_shift, :]
        return [cov, mean]

    @contextmanager
    def _preserve_encoders(self) -> Generator[None, None, None]:
        """Restore encoded controls and cached matrices after a mapped forward or TDM readout step."""
        saved = [
            (op, {**op.__dict__, '_buffers': op._buffers.copy()})
            for encoder in self.encoders
            for op in encoder.modules()
        ]
        try:
            yield
        finally:
            for op, original in saved:
                op.__dict__ = original

    def encode(self, data: torch.Tensor | None) -> None:
        """Encode the input data into the photonic quantum circuit parameters.

        This method iterates over the ``encoders`` of the circuit and initializes their parameters
        with the input data.

        Args:
            data: The input data for the ``encoders``, must be a 1D tensor.
        """
        if data is None:
            return
        assert len(data) >= self.ndata
        count = 0
        for op in self.encoders:
            count_up = count + op.npara
            op.init_para(data[count:count_up])
            count = count_up

    def get_unitary(self) -> torch.Tensor:
        """Get the unitary matrix of the ideal photonic quantum circuit."""
        self._prepare_unroll_dict()
        return self._get_unitary(self._unroll_operators())

    def _get_unitary(self, operators: nn.Sequential, model: HardwareModel | None = None) -> torch.Tensor:
        u = None
        run = model._new_run('fock', self.wires, basis=True) if model is not None else None
        bindings = model._bind(operators) if model is not None else None
        if model is not None:
            u = model._apply_io_plugins(u, run, 'input')
        for op in operators:
            selected = bindings.get(op, ()) if model is not None else ()
            if model is not None:
                u = model._apply_state_plugins(u, op, run, selected, 'before')
            if isinstance(op, PhotonLoss):
                u = PhotonLoss._apply_unitary(u, op.gate.update_matrix(), op.wires, op.nmode)
            elif isinstance(op, Channel):
                raise NotImplementedError(f'{op.name} does not support Fock basis evolution.')
            elif not isinstance(op, Barrier):
                if u is None and model is None:
                    u = op.get_unitary()
                    continue
                u_local = (
                    op.update_matrix()
                    if model is None
                    else model._apply_operation(None, op, run, [(b, p) for b, p in selected if p is not None])
                )
                assert u_local.shape[-2] == u_local.shape[-1] == len(op.wires), (
                    'The matrix may not act on creation operators.'
                )
                if u is None:
                    u = torch.eye(op.nmode, dtype=u_local.dtype, device=u_local.device)
                dtype = torch.promote_types(u.dtype, u_local.dtype)
                u, u_local = u.to(device=u_local.device, dtype=dtype), u_local.to(dtype)
                idx_r = torch.tensor(op.wires, device=u.device)
                idx_c = torch.arange(u.shape[-1], device=u.device)
                u = u.index_put([idx_r[:, None], idx_c], u_local @ u[idx_r])
            if model is not None:
                u = model._apply_state_plugins(u, op, run, selected, 'after')
        if model is not None:
            u = model._apply_io_plugins(u, run, 'output')
        if u is None:
            return torch.eye(self.nmode, dtype=_default_complex_dtype())
        else:
            return u

    def get_symplectic(self) -> torch.Tensor:
        """Get the ideal circuit's symplectic matrix, requiring no explicit channels."""
        self._prepare_unroll_dict()
        return self._get_symplectic(self._unroll_operators(), getattr(self.init_state, 'cov', None))

    def _get_symplectic(self, operators: nn.Sequential, cov: torch.Tensor | None = None) -> torch.Tensor:
        """Compose optical gates, using the covariance's dtype and device for the identity."""
        s = None
        for op in operators:
            if isinstance(op, Barrier):
                continue
            if isinstance(op, Channel):
                raise ValueError(
                    'A circuit containing channels has no symplectic-only representation; call the circuit.'
                )
            matrix = op.get_symplectic()
            if s is None:
                s = matrix
            else:
                matrix, s = _promote_pair(matrix, s)
                s = matrix @ s
        if s is None:
            nquad = 2 * self._nmode_tdm
            if cov is None:
                return torch.eye(nquad)
            return torch.eye(nquad, dtype=cov.dtype, device=cov.device)
        return s

    def get_displacement(self, init_mean: Any) -> torch.Tensor:
        """Get the final mean value of the Gaussian state in ``xxpp`` order for the ideal circuit."""
        self._prepare_unroll_dict()
        return self._get_displacement(init_mean, self._unroll_operators())

    def _get_displacement(self, init_mean: Any, operators: nn.Sequential) -> torch.Tensor:
        if not isinstance(init_mean, torch.Tensor):
            init_mean = torch.tensor(init_mean)
        nmode = self._nmode_tdm
        mean = init_mean
        if self.backend == 'gaussian':
            mean = mean.reshape(-1, 2 * nmode, 1)
        elif self.backend == 'bosonic':
            if mean.ndim == 2:
                mean = mean.unsqueeze(0).unsqueeze(-1)
            elif mean.ndim == 3:
                if mean.shape[-1] == 1:
                    mean = mean.unsqueeze(0)
                elif mean.shape[-1] == 2 * nmode:
                    mean = mean.unsqueeze(-1)
            assert mean.ndim == 4
        for op in operators:
            if isinstance(op, Barrier):
                continue
            if isinstance(op, Channel):
                matrix_x, _ = op.update_transform_xy()
                matrix_x, mean = _promote_pair(matrix_x, mean)
                indices = torch.tensor(op.wires + [wire + nmode for wire in op.wires], device=mean.device)
                mean = mean.index_copy(-2, indices, matrix_x @ mean.index_select(-2, indices))
            else:
                matrix, mean = _promote_pair(op.get_symplectic(), mean)
                mean = matrix @ mean + op.get_displacement()
        return mean

    def _get_permanent_norms(self, init_state: torch.Tensor, final_state: torch.Tensor) -> torch.Tensor:
        """Get the normalization factors for permanent.

        See https://arxiv.org/pdf/quant-ph/0406127v1 Eq.(10).
        """
        return product_factorial(init_state, 0.5) * product_factorial(final_state, 0.5)

    def _reject_unsupported_bargmann_readout(self, method: str) -> None:
        if self.backend == 'bargmann':
            raise NotImplementedError(
                f'{method} is not supported by the Bargmann backend; '
                'call cir() and use the returned BargmannState.to_fock(cutoff) for explicit truncated readout'
            )

    def get_amplitude(
        self, final_state: Any, init_state: Any = None, unitary: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Get the ideal transfer amplitude between the final state and the initial state.

        Note:
            Use ``get_prob`` to sum probabilities over occupations of loss-environment modes or the
            uncoupled mode used to equalize photon totals across a batch.

        Args:
            final_state: The final Fock basis state.
            init_state: The initial Fock basis state. Default: ``None``
            unitary: The unitary matrix. Default: ``None`` (the ideal circuit unitary)
        """
        self._reject_unsupported_bargmann_readout('get_amplitude()')
        assert self.backend == 'fock'
        if not isinstance(final_state, torch.Tensor):
            final_state = torch.tensor(final_state, dtype=torch.long)
        if init_state is None:
            init_state = self.init_state
        elif not isinstance(init_state, FockState):
            init_state = FockState(state=init_state, nmode=self.nmode, cutoff=self.cutoff, basis=self.basis)
        assert init_state.basis, 'The initial state must be a Fock basis state'
        assert max(final_state) < self.cutoff, 'The number of photons in the final state must be less than cutoff'
        if unitary is None:
            unitary = self.get_unitary()
        else:
            assert unitary.ndim == 2, 'The unitary matrix must be 2D'
        state = init_state.state.to(unitary.device)
        final_state = final_state.to(unitary.device)
        if state.ndim == 1:
            sub_mat = sub_matrix(unitary, state, final_state)
            per = permanent(sub_mat)
            amp = per / self._get_permanent_norms(state, final_state).to(per.dtype)
        else:
            idx_nonzero = torch.where(torch.sum(state, dim=-1) == torch.sum(final_state))[0]
            amp = torch.zeros(state.shape[0], dtype=unitary.dtype, device=unitary.device)
            if idx_nonzero.numel() != 0:
                sub_mats = vmap(sub_matrix, in_dims=(None, 0, None))(
                    unitary, state[idx_nonzero], final_state, nphoton=int(final_state.sum())
                )
                per_norms = self._get_permanent_norms(state[idx_nonzero], final_state).to(unitary.dtype)
                rst = vmap(self._get_amplitude_fock_vmap)(sub_mats, per_norms).flatten()
                amp[idx_nonzero] = rst
        return amp

    def _get_amplitude_fock_vmap(self, sub_mat: torch.Tensor, per_norm: torch.Tensor) -> torch.Tensor:
        """Get the transfer amplitude."""
        per = permanent(sub_mat)
        amp = per / per_norm
        return amp.reshape(-1)

    @_loss_readout
    def get_prob(self, final_state: Any, refer_state: Any = None, unitary: torch.Tensor | None = None) -> torch.Tensor:
        """Get the probability of the final state related to the reference state.

        Use the latest forward pass's detector, or the circuit default before the first forward pass.

        Args:
            final_state: The final Fock basis state with shape ``(nmode,)``. For Gaussian backend,
                multiple final states with shape ``(npattern, nmode)`` are also supported and returned in
                the supplied order, including patterns with different total photon counts.
                For Bargmann, give one spatial PNR or threshold pattern after forward.
                Counts sum over each port's basis modes and are independent of the Fock cutoff.
                Threshold patterns contain 0 or 1 per mode.
            refer_state: The initial Fock basis state or the final Gaussian state. Default: ``None``
            unitary: The unitary matrix. Default: ``None`` (the ideal circuit unitary)
        """
        detector = self._readout_detector()
        if self.backend == 'bargmann':
            from .submode import _spatial_counts

            if refer_state is not None or unitary is not None:
                raise ValueError('Bargmann probabilities use the most recent forward state.')
            counts = tuple(_spatial_counts(final_state, self.nmode))
            ports = self._readout_ports()
            wires = self._concurrent_wires(self.wires)
            _, weight = ports._condition_bargmann_on_counts(wires, counts, detector)
            return self._event_weight(weight)
        if (submode_circuit := self._spatial_submode_readout()) is not None:
            if refer_state is not None or unitary is not None:
                raise ValueError('Submode probabilities use the most recent forward state.')
            if detector != 'pnrd':
                raise NotImplementedError('Spatial submode probabilities support only PNR detection.')
            return submode_circuit.get_spatial_prob(final_state)
        if self.backend == 'fock' and detector != 'pnrd':
            raise NotImplementedError('Fock probabilities support only PNR detection.')
        threshold = self.backend == 'gaussian' and detector == 'threshold'
        if not isinstance(final_state, torch.Tensor):
            final_state = torch.as_tensor(final_state, dtype=None if threshold else torch.long)
        result_name = 'clicks' if self.backend == 'gaussian' and detector in ('click', 'threshold') else 'photons'
        assert final_state.numel() > 0, 'The final state must not be empty'
        if self.backend == 'gaussian':
            assert final_state.ndim in (1, 2), 'The final state must be 1D or 2D for Gaussian backend'
        else:
            assert final_state.ndim == 1, 'The final state must be 1D'
        if threshold:
            assert torch.all((final_state == 0) | (final_state == 1)), 'Threshold outcomes must be 0 or 1'
            final_state = final_state.long()
        else:
            assert torch.all(final_state >= 0), f'The number of {result_name} must be non-negative'
            assert final_state.max() < self.cutoff, f'The number of {result_name} must be less than cutoff'
        if self.backend == 'fock':
            if unitary is None:
                unitary = self.get_unitary()
            else:
                assert unitary.ndim == 2, 'The unitary matrix must be 2D'
            if refer_state is None:
                refer_state = self._prepare_init_state(self.init_state.state, nloss=unitary.shape[-1] - self.nmode)
            if self._has_batch_padding_mode:
                identity = torch.eye(1, dtype=unitary.dtype, device=unitary.device)
                unitary = torch.block_diag(unitary, identity)
            nmode = final_state.shape[-1]
            if refer_state.shape[-1] == nmode:
                return self._get_prob_fock(final_state, refer_state, unitary)
            else:
                wires = list(range(nmode))
                nphoton_final = torch.sum(final_state, dim=-1)
                max_photon = torch.sum(refer_state, dim=-1).max().item()
                n_unobserved = refer_state.shape[-1] - nmode
                unobserved_occupations = torch.tensor(
                    fock_combinations(n_unobserved, max_photon - nphoton_final),
                    dtype=torch.long,
                    device=final_state.device,
                )
                final_state = final_state.reshape(-1, nmode).expand(unobserved_occupations.shape[0], -1)
                final_states = torch.cat([final_state, unobserved_occupations], dim=-1)
                if refer_state.ndim == 1:
                    rst = self._measure_fock_unitary_helper(refer_state, unitary, wires, final_states)
                else:
                    rst = vmap(self._measure_fock_unitary_helper, in_dims=(0, None, None, None))(
                        refer_state, unitary, wires, final_states
                    )
                rst = list(rst.values())[0]
            return rst
        elif self.backend == 'gaussian':
            circuit_output = refer_state is None
            if refer_state is None:
                refer_state = self._get_output_state()
            return self._get_prob_gaussian(final_state, refer_state, detector, circuit_output=circuit_output)

    def _get_prob_fock(
        self, final_state: Any, init_state: Any = None, unitary: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Get the transfer probability between the final state and the initial state for the Fock backend.

        Args:
            final_state: The final Fock basis state.
            init_state: The initial Fock basis state. Default: ``None``
            unitary: The unitary matrix. Default: ``None``
        """
        if init_state is None:  # when mcmc
            nmode = self.nmode + self._nloss + self._has_batch_padding_mode
            init_state = FockState(state=self._init_state_sample, nmode=nmode, cutoff=self.cutoff, basis=self.basis)
        if unitary is None:  # when mcmc
            unitary = self._unitary
        amplitude = self.get_amplitude(final_state, init_state, unitary)
        return (amplitude.conj() * amplitude).real

    def _get_prob_fock_vmap(self, sub_mat: torch.Tensor, per_norm: torch.Tensor) -> torch.Tensor:
        """Get the transfer probability."""
        amplitude = self._get_amplitude_fock_vmap(sub_mat, per_norm)
        return (amplitude.conj() * amplitude).real

    def _get_prob_gaussian(
        self, final_state: Any, state: Any, detector: str, *, circuit_output: bool = False
    ) -> torch.Tensor:
        """Get probabilities of one or multiple final states for Gaussian backend."""
        if not isinstance(final_state, torch.Tensor):
            final_state = torch.tensor(final_state, dtype=torch.long)
        assert final_state.ndim in (1, 2)
        is_single = final_state.ndim == 1
        final_states = final_state.unsqueeze(0) if is_single else final_state
        if isinstance(state, (list, tuple)) and all(isinstance(x, torch.Tensor) for x in state):
            cov, mean = state
        else:
            if not isinstance(state, GaussianState):
                state = GaussianState(state=state, cutoff=self.cutoff)
            cov, mean = state.cov, state.mean
        nmode = cov.shape[-1] // 2
        cov = cov.reshape(-1, 2 * nmode, 2 * nmode)
        mean = mean.reshape(-1, 2 * nmode, 1)
        order = None
        event_groups = None
        if detector in ('pnrd', 'threshold'):
            if len(final_states) > 1:
                # Each group has one Hafnian or Torontonian matrix size, shared by all input chunks.
                totals, order = final_states.sum(-1).sort()
                counts, sizes = torch.stack(totals.unique_consecutive(return_counts=True)).tolist()
                final_states = final_states[order].to(cov.device)
                event_groups = tuple(zip(final_states.split(sizes), counts, strict=True))
            else:
                nphoton = int(final_states[0].sum())
                final_states = final_states.to(cov.device)
                event_groups = ((final_states, nphoton),)
        probs = self._get_probs_gaussian_state_batch(final_states, cov, mean, detector, event_groups, circuit_output)
        if order is not None:
            probs = probs[:, order.argsort().to(cov.device)]
        if len(cov) == 1:
            probs = probs[0]
        if is_single:
            probs = probs[..., 0]
        return probs

    def _gaussian_count_branches(
        self, cov: torch.Tensor, mean: torch.Tensor, detector: str, circuit_output: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Choose shortcuts only when they preserve the derivatives of the supplied moments."""
        differentiating = torch.is_grad_enabled()
        # A zero mean may acquire a displacement as the control moves away from the endpoint.
        if detector == 'threshold':
            loop = torch.ones(mean.shape[:-2], device=mean.device, dtype=torch.bool)
        elif differentiating and mean.requires_grad:
            if circuit_output and self._count_input_displaced is not None:
                loop = self._count_input_displaced.expand(mean.shape[:-2])
            else:
                loop = torch.ones(mean.shape[:-2], device=mean.device, dtype=torch.bool)
        else:
            loop = mean.ne(0).any(dim=(-2, -1))
        # Loss can produce a pure vacuum at one setting and a mixed state arbitrarily close to it.
        if detector == 'pnrd' and circuit_output and self._known_pure_gaussian_output():
            pure = torch.ones(cov.shape[:-2], device=cov.device, dtype=torch.bool)
        elif detector == 'pnrd' and not (differentiating and cov.requires_grad):
            tolerance = cov.shape[-1] * torch.finfo(cov.dtype).eps
            pure = GaussianState._purity_mask(cov, atol=tolerance)
        else:
            pure = torch.zeros(cov.shape[:-2], device=cov.device, dtype=torch.bool)
        return pure, loop

    def _get_probs_gaussian_state_batch(
        self,
        final_states: torch.Tensor,
        cov: torch.Tensor,
        mean: torch.Tensor,
        detector: str,
        event_groups: tuple[tuple[torch.Tensor, int], ...] | None,
        circuit_output: bool,
    ) -> torch.Tensor:
        """Evaluate common event patterns for each input, keeping its purity and displacement branches."""
        get_probs = partial(self._get_probs_gaussian_helper, final_states, detector=detector, event_groups=event_groups)
        pure, displaced = self._gaussian_count_branches(cov, mean, detector, circuit_output)
        if len(cov) == len(mean) == 1:
            return get_probs(cov[0], mean[0], purity=bool(pure[0]), loop=bool(displaced[0])).unsqueeze(0)
        batch_get_probs = vmap(get_probs)
        if len(cov) != len(mean):
            if detector == 'threshold':
                return batch_get_probs(cov, mean, purity=False, loop=True)
            # External moments have historically been paired by covariance row.
            return torch.stack(
                [get_probs(c, mean[i], purity=bool(pure[i]), loop=bool(displaced[i])) for i, c in enumerate(cov)]
            )

        if detector == 'threshold':
            state_groups = {(False, True): range(len(cov))}
            entry_bytes = 2 * cov.element_size()
        else:
            state_groups = defaultdict(list)
            for row, (purity, loop) in enumerate(torch.stack([pure, displaced], dim=-1).tolist()):
                state_groups[purity, loop].append(row)
            # Bound the Hafnian subset workspace by complex128. Click counting uses real quadratures.
            entry_bytes = torch.cdouble.itemsize if detector == 'pnrd' else cov.element_size()

        if len(state_groups) == len(cov):
            # Each branch has one input and the groups are already in input order.
            return torch.stack(
                [get_probs(cov[i], mean[i], purity=p, loop=loop) for i, (p, loop) in enumerate(state_groups)]
            )

        capacity = _chunk_capacity(cov.device, entry_bytes)
        if event_groups is None:
            counts = [(int(final_states.sum(-1).max()), len(final_states))]
        else:
            counts = [(total, len(group)) for group, total in event_groups]
        blocks = []
        for (purity, loop), rows in state_groups.items():
            chunk_size = self._gaussian_prob_chunk_size(capacity, cov.shape[-1] // 2, counts, detector, purity)
            whole_batch = len(rows) == len(cov)
            if whole_batch and len(rows) <= chunk_size:
                return batch_get_probs(cov, mean, purity=purity, loop=loop)
            for start in range(0, len(rows), chunk_size):
                stop = min(start + chunk_size, len(rows))
                if stop == start + 1:
                    row = rows[start]
                    block = get_probs(cov[row], mean[row], purity=purity, loop=loop).unsqueeze(0)
                else:
                    indices = slice(start, stop) if whole_batch else rows[start:stop]
                    block = batch_get_probs(cov[indices], mean[indices], purity=purity, loop=loop)
                blocks.append(block)
        probs = torch.cat(blocks)
        if len(state_groups) > 1:
            order = torch.tensor(list(itertools.chain.from_iterable(state_groups.values())), device=cov.device)
            probs = probs[order.argsort()]
        return probs

    def _gaussian_prob_chunk_size(
        self, capacity: int, nmode: int, counts: list[tuple[int, int]], detector: str, pure: bool
    ) -> int:
        """Size an input chunk for the largest intermediate over sequential event groups."""
        elements = (2 * nmode) ** 2
        for total, nevent in counts:
            k = (total + 1) // 2 if pure else total
            if detector == 'threshold' and k:
                # Torontonian subsets of size j run together. C(k,j) * (2*j)**2 peaks at j = k//2 + 1.
                j = k // 2 + 1
                elements = max(elements, nevent * math.comb(k, j) * (2 * j) ** 2)
            else:
                # Once one input fills the budget, larger exponents still give a single-input chunk.
                subsets = 2 ** min(k, capacity.bit_length())
                if detector == 'click' and k > nmode:
                    k = nmode
                    subsets = min(subsets, self.cutoff ** min(k, capacity.bit_length()))
                elements = max(elements, nevent * subsets * (2 * k) ** 2)
        return max(1, capacity // elements)

    def _get_probs_gaussian_helper(
        self,
        final_states: torch.Tensor,
        cov: torch.Tensor,
        mean: torch.Tensor,
        detector: str,
        purity: bool,
        loop: bool,
        *,
        event_groups: tuple[tuple[torch.Tensor, int], ...] | None = None,
    ) -> torch.Tensor:
        r"""Get the probabilities of the final states for Gaussian backend.

        For PNRD and threshold, each consecutive group must have a common total occupation.
        If ``event_groups`` is omitted, all final states form one group.

        See https://arxiv.org/pdf/2010.15595v4 Eq.(3)-(5) and Eq.(8)-(12).
        The vacuum prefactor in Eq.(10) is evaluated using :math:`\ln\det Q`, since :math:`Q` is positive Hermitian.
        """
        if final_states.ndim == 1:
            final_states = final_states.unsqueeze(0)
        assert final_states.ndim == 2
        nmode = final_states.shape[-1]
        final_states = final_states.to(cov.device)
        if detector == 'click':
            return self._get_probs_gaussian_click(final_states, cov, mean, loop)
        identity = cov.new_ones(2 * nmode).diag_embed()
        cov_ladder = quadrature_to_ladder(cov)
        mean_ladder = quadrature_to_ladder(mean)
        q = cov_ladder + identity / 2
        q_solve = torch.linalg.solve(q, torch.cat([identity.to(q.dtype), mean_ladder], dim=-1))
        q_inv = q_solve[:, :-1]
        q_inv_mean = q_solve[:, -1:]
        x_mat = identity.reshape(2, nmode, 2 * nmode).flip(0).reshape(2 * nmode, 2 * nmode) + 0j
        o_mat = identity - q_inv
        a_mat = x_mat @ o_mat
        gamma = q_inv_mean.mH
        if detector == 'pnrd':
            matrix = a_mat
        elif detector == 'threshold':
            matrix = o_mat
        # Q is positive Hermitian. Its log determinant avoids overflow and the
        # complex64 det-backward dtype mismatch with a float64 default in PyTorch.
        log_det = torch.linalg.slogdet(q)[1]
        p_vac = torch.exp(-(mean_ladder.mH @ q_inv_mean + log_det) / 2)
        batch_get_prob = vmap(self._get_prob_gaussian_base, in_dims=(0, None, None, None, None, None, None))
        if event_groups is None:
            event_groups = ((final_states, int(final_states[0].sum())),)
        probs = [
            batch_get_prob(group, matrix, gamma, p_vac, detector, purity, loop, nphoton=nphoton)
            for group, nphoton in event_groups
        ]
        return probs[0] if len(probs) == 1 else torch.cat(probs)

    def _get_probs_gaussian_click(
        self,
        final_states: torch.Tensor,
        cov: torch.Tensor,
        mean: torch.Tensor,
        loop: bool,
    ) -> torch.Tensor:
        """Get click-counting probabilities directly in the real quadrature representation."""
        assert self.cutoff >= 2, 'For click-counting detector, cutoff should be at least 2'
        nmode = final_states.shape[-1]
        identity = cov.new_ones(2 * nmode).diag_embed()
        # Normalize quadratures to the dimensionless convention used by the Kensingtonian.
        sigma_q = cov * (2 * dqp.kappa**2 / dqp.hbar) + identity / 2
        alpha = mean * (dqp.kappa / dqp.hbar**0.5)
        chol = torch.linalg.cholesky(sigma_q)
        inv_chol = torch.linalg.solve_triangular(chol, identity, upper=False)
        whitened = inv_chol @ alpha
        o_mat = identity - inv_chol.mT @ inv_chol
        p_vac = torch.exp(-whitened.square().sum()) / chol.diagonal().prod()
        gamma = (inv_chol.mT @ whitened).squeeze(-1) if loop else None
        kens = self._get_kensingtonian_click_patterns(final_states, o_mat, gamma)
        return _physical_probability(p_vac * kens)

    def _get_kensingtonian_click_patterns(
        self,
        final_states: torch.Tensor,
        matrix: torch.Tensor,
        gamma: torch.Tensor | None,
    ) -> torch.Tensor:
        """Calculate Kensingtonians by batching permutation-equivalent click patterns."""
        num_detectors = self.cutoff - 1
        if len(final_states) == 1:
            return kensingtonian(matrix, final_states[0], num_detectors, gamma).reshape(1)

        click_patterns = final_states.detach().cpu().tolist()
        groups = defaultdict(list)
        for position, clicks in enumerate(click_patterns):
            # Group mode permutations by their sorted canonical click pattern.
            groups[tuple(sorted(clicks))].append(position)

        values = []
        positions = []
        nmode = final_states.shape[-1]
        for clicks, group_positions in groups.items():
            position = torch.tensor(group_positions, dtype=torch.long, device=final_states.device)
            reduced_clicks = tuple(click for click in clicks if click > 0)
            if not reduced_clicks:
                value = matrix.new_ones(len(group_positions))
            else:
                orders = final_states.index_select(0, position).argsort(dim=-1)
                clicked_modes = orders[:, -len(reduced_clicks) :]
                indices = torch.cat([clicked_modes, clicked_modes + nmode], dim=-1)
                matrices = matrix[indices.unsqueeze(-1), indices.unsqueeze(-2)]
                gammas = None if gamma is None else gamma[indices]
                canonical_clicks = final_states.new_tensor(reduced_clicks)
                value = kensingtonian(matrices, canonical_clicks, num_detectors, gammas)
            values.append(value)
            positions.append(position)

        positions = torch.cat(positions)
        return torch.cat(values)[positions.argsort()]

    def _get_prob_gaussian_base(
        self,
        final_state: torch.Tensor,
        matrix: torch.Tensor,
        gamma: torch.Tensor,
        p_vac: torch.Tensor,
        detector: str = 'pnrd',
        purity: bool = True,
        loop: bool = False,
        *,
        nphoton: int,
    ) -> torch.Tensor:
        r"""Get the probability of the final state for Gaussian backend.

        See https://arxiv.org/pdf/2010.15595v4 Eq.(11)-(12).
        For pure states, normalize the loop hafnian by :math:`\sqrt{\prod_j n_j!}` before taking its squared modulus.
        """
        if detector == 'pnrd' and purity and not loop and nphoton % 2:
            # A centered pure Gaussian state contains only even total photon numbers.
            return p_vac.real.reshape(()) * 0
        nmode = len(final_state)
        indices = torch.repeat_interleave(final_state, output_size=nphoton)
        if detector == 'threshold' or not purity:
            indices = torch.cat([indices, indices + nmode])
        sub_gamma = gamma.flatten()[indices]
        sub_mat = matrix[indices[:, None], indices]
        if detector == 'pnrd':
            if len(sub_gamma) == 1:
                sub_mat = sub_gamma
            else:
                sub_mat[torch.arange(len(sub_gamma)), torch.arange(len(sub_gamma))] = sub_gamma
            temp_haf = hafnian(sub_mat, loop=loop)
            norm = product_factorial(final_state, 0.5 if purity else 1.0).to(temp_haf)
            normalized = temp_haf / norm
            prob = p_vac * (normalized.real.square() + normalized.imag.square() if purity else normalized)
        elif detector == 'threshold':
            prob = p_vac * torontonian(sub_mat, sub_gamma)
        return _physical_probability(prob).squeeze()

    def _get_prob_mps(self, final_state: Any, wires: int | list[int] | None = None) -> torch.Tensor:
        """Get the probability of the given bit string for MPS.

        Args:
            final_state: The final Fock basis state.
            wires: The wires to measure. It can be an integer or a list of integers specifying
                the indices of the wires.
        """
        if isinstance(final_state, FockState):
            final_state = final_state.state.tolist()
        wires = list(range(self.nmode)) if wires is None else self._convert_indices(wires)
        assert len(final_state) == len(wires)
        state = copy(self.state)
        if self.state[0].ndim == 3:
            state = [site.unsqueeze(0) for site in state]
        for i, wire in enumerate(wires):
            state[wire] = state[wire][..., [final_state[i]], :]
        return inner_product_mps(state, state).real

    def measure(
        self,
        shots: int = 1024,
        with_prob: bool = False,
        wires: int | list[int] | None = None,
        detector: str | None = None,
        mcmc: bool = False,
        *,
        with_state: bool = False,
    ) -> dict | list[dict] | tuple | None:
        """Measure the final state.

        Bargmann PNR sampling extends the count distribution beyond the Fock cutoff as needed.
        For a port with several orthogonal modes the detector reports their total photon count.
        A conditional Bargmann state retains this total in a single coefficient axis per port.
        The number of count combinations can grow when measuring several ports in sequence.

        Args:
            shots: The number of times to sample from the quantum state. Default: 1024
            with_prob: A flag that indicates whether to return the probabilities along with the number of occurrences.
                Default: ``False``
            wires: The wires to measure. It can be an integer or a list of integers specifying
                the indices of the wires. Default: ``None`` (which means all wires are measured)
            detector: Use ``'pnrd'`` for the photon-number-resolving detector,
                ``'threshold'`` for the threshold detector, or ``'click'`` for the click-counting detector.
                An explicit value applies only to this readout. Bargmann sampling and conditional
                trajectories support PNR and threshold detectors.
                Default: ``None`` (use the latest forward pass's detector)
            mcmc: Whether to use MCMC sampling. A matching Gaussian probability table is sampled directly.
                A different detector samples the retained Gaussian state. Default: ``False``
            with_state: Return individual counts and their normalized conditional states. The counts have
                shape ``(batch, shots, len(wires))`` in the supplied wire order. The state batch is ordered
                by input then shot, or is ``None`` when all modes were measured. With ``with_prob=True``,
                a third tensor of shape ``(batch, shots)`` gives each event weight divided by its input weight.
                Fock state tensors return a density-matrix ``FockState``. Gaussian and Bargmann
                return native Bargmann kernels. Default: ``False``

        See https://arxiv.org/pdf/2108.01622 for MCMC.
        """
        detector = self._readout_detector(detector)
        if with_state or self.backend == 'bargmann':
            if mcmc or detector == 'click':
                raise NotImplementedError('Conditional photon counting supports exact threshold and PNR sampling.')
            return self._sample_count_records(shots, wires, detector, with_state, with_prob)
        if (submode_circuit := self._spatial_submode_readout()) is not None:
            if isinstance(self.state, dict) and detector == self._state_detector:
                wires = self.wires if wires is None else self._convert_indices(wires)
                results = self._measure_dict(shots, with_prob, wires)
                return results[0] if len(results) == 1 else results
            return submode_circuit.measure_spatial(shots, with_prob, wires, detector, mcmc)
        assert self.backend in ('fock', 'gaussian'), 'Currently Fock measurement is not supported in Bosonic backend'
        if self.state is None:
            return
        if wires is None:
            wires = self.wires
        wires = sorted(self._convert_indices(wires))
        if self.backend == 'fock':
            if detector != 'pnrd':
                raise NotImplementedError('Fock sampling supports only PNR detection.')
            results = self._measure_fock(shots, with_prob, wires, mcmc)
        elif self.backend == 'gaussian':
            results = self._measure_gaussian(shots, with_prob, wires, detector, mcmc)
        if len(results) == 1:
            results = results[0]
        return results

    @_loss_readout
    def _sample_count_records(
        self, shots: int, wires: int | list[int] | None, detector: str, with_state: bool, with_prob: bool
    ) -> tuple | dict | list[dict]:
        """Sample photon counts for a histogram or per-shot conditional states."""
        if not isinstance(shots, int) or isinstance(shots, bool) or shots < int(with_state):
            raise ValueError('shots must be a nonnegative integer and with_state=True requires at least one shot.')
        wires = moment_wires(wires, self.nmode)
        ports = self._readout_ports(as_bargmann=self.backend == 'gaussian', threshold=detector == 'threshold')
        source, nsubmode = ports.to_joint(), ports.nsubmode
        if self.backend == 'fock':
            if self.basis or self.mps or isinstance(self, DistributedQumodeCircuit):
                raise NotImplementedError('Fock conditional trajectories require state tensors (basis=False).')
            return self._sample_fock_count_records(source, shots, wires, nsubmode, detector, with_prob)
        if not isinstance(source, BargmannState):
            raise NotImplementedError('Native conditional trajectories require a Gaussian or Bargmann output.')
        remaining = list(range(source.nmode))
        positions = []
        for port in self._concurrent_wires(wires):
            group = [port * nsubmode + k for k in range(nsubmode)]
            positions.append([remaining.index(w) for w in group])
            remaining = [w for w in remaining if w not in group]

        weights = self._event_weight(source.norm())
        if not bool((weights > 0).all()):
            raise ValueError('Cannot sample a zero-weight input state.')
        batch = len(weights)
        if shots == 0:
            return {} if batch == 1 else [{} for _ in range(batch)]
        records = torch.empty(batch, shots, len(wires), dtype=torch.long, device=weights.device)
        probability = weights.new_empty(batch, shots) if with_prob else None
        indices = records.new_empty(batch, shots) if with_state and remaining else None
        saved = []
        uniform_values = torch.rand(records.shape, dtype=weights.dtype, device=weights.device)
        for b in range(batch):
            branches = [(source._select_batch(b), weights[b], torch.arange(shots, device=weights.device))]
            for j, group in enumerate(positions):
                children = []
                last = j + 1 == len(positions)
                for state, weight, rows in branches:
                    counts = self._sample_port_counts(state, group, detector, uniform_values[b, rows, j], weight)
                    records[b, rows, j] = counts
                    if last and indices is None:
                        if probability is None:
                            continue
                        if detector == 'pnrd' and len(group) > 1:
                            # Recompute the sampled weights with gradients, without building discarded posteriors.
                            # The branch still includes the probability of all previous counts.
                            marginal = state._marginal(group)
                            probs = self._port_pnr_probabilities(marginal, int(counts.max()) + 1, weights[b])
                            event_probs = probs[counts]
                            if not bool((event_probs > 0).all()):
                                raise ValueError('Sampled a numerically unresolved event; use higher precision.')
                            probability[b, rows] = event_probs
                            continue
                    for count in counts.unique().tolist():
                        selected = rows[counts == count]
                        child = state._condition_on_counts([group], (count,), detector)
                        mass = child.norm()[0]
                        if not bool(mass > 0):
                            raise ValueError('Sampled a numerically unresolved event; use higher precision.')
                        if not last:
                            children.append((child, mass, selected))
                        else:
                            if probability is not None:
                                probability[b, selected] = mass / weights[b]
                            if indices is not None:
                                indices[b, selected] = len(saved)
                                saved.append(child._normalize(mass))
                branches = children
        if with_state:
            state = BargmannState._cat_batch(saved)._select_batch(indices.flatten()) if indices is not None else None
            return (records, state, probability) if with_prob else (records, state)
        results = []
        order = sorted(range(len(wires)), key=wires.__getitem__)
        for b, row in enumerate(records[..., order]):
            patterns, inverse, freq = row.unique(dim=0, return_inverse=True, return_counts=True)
            results.append(
                {
                    FockState(pattern): (n, probability[b, (inverse == i).nonzero()[0, 0]]) if with_prob else n
                    for i, (pattern, n) in enumerate(zip(patterns, freq.tolist(), strict=True))
                }
            )
        return results[0] if batch == 1 else results

    def _sample_fock_count_records(
        self, source: torch.Tensor, shots: int, wires: list[int], nsubmode: int, detector: str, with_prob: bool
    ) -> tuple:
        """Sample from the finite Fock diagonal and condition only on the reported spatial counts."""
        from .qmath import _condition_fock_on_counts

        nmode = self.nmode * nsubmode
        dim = self.cutoff**nmode
        diagonal = (
            source.reshape(-1, dim, dim).diagonal(dim1=-2, dim2=-1).real
            if self.den_mat
            else source.reshape(-1, dim).abs().square()
        )
        diagonal = self._event_weight(diagonal)
        weights = diagonal.sum(-1)
        if not bool((weights > 0).all()):
            raise ValueError('Cannot sample a zero-weight input state.')
        flat = torch.multinomial(diagonal.detach(), shots, replacement=True)
        groups = [[w * nsubmode + k for k in range(nsubmode)] for w in wires]
        keep = [k for k in range(nmode) if k // nsubmode not in wires]
        records = torch.stack(
            [sum((flat // self.cutoff ** (nmode - 1 - k)) % self.cutoff for k in group) for group in groups], dim=-1
        )
        if detector == 'threshold':
            records = (records > 0).long()
        probability = weights.new_empty(*flat.shape) if with_prob else None
        density = source.new_empty(*flat.shape, *([self.cutoff] * (2 * len(keep)))) if keep else None
        if keep or with_prob:
            for event in records.flatten(0, 1).unique(dim=0):
                b, s = (records == event).all(-1).nonzero(as_tuple=True)
                rows, inv = b.unique(return_inverse=True)
                child, mass = _condition_fock_on_counts(
                    source[rows], nmode, self.cutoff, groups, event.tolist(), keep, detector, self.den_mat
                )
                if with_prob:
                    probability[b, s] = (mass / weights[rows])[inv]
                if keep:
                    density[b, s] = child[inv]
        state = FockState(density.flatten(0, 1), basis=False, den_mat=True) if keep else None
        return (records, state, probability) if with_prob else (records, state)

    @torch.no_grad()
    def _sample_port_counts(
        self, state: BargmannState, group: list[int], detector: str, uniform: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        """Sample counts at one spatial port without truncating the PNR tail or resolving individual submodes."""
        device = uniform.device
        # Near 1, rounding can prevent the float32 CDF from exceeding the largest uniform random number.
        # Recompute both the probabilities and their normalizer at the same precision.
        # Only sampling uses this temporary kernel. Conditioning uses the original state.
        if (
            detector == 'pnrd'
            and uniform.dtype == torch.float32
            and bool((uniform >= 1 - 100 * torch.finfo(uniform.dtype).eps).any())
        ):
            work_device = torch.device('cpu') if device.type == 'mps' else device
            # Move off MPS before casting. MPS does not implement complex128.
            state = state._new(state.polyexp.to(device=work_device).to(dtype=torch.complex128))
            weight = state._norm(input_dtype=uniform.dtype)[0]
            uniform = uniform.to(work_device).double()
        marginal = state._marginal(group)
        if detector == 'threshold':
            resolved = [[i] for i in range(len(group))]
            vacuum_state = marginal._condition_on_counts(resolved, (0,) * len(group), 'pnrd')
            vacuum = self._event_weight(vacuum_state.norm()[0] / weight)
            click = self._event_weight(1 - vacuum)
            return (uniform < click).long()
        # Extend the CDF until it exceeds every draw, without renormalizing a truncated distribution.
        width = 2
        cdf = None
        while True:
            try:
                mass = self._port_pnr_probabilities(marginal, width, weight)
            except MemoryError as exc:
                # A gap in the distribution can span many widths. Only stop at the
                # recurrence's pre-allocation guard, never assign missing mass to a bin.
                if cdf is not None and cdf[-1] >= 1 - 100 * torch.finfo(cdf.dtype).eps:
                    raise ValueError(
                        'PNR tail unresolved within the working-set limit. Check the state precision.'
                    ) from exc
                raise
            cdf = mass.cumsum(0)
            if bool((uniform < cdf[-1]).all()):
                return torch.searchsorted(cdf, uniform, right=True).to(device)
            width *= 2

    def _port_pnr_probabilities(self, marginal: BargmannState, width: int, weight: torch.Tensor) -> torch.Tensor:
        """Get the probabilities of total counts below the requested width for one sample at one port."""
        # For a polynomial ket, computing amplitudes first avoids squaring all its auxiliary axes.
        if marginal.nmode > 1 and (marginal.den_mat or not marginal.polyexp.naux):
            return self._event_weight(_total_photon_probabilities(marginal.to_dm().polyexp, width)[0] / weight)
        # All occupations with total count below width fit in a local Fock box of this width.
        tensor = marginal.to_fock(width)
        dim = width**marginal.nmode
        diagonal = tensor.reshape(dim, dim).diagonal().real if marginal.den_mat else tensor.flatten().abs().square()
        diagonal = self._event_weight(diagonal / weight)
        flat = torch.arange(dim, device=diagonal.device)
        total = sum((flat // width**j) % width for j in range(marginal.nmode))
        mass = diagonal.new_zeros(marginal.nmode * (width - 1) + 1).scatter_add_(0, total, diagonal)
        return mass[:width]

    def _prob_dict_to_measure_result(self, prob_dict: dict, shots: int, with_prob: bool) -> dict:
        """Get the measurement result from the dictionary of probabilities."""
        if shots == 0:
            return {}
        keys = list(prob_dict.keys())
        probs = torch.cat(list(prob_dict.values()))
        samples = Counter(block_sample(probs, shots))
        results = {keys[u]: v for u, v in samples.items()}
        if with_prob:
            results = {key: (value, prob_dict[key]) for key, value in results.items()}
        return results

    def _measure_fock(self, shots: int, with_prob: bool, wires: list[int], mcmc: bool) -> list[dict]:
        """Measure the final state for Fock backend."""
        if isinstance(self.state, torch.Tensor):
            if self.basis:
                return self._measure_fock_unitary(shots, with_prob, wires, mcmc)
            else:
                assert not mcmc, "Final states have been calculated, we don't need mcmc!"
                return self._measure_fock_tensor(shots, with_prob, wires)
        elif isinstance(self.state, dict):
            assert not mcmc, "Final states have been calculated, we don't need mcmc!"
            return self._measure_dict(shots, with_prob, wires)
        elif isinstance(self.state, list):
            assert not mcmc, "Final states have been calculated, we don't need mcmc!"
            return self._measure_mps(shots, with_prob, wires)
        else:
            raise ValueError('Check your forward function or input!')

    def _measure_fock_unitary(self, shots: int, with_prob: bool, wires: list[int], mcmc: bool) -> list[dict]:
        """Measure the final state according to the unitary matrix for Fock backend."""
        if self.state.ndim == 2:
            self.state = self.state.unsqueeze(0)
        batch = self.state.shape[0]
        init_state = self._init_state_forward
        if init_state.ndim == 1:
            init_state = init_state.unsqueeze(0)
        batch_init = init_state.shape[0]
        unitary = self.state
        if self._has_batch_padding_mode:
            identity = torch.eye(1, dtype=self.state.dtype, device=self.state.device)
            unitary = vmap(torch.block_diag, in_dims=(0, None))(self.state, identity)
        all_results = []
        if mcmc:
            for i in range(batch):
                if batch_init == 1:
                    samples_i = self._sample_mcmc_fock(
                        shots=shots, init_state=init_state[0], unitary=unitary[i], num_chain=5
                    )
                else:
                    samples_i = self._sample_mcmc_fock(
                        shots=shots, init_state=init_state[i], unitary=unitary[i], num_chain=5
                    )
                results = defaultdict(list)
                if with_prob:
                    for k in samples_i:
                        prob = self._get_prob_fock(k)
                        samples_i[k] = samples_i[k], prob
                for key in samples_i:
                    state_b = [key[wire] for wire in wires]
                    state_b = FockState(state=state_b)
                    results[state_b].append(samples_i[key])
                if with_prob:
                    results = {
                        key: (sum(count for count, _ in value), sum(prob for _, prob in value))
                        for key, value in results.items()
                    }
                else:
                    results = {key: sum(value) for key, value in results.items()}
                all_results.append(results)
        else:
            if batch_init == 1:
                prob_dict_batch = vmap(self._measure_fock_unitary_helper, in_dims=(None, 0, None))(
                    init_state[0], unitary, wires
                )
            else:
                prob_dict_batch = vmap(self._measure_fock_unitary_helper, in_dims=(0, 0, None))(
                    init_state, unitary, wires
                )
            for i in range(batch):
                prob_dict = {key: value[i] for key, value in prob_dict_batch.items()}
                results = self._prob_dict_to_measure_result(prob_dict, shots, with_prob)
                all_results.append(results)
        return all_results

    def _measure_fock_unitary_helper(
        self,
        init_state: torch.Tensor,
        unitary: torch.Tensor,
        wires: int | list[int] | None = None,
        final_states: torch.Tensor | None = None,
    ) -> dict:
        """VMAP helper for measuring the final state according to the unitary matrix for Fock backend.

        Returns:
            A dictionary of probabilities for final states.
        """
        if final_states is None:
            final_states = self._out_fock_basis
        nphoton = int(final_states[0].sum())
        sub_mats = vmap(sub_matrix, in_dims=(None, None, 0))(unitary, init_state, final_states, nphoton=nphoton)
        per_norms = self._get_permanent_norms(init_state, final_states).to(unitary.dtype)
        rst = vmap(self._get_prob_fock_vmap)(sub_mats, per_norms)
        state_dict = {}
        prob_dict = defaultdict(list)
        for i in range(len(final_states)):
            final_state = FockState(state=final_states[i])
            state_dict[final_state] = rst[i]
        for key in state_dict:
            state_b = key.state[wires]
            state_b = FockState(state=state_b)
            prob_dict[state_b].append(state_dict[key])
        prob_dict = {key: sum(value) for key, value in prob_dict.items()}
        return prob_dict

    def _measure_dict(self, shots: int, with_prob: bool, wires: list[int], state: dict | None = None) -> list[dict]:
        """Measure the final state according to the dictionary of amplitudes or probabilities."""
        state = self.state if state is None else state
        all_results = []
        first = next(iter(state))
        batch = len(state[first])
        all_wires = wires == list(range(first.nmode))
        is_complex = any(v.dtype.is_complex for v in state.values())
        is_prob = not (self.backend == 'fock' and is_complex)
        for i in range(batch):
            prob_dict = defaultdict(list)
            for key in state:
                if all_wires:
                    state_b = key
                else:
                    state_b = key.state[wires]
                    state_b = FockState(state=state_b)
                if is_prob:
                    prob_dict[state_b].append(state[key][i].reshape(-1))
                else:
                    prob_dict[state_b].append(abs(state[key][i].reshape(-1)) ** 2)
            prob_dict = {key: sum(value) for key, value in prob_dict.items()}
            results = self._prob_dict_to_measure_result(prob_dict, shots, with_prob)
            all_results.append(results)
        return all_results

    def _measure_fock_tensor(self, shots: int, with_prob: bool, wires: list[int]) -> list[dict]:
        """Measure the final state according to Fock state tensor for Fock backend."""
        all_results = []
        if self.state.is_complex():
            if self.den_mat:
                state_tensor = self.state.reshape(-1, self.cutoff**self.nmode, self.cutoff**self.nmode)
                state_tensor = abs(state_tensor.diagonal(dim1=-2, dim2=-1)).reshape([-1] + [self.cutoff] * self.nmode)
            else:
                state_tensor = self.tensor_rep(abs(self.state) ** 2)
        else:
            state_tensor = self.state.reshape([-1] + [self.cutoff] * self.nmode)
        batch = state_tensor.shape[0]
        combi = list(itertools.product(range(self.cutoff), repeat=len(wires)))
        for i in range(batch):
            prob_dict = {}
            probs = state_tensor[i]
            if wires == self.wires:
                ptrace_probs = probs
            else:
                sum_idx = list(range(self.nmode))
                for idx in wires:
                    sum_idx.remove(idx)
                ptrace_probs = probs.sum(dim=sum_idx)
            for p_state in combi:
                p_state_b = FockState(list(p_state))
                prob_dict[p_state_b] = ptrace_probs[p_state].reshape(-1)
            results = self._prob_dict_to_measure_result(prob_dict, shots, with_prob)
            all_results.append(results)
        return all_results

    def _measure_mps(self, shots: int, with_prob: bool, wires: list[int]) -> list[dict]:
        """Measure the final state according to MPS."""
        all_results = []
        samples = [self._generate_chain_sample_mps(wires) for _ in range(shots)]
        for j in range(samples[0].shape[0]):
            samples_j = [tuple(sample[j].tolist()) for sample in samples]
            samples_j = dict(Counter(samples_j))
            keys = list(map(FockState, samples_j.keys()))
            results = dict(zip(keys, samples_j.values(), strict=True))
            if with_prob:
                for k in results:
                    prob = self._get_prob_mps(k, wires)[j]
                    results[k] = results[k], prob
            all_results.append(results)
        return all_results

    def _sample_mcmc_fock(
        self, shots: int, init_state: torch.Tensor, unitary: torch.Tensor, num_chain: int
    ) -> defaultdict[tuple[int, ...], int]:
        """Sample the output states for Fock backend via SC-MCMC method."""
        self._init_state_sample = init_state
        self._unitary = unitary
        self._out_fock_basis = self._get_all_fock_basis(init_state)
        return sample_sc_mcmc(
            prob_func=self._get_prob_fock,
            proposal_sampler=self._proposal_sampler_fock,
            shots=shots,
            num_chain=num_chain,
        )

    def _proposal_sampler_fock(self) -> tuple[int, ...]:
        """Sample a proposal uniformly from the output Fock basis."""
        assert self.basis, 'Currently NOT supported.'
        sample = self._out_fock_basis[torch.randint(0, len(self._out_fock_basis), (1,))[0]]
        return tuple(sample.tolist())

    def _measure_gaussian(self, shots: int, with_prob: bool, wires: list[int], detector: str, mcmc: bool) -> list[dict]:
        """Measure the final state according to Gaussian state for Gaussian backend.

        See https://arxiv.org/pdf/2108.01622
        """
        wires = self._concurrent_wires(wires)
        if isinstance(self.state, dict) and detector == self._state_detector:
            return self._measure_dict(shots, with_prob, wires)
        cov, mean = self._get_output_state()
        if mcmc or with_prob:
            cov, mean = gaussian_marginal([cov, mean], wires)
        batch = cov.shape[0]
        if shots == 0:
            return [{} for _ in range(batch)]
        all_samples = []
        if mcmc:
            print('Using MCMC method to sample the final states!')
            for i in range(batch):
                samples_i = self._sample_mcmc_gaussian(
                    shots=shots, cov=cov[i], mean=mean[i], detector=detector, num_chain=5
                )
                all_samples.append(samples_i)
        else:  # chain-rule method with small number of shots
            print('Using chain-rule method to sample the final states!')
            samples = [self._generate_chain_sample_gaussian(wires, detector) for _ in range(shots)]
            samples = torch.stack(samples).permute(1, 0, 2)  # (batch, shots, wires)
            for i in range(batch):
                sample_lst = samples[i].tolist()
                sample_tup = [tuple(s) for s in sample_lst]
                samples_i = defaultdict(int, Counter(sample_tup))
                all_samples.append(samples_i)
        all_results = []
        for i, samples_i in enumerate(all_samples):
            results = {}
            for key, count in samples_i.items():
                value = (count, self._get_prob_gaussian(key, [cov[i], mean[i]], detector)) if with_prob else count
                results[FockState(list(key))] = value
            all_results.append(results)
        return all_results

    def _sample_mcmc_gaussian(
        self, shots: int, cov: torch.Tensor, mean: torch.Tensor, detector: str, num_chain: int
    ) -> defaultdict[tuple[int, ...], int]:
        """Sample the output states for Gaussian backend via SC-MCMC method."""
        nmode = cov.shape[-1] // 2
        cutoff = 2 if detector == 'threshold' else self.cutoff

        def proposal_sampler() -> tuple[int, ...]:
            return tuple(torch.randint(cutoff, (nmode,)).tolist())

        @cache
        def threshold_weights(prefix: tuple[int, ...]) -> torch.Tensor:
            wires = list(range(len(prefix) + 1))
            state = gaussian_marginal([cov, mean], wires)
            return self._get_prob_gaussian([(*prefix, 0), (*prefix, 1)], state, 'threshold')

        def initial_threshold_pattern() -> tuple[int, ...]:
            # The initial pattern counts as a shot, so sample its bits from successive conditional probabilities.
            prefix = ()
            for _ in range(nmode):
                bit = torch.multinomial(threshold_weights(prefix), 1).item()
                prefix += (bit,)
            return prefix

        return sample_sc_mcmc(
            prob_func=partial(self._get_prob_gaussian, state=(cov, mean), detector=detector),
            proposal_sampler=proposal_sampler,
            shots=shots,
            num_chain=num_chain,
            initial_sampler=initial_threshold_pattern if detector == 'threshold' else None,
        )

    def _generate_chain_sample_mps(self, wires: list[int]) -> torch.Tensor:
        """Sample one PNR pattern per Fock MPS batch row in the requested wire order."""
        mps = copy(self.state)
        if mps[0].ndim == 3:
            mps = [site.unsqueeze(0) for site in mps]
        sample = []
        for i in wires:
            p = vmap(get_prob_mps)(mps, wire=i)
            count = torch.multinomial(p, num_samples=1)
            sample.append(count)
            index = count.reshape(-1, 1, 1, 1).expand(-1, mps[i].shape[-3], -1, mps[i].shape[-1])
            mps[i] = torch.gather(mps[i], dim=2, index=index)
        return torch.stack(sample, dim=-1).squeeze(1)

    def _generate_chain_sample_gaussian(self, wires: list[int], detector: str) -> torch.Tensor:
        """Generate batched random samples via chain rule for Gaussian backend.

        See
        https://research-information.bris.ac.uk/en/studentTheses/classical-simulations-of-gaussian-boson-sampling
        Chapter 5
        """

        def _sample_wire(sample: list[torch.Tensor], cov_sub: torch.Tensor, mean_sub: torch.Tensor) -> torch.Tensor:
            """Sample for a wire."""
            states = [torch.tensor(sample + [i], device=cov_sub.device) for i in range(cutoff)]
            pure, loop = self._gaussian_count_branches(cov_sub, mean_sub, detector)
            probs = [
                self._get_probs_gaussian_helper(s, cov_sub, mean_sub, detector, bool(pure), bool(loop)) for s in states
            ]
            sample_wire = torch.multinomial(torch.cat(probs), num_samples=1)
            return sample_wire

        def _sample_pure(cov: torch.Tensor, mean: torch.Tensor, wires: list[int], nmode: int) -> torch.Tensor:
            """Sample for a pure state."""
            wires = torch.tensor(wires, device=cov.device)
            sample = []
            for i in range(1, len(wires) + 1):
                idx = torch.cat([wires[:i], wires[:i] + nmode])
                cov_sub = cov[idx[:, None], idx]
                mean_sub = mean[idx, :]
                sample_wire = _sample_wire(sample, cov_sub, mean_sub)
                sample.append(sample_wire)
            return torch.cat(sample)

        def _sample_mixed(
            cov: torch.Tensor, mean: torch.Tensor, wires: list[int], nmode: int, eps: float = 5e-5
        ) -> torch.Tensor:
            """Sample for a mixed state."""
            wires = torch.tensor(wires, device=cov.device)
            _, s = williamson(cov)
            cov_t = s @ s.mT * dqp.hbar / (4 * dqp.kappa**2)
            cov_w = cov - cov_t  # cov_mix = cov_t + cov_w
            cov_w += cov.new_ones(cov_w.shape[-1]).diag_embed() * eps
            mean0 = MultivariateNormal(mean.squeeze(-1), cov_w).sample([1])[0]  # may be numerically unstable
            sample = []
            mean_m = None
            for i in range(1, len(wires) + 1):
                wires_i = wires[i:].tolist()
                cov_m = cov.new_ones(2 * len(wires_i)).diag_embed() * dqp.hbar / (4 * dqp.kappa**2)  # See Eq.(5.18)
                heterodyne = Generaldyne(cov_m=cov_m, nmode=nmode, wires=wires_i)
                # collapse the state
                state = [cov_t.unsqueeze(0), mean0.reshape(1, -1, 1)]
                if i < len(wires):
                    cov_out, mean_out = heterodyne(state, mean_m)
                    mean_m = heterodyne.samples[0]  # with batch
                    mask = torch.ones_like(mean_m, dtype=bool)
                    idx_discard = torch.tensor([0, len(mean_m) // 2], device=mask.device)
                    mask[idx_discard] = False
                    mean_m = mean_m[mask]  # discard the first mode
                else:
                    cov_out, mean_out = state
                idx = torch.cat([wires[:i], wires[:i] + nmode])
                cov_sub = cov_out[0, idx[:, None], idx]
                mean_sub = mean_out[0, idx, :]
                sample_wire = _sample_wire(sample, cov_sub, mean_sub)
                sample.append(sample_wire)
            return torch.cat(sample)

        cov, mean = self._get_output_state()
        purity = bool(GaussianState._purity_mask(cov).all())
        nmode = cov.shape[-1] // 2
        if not purity and wires != list(range(nmode)):
            cov, mean = gaussian_marginal([cov, mean], wires)
            nmode = len(wires)
            wires = list(range(nmode))
        batch = cov.shape[0]
        cutoff = 2 if detector == 'threshold' else self.cutoff
        sampler = _sample_pure if purity else _sample_mixed
        return torch.stack([sampler(cov[i], mean[i], wires, nmode) for i in range(batch)])

    @_loss_readout
    def photon_number_mean_var(self, wires: int | list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Get the expectation value and variance of the photon number operator.

        Fock readout uses the first and second moments without dividing by the
        retained state weight, then computes variance as second minus first squared.
        On distributed Fock circuits, all ranks must call this method with the
        same wires. For gradients, run the distributed circuit with ``with_grad=True``
        and differentiate the same loss on every rank.
        Bargmann readout divides by the state weight. The stored state is not modified.

        Args:
            wires: The wires to measure. It can be an integer or a list of integers specifying
                the indices of the wires. Default: ``None`` (which means all wires are measured)

        Returns:
            Two tensors with shape ``(batch, len(wires))`` for the mean and variance.
        """
        if (submode_circuit := self._spatial_submode_readout()) is not None:
            return submode_circuit.spatial_photon_number_mean_var(wires)

        if self.state is None:
            return
        if wires is None:
            wires = self.wires
        wires = sorted(self._convert_indices(wires))
        wires = self._concurrent_wires(wires)
        state = self._get_output_state()
        if self.backend == 'bargmann':
            return state.photon_number_mean_var(wires)
        if self.backend == 'fock':
            assert not self.basis
            exp, var = photon_number_mean_var_fock(state, self.nmode, self.cutoff, wires, self.den_mat)
        elif self.backend in ('gaussian', 'bosonic'):
            if self.backend == 'gaussian':
                cov, mean = state
            elif self.backend == 'bosonic':
                cov, mean, weight = state
            shape_cov = cov.shape
            shape_mean = mean.shape
            batch = shape_cov[0]
            nwire = len(wires)
            cov = cov.reshape(-1, *shape_cov[-2:])
            mean = mean.reshape(-1, *shape_mean[-2:])
            covs, means = self._get_local_covs_means(cov, mean, wires)
            if self.backend == 'gaussian':
                weights = None
            elif self.backend == 'bosonic':
                covs = covs.reshape(*shape_cov[:2], nwire, 2, 2).transpose(1, 2)
                covs = covs.reshape(-1, shape_cov[-3], 2, 2)  # (batch*nwire, ncomb, 2, 2)
                means = means.reshape(*shape_mean[:2], nwire, 2, 1).transpose(1, 2)
                means = means.reshape(-1, shape_mean[-3], 2, 1)
                if weight.shape[0] == 1:
                    weights = weight
                else:
                    weights = torch.stack([weight] * nwire, dim=-2).reshape(batch * nwire, weight.shape[-1])
                ncomb = weights.shape[-1]
                if covs.shape[1] == 1:
                    covs = covs.expand(-1, ncomb, -1, -1)
                if means.shape[1] == 1:
                    means = means.expand(-1, ncomb, -1, -1)
            if self.backend == 'bosonic' and weight is self._prepared_bosonic_weight:
                # Each selected wire is now a one-mode state in the batch.
                var, exp = photon_number_moments_bosonic(covs, means, weights, [0], prepared=True)
            else:
                exp, var = photon_number_mean_var_cv(covs, means, weights)
            exp = exp.reshape(batch, nwire)
            var = var.reshape(batch, nwire)
        return exp, var

    @overload
    def photon_number_moments(
        self,
        wires: int | list[int] | None = None,
        *,
        powers: None = None,
        normal_ordered: bool = False,
        centered: bool | None = None,
        normalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @overload
    def photon_number_moments(
        self,
        wires: int | list[int] | None = None,
        *,
        powers: Sequence[Sequence[int]] | torch.Tensor,
        normal_ordered: bool = False,
        centered: bool | None = None,
        normalize: bool = True,
    ) -> torch.Tensor: ...

    @_loss_readout
    def photon_number_moments(
        self,
        wires: int | list[int] | None = None,
        *,
        powers: Sequence[Sequence[int]] | torch.Tensor | None = None,
        normal_ordered: bool = False,
        centered: bool | None = None,
        normalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        r"""Compute photon-number moments of the latest output state.

        For :math:`K` selected modes, the default call returns the photon-number covariance and mean.
        Use ``centered=False`` for the raw second moment :math:`\langle n_i n_j\rangle`.
        With ``normal_ordered=True``, the matrix contains the numerator of :math:`g^{(2)}_{ij}`,
        :math:`\langle n_i n_j\rangle - \delta_{ij}\langle n_i\rangle`.

        Pass ``powers`` to request individual moments. For example, ``powers=[(2, 1)]`` on modes 0 and 1 gives
        :math:`\langle n_0^2 n_1\rangle` by default, :math:`\langle n_0(n_0-1)n_1\rangle` with
        ``normal_ordered=True`` or :math:`\langle(n_0-\bar n_0)^2(n_1-\bar n_1)\rangle` with ``centered=True``.

        Args:
            wires: Distinct spatial modes in output order. Default: ``None`` (all modes)
            powers: Nonempty 2D sequence or tensor of nonnegative integers, one exponent per wire in
                ``wires`` order. An all-zero row gives one, or the state weight if ``normalize=False``.
                Default: ``None`` (all second moments and means)
            normal_ordered: Use falling factorials in place of ordinary powers. Incompatible with
                ``centered=True``. Default: ``False``
            centered: Subtract the normalized mean of each mode before taking powers.
                Default: ``None`` (center only when ``powers=None`` and ``normal_ordered=False``)
            normalize: Divide by the state weight :math:`W=\operatorname{Tr}\rho`, which must then be
                positive in each batch entry. Set to ``False`` to retain the weight. Default: ``True``

        Returns:
            With ``powers=None``, a pair ``(second, mean)`` of shape ``(batch, K, K)`` and ``(batch, K)``.
            Otherwise, a real tensor of shape ``(batch, len(powers))`` in request order.

        Note:
            Counts resolve photon number regardless of the detector setting. Fock states require
            ``basis=False`` and use the circuit cutoff. Gaussian, Bosonic and Bargmann states need no
            cutoff. Only Bargmann supports delay loops, on the current spatial outputs.
            Matrix product states and orthogonal submodes are unsupported.

            On distributed Fock circuits, all ranks must request the same moments.
            Normalization and centering use the full state. For gradients, run the circuit
            with ``with_grad=True`` and differentiate the same loss on every rank.

            With ``normalize=False``, raw and factorial moments add over exclusive branches. At zero
            weight, central moments of order two and above vanish. Forward mode gives the right
            derivative along a physical direction. Reverse mode returns ``nan`` for active entries
            because this derivative is generally nonlinear in the direction. For a single Gaussian
            component the moment is linear in its weight and the reverse derivative exists.

            For Gaussian components at risk of overflow, the moment calculation uses double
            precision, on CPU for Apple MPS. Results retain the input device and real dtype.
            A moment outside that dtype's range can be infinite even when its derivative and
            lower orders are finite. Signed or complex terms can lose precision through
            cancellation. Use ``cir.to(torch.float64)`` before the forward pass where supported.
            At zero Fock probability, reverse gradients outside the probability dtype's range
            are set to zero. Forward tangents are preserved.

        Examples:
            >>> import deepquantum as dq
            >>> cir = dq.QumodeCircuit(2, 'vac', backend='gaussian')
            >>> cir.d(0, 2.0, 0.0)
            >>> cir.d(1, 1.0, 0.0)
            >>> _ = cir()
            >>> cov, mean = cir.photon_number_moments()
            >>> cir.photon_number_moments(powers=[(3, 0), (2, 1)]).tolist()
            [[116.0, 20.0]]
        """
        if self.mps or (self._with_delay and self.backend != 'bargmann') or self._spatial_submode_readout() is not None:
            raise NotImplementedError(
                'photon_number_moments does not support MPS, Gaussian/Bosonic TDM or orthogonal basis modes '
                '(Bargmann TDM delay loops are supported on current spatial outputs)'
            )
        if self.backend == 'fock' and self.basis:
            raise NotImplementedError('Fock photon-number moments require basis=False')
        resolved_centered = resolve_photon_centering(powers, normal_ordered, centered)
        wires = self.wires if wires is None else wires
        state = self._get_output_state()
        if self.backend in ('gaussian', 'bosonic') and self._state_units != (dqp.hbar, dqp.kappa):
            raise RuntimeError('Quadrature units changed after forward; recreate the circuit with consistent units')
        if self.backend == 'bargmann':
            if self._with_delay:
                wires = self._concurrent_wires(moment_wires(wires, self.nmode))
            return state.photon_number_moments(
                wires,
                powers=powers,
                normal_ordered=normal_ordered,
                centered=resolved_centered,
                normalize=normalize,
            )
        selected = moment_wires(wires, self.nmode)
        terms = None if powers is None else moment_powers(powers, len(selected))
        if self.backend == 'fock':
            return photon_number_moments_fock(
                state,
                self.nmode,
                self.cutoff,
                selected,
                self.den_mat,
                powers=terms,
                normal_ordered=normal_ordered,
                centered=resolved_centered,
                normalize=normalize,
            )
        if self.backend == 'gaussian':
            return photon_number_moments_gaussian(
                state[0],
                state[1],
                selected,
                powers=terms,
                normal_ordered=normal_ordered,
                centered=resolved_centered,
                normalize=normalize,
            )
        if self.backend == 'bosonic':
            return photon_number_moments_bosonic(
                state[0],
                state[1],
                state[2],
                selected,
                prepared=state[2] is self._prepared_bosonic_weight,
                powers=terms,
                normal_ordered=normal_ordered,
                centered=resolved_centered,
                normalize=normalize,
            )
        raise NotImplementedError(f'photon_number_moments does not support backend {self.backend!r}')

    def _quadrature_settings(self, wires: int | list[int] | None, phi: Any) -> tuple[list[int], Any, bool]:
        """Resolve spatial ports and angles before mapping delays or binding detector rules."""
        registered = wires is None and phi is None and bool(self.measurements)
        if registered:
            wires = [measurement.wires[0] for measurement in self.measurements]
            phi = torch.cat([measurement.phi for measurement in self.measurements])
        return moment_wires(wires, self.nmode), phi, registered

    def _submode_quadratures(
        self,
        wires: list[int],
        phi: Any,
        *,
        powers: Sequence[Sequence[int]] | torch.Tensor | None = None,
        centered: bool | None = None,
        normalize: bool | None,
        lo: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
        """Read one LO mode per selected spatial wire. An omitted centering flag requests only the mean."""
        submode_circuit = self._spatial_submode_readout()
        if submode_circuit is None:
            if lo is not None:
                raise ValueError('Configure orthogonal basis modes before specifying local-oscillator coefficients.')
            return None
        if self.basis and self.backend == 'fock':
            raise NotImplementedError('Homodyne readout requires Fock state tensors (basis=False).')
        from .submode import _bargmann_lo_state, _fock_lo_moments, _lo_view

        result = submode_circuit.result()
        if self.backend == 'fock':
            return _fock_lo_moments(
                result, self.cutoff, wires, phi, centered=centered, normalize=bool(normalize), lo=lo
            )
        if self.backend == 'bargmann':
            view = _bargmann_lo_state(result, wires, lo)
            normalize = True if normalize is None else normalize
        else:
            view = _lo_view(result, self.cutoff, wires, lo)
        if centered is None:
            return view.quadrature_mean(phi=phi, normalize=normalize)
        return view.quadrature_moments(phi=phi, powers=powers, centered=centered, normalize=normalize)

    @_loss_readout
    def quadrature_mean(
        self, wires: int | list[int] | None = None, phi: Any = None, *, normalize: bool | None = None, lo: Any = None
    ) -> torch.Tensor:
        r"""Get the expectation value of the quadrature operator :math:`\hat{X}\cos\phi + \hat{P}\sin\phi`.

        Like ``quadrature_moments``, omitting both ``wires`` and ``phi`` uses the registered
        Homodyne wires and angles in registration order. Supplying either starts an explicit query.
        Only first moments are evaluated.

        Args:
            wires: Distinct spatial modes in output order. Default for an explicit query: all modes
            phi: A shared angle in radians or one per selected wire. Default for an explicit query: zero
            normalize: Divide by the state weight, which must then be positive. Default: ``None``
                (retain Fock and Bosonic weights, normalize Bargmann states). Gaussian states have unit weight.
            lo: Local-oscillator coefficients in the common orthogonal basis, normalized per spatial mode.
                Default: ``None`` (the first orthogonal basis mode)

        Returns:
            A tensor with shape ``(batch, len(wires), 1)``.
        """
        if self.measurements and (wires is not None or phi is not None):
            warnings.warn(
                'Explicit wires or phi now override registered Homodyne settings in quadrature_mean(). '
                'Omit both arguments to use the registered settings.',
                stacklevel=2,
            )
        state = self._get_output_state()
        wires, phi, _ = self._quadrature_settings(wires, phi)
        if (selected := self._submode_quadratures(wires, phi, normalize=normalize, lo=lo)) is not None:
            return selected
        wires = self._concurrent_wires(wires)
        if self.backend == 'bargmann':
            if normalize is None:
                # Preserve the two-argument call and tensor angles for existing state subclasses.
                return state.quadrature_mean(wires, quadrature_angles(phi, len(wires), state.vec_b, flatten=True))
            return state.quadrature_mean(wires, phi, normalize=normalize)
        if self.backend == 'fock':
            assert not self.basis
            return quadrature_mean_fock(
                state, self.nmode, self.cutoff, wires, self.den_mat, phi=phi, normalize=bool(normalize)
            )
        indices = wires + [w + self._nmode_tdm for w in wires]
        first = state[1][..., indices, :]
        if self.backend == 'bosonic':
            weight = state[2]
            first = (first * weight[..., None, None]).sum(1)
            if normalize:
                first = first / quadrature_weight(weight.sum(-1), normalize=True)
        return project_quadrature_mean(first, quadrature_angles(phi, len(wires), first, flatten=True))

    @overload
    def quadrature_moments(
        self,
        wires: int | list[int] | None = None,
        phi: Any = None,
        *,
        powers: None = None,
        centered: bool | None = None,
        normalize: bool = True,
        lo: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @overload
    def quadrature_moments(
        self,
        wires: int | list[int] | None = None,
        phi: Any = None,
        *,
        powers: Sequence[Sequence[int]] | torch.Tensor,
        centered: bool | None = None,
        normalize: bool = True,
        lo: Any = None,
    ) -> torch.Tensor: ...

    @_loss_readout
    def quadrature_moments(
        self,
        wires: int | list[int] | None = None,
        phi: Any = None,
        *,
        powers: Sequence[Sequence[int]] | torch.Tensor | None = None,
        centered: bool | None = None,
        normalize: bool = True,
        lo: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        r"""Get a covariance and mean, or the moments of specified quadrature products.

        With both ``wires`` and ``phi`` omitted, registered Homodyne settings select the
        quadratures in registration order. Supplying either argument starts an explicit query.
        With no registered settings or an explicit wire selection, the default pair uses ``xxpp`` order.
        Supply ``phi`` to select :math:`q_i=x_{w_i}\cos\phi_i+p_{w_i}\sin\phi_i` on each wire.
        On Gaussian and Bargmann states, ``powers=[(4, 0), (2, 2), (0, 4)]`` returns
        :math:`\langle q_0^4\rangle,\langle q_0^2 q_1^2\rangle,\langle q_1^4\rangle`.

        The covariance and mean are available on Fock state tensors, Gaussian, Bosonic and Bargmann
        states. With orthogonal basis modes, each selected spatial wire contributes one LO mode.
        Delay circuits read the current spatial outputs. MPS and Fock delay circuits are unsupported.

        At zero transmitted or reflected field, reverse-mode power gradients use the one-sided
        limit of the requested moment. A nonzero term linear in the field gives an infinite slope.
        A linear coefficient at the level of roundoff can give ``nan``, for example after Fock truncation.
        Use the signed coupling angle to inspect the linear and quadratic coefficients separately.

        Args:
            wires: Distinct spatial modes in output order. An explicit query defaults to all modes.
            phi: A shared angle in radians or one per selected wire. An explicit query without angles uses
                ``xxpp`` for the pair or the x quadrature on each wire for ``powers``.
            powers: Rows of nonnegative exponents in wire order. Default: ``None`` (return the pair)
            centered: Subtract the normalized mean from each factor in a product or in the second moment
                of the pair. The pair always includes the first moment. Default: covariance for the pair,
                raw moments for explicit powers
            normalize: Divide by the state weight, which must then be positive for every batch entry.
                Default: ``True``
            lo: Local-oscillator coefficients in the common orthogonal basis, normalized per spatial mode.
                Default: ``None`` (the first orthogonal basis mode)

        Returns:
            Without ``powers``, a pair of shape ``(batch, D, D)``, ``(batch, D, 1)``, where ``D`` is twice
            the selected mode count for ``xxpp`` or the selected mode count for registered or specified angles.
            With ``powers``, a real tensor of shape ``(batch, len(powers))`` in request order.
            With ``normalize=False``, an all-zero row returns the state weight. Raw unnormalized
            moments add over mutually exclusive events. Units follow ``hbar`` and ``kappa``.
        """
        if self.mps or (self._with_delay and self.backend == 'fock'):
            raise NotImplementedError('quadrature_moments does not support MPS or Fock delay circuits')
        if self.backend == 'fock' and self.basis:
            raise NotImplementedError('Fock quadrature moments require basis=False')
        if powers is not None and self.backend not in ('gaussian', 'bargmann'):
            raise NotImplementedError('quadrature_moments with powers requires a Gaussian or Bargmann state')
        if centered is None:
            centered = powers is None
        state = self._get_output_state()
        wires, phi, _ = self._quadrature_settings(wires, phi)
        if (
            selected := self._submode_quadratures(
                wires, phi, powers=powers, centered=centered, normalize=normalize, lo=lo
            )
        ) is not None:
            return selected
        wires = self._concurrent_wires(wires)
        if self.backend == 'bargmann':
            if phi is None and powers is None:
                # Existing state subclasses can implement the original covariance/mean signature.
                return state.quadrature_moments(wires, centered=centered, normalize=normalize)
            return state.quadrature_moments(wires, phi, powers=powers, centered=centered, normalize=normalize)
        if self.backend == 'fock':
            second, first = quadrature_moments_fock(
                state, self.nmode, self.cutoff, wires, self.den_mat, centered=centered, normalize=normalize
            )
        else:
            indices = wires + [wire + self._nmode_tdm for wire in wires]
            mean = state[1][..., indices, :]
            if powers is not None:
                terms = moment_powers(powers, len(wires))
                columns = first_order_indices(terms)
                if columns is not None:
                    angles = quadrature_angles(phi, len(wires), mean)
                    first = project_quadrature_mean(mean, angles)[:, columns, 0]
                    return first * 0 if centered else first
            cov = state[0][..., indices, :][..., indices]
            if self.backend == 'bosonic':
                weight = state[2][..., None, None]
                raw = ((cov + mean @ mean.mT) * weight).sum(1)
                first = (mean * weight).sum(1)
                second, first = quadrature_moments_from_raw(
                    raw.real, first.real, state[2].sum(-1), centered=centered, normalize=normalize
                )
            elif powers is not None:
                cov, mean = project_quadrature_moments(cov, mean, phi)
                mean = mean.squeeze(-1)
                # Centering cancels the displacement, including its gradient.
                return wick_moments(cov, mean * 0 if centered else mean, terms)
            else:
                second, first = (cov if centered else cov + mean @ mean.mT), mean
        return (second, first) if phi is None else project_quadrature_moments(second, first, phi)

    def _homodyne_settings(self, wires: int | list[int] | None, phi: Any) -> tuple[list[int], _HomodyneSettings]:
        """Resolve spatial detector bindings before mapping ports to concurrent or orthogonal modes."""
        state = self._get_output_state()
        if isinstance(state, dqp.SubmodeResult):
            state = state._factors()[0][1]
        if isinstance(state, BargmannState):
            reference = state.mat_a.real
        elif self.backend == 'fock':
            if self.basis or self.mps or not isinstance(state, torch.Tensor):
                raise NotImplementedError('Homodyne readout requires a dense Fock state tensor (basis=False).')
            reference = state.real
        else:
            reference = state[0].real
        selected, phi, registered = self._quadrature_settings(wires, phi)
        angles = quadrature_angles(phi, len(selected), reference)
        model = self.hardware_model
        if model is None:
            return selected, _HomodyneSettings(
                angles, torch.ones_like(angles), torch.zeros_like(angles), torch.zeros_like(angles)
            )
        self._validate_hardware_model(model)
        sources = (
            self.measurements
            if registered
            else [Homodyne(angle, self.nmode, wire) for wire, angle in zip(selected, angles, strict=True)]
        )
        return selected, model._homodyne_settings(sources, model._new_run(self.backend, self.wires), reference)

    @partial(_loss_readout, detector=True)
    def homodyne_moments(
        self, wires: int | list[int] | None = None, phi: Any = None, *, lo: Any = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Get the covariance and mean of the calibrated Homodyne records.

        For field quadrature :math:`q_i` at the calibrated angle, the detector returns
        :math:`y_i=g_i\sqrt{\eta_i}q_i+b_i+e_i`. Independent noise has variance
        :math:`g_i^2(1-\eta_i)\hbar/(4\kappa^2)+\sigma_i^2`, including vacuum loss and electronics.
        The moments use the normalized output of the last forward pass. Each call resolves phase
        noise once per detector, without sampling the electronic noise or changing the field.
        Use ``quadrature_moments`` for field moments before detection.

        Args:
            wires: Distinct spatial ports, in record order. Omit both wires and phi to use registered
                Homodyne operations in registration order. Explicit queries default to all ports.
            phi: Shared nominal angle or one angle per selected port. Default for explicit queries: zero
            lo: One local-oscillator profile or one row per selected port. Default: first basis mode

        Returns:
            Record covariance and mean with shapes ``(batch, nwire, nwire)`` and ``(batch, nwire, 1)``.
        """
        wires, settings = self._homodyne_settings(wires, phi)
        cov, mean = self.quadrature_moments(wires, settings.phi, lo=lo)
        scale = settings.scale[:, None]
        return cov * scale * scale.mT + settings.variance.diag(), scale * mean + settings.bias[:, None]

    def _homodyne_inputs(
        self, wires: int | list[int] | None, phi: Any, lo: Any, samples: Any, *, as_bargmann: bool
    ) -> tuple[list[int], _HomodyneSettings, list[torch.Tensor] | BargmannState, torch.Tensor, torch.Tensor | None]:
        """Resolve settings on spatial ports and map records to the full concurrent state."""
        from .submode import _lo_coefficients

        if lo is not None and self._submode_circuit is None:
            raise ValueError('Configure orthogonal basis modes before specifying local-oscillator coefficients.')
        wires, settings = self._homodyne_settings(wires, phi)
        wires = self._concurrent_wires(wires)
        ports = self._readout_ports(as_bargmann=as_bargmann)
        source = ports.to_joint()
        reference = source.mat_a if isinstance(source, BargmannState) else source[0]
        if samples is not None:
            samples = Generaldyne._format_samples(samples, reference, len(wires))
            if not bool(torch.isfinite(samples).all()):
                raise ValueError('samples must contain finite quadrature outcomes.')
        coefficients = _lo_coefficients(lo, len(wires), ports.nsubmode, reference)
        return wires, settings, source, coefficients, samples

    @partial(_loss_readout, detector=True)
    def post_select_homodyne(
        self,
        wires: int | list[int] | None = None,
        samples: Any = None,
        phi: Any = None,
        *,
        keep: int | list[int] | None = None,
        lo: Any = None,
        normalize: bool = True,
        return_info: bool = False,
    ) -> tuple[BargmannState | None, torch.Tensor] | tuple[BargmannState | None, torch.Tensor, dict[str, Any]]:
        """Condition a Gaussian or Bargmann output on specified Homodyne records.

        Records use the instrument units of ``homodyne_moments``, including detection loss, gain,
        bias and electronic noise. The saved circuit output is unchanged. The remaining state
        is a native Bargmann kernel, including all orthogonal modes of each retained port.

        Args:
            wires: Distinct spatial ports, in record order. Omit both wires and phi to use registered
                Homodyne operations in registration order. Explicit queries default to all ports.
            samples: Real records of shape ``(batch, len(wires))``. Singleton axes may be omitted.
            phi: Shared nominal angle or one per selected port. Default for explicit queries: zero
            keep: Unmeasured ports in desired order. On a delay circuit use concurrent indices.
                Default: all remaining ports, including loop modes
            lo: One local-oscillator profile or one row per measured port. Default: first basis mode
            normalize: Normalize the conditional state. A zero density requires ``normalize=False``.
            return_info: Also return the original retained wire labels, input weight and density
                conditional on that input.

        Returns:
            ``(state, density)`` or ``(state, density, info)``. With no ports left, state is ``None``.
            The density has shape ``(batch,)`` and can exceed one. For a weighted input, e.g. the
            result of ``post_select(..., normalize=False)``, it includes that input weight.
            ``info['conditional_density']`` divides it out.
        """
        if self.backend not in ('gaussian', 'bargmann'):
            raise NotImplementedError('post_select_homodyne supports Gaussian and Bargmann outputs.')
        if samples is None:
            raise ValueError('Specify the observed Homodyne records in samples.')
        wires, settings, state, coefficients, samples = self._homodyne_inputs(wires, phi, lo, samples, as_bargmann=True)
        keep, positions = self._retained_ports(wires, keep)
        state, _ = settings.measure_bargmann(state, wires, coefficients, samples)
        state = state._marginal(_basis_wires(positions, coefficients.shape[-1]))
        state, density = self._homodyne_output(state, normalize=normalize and bool(keep))
        output = state if keep else None
        if not return_info:
            return output, density
        weight, conditional = self._conditional_weight(density)
        info = {'remaining_wires': tuple(keep), 'input_weight': weight, 'conditional_density': conditional}
        return output, density, info

    def _homodyne_output(self, state: BargmannState, *, normalize: bool = True) -> tuple[BargmannState, torch.Tensor]:
        """Extract the record density before normalizing a retained Bargmann kernel."""
        density = self._event_weight(state.norm())
        if normalize:
            if bool((density <= 0).any()):
                raise ValueError('Cannot normalize a zero-density record.')
            state = state._normalize(density)
        return state, density

    def _get_local_covs_means(
        self, cov: torch.Tensor, mean: torch.Tensor, wires: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the local covariance matrices and mean vectors of a Gaussian state according to the wires to measure."""

        def extract_blocks(mat: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            """Extract specified blocks from the input tensor.

            Args:
                mat: Input tensor.
                idx: Index tensor of shape (nblock, block_size), where each row contains the row/column indices for
                    a block.

            Returns:
                Output tensor of shape (batch, nblock, block_size, -1) containing all extracted blocks.
            """
            nblock, block_size = idx.shape
            if mat.shape[-2] == mat.shape[-1]:  # cov
                rows = idx[:, :, None].expand(-1, -1, block_size)  # (nblock, block_size, block_size)
                cols = idx[:, None, :].expand(-1, block_size, -1)  # (nblock, block_size, block_size)
                all_rows = rows.reshape(-1)
                all_cols = cols.reshape(-1)
                out = mat[:, all_rows, all_cols]
            elif mat.shape[-1] == 1:  # mean
                out = mat[:, idx, :]
            return out.reshape(mat.shape[0], nblock, block_size, -1)

        indices = []
        nmode = self._nmode_tdm if self._with_delay else self.nmode
        for wire in wires:
            indices.append([wire] + [wire + nmode])
        indices = torch.tensor(indices, device=cov.device)
        covs = extract_blocks(cov, indices).reshape(-1, 2, 2)  # batch * nwire
        means = extract_blocks(mean, indices).reshape(-1, 2, 1)
        return covs, means

    @_loss_readout
    def post_select(
        self,
        wires: int | list[int] | tuple[int, ...] | torch.Tensor,
        photons: int | list[int] | tuple[int, ...] | torch.Tensor,
        keep: int | list[int] | None = None,
        detector: str | None = None,
        *,
        cutoff: int | None = None,
        normalize: bool = True,
        submode: int | None = None,
        lo: Any = None,
        return_info: bool = False,
    ) -> (
        tuple[FockState | BargmannState, torch.Tensor] | tuple[FockState | BargmannState, torch.Tensor, dict[str, Any]]
    ):
        """Return a photon-counting conditional state and event weight from the latest forward pass.

        As in ``measure(with_state=True)``, Fock returns a density-matrix ``FockState``.
        Gaussian and Bargmann return a ``BargmannState`` for continued Bargmann evolution.
        Use ``state.to_fock(cutoff)`` to read its Fock tensor.
        Threshold detection always returns a density operator, including for pure inputs.
        The circuit state is unchanged and gates are not rerun, including after
        a Fock or Gaussian ``forward(is_prob=True)``.

        On a Gaussian or Bargmann delay circuit, ``wires`` selects current spatial outputs.
        Conditioning all spatial outputs returns the loop modes in next-step order.
        This conditional memory is accepted by the corresponding Bargmann delay circuit.

        Args:
            wires: Measured spatial modes, in the same order as ``photons``.
            photons: The selected photon numbers, one nonnegative integer per measured spatial mode.
                With submodes, each number sums over all orthogonal basis modes.
                With ``detector='threshold'``, use 0 for vacuum and 1 for one or more photons.
            keep: Unmeasured spatial modes to retain, in output order. On a delay circuit,
                these indices refer to the concurrent wires of the one-step joint state.
                Other unmeasured modes are traced out. Default: ``None`` (all unmeasured modes)
            detector: Use ``'pnrd'`` for the photon-number-resolving detector or
                ``'threshold'`` for the threshold detector. An explicit value applies only to this readout.
                Default: ``None`` (use the latest forward pass's detector)
            cutoff: The Fock space truncation for readout. Fock outputs cannot exceed the simulated cutoff.
                For Gaussian and Bargmann inputs, it sets the returned state's default ``to_fock()`` cutoff.
                Default: ``None`` (which means ``self.cutoff``)
            normalize: Divide by the event weight, or its square root for a ket.
                Finite-cutoff outputs may still have norm squared or trace below one.
                Zero-weight events cannot be normalized. Default: ``True``
            submode: Orthogonal basis mode to retain at each selected spatial wire.
                Cannot be combined with ``lo``. Default: ``None`` (all basis modes)
            lo: Local-oscillator coefficients selecting one basis combination at each
                retained spatial wire. A vector is shared across wires. Default: ``None``
            return_info: Also return remaining mode labels and cutoff diagnostics.
                This does not change the conditional state or its representation. Default: ``False``

        Returns:
            ``(state, probability)`` or ``(state, probability, info)``, with a leading
            batch axis and probability shape ``(B,)``. The probability is computed
            before normalization and output cropping. For unnormalized inputs it is an
            event weight, such as a joint probability in a chain of post-selections.
            Pure Gaussian PNR outputs can retain a ket. Mixed inputs, density-matrix simulations and
            unresolved multimode counts use density kernels. The returned state uses consecutive local
            mode indices. ``info['remaining_wires']`` lists the original spatial wires, or the wire indices
            in the single-step joint state on a delay circuit. With orthogonal basis modes, a native
            output retains them all in spatial-then-basis order unless ``submode`` or ``lo`` selects one per wire.

            ``probability_in_cutoff`` and ``retained_fraction`` report the unnormalized
            finite-output weight and its fraction of the event weight. They are ``None`` for
            native output, which additionally reports ``input_weight`` and
            ``conditional_probability``. ``source_cutoff`` is set only for Fock inputs.
        """
        if self.backend not in ('fock', 'gaussian', 'bargmann'):
            raise NotImplementedError('post_select supports Fock, Gaussian and Bargmann backends')
        detector = self._readout_detector(detector)
        if self.backend == 'fock' and self.basis:
            raise NotImplementedError('Fock post_select requires basis=False')
        if self.backend != 'fock' and self._submode_circuit is None and (submode is not None or lo is not None):
            raise NotImplementedError('submode and lo require the Fock backend or orthogonal basis modes')
        wires, photons, cutoff = self._prepare_post_select(wires, photons, detector, cutoff)
        if self.backend == 'fock' and cutoff > self.cutoff:
            raise ValueError('Output cutoff must lie within the simulated Fock space')
        state, probability, remaining = self._post_select_spatial(
            wires, photons, keep, detector, submode=submode, lo=lo
        )
        if isinstance(state, BargmannState):
            state.cutoff = cutoff
        else:
            state = state[(slice(None), *([slice(cutoff)] * (state.ndim - 1)))]
        return self._finish_post_select(state, probability, remaining, normalize=normalize, return_info=return_info)

    def _readout_ports(self, *, as_bargmann: bool = False, threshold: bool = False) -> 'dqp.SubmodeResult':
        """Group ordinary and multimode outputs by port, optionally converting Gaussian moments to a kernel."""
        source = self._get_output_state()
        if isinstance(source, dqp.SubmodeResult):
            ports = source
        else:
            den_mat = source.den_mat if isinstance(source, BargmannState) else self.den_mat
            ports = dqp.SubmodeResult(source, self._nmode_tdm, 1, self.backend, den_mat, False)
        if self.backend != 'gaussian' or not as_bargmann:
            return ports
        if self._state_units != (dqp.hbar, dqp.kappa):
            raise RuntimeError('Quadrature units changed after forward; recreate the circuit with consistent units')
        den_mat = threshold or not self._known_pure_gaussian_output()
        cov, mean = ports.to_joint()
        state = BargmannState([cov, mean], cutoff=self.cutoff, den_mat=den_mat)
        return replace(ports, data=state, backend='bargmann', den_mat=state.den_mat, factorized=False, blocks=())

    def _known_pure_gaussian_output(self) -> bool:
        """Check the saved preparation once when Gaussian unitaries preserve its purity."""
        if self._pnr_input_cov is not None:
            cov = self._pnr_input_cov
            atol = cov.shape[-1] * torch.finfo(torch.float64).eps
            self._state_gaussian_ket = bool(GaussianState._purity_mask(cov, atol=atol).all())
            self._pnr_input_cov = None
        return self._state_gaussian_ket

    def _get_output_state(
        self,
    ) -> 'torch.Tensor | DistributedFockState | BargmannState | dqp.SubmodeResult | Sequence[torch.Tensor]':
        """Get the quantum state retained by the latest forward pass."""
        state = self.state if self._state_raw is None else self._state_raw
        if state is None:
            raise RuntimeError('Run the circuit forward before reading out the state')
        if self.backend == 'gaussian' and isinstance(state, dict):
            raise RuntimeError(
                'This Gaussian probability table has no saved moments. Run forward again for this readout.'
            )
        return state

    def _prepare_post_select(
        self,
        wires: int | list[int] | tuple[int, ...] | torch.Tensor,
        photons: int | list[int] | tuple[int, ...] | torch.Tensor,
        detector: str,
        cutoff: int | None,
    ) -> tuple[list[int], tuple[int, ...], int]:
        """Validate the measured outcomes and cutoff and map the detector ports."""
        if detector == 'click':
            raise NotImplementedError('Click-counting post-selection is not implemented')
        if self.mps or (self._with_delay and self.backend == 'fock') or isinstance(self, DistributedQumodeCircuit):
            raise NotImplementedError('post_select does not support MPS, Fock delay or distributed circuits')
        self._get_output_state()

        def integers(values: int | list[int] | tuple[int, ...] | torch.Tensor) -> tuple[int, ...]:
            if isinstance(values, torch.Tensor):
                if values.ndim > 1 or values.dtype == torch.bool or values.is_floating_point() or values.is_complex():
                    raise ValueError('wires and photons must contain integers')
                values = values.tolist()
            if not isinstance(values, (list, tuple)):
                values = [values]
            try:
                if any(isinstance(v, bool) for v in values):
                    raise TypeError
                return tuple(operator_index(v) for v in values)
            except TypeError as exc:
                raise ValueError('wires and photons must contain integers') from exc

        wires, photons = integers(wires), integers(photons)
        if len(wires) != len(photons):
            raise ValueError('One photon number is required for each measured wire')
        if len(set(wires)) != len(wires) or any(w < 0 or w >= self.nmode for w in wires):
            raise ValueError('Measured wires must be unique valid mode indices')
        if not wires:
            raise ValueError('post_select requires at least one measured mode')
        if len(wires) == self.nmode and not self._with_delay:
            raise ValueError('post_select requires at least one remaining mode')
        if any(n < 0 for n in photons):
            raise ValueError('Photon numbers must be nonnegative')
        if detector == 'threshold' and any(n not in (0, 1) for n in photons):
            raise ValueError('Threshold outcomes must be 0 or 1')
        cutoff = self.cutoff if cutoff is None else cutoff
        try:
            if isinstance(cutoff, bool):
                raise TypeError
            cutoff = operator_index(cutoff)
        except TypeError as exc:
            raise ValueError('cutoff must be a positive integer') from exc
        if cutoff < 1:
            raise ValueError('cutoff must be a positive integer')
        return self._concurrent_wires(list(wires)), photons, cutoff

    @staticmethod
    def _event_weight(probability: torch.Tensor) -> torch.Tensor:
        """Validate event weights or densities and discard negative roundoff."""
        tolerance = 100 * torch.finfo(probability.dtype).eps
        if bool((probability < -tolerance).any()) or not bool(torch.isfinite(probability).all()):
            raise ValueError('Invalid post-selection weight. Check the input state or use higher precision.')
        return probability.clamp_min(0)

    def _conditional_weight(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Report the input mass and the probability or density conditional on that input."""
        if self.backend == 'gaussian':
            weight = torch.ones_like(value)
        elif self._submode_circuit is None:
            weight = self._get_output_state().norm()
        else:
            weight = math.prod(block.norm() for _, block in self._get_output_state()._factors())
        return weight, self._weight_fraction(value, weight)

    @staticmethod
    def _weight_fraction(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Report undefined fractions as NaN without dividing by zero in the backward pass."""
        positive = weight > 0
        safe = torch.where(positive, weight, torch.ones_like(weight))
        return torch.where(positive, value / safe, torch.full_like(weight, float('nan')))

    def _finish_post_select(
        self,
        state: torch.Tensor | BargmannState,
        probability: torch.Tensor,
        remaining: tuple[int, ...],
        *,
        normalize: bool,
        return_info: bool,
    ) -> (
        tuple[FockState | BargmannState, torch.Tensor] | tuple[FockState | BargmannState, torch.Tensor, dict[str, Any]]
    ):
        """Normalize the conditional output and attach optional readout diagnostics."""
        probability = self._event_weight(probability)
        native = isinstance(state, BargmannState)
        mass = None
        if return_info and not native:
            dimension = math.prod(state.shape[1 : (state.ndim + 1) // 2])
            mass = state.reshape(-1, dimension, dimension).diagonal(dim1=-2, dim2=-1).sum(-1).real
        if normalize:
            if bool((probability <= 0).any()):
                raise ValueError('Cannot normalize a zero-probability event')
            if native:
                state = state._normalize(probability)
            else:
                state = state / probability.reshape(-1, *([1] * (state.ndim - 1)))
        if not native:
            state = FockState(state, basis=False, den_mat=True)
        if not return_info:
            return state, probability
        info = {
            'remaining_wires': tuple(remaining),
            'representation': 'dm' if state.den_mat else 'ket',
            'probability_in_cutoff': mass,
            'retained_fraction': None if native else self._weight_fraction(mass, probability),
            'source_cutoff': self.cutoff if self.backend == 'fock' else None,
        }
        if native:
            info['input_weight'], info['conditional_probability'] = self._conditional_weight(probability)
        return state, probability, info

    def _retained_ports(self, wires: list[int], keep: int | list[int] | None) -> tuple[list[int], list[int]]:
        """Return original port labels and their positions after removing the measured ports."""
        measured = set(wires)
        remaining = [w for w in range(self._nmode_tdm) if w not in measured]
        if keep is None:
            return remaining, list(range(len(remaining)))
        keep = moment_wires(keep, self._nmode_tdm)
        if measured.intersection(keep):
            raise ValueError('Only unmeasured ports can be retained.')
        positions = {wire: i for i, wire in enumerate(remaining)}
        return keep, [positions[w] for w in keep]

    def _post_select_spatial(
        self,
        wires: list[int],
        photons: tuple[int, ...],
        keep: int | list[int] | None = None,
        detector: str = 'pnrd',
        *,
        submode: int | None = None,
        lo: Any = None,
    ) -> tuple[torch.Tensor | BargmannState, torch.Tensor, tuple[int, ...]]:
        """Return the weighted conditional state, event weight and retained spatial labels."""
        from .qmath import _condition_fock_on_counts

        keep, positions = self._retained_ports(wires, keep)
        submode_circuit = self._submode_circuit
        d = 1 if submode_circuit is None else submode_circuit.nsubmode
        if self.backend == 'fock' and detector == 'pnrd' and any(n > d * (self.cutoff - 1) for n in photons):
            raise ValueError('Photon numbers must lie within the simulated Fock space')
        if lo is not None and submode is not None:
            raise ValueError('Specify either submode or lo for the retained state.')
        if submode is not None and (type(submode) is not int or not 0 <= submode < d):
            raise ValueError('submode must index the common submode basis.')
        if self.backend != 'fock':
            ports = self._readout_ports(as_bargmann=True, threshold=detector == 'threshold')
            state, probability = ports._condition_bargmann_on_counts(
                wires, photons, detector, positions=positions, submode=submode, lo=lo
            )
            return state, probability, tuple(keep)
        photons = list(photons)
        retained = list(range(d)) if submode is None else [submode]
        if lo is not None:
            from .submode import _lo_coefficients

            reference = self.init_state.state
            coefficients = _lo_coefficients(lo, len(keep), d, reference)
            retained = (coefficients.abs().sum(0) != 0).nonzero().flatten().tolist()
        selected = _basis_wires(keep, d, retained)
        measured = [[w * d + k for k in range(d)] for w in wires]
        if submode_circuit is not None and submode_circuit.factorized:
            from .submode import _post_select_spatial

            density, probability = _post_select_spatial(
                submode_circuit.result(), self.cutoff, wires, photons, keep, detector, retained_submodes=retained
            )
        else:
            state = self._get_output_state() if submode_circuit is None else submode_circuit.state
            if not isinstance(state, torch.Tensor) or not state.is_complex():
                raise ValueError('Run the circuit to obtain a Fock state tensor before post-selection.')
            density, probability = _condition_fock_on_counts(
                state,
                self.nmode * d,
                self.cutoff,
                measured,
                photons,
                selected,
                detector=detector,
                den_mat=self.den_mat,
                normalize=False,
            )
        if lo is not None:
            from .submode import SubmodeResult, _lo_view

            result = SubmodeResult(density, len(keep), len(retained), 'fock', True, False)
            density = _lo_view(result, self.cutoff, list(range(len(keep))), coefficients[:, retained]).state
        return density, probability, tuple(keep)

    @partial(_loss_readout, detector=True)
    def _homodyne_step(
        self,
        shots: int,
        wires: int | list[int] | None,
        phi: Any,
        lo: Any,
        samples: Any,
        *,
        remove_measured: bool = False,
    ) -> tuple[BargmannState | list[torch.Tensor] | None, torch.Tensor, torch.Tensor | None]:
        """Return state, records and density, optionally dropping measured Bargmann ports."""
        if type(shots) is not int or shots < 1:
            raise ValueError('shots must be a positive integer.')
        if self.measurements:
            wires, phi = None, None
        wires, settings, state, coefficients, samples = self._homodyne_inputs(
            wires, phi, lo, samples, as_bargmann=False
        )
        if self.backend == 'gaussian':
            return settings.measure_gaussian(state, wires, coefficients, samples, shots=shots)
        state, records = settings.measure_bargmann(
            state, wires, coefficients, samples, shots=shots, conditional=remove_measured or bool(self.measurements)
        )
        if state is None:
            return None, records, None
        state, density = self._homodyne_output(state)
        if remove_measured:
            return state, records, density
        # Embed the retained conditional modes back at their concurrent positions.
        d = coefficients.shape[-1]
        keep = _basis_wires([w for w in range(self._nmode_tdm) if w not in wires], d)
        embedding = torch.eye(self._nmode_tdm * d, dtype=state.dtype, device=state.device)[:, keep]
        state = state._transform_modes(embedding)
        state._homodyne_retained = tuple(keep)
        return state, records, density

    def _measure_native_homodyne(
        self, shots: int = 1, wires: int | list[int] | None = None, phi: Any = None, lo: Any = None, samples: Any = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Save the conditioned output outside the module tree, with its full spatial layout."""
        state, records, density = self._homodyne_step(shots, wires, phi, lo, samples)
        if state is not None and self._submode_circuit is not None:
            state = replace(
                self._get_output_state(),
                data=state,
                factorized=False,
                blocks=(),
                den_mat=state.den_mat if isinstance(state, BargmannState) else self.den_mat,
            )
        self.__dict__['state_measured'] = state
        return records.reshape(shots, -1, records.shape[-1]).transpose(0, 1).squeeze(), density

    def measure_homodyne(
        self, shots: int = 10, wires: int | list[int] | None = None, *, lo: Any = None, phi: Any = None
    ) -> torch.Tensor | None:
        """Get the homodyne measurement results.

        Measurements added by ``homodyne`` condition the state and store it in ``state_measured``.
        Otherwise, sample the terminal quadrature distribution.

        Note:
            ``batch`` * ``shots`` can not be too large for Fock backend.

        Args:
            shots: The number of times to sample from the quantum state. Default: 10
            wires: The wires to measure for the ideal homodyne. It can be an integer or a list of integers specifying
                the indices of the wires. Default: ``None`` (which means all wires are measured)
            lo: Local-oscillator coefficients in the common orthogonal basis, normalized per spatial mode.
                Default: ``None`` (the first orthogonal basis mode)
            phi: The terminal quadrature angle. Default: ``None`` (joint x/p Wigner samples for Gaussian/Bosonic
                states, x samples for Fock and Bargmann states). Registered measurements use their own angles.

        Returns:
            Records in batch, shot, wire order with singleton axes squeezed. On the Bargmann backend,
            non-Gaussian marginals use rejection sampling of the continuous density. Registered
            measurements reset the measured spatial ports to vacuum in the saved conditional state.
            Its leading axis flattens shots then batch. Use ``post_select_homodyne`` for fixed records.
        """
        if self.backend == 'bargmann' or (self.backend == 'gaussian' and self.measurements and self._uses_submodes):
            return self._measure_native_homodyne(shots, wires, phi, lo)[0]
        if (submode_circuit := self._spatial_submode_readout()) is not None:
            from .submode import _lo_view

            if self.measurements:
                raise NotImplementedError(
                    'Use terminal measure_homodyne() without conditional operations for submodes.'
                )
            selected = self.wires if wires is None else self._convert_indices(wires)
            if self.basis and self.backend == 'fock':
                raise NotImplementedError('Homodyne readout requires Fock state tensors (basis=False).')
            view = _lo_view(submode_circuit.result(), self.cutoff, selected, lo)
            if self.hardware_model is not None and self.hardware_model._has_terminal_homodyne:
                self._validate_hardware_model(self.hardware_model)
                return view._measure_homodyne_hardware(shots, view.wires, phi, self.hardware_model, selected)
            return view.measure_homodyne(shots, phi=phi)
        if lo is not None:
            raise ValueError('Configure orthogonal basis modes before specifying local-oscillator coefficients.')
        if self.state is None:
            return
        assert isinstance(self.state, (list, torch.Tensor)), 'NOT valid when "is_prob" is True'
        calibrated = self.hardware_model is not None and self.hardware_model._has_terminal_homodyne
        if not self.measurements and (calibrated or self._with_delay):
            selected = self.wires if wires is None else self._convert_indices(wires)
            if phi is None:
                selected = sorted(selected)
            self._prepare_unroll_dict()
            mapped = self._concurrent_wires(selected)
            if calibrated:
                self._validate_hardware_model(self.hardware_model)
                return self._measure_homodyne_hardware(shots, mapped, phi, self.hardware_model, selected)
            view = copy(self)
            view.nmode, view._with_delay = self._nmode_tdm, False
            return view.measure_homodyne(shots, mapped, phi=phi)
        if phi is not None and not self.measurements:
            selected = self.wires if wires is None else self._convert_indices(wires)
            reference = self.state if self.backend == 'fock' else self.state[0]
            angles = quadrature_angles(phi, len(selected), reference, flatten=True)
            if self.backend == 'fock':
                view = copy(self)
                view.state = self.tensor_rep(self.state)
                for wire, angle in zip(selected, angles, strict=True):
                    view.state = PhaseShift(-angle, self.nmode, wire, cutoff=self.cutoff, den_mat=self.den_mat)(
                        view.state
                    )
                return view.measure_homodyne(shots, selected)
            cov, mean = self.state[:2]
            projection = cov.new_zeros(len(selected), 2 * self.nmode)
            idx = torch.arange(len(selected), device=cov.device)
            projection[idx, selected] = angles.cos()
            projection[idx, [w + self.nmode for w in selected]] = angles.sin()
            covariance = projection @ cov @ projection.mT
            location = (projection.to(mean.dtype) @ mean).squeeze(-1)
            if self.backend == 'gaussian':
                return MultivariateNormal(location, covariance).sample([shots]).movedim(0, 1).squeeze()
            # The existing rejection sampler also accepts a reduced real quadrature space.
            covariance, location, weight = align_shape(covariance, location.unsqueeze(-1), self.state[2])
            return sample_reject_bosonic(covariance, location, weight, covariance.new_zeros(1), shots).squeeze()
        if len(self.measurements) > 0:
            self._prepare_unroll_dict()
            measurements = self._unroll_measurements()
            model = self.hardware_model
            if model is not None:
                self._validate_hardware_model(model)
                bindings = model._bind(self.measurements)
                run = model._new_run(self.backend, self.wires)
            samples = []
            if self.backend == 'fock':
                assert not self.basis
                assert not self.mps, 'Currently NOT supported.'
                state = self.tensor_rep(self.state)
                shape = state.shape
                batch = shape[0]
                self.state_measured = torch.stack([state] * shots).reshape(-1, *shape[1:])
            else:
                batch = self.state[0].shape[0]
                self.state_measured = []
                state = align_shape(*self.state) if self.backend == 'bosonic' else self.state
                for s in state:  # [cov, mean, weight]
                    shape = s.shape
                    self.state_measured.append(torch.stack([s] * shots).reshape(-1, *shape[1:]))
            for op_m, source in zip(measurements, self.measurements, strict=True):
                if model is None:
                    self.state_measured = op_m(self.state_measured)
                else:
                    self.state_measured = model._apply_operation(
                        self.state_measured, op_m, run, bindings.get(source, ()), source
                    )
                nwire = len(op_m.wires)
                samples.append(op_m.samples[:, :nwire].reshape(shots, batch, nwire).permute(1, 0, 2))
            return torch.cat(samples, dim=-1).squeeze()  # (batch, shots, nwire)
        else:
            if wires is None:
                wires = self.wires
            wires = torch.tensor(sorted(self._convert_indices(wires)))
            if self.backend == 'fock':
                assert not self.basis
                assert len(wires) == 1
                # (batch, shots, 1)
                samples = sample_homodyne_fock(self.state, wires[0], self.nmode, self.cutoff, shots, self.den_mat)
            else:
                cov, mean = self.state[:2]
                if not is_positive_definite(cov):
                    size = cov.size()
                    if cov.dtype == torch.double:
                        epsilon = 1e-16
                    elif cov.dtype == torch.float:
                        epsilon = 1e-8
                    else:
                        raise ValueError('Unsupported dtype.')
                    cov += epsilon * cov.new_ones(size[:-1].numel()).reshape(size[:-1]).diag_embed()
                idx = torch.cat([wires, wires + self.nmode])
                cov_sub = cov[..., idx[:, None], idx]
                mean_sub = mean[..., idx, :]
                if len(self.state) == 2:
                    # (shots, batch, 2 * nwire)
                    samples = MultivariateNormal(mean_sub.squeeze(-1), cov_sub).sample([shots])
                    samples = samples.permute(1, 0, 2)
                elif len(self.state) == 3:
                    cov_sub, mean_sub, weight = align_shape(cov_sub, mean_sub, self.state[2])
                    samples = sample_reject_bosonic(cov_sub, mean_sub, weight, cov_sub.new_zeros(1), shots)
            return samples.squeeze()

    def _measure_homodyne_hardware(
        self,
        shots: int,
        wires: list[int],
        phi: float | list[float] | torch.Tensor | None,
        model: HardwareModel,
        spatial_wires: list[int],
    ) -> torch.Tensor:
        """Apply detector rules to a saved state without constructing shot-wise conditional states."""
        reference = self.state.real if self.backend == 'fock' else self.state[0]
        angles = quadrature_angles(phi, len(wires), reference, flatten=True)
        sources = [
            Homodyne(angle, max(spatial_wires) + 1, wire) for wire, angle in zip(spatial_wires, angles, strict=True)
        ]
        bindings = model._bind(sources)
        view = copy(self)
        view._modules = self._modules.copy()
        view.hardware_model = None
        view._with_delay = False
        view.nmode = reference.shape[-1] // 2 if self.backend != 'fock' else self.nmode
        view.state = self.tensor_rep(self.state) if self.backend == 'fock' else list(self.state)
        run = model._new_run(self.backend, range(view.nmode))
        readouts = []
        resolved_angles = []
        for source, wire in zip(sources, wires, strict=True):
            op = copy(source)
            op.wires, op.nmode = [wire], view.nmode
            rules = bindings.get(source, ())
            if any(b.where == 'after' for b, _ in rules):
                raise ValueError('Terminal homodyne has no conditional state for after plugins.')
            view.state = model._apply_state_plugins(view.state, op, run, rules, 'before', source)
            angle = model._parameter_overrides(op, run, rules, source).get('phi', op.phi)
            if phi is None:
                rotation = PhaseShift(-angle, view.nmode, wire, cutoff=self.cutoff, den_mat=self.den_mat)
                view.state = rotation(view.state)
            else:
                resolved_angles.append(angle.reshape(()))
            readouts.append(next((b.plugin for b, _ in rules if b.where == 'readout'), None))
        samples = view.measure_homodyne(shots, wires, phi=None if phi is None else torch.stack(resolved_angles))
        shape = samples.shape
        nquad = 2 if phi is None and self.backend != 'fock' else 1
        records = samples.reshape(-1, shots, nquad * len(wires))
        columns = [
            records[..., i] if readouts[i % len(wires)] is None else readouts[i % len(wires)](records[..., i], run)
            for i in range(records.shape[-1])
        ]
        return torch.stack(columns, -1).reshape(shape)

    @property
    def max_depth(self) -> int:
        """Get the max number of gates on the wires."""
        return max(self.depth)

    def draw(self, filename: str | None = None, unroll: bool = False) -> Drawing:
        """Visualize the photonic quantum circuit.

        Args:
            filename: The path for saving the figure.
            unroll: Whether to draw the unrolled circuit.
        """
        if unroll:
            self._prepare_unroll_dict()
            nmode = self._nmode_tdm
            operators = self._unroll_operators()
            measurements = self._unroll_measurements()
        else:
            nmode = self.nmode
            operators = self.operators
            measurements = self.measurements
        self.draw_circuit = DrawCircuit(self.name, nmode, operators, measurements)
        self.draw_circuit.draw()
        if filename is not None:
            self.draw_circuit.save(filename)
        else:
            if self.nmode > 50:
                print('Too many modes in the circuit, please set filename to save the figure.')
        return self.draw_circuit.draw_

    def thermal(
        self, wires: int | list[int], nbar: Any = None, *, purity: Any = None, requires_grad: bool = False
    ) -> None:
        """Prepare thermal inputs. See :class:`~deepquantum.photonic.source.ThermalSource`."""
        if self.backend == 'bargmann' and not self.den_mat:
            raise NotImplementedError('Thermal Bargmann inputs require den_mat=True')
        if self.mps or self.backend == 'fock' and (self.basis or not self.den_mat):
            raise NotImplementedError(
                'Thermal inputs require a circuit without MPS. Use basis=False, den_mat=True for Fock density matrices.'
            )
        source = ThermalSource(nbar, purity=purity, requires_grad=requires_grad)
        for wire in self._convert_indices(wires):
            self.sources[str(wire)] = source
        self._invalidate_state()

    def single_photon(
        self,
        wires: int | list[int],
        coefficients: Any = None,
        *,
        density_matrix: Any = None,
        factor: Any = None,
        requires_grad: bool = False,
    ) -> None:
        """Prepare single-photon inputs. See :class:`~deepquantum.photonic.source.SinglePhotonSource`."""
        if self.backend not in ('fock', 'bargmann') or self.mps:
            raise NotImplementedError('Single photons require the Fock or Bargmann backend without MPS.')
        source = SinglePhotonSource(
            density_matrix, coefficients=coefficients, factor=factor, requires_grad=requires_grad
        )
        if self.backend == 'bargmann':
            if not source.is_pure and not self.den_mat:
                raise NotImplementedError('Mixed single-photon inputs require den_mat=True')
            for wire in self._convert_indices(wires):
                self.sources[str(wire)] = source
            self._invalidate_state()
            return
        if not source.is_pure and (self.basis or not self.den_mat):
            raise NotImplementedError('Mixed single photons require Fock density matrices (basis=False, den_mat=True).')
        if self.cutoff < 2:
            raise ValueError('A single-photon input requires cutoff >= 2.')
        for wire in self._convert_indices(wires):
            if not self.basis and not self.den_mat:
                initial = self.init_state.state.reshape([-1] + [self.cutoff] * self.nmode)
                if torch.count_nonzero(initial.narrow(wire + 1, 1, self.cutoff - 1)):
                    raise ValueError('Pure input preparation requires vacuum on the selected input wire.')
            self.sources[str(wire)] = source
        self._invalidate_state()

    def _prepare_sources(
        self,
        init_state: list[torch.Tensor] | GaussianState | BargmannState | None = None,
        *,
        defer_photons: bool = False,
    ) -> FockState | GaussianState | BosonicState | BargmannState | list[torch.Tensor]:
        """Build the declared input state before optical evolution."""
        init_state = self.init_state if init_state is None else init_state
        if isinstance(init_state, (BargmannState, list)):
            state = init_state
            run = _HardwareRun(self.backend, None, tuple(self.wires), self.nmode, False)
            local_states = {}
            for wire, preparation in self.sources.items():
                if isinstance(preparation, (_CatSource, _GridSource)):
                    preparation = preparation(state)
                if isinstance(preparation, BargmannState):
                    local_states[int(wire)] = preparation
                    continue
                if defer_photons and isinstance(preparation, SinglePhotonSource):
                    continue
                state = preparation(state, replace(run, wires=(int(wire),)))
            if local_states:
                # Check vacuum only once, before expanding coherent superpositions and grid states.
                wires = sorted(local_states)
                state, product, *others = BargmannState._common_dtype([state, *(local_states[w] for w in wires)])
                for other in others:
                    product = product.tensor_product(other)
                state = state._replace_modes(wires, product)
            return state
        source = copy(init_state)
        source._buffers = init_state._buffers.copy()
        if self.backend == 'bosonic':
            for wire in sorted(self.sources, key=int):
                local = self.sources[wire]
                if isinstance(local, BosonicState):
                    source = source._replace_mode(int(wire), local)
        state = source.state if self.backend == 'fock' else [source.cov, source.mean]
        if self.backend == 'bosonic':
            state.append(source.weight)
        run = _HardwareRun(self.backend, None, tuple(self.wires), self.nmode, self.basis)
        for wire, preparation in self.sources.items():
            wire = int(wire)
            if isinstance(preparation, BosonicState):
                continue
            if isinstance(preparation, ThermalSource):
                state = preparation(state, replace(run, wires=(wire,)))
            elif self.basis:
                state = state.clone()
                state[..., wire] = 1
            elif not self.den_mat:
                state = state.reshape([-1] + [self.cutoff] * self.nmode)
                vacuum = state.select(wire + 1, 0)
                photon = state.new_zeros(self.cutoff)
                photon[1] = 1
                state = torch.tensordot(vacuum, photon, dims=0).movedim(-1, wire + 1)
            # Single-photon sources prepare their density operators in the orthogonal mode basis.
        if self.backend == 'fock':
            source.state = state
        else:
            source.cov, source.mean = state[:2]
            if self.backend == 'gaussian':
                source.is_pure = False
        return source

    def cat(self, wires: int, r: Any = None, theta: Any = None, p: int = 1) -> None:
        r"""Prepare a normalized superposition of two coherent states on one input.

        The Bargmann backend uses two ket terms or their four density components.
        The Bosonic backend uses four phase-space Gaussians including the coherences.
        Use double precision for a weak odd cat. Bargmann rejects a superposition when
        cancellation in its squared norm would cost more than half the precision.

        Args:
            wires: Input spatial wire
            r: Coherent displacement magnitude. Default: a random value in [0, 1)
            theta: Displacement angle in radians. Default: a random angle
            p: Relative phase in units of :math:`\pi`. Use 0 for even or 1 for odd. Default: 1
        """
        if self.backend == 'bargmann':
            state = _CatSource(r, theta, p)
        elif self.backend == 'bosonic':
            state = CatState(r=r, theta=theta, p=p, cutoff=self.cutoff)
        else:
            raise NotImplementedError('Cat states require the Bosonic or Bargmann backend.')
        self._set_local_state(wires, state)

    def _set_local_state(self, wire: int, state: BosonicState | BargmannState | _CatSource | _GridSource) -> None:
        """Register an independent one-mode input, replacing only the source on its wire."""
        (wire,) = self._convert_indices(wire)
        device = self.init_state.mat_a.device if self.backend == 'bargmann' else self.init_state.cov.device
        self.sources[str(wire)] = state.to(device)
        self._invalidate_state()

    def _grid_state(
        self, angles: tuple | None, epsilon: Any, amp_cutoff: float | None, env_cutoff: float | None
    ) -> BosonicState | BargmannState | _GridSource:
        """Validate a grid input before registering a fixed state or its trainable controls."""
        if self.backend == 'bosonic':
            if env_cutoff is not None:
                raise ValueError('Use amp_cutoff for Bosonic grid states, not env_cutoff')
            constructor = QunaughtStateBosonic if angles is None else GKPStateBosonic
            options = {} if amp_cutoff is None else {'amp_cutoff': amp_cutoff}
        elif self.backend == 'bargmann':
            if amp_cutoff is not None:
                raise ValueError('Use env_cutoff for Bargmann grid states, not amp_cutoff')
            controls = (epsilon, *(angles or ()))
            if any(isinstance(x, nn.Parameter) or (isinstance(x, torch.Tensor) and x.requires_grad) for x in controls):
                source = _GridSource(angles, epsilon, env_cutoff)
                # Validate both Bell inputs before either replaces a source. Only keep the controls.
                with torch.no_grad():
                    source(self.init_state)
                return source
            constructor = QunaughtStateBargmann if angles is None else GKPStateBargmann
            options = {} if env_cutoff is None else {'env_cutoff': env_cutoff}
        else:
            raise NotImplementedError('Grid states require the Bosonic or Bargmann backend.')
        return constructor(*(angles or ()), epsilon=epsilon, cutoff=self.cutoff, **options)

    def gkp(
        self,
        wires: int,
        theta: Any = None,
        phi: Any = None,
        *,
        label: str | None = None,
        epsilon: Any = 0.05,
        amp_cutoff: float | None = None,
        env_cutoff: float | None = None,
    ) -> None:
        r"""Prepare a finite-energy GKP input on one wire before gate evolution.

        On Bargmann circuits, differentiable angles and damping rebuild the ket on every forward
        pass. Gradients hold the selected peaks fixed. Random angles are drawn once at registration.

        Args:
            wires: Input wire. A pure Bargmann input requires vacuum on this wire.
            theta: Bloch polar angle in radians. Sampled randomly if both ``theta`` and ``label`` are omitted.
            phi: Bloch azimuth in radians. Sampled randomly if both ``phi`` and ``label`` are omitted.
            label: Logical state ``'0'``, ``'1'``, ``'+'``, ``'-'``, ``'+i'`` or ``'-i'``. Mutually exclusive with
                either angle. With the :math:`e^{-i\phi}` convention, ``'+i'`` uses :math:`\phi=-\pi/2`.
            epsilon: Positive finite-energy damping parameter. Default: 0.05.
            amp_cutoff: Bosonic Gaussian weight threshold. Default: 1e-9 for single-precision ``epsilon``
                and 1e-12 for double precision. If either angle requires gradients or carries a forward-mode
                tangent, the threshold applies to the damping envelope so zero-weight terms can contribute
                derivatives. This can increase the component count and change the result for loose cutoffs.
            env_cutoff: Bargmann relative peak envelope threshold. Default: 1e-4.

        The circuit cutoff controls Fock readout. Other input wires retain their joint marginal.
        """
        if label is not None:
            if theta is not None or phi is not None:
                raise ValueError('GKP label cannot be combined with theta or phi')
            if not isinstance(label, str) or label not in _GKP_ANGLES:
                raise ValueError(f'GKP label must be one of {tuple(_GKP_ANGLES)}')
            theta, phi = _GKP_ANGLES[label]
        self._set_local_state(wires, self._grid_state((theta, phi), epsilon, amp_cutoff, env_cutoff))

    def qunaught(
        self, wires: int, epsilon: Any = 0.05, *, amp_cutoff: float | None = None, env_cutoff: float | None = None
    ) -> None:
        """Prepare a finite-energy qunaught input on one wire before gate evolution.

        On Bargmann circuits, differentiable damping rebuilds the ket on every forward pass.
        Gradients hold the selected peaks fixed.

        Args:
            wires: Input wire. A pure Bargmann input requires vacuum on this wire.
            epsilon: Positive finite-energy damping parameter. Default: 0.05.
            amp_cutoff: Bosonic Gaussian weight threshold. Default: 1e-9 in single precision and 1e-12 in double.
            env_cutoff: Bargmann relative peak envelope threshold. Default: 1e-4.

        The circuit cutoff controls Fock readout. Other input wires retain their joint marginal.
        """
        self._set_local_state(wires, self._grid_state(None, epsilon, amp_cutoff, env_cutoff))

    def gkp_bell(
        self,
        wires: list[int],
        *,
        method: str = 'qunaught_bs',
        epsilon: Any = 0.05,
        amp_cutoff: float | None = None,
        env_cutoff: float | None = None,
    ) -> None:
        """Register two independent grid inputs and append their entangling gate.

        Args:
            wires: Two distinct input wires in preparation order.
            method: ``'qunaught_bs'`` mixes two qunaughts on a balanced beam splitter.
                ``'controlled'`` applies a unit SUM from logical plus to logical zero.
            epsilon: Positive damping for both sources or a pair in wire order.
            amp_cutoff: Bosonic Gaussian weight threshold, as in :meth:`gkp`.
            env_cutoff: Bargmann relative peak envelope threshold, as in :meth:`qunaught`.

        The sources replace inputs before all gates. The beam splitter or SUM runs at the
        current circuit position, even when ``state=`` overrides the inputs for one forward pass.
        Register the pair on the target circuit or on the left of ``+``, since circuit addition
        inherits only the left circuit's sources.
        """
        wires = self._convert_indices(wires)
        if len(wires) != 2 or any(isinstance(wire, bool) for wire in wires):
            raise ValueError('GKP Bell preparation requires two integer wires')
        if method == 'qunaught_bs':
            angles = (None, None)
        elif method == 'controlled':
            angles = (_GKP_ANGLES['+'], _GKP_ANGLES['0'])
        else:
            raise ValueError("Expected method 'qunaught_bs' or 'controlled'")
        damping = epsilon if isinstance(epsilon, (tuple, list)) else (epsilon, epsilon)
        if len(damping) != 2 or any(e is None for e in damping):
            raise ValueError('epsilon must be a scalar or a pair in wire order')
        # Construct both inputs before replacing either source on the circuit.
        pair = [self._grid_state(a, e, amp_cutoff, env_cutoff) for a, e in zip(angles, damping, strict=True)]
        for wire, source in zip(wires, pair, strict=True):
            self._set_local_state(wire, source)
        if self.backend == 'bargmann':
            ref = pair[0]._precision if isinstance(pair[0], _GridSource) else pair[0].mat_a.real
            dtype = ref.dtype
        else:
            ref = self.init_state.cov
            dtype = torch.promote_types(ref.dtype, torch.promote_types(pair[0].cov.dtype, pair[1].cov.dtype))
        if method == 'qunaught_bs':
            self.bs(wires, inputs=ref.new_tensor([math.pi / 4, 0.0], dtype=dtype))
        else:
            self.cx(wires, inputs=ref.new_tensor(1.0, dtype=dtype))

    def add(self, op: Operation, encode: bool = False, wires: int | list[int] | None = None) -> None:
        """A method that adds an operation to the photonic quantum circuit.

        The operation can be a gate or another photonic quantum circuit. The method also updates the
        attributes of the photonic quantum circuit. If ``wires`` is specified, the parameters of gates
        are shared.

        Args:
            op: The operation to add. It is an instance of ``Operation`` class or its subclasses, such as
                ``Gate``, or ``QumodeCircuit``.
            encode: Whether the gate is to encode data. Default: ``False``
            wires: The wires to apply the gate on. It can be an integer or a list of integers specifying
                the indices of the wires. Default: ``None`` (which means the gate has its own wires)

        Raises:
            AssertionError: If the input arguments are invalid or incompatible with the quantum circuit.
        """
        if not isinstance(encode, bool):
            raise TypeError('encode must be a bool.')
        self._invalidate_state()
        assert isinstance(op, Operation)
        if self.backend == 'fock':
            operations = op.gates if isinstance(op, Delay) else [op]
            if any(isinstance(operation, DisplacementChannel) for operation in operations) and (
                self.basis or not self.den_mat or self.mps
            ):
                raise NotImplementedError('d_channel requires Fock state tensors with den_mat=True.')
            if any(isinstance(operation, OPA) for operation in operations) and (
                self.basis or not self.den_mat or self.mps
            ):
                raise NotImplementedError('OPA requires Fock state tensors with den_mat=True.')
        if wires is not None:
            assert isinstance(op, Gate)
            wires = self._convert_indices(wires)
            assert len(wires) == len(op.wires), 'Invalid input'
            op = copy(op)
            op.wires = wires
        if isinstance(op, QumodeCircuit):
            if op.hardware_model is not None:
                raise ValueError('Add ideal subcircuits before attaching their HardwareModel to the combined circuit.')
            assert self.nmode == op.nmode
            self.operators += op.operators
            self.encoders += op.encoders
            self.measurements = op.measurements
            self.wires_homodyne = op.wires_homodyne
            self.npara += op.npara
            self.ndata += op.ndata
            self.depth += op.depth
            self._lossy = self._lossy or op._lossy
            self._nloss += op._nloss
            self._with_delay = self._with_delay or op._with_delay
            self._nmode_tdm += op._nmode_tdm - self.nmode
            for key, value in op._ntau_dict.items():
                self._ntau_dict[key].extend(value)
        elif isinstance(op, (Gate, Channel, Delay)):
            self.operators.append(op)
            for i in op.wires:
                self.depth[i] += 1
            if encode:
                assert not op.requires_grad, 'Please set requires_grad of the operation to be False'
                self.encoders.append(op)
                self.ndata += op.npara
            else:
                self.npara += op.npara
            if isinstance(op, Delay):
                self._with_delay = True
                self._nmode_tdm += op.ntau
                self._ntau_dict[op.wires[0]].append(op.ntau)
        elif isinstance(op, Homodyne):
            self.measurements.append(op)
            self.wires_homodyne.append(op.wires[0])

    def ps(self, wires: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a phase shifter."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        ps = PhaseShift(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(ps, encode=encode)

    def bs(self, wires: list[int], inputs: Any = None, encode: bool = False) -> None:
        """Add a beam splitter."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        bs = BeamSplitter(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(bs, encode=encode)

    def mzi(self, wires: list[int], inputs: Any = None, phi_first: bool = True, encode: bool = False) -> None:
        """Add a Mach-Zehnder interferometer."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        mzi = MZI(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            phi_first=phi_first,
            requires_grad=requires_grad,
        )
        self.add(mzi, encode=encode)

    def bs_theta(self, wires: list[int], inputs: Any = None, encode: bool = False) -> None:
        r"""Add a beam splitter with fixed :math:`\phi` at :math:`\pi/2`."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        bs = BeamSplitterTheta(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(bs, encode=encode)

    def bs_phi(self, wires: list[int], inputs: Any = None, encode: bool = False) -> None:
        r"""Add a beam splitter with fixed :math:`\theta` at :math:`\pi/4`."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        bs = BeamSplitterPhi(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(bs, encode=encode)

    def bs_rx(self, wires: list[int], inputs: Any = None, encode: bool = False) -> None:
        """Add an Rx-type beam splitter."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        bs = BeamSplitterSingle(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            convention='rx',
            requires_grad=requires_grad,
        )
        self.add(bs, encode=encode)

    def bs_ry(self, wires: list[int], inputs: Any = None, encode: bool = False) -> None:
        """Add an Ry-type beam splitter."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        bs = BeamSplitterSingle(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            convention='ry',
            requires_grad=requires_grad,
        )
        self.add(bs, encode=encode)

    def bs_h(self, wires: list[int], inputs: Any = None, encode: bool = False) -> None:
        """Add an H-type beam splitter."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        bs = BeamSplitterSingle(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            convention='h',
            requires_grad=requires_grad,
        )
        self.add(bs, encode=encode)

    def dc(self, wires: list[int]) -> None:
        """Add a directional coupler."""
        theta = torch.pi / 2
        bs = BeamSplitterSingle(
            inputs=theta,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            convention='rx',
            requires_grad=False,
        )
        self.add(bs)

    def h(self, wires: list[int]) -> None:
        """Add a photonic Hadamard gate."""
        theta = torch.pi / 2
        bs = BeamSplitterSingle(
            inputs=theta,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            convention='h',
            requires_grad=False,
        )
        self.add(bs)

    def any(
        self, unitary: Any, wires: int | list[int] | None = None, minmax: list[int] | None = None, name: str = 'uany'
    ) -> None:
        """Add an arbitrary unitary gate."""
        uany = UAnyGate(
            unitary=unitary,
            nmode=self.nmode,
            wires=wires,
            minmax=minmax,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            name=name,
        )
        self.add(uany)

    def clements(self, unitary: Any, wires: int | list[int] | None = None, minmax: list[int] | None = None) -> None:
        """Implement a unitary with the ``'cssr'`` Clements decomposition.

        The MZIs precede the single-mode phases. Angles follow the precision and device of the
        initial state or, for an integer Fock basis state, the existing optical gates when available.

        Args:
            unitary: Square matrix in the selected wire order.
            wires: Consecutive wires in ascending order. Default: ``None`` (use ``minmax``)
            minmax: Inclusive wire range when ``wires`` is omitted. Default: ``None`` (all wires)
        """
        if wires is None:
            if minmax is None:
                minmax = [0, self.nmode - 1]
            self._check_minmax(minmax)
            wires = list(range(minmax[0], minmax[1] + 1))
        else:
            wires = self._convert_indices(wires)
        # clements decomposition
        ud = UnitaryDecomposer(unitary, 'cssr')
        mzi_info = ud.decomp()
        dic_mzi = mzi_info[1]
        phase_angle = mzi_info[0]['phase_angle']
        assert len(phase_angle) == len(wires), 'Please check wires'

        # Match the initial state first, then the optical gates for an integral Fock basis state.
        # Hardware model parameters may use a different precision and device.
        reference = next(
            (
                t
                for module in (self.init_state, self.operators)
                for t in itertools.chain(module.parameters(), module.buffers())
                if t.is_floating_point() or t.is_complex()
            ),
            None,
        )

        def to_gate_input(angle: Any) -> Any:
            if reference is None:
                return angle
            return torch.as_tensor(angle, dtype=reference.real.dtype, device=reference.device)

        wires1 = wires[1::2]
        wires2 = wires[2::2]
        shift = wires[0]  # clements decomposition starts from 0
        for i in range(len(wires)):
            if i % 2 == 0:
                idx = i // 2
                for j in range(len(wires1)):
                    phi, theta = dic_mzi[(wires1[j] - 1 - shift, wires1[j] - shift)][idx]
                    self.mzi(wires=[wires1[j] - 1, wires1[j]], inputs=[to_gate_input(theta), to_gate_input(phi)])
            else:
                idx = (i - 1) // 2
                for j in range(len(wires2)):
                    phi, theta = dic_mzi[(wires2[j] - 1 - shift, wires2[j] - shift)][idx]
                    self.mzi(wires=[wires2[j] - 1, wires2[j]], inputs=[to_gate_input(theta), to_gate_input(phi)])
        for wire in wires:
            self.ps(wires=wire, inputs=to_gate_input(phase_angle[wire - shift]))

    def s(self, wires: int, r: Any = None, theta: Any = None, encode: bool = False) -> None:
        """Add a squeezing gate."""
        requires_grad = not encode
        if r is None and theta is None:
            inputs = None
        else:
            requires_grad = False
            if r is None:
                inputs = [torch.rand(1)[0], theta]
            elif theta is None:
                inputs = [r, 0]
            else:
                inputs = [r, theta]
        s = Squeezing(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(s, encode=encode)

    def opa(
        self,
        wires: int,
        r: Any = None,
        theta: Any = None,
        loss: Any = None,
        convention: str = 'theta',
        encode: bool = False,
    ) -> None:
        """Add a single-mode OPA channel with distributed loss."""
        requires_grad = not encode
        if r is None and theta is None and loss is None:
            inputs = None
        else:
            requires_grad = False
            inputs = [torch.rand(1)[0] if r is None else r, 0 if theta is None else theta, loss]
            if loss is None:
                inputs[2] = 1 if convention == 't' else 0
        opa = OPA(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            convention=convention,
            requires_grad=requires_grad,
        )
        self.add(opa, encode=encode)

    def opa_db(
        self,
        wires: int,
        gain_db: Any = None,
        theta: Any = None,
        loss_db: Any = None,
        encode: bool = False,
    ) -> None:
        """Add an OPA using amplified-axis net gain and pump-off loss in dB, with gain_db >= -loss_db."""
        self.opa(wires, r=gain_db, theta=theta, loss=loss_db, convention='gain_db', encode=encode)

    def s2(self, wires: list[int], r: Any = None, theta: Any = None, encode: bool = False) -> None:
        """Add a two-mode squeezing gate."""
        requires_grad = not encode
        if r is None and theta is None:
            inputs = None
        else:
            requires_grad = False
            if r is None:
                inputs = [torch.rand(1)[0], theta]
            elif theta is None:
                inputs = [r, 0]
            else:
                inputs = [r, theta]
        s2 = Squeezing2(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(s2, encode=encode)

    def d(self, wires: int, r: Any = None, theta: Any = None, encode: bool = False) -> None:
        """Add a displacement gate."""
        requires_grad = not encode
        if r is None and theta is None:
            inputs = None
        else:
            requires_grad = False
            if r is None:
                inputs = [torch.rand(1)[0], theta]
            elif theta is None:
                inputs = [r, 0]
            else:
                inputs = [r, theta]
        d = Displacement(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(d, encode=encode)

    def d_channel(
        self,
        wires: int,
        amplitude: Any = None,
        phase: Any = None,
        t: Any = None,
        convention: str = 't',
        encode: bool = False,
    ) -> None:
        """Add a displacement channel."""
        requires_grad = not encode
        if amplitude is None and phase is None and t is None:
            inputs = None
        else:
            requires_grad = False
            inputs = [torch.rand(1)[0] if amplitude is None else amplitude, 0 if phase is None else phase, t]
            if t is None:
                inputs[2] = 1 if convention == 't' else 0
        channel = DisplacementChannel(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            convention=convention,
            requires_grad=requires_grad,
        )
        self.add(channel, encode=encode)

    def x(self, wires: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a position displacement gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        dx = DisplacementPosition(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(dx, encode=encode)

    def z(self, wires: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a momentum displacement gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        dp = DisplacementMomentum(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(dp, encode=encode)

    def r(self, wires: int, inputs: Any = None, encode: bool = False, inv_mode: bool = False) -> None:
        """Add a rotation gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        r = PhaseShift(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
            inv_mode=inv_mode,
        )
        self.add(r, encode=encode)

    def f(self, wires: int) -> None:
        """Add a Fourier gate."""
        theta = torch.pi / 2
        f = PhaseShift(
            inputs=theta, nmode=self.nmode, wires=wires, cutoff=self.cutoff, den_mat=self.den_mat, requires_grad=False
        )
        self.add(f)

    def qp(self, wires: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a quadratic phase gate.

        With submodes the gate addresses the first basis mode on each port by default.
        Set a common mode profile with ``model.on(gate).submodes(coefficients)``.
        """
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        qp = QuadraticPhase(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(qp, encode=encode)

    def cx(self, wires: list[int], inputs: Any = None, encode: bool = False) -> None:
        """Add a controlled-X gate.

        With submodes the gate addresses the first basis mode on each port by default.
        Set a common mode profile with ``model.on(gate).submodes(coefficients)``.
        """
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        cx = ControlledX(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(cx, encode=encode)

    def cz(self, wires: list[int], inputs: Any = None, encode: bool = False) -> None:
        """Add a controlled-Z gate.

        With submodes the gate addresses the first basis mode on each port by default.
        Set a common mode profile with ``model.on(gate).submodes(coefficients)``.
        """
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        cz = ControlledZ(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(cz, encode=encode)

    def cp(self, wires: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a cubic phase gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        cp = CubicPhase(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(cp, encode=encode)

    def k(self, wires: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a Kerr gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        k = Kerr(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(k, encode=encode)

    def ck(self, wires: list[int], inputs: Any = None, encode: bool = False) -> None:
        """Add a cross-Kerr gate."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        ck = CrossKerr(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=requires_grad,
        )
        self.add(ck, encode=encode)

    def delay(
        self,
        wires: int,
        ntau: int = 1,
        inputs: Any = None,
        convention: str = 'bs',
        encode: bool = False,
        loop_gates: list | None = None,
    ) -> None:
        """Add a delay loop with a round-trip delay of ``ntau`` time bins."""
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        if convention == 'bs':
            delay = DelayBS(
                inputs=inputs,
                ntau=ntau,
                nmode=self.nmode,
                wires=wires,
                cutoff=self.cutoff,
                den_mat=self.den_mat,
                requires_grad=requires_grad,
                loop_gates=loop_gates,
            )
        elif convention == 'mzi':
            delay = DelayMZI(
                inputs=inputs,
                ntau=ntau,
                nmode=self.nmode,
                wires=wires,
                cutoff=self.cutoff,
                den_mat=self.den_mat,
                requires_grad=requires_grad,
                loop_gates=loop_gates,
            )
        self.add(delay, encode=encode)

    def homodyne(self, wires: int, phi: Any = None) -> None:
        """Add a homodyne measurement."""
        homodyne = Homodyne(
            phi=phi,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=False,
        )
        self.add(homodyne)

    def homodyne_x(self, wires: int) -> None:
        """Add a homodyne measurement for quadrature x."""
        phi = 0.0
        homodyne = Homodyne(
            phi=phi,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=False,
        )
        self.add(homodyne)

    def homodyne_p(self, wires: int) -> None:
        """Add a homodyne measurement for quadrature p."""
        phi = np.pi / 2
        homodyne = Homodyne(
            phi=phi,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            den_mat=self.den_mat,
            requires_grad=False,
        )
        self.add(homodyne)

    def loss(self, wires: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a photon loss channel.

        The `inputs` corresponds to `theta` of the loss channel.
        """
        if (self.backend == 'fock' and not self.basis) or self.backend == 'bargmann':
            assert self.den_mat, 'Photon loss on this state requires den_mat=True'
        self._lossy = True
        self._nloss += 1
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
        loss = PhotonLoss(inputs=inputs, nmode=self.nmode, wires=wires, cutoff=self.cutoff, requires_grad=requires_grad)
        self.add(loss, encode=encode)

    def loss_t(self, wires: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a photon loss channel.

        The `inputs` corresponds to the transmittance of the loss channel.
        """
        if (self.backend == 'fock' and not self.basis) or self.backend == 'bargmann':
            assert self.den_mat, 'Photon loss on this state requires den_mat=True'
        self._lossy = True
        self._nloss += 1
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
            if isinstance(inputs, torch.Tensor) and inputs.requires_grad and inputs.is_leaf:
                warnings.warn(
                    'loss_t() does not optimize leaf transmittance inputs directly; use loss() or encode=True.',
                    UserWarning,
                    stacklevel=2,
                )
        loss = PhotonLoss(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            convention='t',
            requires_grad=requires_grad,
        )
        self.add(loss, encode=encode)

    def loss_db(self, wires: int, inputs: Any = None, encode: bool = False) -> None:
        """Add a photon loss channel.

        The `inputs` corresponds to the probability of loss with the unit of dB and is positive.
        """
        if (self.backend == 'fock' and not self.basis) or self.backend == 'bargmann':
            assert self.den_mat, 'Photon loss on this state requires den_mat=True'
        self._lossy = True
        self._nloss += 1
        requires_grad = not encode
        if inputs is not None:
            requires_grad = False
            if isinstance(inputs, torch.Tensor) and inputs.requires_grad and inputs.is_leaf:
                warnings.warn(
                    'loss_db() does not optimize leaf dB inputs directly; use loss() or encode=True.',
                    UserWarning,
                    stacklevel=2,
                )
        loss = PhotonLoss(
            inputs=inputs,
            nmode=self.nmode,
            wires=wires,
            cutoff=self.cutoff,
            convention='db',
            requires_grad=requires_grad,
        )
        self.add(loss, encode=encode)

    def barrier(self, wires: int | list[int] | None = None) -> None:
        """Add a barrier."""
        br = Barrier(nmode=self.nmode, wires=wires, cutoff=self.cutoff)
        self.add(br)


class DistributedQumodeCircuit(QumodeCircuit):
    """Photonic quantum circuit for a distributed Fock state.

    Call ``photon_number_mean_var`` and ``photon_number_moments`` collectively on all
    ranks. These methods reduce the requested statistics without gathering the state.

    Args:
        nmode: The number of modes in the circuit.
        init_state: The initial state of the circuit. It can be a vacuum state with ``'vac'`` or ``'zeros'``.
            It can be a Fock basis state, e.g., ``[1,0,0]``, or a Fock state tensor,
            e.g., ``[(1/2**0.5, [1,0]), (1/2**0.5, [0,1])]``.
        cutoff: The Fock space truncation. Default: ``None``
        name: The name of the circuit. Default: ``None``
    """

    def __init__(self, nmode: int, init_state: Any, cutoff: int | None = None, name: str | None = None) -> None:
        super().__init__(
            nmode,
            init_state,
            cutoff,
            backend='fock',
            basis=False,
            den_mat=False,
            detector='pnrd',
            name=name,
            mps=False,
            chi=None,
        )

    @torch.no_grad()
    def set_init_state(self, init_state: Any = None) -> None:
        """Set the initial state. Each forward pass rebuilds the shard in its own gradient mode."""
        self._invalidate_state()
        if isinstance(init_state, DistributedFockState):
            assert self.nmode == init_state.nmode
            self.init_state = init_state
        else:
            self.init_state = DistributedFockState(init_state, self.nmode, self.cutoff)
        self.cutoff = self.init_state.cutoff

    def forward(
        self, data: torch.Tensor | None = None, state: DistributedFockState | None = None, *, with_grad: bool = False
    ) -> DistributedFockState:
        """Evolve the local Fock shard, reusing its storage by default.

        Use the same gradient setting, gate parameters and input list on every rank.
        With ``with_grad=True``, differentiating the same photon-number loss on all ranks gives
        global gradients for these shared inputs and local gradients for ``state.amps``.

        Args:
            data: The 1D input tensor for the ``encoders``. Default: ``None``
            state: The initial state for the photonic quantum circuit. Default: ``None``
            with_grad: Record this forward pass for backpropagation when PyTorch gradient
                recording is enabled. Saved intermediate states can grow with circuit depth.
                Default: ``False``
        """
        with torch.set_grad_enabled(with_grad and torch.is_grad_enabled()):
            if state is None:
                self.init_state.reset()
            else:
                self.init_state = state
            self.encode(data)
            if self.hardware_model is None:
                out = self.operators(self.init_state)
            else:
                self._validate_hardware_model(self.hardware_model)
                if self.init_state.world_size > 1 and self.hardware_model._generator is None:
                    raise ValueError(
                        'Distributed hardware simulation requires the same HardwareModel seed on every rank.'
                    )
                out = self.hardware_model(self.init_state, self.operators, self.backend, self.wires)
            if not torch.is_grad_enabled() and out.amps.requires_grad:
                # An empty circuit can pass a caller's leaf through no_grad unchanged.
                out = copy(out)
                out._buffers = out._buffers.copy()
                out.amps = out.amps.detach()
            self.state = out
            return out

    def measure(
        self, shots: int = 1024, with_prob: bool = False, wires: int | list[int] | None = None, block_size: int = 2**24
    ) -> dict | None:
        """Measure the final state.

        On multiple ranks, sampling and the returned probabilities are detached from
        autograd. The state remains available for differentiable photon-number readout.

        Args:
            shots: The number of times to sample from the quantum state. Default: 1024
            with_prob: A flag that indicates whether to return the probabilities along with the number of occurrences.
                Default: ``False``
            wires: The wires to measure. It can be an integer or a list of integers specifying
                the indices of the wires. Default: ``None`` (which means all wires are measured)
            block_size: The block size for sampling. Default: 2**24
        """
        if wires is None:
            wires = list(range(self.nmode))
        wires = sorted(self._convert_indices(wires))
        if self.state is None:
            return
        else:
            if self.state.world_size == 1:
                return measure_fock_tensor(self.state.amps.unsqueeze(0), shots, with_prob, wires, block_size)
            else:
                return measure_dist(self.state, shots, with_prob, wires, block_size)
