"""Draw photonic quantum circuit"""

from collections import defaultdict
from collections.abc import Sequence
from copy import copy
from os import PathLike
from typing import Any, TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from matplotlib import cm, patches
from matplotlib.axes import Axes
from torch import nn

from .._drawing import render, save
from .._drawing.layout import Layout, Symbol, parameter_mode, parameters

if TYPE_CHECKING:
    from .circuit import QumodeCircuit
    from .operation import Operation


def _show_phase(mode: str, angle: torch.Tensor) -> bool:
    return mode == 'all' or mode == 'brief' and (angle.requires_grad or angle.item() != 0)


def _optical_symbol(op: 'Operation', mode: str) -> Symbol:
    # Gate and channel modules themselves import the state plotting functions below.
    from . import gate as g
    from .channel import DisplacementChannel, OPA, PhotonLoss
    from .operation import Delay

    wires = tuple(op.wires)
    if isinstance(op, g.Barrier):
        return Symbol('Barrier', wires, kind='barrier')
    if isinstance(op, Delay):
        bs = isinstance(op, g.DelayBS)
        extras = tuple(_optical_symbol(child, mode) for child in op.gates[2 if bs else 1 :])
        return Symbol(
            'BS' if bs else 'MZI',
            wires,
            parameters(mode, θ=op.theta, φ=op.phi),
            'passive',
            'loop',
            ntau=op.ntau,
            inner=extras,
        )
    if isinstance(op, PhotonLoss):
        return Symbol('Loss', wires, parameters(mode, T=op.t), 'loss', 'loss')
    if isinstance(op, DisplacementChannel):
        return Symbol('Dch', wires, parameters(mode, amp=op.amplitude, φ=op.phase, T=op.t), 'loss')
    if isinstance(op, (g.Squeezing, g.Squeezing2, g.Displacement, OPA)):
        values = parameters(mode, r=op.r)
        if _show_phase(mode, op.theta):
            values += parameters(mode, θ=op.theta)
        if isinstance(op, OPA):
            return Symbol('OPA', wires, values + parameters(mode, dB=op.db), 'loss')
        label = 'D' if isinstance(op, g.Displacement) else 'S2' if isinstance(op, g.Squeezing2) else 'S'
        return Symbol(label, wires, values, numbered=True)
    if isinstance(op, g.PhaseShift):
        return Symbol('PS', wires, parameters(mode, θ=-op.theta if op.inv_mode else op.theta), 'passive')
    if isinstance(op, g.BeamSplitter):
        label, phase = 'BS', 0
        values = parameters(mode, θ=op.theta)
        if isinstance(op, g.MZI):
            label, phase = ('MZI-PT', -1) if op.phi_first else ('MZI-TP', 1)
            values += parameters(mode, φ=op.phi)
        elif isinstance(op, g.BeamSplitterSingle):
            label += '-' + op.convention.upper()
        elif isinstance(op, g.BeamSplitterTheta):
            label += 'θ'
            if mode == 'all':
                values += parameters(mode, φ=op.phi)
        elif isinstance(op, g.BeamSplitterPhi):
            label += 'φ'
            values = (values if mode == 'all' else ()) + parameters(mode, φ=op.phi)
        elif _show_phase(mode, op.phi):
            values += parameters(mode, φ=op.phi)
        return Symbol(label, wires, values, 'passive', 'coupler', numbered=True, phase=phase)
    if isinstance(op, g.UAnyGate):
        label = f'U{len(wires)}' if op.name in (None, 'uany', 'UAnyGate') else op.name
        return Symbol(label, wires, family='passive', numbered=True)
    if isinstance(op, (g.QuadraticPhase, g.ControlledX, g.ControlledZ)):
        label = 'QP' if isinstance(op, g.QuadraticPhase) else 'CX' if isinstance(op, g.ControlledX) else 'CZ'
        return Symbol(label, wires, parameters(mode, s=op.s), numbered=True)
    if isinstance(op, g.CubicPhase):
        return Symbol('CP', wires, parameters(mode, γ=op.gamma), 'nonlinear')
    if isinstance(op, (g.Kerr, g.CrossKerr)):
        label = 'K' if isinstance(op, g.Kerr) else 'CK'
        return Symbol(label, wires, parameters(mode, κ=op.kappa), 'nonlinear', numbered=True)
    return Symbol(op.name or type(op).__name__, wires, numbered=True)


class DrawCircuit:
    """Draw spatial modes or time bins using the common circuit layout.

    Args:
        circuit_name: The name of the circuit.
        circuit_nmode: The number of modes in the drawing.
        circuit_operators: The operators of the circuit.
        measurements: The registered readouts.
    """

    def __init__(
        self,
        circuit_name: str | None,
        circuit_nmode: int,
        circuit_operators: nn.Sequential,
        measurements: nn.ModuleList,
    ) -> None:
        self.name = (circuit_name or 'circuit') + '.svg'
        self.nmode = circuit_nmode
        self.ops = circuit_operators
        self.mea = measurements
        self.loops: tuple[tuple[int, ...], ...] = ()
        self._step_ends: dict[int, tuple[int, ...]] = {}

    @classmethod
    def _unrolled(cls, circuit: 'QumodeCircuit', nstep: int) -> 'DrawCircuit':
        """Use the execution wire map, without allocating a global state or running a forward pass."""
        if isinstance(nstep, bool) or not isinstance(nstep, int) or nstep < 1:
            raise ValueError('nstep must be a positive integer')
        mapping = circuit._prepare_unroll_dict()
        if not circuit._with_delay and nstep == 1:
            return cls(circuit.name, circuit.nmode, circuit.operators, circuit.measurements)
        outputs = circuit.tdm_output_wires(nstep).tolist()
        nmode = circuit._nmode_tdm + (nstep - 1) * circuit.nmode
        ops, measurements = nn.Sequential(), nn.ModuleList()
        drawing = cls(circuit.name, nmode, ops, measurements)
        for step, spatial in enumerate(outputs):
            ops.extend(circuit._unroll_operators(spatial, nmode, step))
            drawing._step_ends[len(ops)] = tuple(spatial)
            for meter in circuit.measurements:
                mapped = copy(meter)
                mapped.nmode = nmode
                mapped.wires = [spatial[w] for w in meter.wires]
                measurements.append(mapped)
        drawing.loops = tuple(tuple(loop) for group in mapping.values() for loop in group[:-1])
        return drawing

    @torch.no_grad()
    def draw(
        self,
        depth: list[int] | None = None,
        ops: nn.Sequential | None = None,
        measurements: nn.ModuleList | None = None,
        *,
        output: str = 'svg',
        show_params: bool | str = 'brief',
        fold: int | None = None,
        scale: float = 1.0,
        ax: Axes | None = None,
    ) -> None:
        """Populate the drawing, keeping the original wire IDs even when grouping loop modes."""
        mode = parameter_mode(show_params)
        ops = self.ops if ops is None else ops
        measurements = self.mea if measurements is None else measurements
        order = list(range(self.nmode))
        gates = []
        for i, op in enumerate(ops, 1):
            gates.append(_optical_symbol(op, mode))
            if i in self._step_ends:
                gates.append(Symbol('Step', self._step_ends[i], kind='step'))
        if self.loops:
            memory = [w for loop in self.loops for w in loop]
            if len(self.loops) == len(self._step_ends) == 1:
                # In a single-step view put the coupling port next to the new spatial input.
                order[memory[0] : memory[-1] + 1] = memory[1:] + memory[:1]
            else:
                memory_set = set(memory)
                order = memory + [w for w in order if w not in memory_set]
        meters = [Symbol('HD', (w,), parameters(mode, φ=m.phi), 'read', 'meter') for m in measurements for w in m.wires]
        layout = Layout(order, 'u' if self.loops else 'm', gates, meters, depth=depth, loops=self.loops)
        self.depth = [layout.depth[layout.row[w]] for w in range(self.nmode)]
        self.order_dic = {j: [w for gate in col for w in gate.wires] for j, col in enumerate(layout.columns)}
        self.draw_ = render(layout, output, fold, scale, ax, self.name)

    def save(self, filename: str | PathLike[str]) -> None:
        """Save the most recent drawing."""
        save(self.draw_, filename)


class DrawClements:
    """Draw the n-mode Clements architecture.

    Args:
        nmode: The number of modes of the Clements architecture.
        mzi_info: The dictionary for mzi parameters, resulting from the decompose function.
        cl: The color for plotting. Default: ``'dodgerblue'``
        fs: The fontsize. Default: 30
        method: The way for Clements decomposition, ``'cssr'`` or ``'cssl'``. Default: ``'cssr'``
    """

    def __init__(self, nmode: int, mzi_info: dict, cl: str = 'dodgerblue', fs: int = 30, method: str = 'cssr') -> None:
        self.nmode = nmode
        self.method = method
        self.mzi_info = mzi_info
        self.color = cl
        self.fontsize = fs
        self.wid = 0.1
        self.height = 0.08
        self.axis_off = 'off'
        self.phase_angle = self.mzi_info['phase_angle']  # for phase shifter
        self.dic_mzi = self.sort_mzi()  # for mzi parameters in the same array
        self.ps_position = self.ps_pos()

    def plotting_clements(self) -> None:
        """Plot Clements structure with ``'cssr'`` or ``'cssl'`` type."""
        if self.method == 'cssr':
            assert self.nmode % 2 == 0, 'plotting only valid for even modes'
            self.plotting_clements_1()
        if self.method == 'cssl':
            self.plotting_clements_2()

    def plotting_clements_1(self) -> None:
        """Plot ``'cssr'`` with left to right order."""
        fig, ax = plt.subplots(1, 1)
        fig.set_size_inches(8 * 3, 5 * 3)
        # plt.rcParams['figure.figsize'] = (8*3,5.0*3)
        coords1 = []
        coords2 = []
        nmode = self.nmode
        phase_angle = self.phase_angle
        fs = self.fontsize
        cl = self.color
        wid = self.wid
        height = self.height
        for i in range(nmode):
            plt.annotate(
                '',
                xy=(-0.1, 1 - 0.25 * i),
                xytext=(-0.5, 1 - 0.25 * i),
                arrowprops={'arrowstyle': '-|>', 'lw': 5},
                va='center',
            )
            plt.text(-0.8, 1 - 0.25 * i, f'{i}', fontsize=fs)
            plt.plot([0, 1.2], [1 - 0.25 * i, 1 - 0.25 * i], color=cl)
            plt.text(
                3.2 * (nmode / 2 - 1) + 2.2 + 2.1, 1 - 0.25 * i + 0.05, f'{phase_angle[i]:.3f}', fontsize=fs - 8
            )  # phase angle
            ax.add_patch(
                patches.Rectangle(
                    (3.2 * (nmode / 2 - 1) + 2.2 + 2.1, 1 - 0.25 * i - 0.05),
                    wid,
                    height,
                    edgecolor='green',
                    facecolor='green',
                    fill=True,
                    zorder=3,
                )
            )  ## for PS
            if nmode % 2 == 1:
                plt.plot(
                    [2.2 + 3.2 * (int((nmode + 1) / 2) - 1), 3.2 * int((nmode + 1) / 2 - 1) + 2.2 + 2.2],
                    [1 - 0.25 * i, 1 - 0.25 * i],
                    color=cl,
                )
        if nmode % 2 == 0:  # for even mode
            for i in range(int(nmode / 2)):
                plt.plot([2.2 + 3.2 * i, 3.2 * i + 2.2 + 2.2], [1, 1], color=cl)
                plt.plot(
                    [2.2 + 3.2 * i, 3.2 * i + 2.2 + 2.2], [1 - 0.25 * (nmode - 1), 1 - 0.25 * (nmode - 1)], color=cl
                )
                for j in range(nmode):
                    plt.plot([1.5 + 3.2 * i, 3.2 * i + 1.9], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
                    coords1.append([1.5 + 3.2 * i, 3.2 * i + 1.9, 1 - 0.25 * j, 1 - 0.25 * j])
                    if 0 < j < nmode - 1:
                        plt.plot([3.1 + 3.2 * i, 3.2 * i + 3.5], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
                        coords2.append([3.1 + 3.2 * i, 3.2 * i + 3.5, 1 - 0.25 * j, 1 - 0.25 * j])
                        plt.plot([2.2 + 3.2 * i, 3.2 * i + 2.8], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
                        plt.plot([3.8 + 3.2 * i, 3.2 * i + 4.4], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
        if nmode % 2 == 1:  # for odd mode
            for i in range(int((nmode + 1) / 2)):
                plt.plot([2.2 + 3.2 * i, 3.2 * i + 2.2 + 2.2], [1, 1], color=cl)
                #     plt.plot([1.2+3.2*i, 3.2*i+2.2+2.2], [1-0.25*(nmode-1), 1-0.25*(nmode-1) ], color = cl)
                for j in range(nmode):
                    if j < nmode - 1:  # remove last line
                        plt.plot([1.5 + 3.2 * i, 3.2 * i + 1.9], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
                        coords1.append([1.5 + 3.2 * i, 3.2 * i + 1.9, 1 - 0.25 * j, 1 - 0.25 * j])
                    if j >= nmode - 1:
                        plt.plot([1.2 + 3.2 * i, 3.2 * i + 2.2], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
                    if i < int((nmode + 1) / 2) - 1 and 0 < j < nmode:  # remove the last column
                        plt.plot([3.1 + 3.2 * i, 3.2 * i + 3.5], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
                        coords2.append([3.1 + 3.2 * i, 3.2 * i + 3.5, 1 - 0.25 * j, 1 - 0.25 * j])
                        plt.plot([2.2 + 3.2 * i, 3.2 * i + 2.8], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
                        plt.plot([3.8 + 3.2 * i, 3.2 * i + 4.4], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
        # connecting lines i, i+1
        for i in range(len(coords1)):
            if i % 2 == 0:
                self.connect1(coords1[i], ax, a=-0.5 - 0.4, c=0.7 - 0.7, cl=self.color)
            if i % 2 == 1:
                self.connect2(coords1[i], cl=self.color)
        for i in range(len(coords2)):
            if i % 2 == 0:
                self.connect1(coords2[i], ax, a=-0.5 - 0.4, c=0.7 - 0.7, cl=self.color)
            if i % 2 == 1:
                self.connect2(coords2[i], cl=self.color)
        # plotting paras
        self.plot_paras_1(self.dic_mzi, fs=self.fontsize - 8)
        plt.axis(self.axis_off)
        # if self.axis_off:
        #     plt.axis('off')
        plt.show()

    def plotting_clements_2(self) -> None:
        """Plot ``cssl`` with right to left order."""
        fig, ax = plt.subplots(1, 1)
        fig.set_size_inches(8 * 3, 5 * 3)
        # plt.rcParams['figure.figsize'] = (8*3,5.0*3)
        coords1 = []
        coords2 = []
        nmode = self.nmode
        phase_angle = self.phase_angle
        fs = self.fontsize
        cl = self.color
        wid = self.wid
        height = self.height
        for i in range(nmode):
            plt.annotate(
                '',
                xy=(-0.1, 1 - 0.25 * i),
                xytext=(-0.5, 1 - 0.25 * i),
                arrowprops={'arrowstyle': '-|>', 'lw': 5},
                va='center',
            )
            plt.text(-0.8, 1 - 0.25 * i, f'{i}', fontsize=fs)
            plt.plot([0, 1.2], [1 - 0.25 * i, 1 - 0.25 * i], color=cl)
            plt.text(0.4, 1 - 0.25 * i + 0.05, f'{phase_angle[i]:.3f}', fontsize=fs - 8)  # phase angle
            ax.add_patch(
                patches.Rectangle((0.5, 1 - 0.25 * i - 0.05), wid, height, edgecolor=cl, facecolor=cl, fill=True)
            )
            if nmode % 2 == 1:
                plt.plot(
                    [2.2 + 3.2 * (int((nmode + 1) / 2) - 1), 3.2 * int((nmode + 1) / 2 - 1) + 2.2 + 2.2],
                    [1 - 0.25 * i, 1 - 0.25 * i],
                    color=cl,
                )
        if nmode % 2 == 0:  # for even mode
            for i in range(int(nmode / 2)):
                plt.plot([2.2 + 3.2 * i, 3.2 * i + 2.2 + 2.2], [1, 1], color=cl)
                plt.plot(
                    [2.2 + 3.2 * i, 3.2 * i + 2.2 + 2.2], [1 - 0.25 * (nmode - 1), 1 - 0.25 * (nmode - 1)], color=cl
                )
                for j in range(nmode):
                    plt.plot([1.5 + 3.2 * i, 3.2 * i + 1.9], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
                    coords1.append([1.5 + 3.2 * i, 3.2 * i + 1.9, 1 - 0.25 * j, 1 - 0.25 * j])
                    if 0 < j < nmode - 1:
                        plt.plot([3.1 + 3.2 * i, 3.2 * i + 3.5], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
                        coords2.append([3.1 + 3.2 * i, 3.2 * i + 3.5, 1 - 0.25 * j, 1 - 0.25 * j])
                        plt.plot([2.2 + 3.2 * i, 3.2 * i + 2.8], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
                        plt.plot([3.8 + 3.2 * i, 3.2 * i + 4.4], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
        if nmode % 2 == 1:  # for odd mode
            for i in range(int((nmode + 1) / 2)):
                plt.plot([2.2 + 3.2 * i, 3.2 * i + 2.2 + 2.2], [1, 1], color=cl)
                #     plt.plot([1.2+3.2*i, 3.2*i+2.2+2.2], [1-0.25*(nmode-1), 1-0.25*(nmode-1) ], color = cl)
                for j in range(nmode):
                    if j < nmode - 1:  # remove last line
                        plt.plot([1.5 + 3.2 * i, 3.2 * i + 1.9], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
                        coords1.append([1.5 + 3.2 * i, 3.2 * i + 1.9, 1 - 0.25 * j, 1 - 0.25 * j])
                    if j >= nmode - 1:
                        plt.plot([1.2 + 3.2 * i, 3.2 * i + 2.2], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
                    if i < int((nmode + 1) / 2) - 1 and 0 < j < nmode:  # remove the last column
                        plt.plot([3.1 + 3.2 * i, 3.2 * i + 3.5], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
                        coords2.append([3.1 + 3.2 * i, 3.2 * i + 3.5, 1 - 0.25 * j, 1 - 0.25 * j])
                        plt.plot([2.2 + 3.2 * i, 3.2 * i + 2.8], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
                        plt.plot([3.8 + 3.2 * i, 3.2 * i + 4.4], [1 - 0.25 * j, 1 - 0.25 * j], color=cl)
        # connecting lines i, i+1
        for i in range(len(coords1)):
            if i % 2 == 0:
                self.connect1(coordinate=coords1[i], ax=ax, cl=self.color)
            if i % 2 == 1:
                self.connect2(coordinate=coords1[i], ax=ax, cl=self.color)
        for i in range(len(coords2)):
            if i % 2 == 0:
                self.connect1(coordinate=coords2[i], ax=ax, cl=self.color)
            if i % 2 == 1:
                self.connect2(coordinate=coords2[i], ax=ax, cl='black')
        # plotting paras
        self.plot_paras(self.dic_mzi, self.nmode, fs=self.fontsize - 8)
        plt.axis(self.axis_off)
        # if self.axis_off:
        #     plt.axis('off')
        plt.show()

    def sort_mzi(self) -> dict[tuple[int, int], list[list[float]]]:
        """Sort mzi parameters in the same array for plotting."""
        dic_mzi = defaultdict(list)  # 当key不存在时对应的value是[]
        mzi_list = self.mzi_info['MZI_list']
        for i in mzi_list:
            dic_mzi[tuple(i[0:2])].append(i[2:])
        return dic_mzi

    def ps_pos(self) -> dict[tuple[int, int], float] | None:
        """Label the position of each phaseshifter for ``'cssr'`` case."""
        if self.method == 'cssr':
            dic_pos = {}
            nmode = self.nmode
            phase_angle = self.phase_angle
            dic_ = self.dic_mzi
            for mode in range(nmode):
                pair = (mode, mode + 1)
                value = dic_[pair]
                value = np.array(value).flatten()
                for k in range(len(value)):
                    dic_pos[(mode, k)] = np.round(value[k], 4)
                if mode == nmode - 1:
                    dic_pos[(mode, 0)] = np.round(phase_angle[mode], 4)
                else:
                    dic_pos[(mode, k + 1)] = np.round(phase_angle[mode], 4)
            return dic_pos
        else:
            return None

    @staticmethod
    def connect1(
        coordinate: Sequence[float],
        ax: Axes,
        cl: str,
        wid: float = 0.1,
        height: float = 0.08,
        a: float = -0.05,
        b: float = -0.05,
        c: float = 0.7,
        d: float = -0.05,
    ) -> None:
        """Connect odd column."""
        x0, x1, y0, y1 = coordinate
        #     print(x0,x1,y0,y1)
        plt.plot([x0, x0 - 0.3], [y0, y0 - 0.25], color=cl)
        plt.plot([x1, x1 + 0.3], [y1, y1 - 0.25], color=cl)
        ax.add_patch(patches.Rectangle(((x0 + x1) / 2 + a, y0 + b), wid, height, edgecolor=cl, facecolor=cl, fill=True))
        ax.add_patch(patches.Rectangle(((x0 + x1) / 2 + c, y0 + d), wid, height, edgecolor=cl, facecolor=cl, fill=True))

    @staticmethod
    def connect2(coordinate: Sequence[float], cl: str) -> None:
        """Connect even column."""
        x0, x1, y0, y1 = coordinate
        plt.plot([x0, x0 - 0.3], [y0, y0 + 0.25], color=cl)
        plt.plot([x1, x1 + 0.3], [y1, y1 + 0.25], color=cl)

    @staticmethod
    def plot_paras(sort_mzi_dic: dict[tuple[int, int], list[list[float]]], nmode: int, fs: int = 20) -> None:
        """Plot mzi parameters for ``'cssl'`` case."""
        for i in sort_mzi_dic:
            if i[0] % 2 == 0:  # 0, 2, 4, 6..
                temp_values = sort_mzi_dic[i]
                len_ = len(temp_values)
                for j in range(len_):
                    plt.text(
                        8.6 - 3.2 * j + 3.2 * ((nmode - 6) // 2 + nmode % 2),
                        1 - 0.25 * i[0] + 0.05,
                        f'{temp_values[j][0]:.3f}',
                        fontsize=fs,
                    )
                    plt.text(
                        7.8 - 3.2 * j + 3.2 * ((nmode - 6) // 2 + nmode % 2),
                        1 - 0.25 * i[0] + 0.05,
                        f'{temp_values[j][1]:.3f}',
                        fontsize=fs,
                    )
            if i[0] % 2 == 1:  # 1, 3..
                temp_values = sort_mzi_dic[i]
                len_ = len(temp_values)
                for j in range(len_):
                    plt.text(
                        8.6 - 3.2 * j + 1.6 + 3.2 * ((nmode - 6) // 2),
                        1 - 0.25 * i[0] + 0.05,
                        f'{temp_values[j][0]:.3f}',
                        fontsize=fs,
                    )
                    plt.text(
                        7.8 - 3.2 * j + 1.6 + 3.2 * ((nmode - 6) // 2),
                        1 - 0.25 * i[0] + 0.05,
                        f'{temp_values[j][1]:.3f}',
                        fontsize=fs,
                    )

    @staticmethod
    def plot_paras_1(sort_mzi_dic: dict[tuple[int, int], list[list[float]]], fs: int = 20) -> None:
        """Plot mzi parameters for ``'cssr'`` case."""
        for i in sort_mzi_dic:
            if i[0] % 2 == 0:  # 0, 2, 4, 6..
                temp_values = sort_mzi_dic[i]
                len_ = len(temp_values)
                for j in range(len_):
                    plt.text(3.2 * j + 0.6, 1 - 0.25 * i[0] + 0.05, f'{temp_values[j][0]:.3f}', fontsize=fs)
                    plt.text(3.2 * j + 0.6 + 0.9, 1 - 0.25 * i[0] + 0.05, f'{temp_values[j][1]:.3f}', fontsize=fs)
            if i[0] % 2 == 1:  # 1, 3..
                temp_values = sort_mzi_dic[i]
                len_ = len(temp_values)
                for j in range(len_):
                    plt.text(3.2 * j + 0.6 + 1.6, 1 - 0.25 * i[0] + 0.05, f'{temp_values[j][0]:.3f}', fontsize=fs)
                    plt.text(3.2 * j + 0.6 + 2.4, 1 - 0.25 * i[0] + 0.05, f'{temp_values[j][1]:.3f}', fontsize=fs)


def plot_marginal(marginal: torch.Tensor, xvec: torch.Tensor, k: int = 0) -> None:
    """Plot the probability density of one quadrature.

    Args:
        marginal (torch.Tensor): Discretized density values with shape (batch, npoints).
        xvec (torch.Tensor): Values of the quadrature.
        k (int): Batch index to visualize.
    """
    plt.subplots(1, 1, figsize=(12, 10))
    plt.xlabel('Quadrature q')
    plt.ylabel('Probability density')
    plt.plot(xvec.cpu(), marginal[k].detach().cpu())
    plt.show()


def plot_wigner(wigner: torch.Tensor, xvec: torch.Tensor, pvec: torch.Tensor, k: int = 0) -> None:
    """Plot a 2D contour and a 3D surface of a discretized Wigner function W(x, p).

    Args:
        wigner (torch.Tensor): Discretized Wigner values with shape (batch, nx, np).
        xvec (torch.Tensor): 1D grid for quadrature x.
        pvec (torch.Tensor): 1D grid for quadrature p.
        k (int, optional): The index of the Wigner function within the batch to plot. Default: 0
    """
    x, y = torch.meshgrid(xvec.cpu(), pvec.cpu(), indexing='ij')
    z = wigner[k].detach().cpu()
    fig = plt.figure(figsize=(16, 8))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.set_xlabel('Quadrature x')
    ax1.set_ylabel('Quadrature p')
    cntr = ax1.contourf(x, y, z, 60, cmap=cm.RdBu)
    fig.colorbar(cntr, ax=ax1, shrink=0.5)
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    ax2.plot_surface(x, y, z, cmap=cm.RdBu, alpha=0.8)
    ax2.set_xlabel('Quadrature x')
    ax2.set_ylabel('Quadrature p')
    ax2.set_zlabel('W(x, p)')
    plt.tight_layout()
    plt.show()


class GaussianGraphVisualizer:
    r"""Visualize the graph state for a Gaussian pure state.

    Args:
        cov: The covariance matrix of the Gaussian state.
        threshold: Cutoff threshold for ignoring extremely small numerical edge weights
            in the visualization.
        mode: The ``'simplified'`` mode for the core structure including node squeezing :math:`Im(Z_{jj})` and
            edge entanglement :math:`Re(Z_{jk})`. The ``'full'`` mode for all structure including
            local shear :math:`Re(Z_{jj})` and correlated noise :math:`Im(Z_{jk})`. Default: ``'simplified'``
    """

    def __init__(self, cov: torch.Tensor, threshold: float = 1e-3, mode: str = 'simplified') -> None:

        cov = cov.detach().cpu().numpy() if hasattr(cov, 'detach') else np.array(cov, dtype=np.float64)
        nmode = cov.shape[-1] // 2

        self.cov = cov
        self.nmode = nmode
        self.threshold = threshold
        self.mode = mode

        self.z = self._extract_z_matrix(self.cov)
        self.graph = self._build_networkx_graph(self.z)

    def _extract_z_matrix(self, cov: np.ndarray | torch.Tensor) -> np.ndarray:
        """Extract the complex adjacency matrix :math:`Z = V + iU` from the covariance matrix.

        See https://arxiv.org/abs/1007.0725.
        """
        nmode = cov.shape[-1] // 2
        cov_qq = cov[:nmode, :nmode]
        cov_qp = cov[:nmode, nmode:]
        u = 0.5 * np.linalg.inv(cov_qq)  # Eq.(2.25)
        v = 2 * (u @ cov_qp)  # Eq.(2.26)
        z = v + 1j * u
        return z

    def _build_networkx_graph(self, z: np.ndarray | torch.Tensor) -> nx.Graph:
        """Build a NetworkX graph from the complex adjacency matrix."""
        g = nx.Graph()
        n = self.nmode
        g.add_nodes_from(range(n))
        self._node_u, self._node_v = [], []
        self._edges_real, self._edges_imag = [], []
        for i in range(n):
            self._node_u.append(z[i, i].imag)
            if self.mode == 'full':
                self._node_v.append(z[i, i].real)
            for j in range(i + 1, n):
                val = z[i, j]
                layout_weight = np.abs(val) if self.mode == 'full' else np.abs(val.real)
                if layout_weight > self.threshold:
                    g.add_edge(i, j, layout_weight=layout_weight)
                if np.abs(val.real) > self.threshold:
                    self._edges_real.append((i, j, val.real))
                if self.mode == 'full' and np.abs(val.imag) > self.threshold:
                    self._edges_imag.append((i, j, val.imag))
        return g

    def draw(
        self,
        layout: str = 'circular',
        pos_dict: dict[int, tuple[float, float]] | None = None,
        style_config: dict[str, Any] | None = None,
    ) -> None:
        """Draw Gaussian graph state.

        Args:
            layout: The layout algorithm (``'spring'``, ``'circular'``, ``'kamada_kawai'`` or ``'custom'``).
                Also accepts ``'kamada'`` for Kamada-Kawai layout. Default: ``'circular'``
            pos_dict: Custom positions when ``layout='custom'``.
            style_config: Dictionary to override default visual styles.
        """
        g = self.graph
        nmode = self.nmode
        mode = self.mode

        is_large_scale = self.nmode > 50
        default_style = {
            'edge_cmap': plt.cm.copper,
            'node_cmap': plt.cm.winter,
            'edge_cmap_real': plt.cm.PRGn,
            'edge_cmap_imag': plt.cm.PRGn,
            'with_labels': not is_large_scale,
            'font_size': 10,
            'edge_alpha_real': 0.9,
            'edge_alpha_imag': 0.8,
            'cb_shrink': 0.35,
        }
        if style_config:
            default_style.update(style_config)
        cfg = default_style

        if layout == 'custom' and pos_dict is not None:
            pos = pos_dict
        elif layout == 'circular':
            pos = nx.circular_layout(g)
        elif layout in ('kamada', 'kamada_kawai'):
            pos = nx.kamada_kawai_layout(g, weight='layout_weight')
        else:
            pos = nx.spring_layout(g, seed=42, weight='layout_weight')
        fig, ax = plt.subplots(figsize=(12 if mode == 'simplified' else 15, 10 if mode == 'simplified' else 12))
        cmap_node_u = cfg['node_cmap']
        vmin_u, vmax_u = min(self._node_u), max(self._node_u)
        if mode == 'simplified':
            nx.draw_networkx_nodes(
                g,
                pos,
                ax=ax,
                node_size=4000 / np.sqrt(nmode),
                node_color=self._node_u,
                cmap=cmap_node_u,
                vmin=vmin_u,
                vmax=vmax_u,
                edgecolors='lightgray',
                linewidths=2,
            )
        else:
            cmap_node_v = cfg['edge_cmap']
            vmin_v, vmax_v = (min(self._node_v), max(self._node_v))
            if abs(vmax_v) > self.threshold:
                edgecolors = [cmap_node_v(mpl.colors.Normalize(vmin=vmin_v, vmax=vmax_v)(val)) for val in self._node_v]
            else:
                edgecolors = 'lightgray'
            nx.draw_networkx_nodes(
                g,
                pos,
                ax=ax,
                node_size=4000 / np.sqrt(nmode),
                node_color=self._node_u,
                cmap=cmap_node_u,
                vmin=vmin_u,
                vmax=vmax_u,
                edgecolors=edgecolors,
                linewidths=5,
            )
        edges_val = [value for _, _, value in self._edges_imag + self._edges_real]
        vmax_e = max(edges_val, default=0.0)
        vmin_e = min(edges_val, default=0.0)
        if self._edges_real:
            e_real_u, e_real_v, e_real_w = zip(*self._edges_real, strict=True)
            cmap_e_real = cfg['edge_cmap_real']
            nx.draw_networkx_edges(
                g,
                pos,
                ax=ax,
                edgelist=list(zip(e_real_u, e_real_v, strict=True)),
                width=[np.abs(w) * 4 for w in e_real_w],
                edge_color=e_real_w,
                edge_cmap=cmap_e_real,
                edge_vmin=vmin_e,
                edge_vmax=vmax_e,
                style='solid',
                alpha=cfg['edge_alpha_real'],
            )
        if mode == 'full' and self._edges_imag:
            e_imag_u, e_imag_v, e_imag_w = zip(*self._edges_imag, strict=True)
            cmap_e_imag = cfg['edge_cmap_imag']
            nx.draw_networkx_edges(
                g,
                pos,
                ax=ax,
                edgelist=list(zip(e_imag_u, e_imag_v, strict=True)),
                width=[np.abs(w) * 4 for w in e_imag_w],
                edge_color=e_imag_w,
                edge_cmap=cmap_e_imag,
                edge_vmin=vmin_e,
                edge_vmax=vmax_e,
                style='dashed',
                alpha=cfg['edge_alpha_imag'],
                connectionstyle='arc3,rad=0.2',
                arrows=True,
                arrowstyle='-',
            )
        if cfg['with_labels']:
            nx.draw_networkx_labels(g, pos, font_size=cfg['font_size'], font_color='white', font_weight='bold')
        cbar_nu = fig.colorbar(
            mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin=vmin_u, vmax=vmax_u), cmap=cmap_node_u),
            ax=ax,
            shrink=cfg['cb_shrink'],
            pad=0.02,
            location='left',
        )
        cbar_nu.set_label(r'p-Squeezing Level: Im($Z_{jj}$)', fontsize=cfg['font_size'])
        if self._edges_real:
            cbar_er = fig.colorbar(
                mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin=vmin_e, vmax=vmax_e), cmap=cmap_e_real),
                ax=ax,
                shrink=cfg['cb_shrink'],
                pad=0.02,
                location='right',
            )
            cbar_er.set_label(r'$C_Z$ Entanglement Strength: Re($Z_{jk}$)', fontsize=cfg['font_size'])
        if mode == 'full' and abs(vmax_v) > self.threshold:
            cbar_nv = fig.colorbar(
                mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin=vmin_v, vmax=vmax_v), cmap=cmap_node_v),
                ax=ax,
                shrink=cfg['cb_shrink'],
                pad=0.08,
                location='left',
            )
            cbar_nv.set_label(r'Node Border: Re($Z_{jj}$) [Local Shear]', fontsize=cfg['font_size'])
            if self._edges_imag:
                cbar_ei = fig.colorbar(
                    mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin=vmin_e, vmax=vmax_e), cmap=cmap_e_imag),
                    ax=ax,
                    shrink=cfg['cb_shrink'],
                    pad=0.08,
                    location='right',
                )
                cbar_ei.set_label(r'Curved Edge: Im($Z_{jk}$) [Correlated Noise]', fontsize=cfg['font_size'])
        title_mode = 'Simplified Graph' if mode == 'simplified' else 'Full Graph'
        plt.title(
            f'Gaussian Pure State ({nmode} Modes) - {title_mode}\n'
            r'$\mathbf{Z} = \mathbf{V} + i\mathbf{U}$',
            fontsize=cfg['font_size'] + 4,
        )
        plt.axis('off')
        plt.tight_layout()
        plt.show()
