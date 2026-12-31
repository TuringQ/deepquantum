"""Draw photonic quantum circuit"""

from collections import defaultdict
from collections.abc import Sequence
from os import PathLike
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import svgwrite
import torch
from matplotlib import cm, patches
from matplotlib.axes import Axes
from torch import nn

info_dic = {
    'PS': ['teal', 0],
    'S': ['royalblue', 3],
    'OPA': ['royalblue', -4],
    'S2': ['royalblue', 0],
    'D': ['green', 3],
    'Dch': ['green', -4],
    'U': ['cadetblue', 0],
    'QP': ['peru', 0],
    'CP': ['peru', 0],
    'K': ['pink', 3],
    'CX': ['gold', 0],
    'CZ': ['gold', 0],
    'CK': ['pink', 0],
}


class DrawCircuit:
    """Draw the photonic quantum circuit.

    Args:
        circuit_name: The name of the circuit.
        circuit_nmode: The number of modes in the circuit.
        circuit_operators: The operators of the circuit.
        measurements: The measurements of the circuit.
    """

    def __init__(
        self, circuit_name: str, circuit_nmode: int, circuit_operators: nn.Sequential, measurements: nn.ModuleList
    ) -> None:
        if circuit_name is None:
            circuit_name = 'circuit'
        nmode = circuit_nmode
        name = circuit_name + '.svg'
        self.draw_ = svgwrite.Drawing(name, profile='full')
        self.draw_['height'] = f'{10.5 / 11 * nmode}cm'
        self.nmode = nmode
        self.name = name
        self.ops = circuit_operators
        self.mea = measurements

    def draw(
        self,
        depth: list[int] | None = None,
        ops: nn.Sequential | None = None,
        measurements: nn.ModuleList | None = None,
    ) -> None:
        """Draw circuit."""
        from .channel import DisplacementChannel, OPA, PhotonLoss
        from .gate import (
            Barrier,
            BeamSplitter,
            BeamSplitterSingle,
            ControlledX,
            ControlledZ,
            CrossKerr,
            CubicPhase,
            Displacement,
            Kerr,
            MZI,
            PhaseShift,
            QuadraticPhase,
            Squeezing,
            Squeezing2,
            UAnyGate,
        )
        from .measurement import Homodyne
        from .operation import Delay

        order_dic = defaultdict(list)  # 当key不存在时对应的value是[]
        nmode = self.nmode
        if depth is None:
            depth = [0] * nmode  # record the depth of each mode
        if ops is None:
            ops = self.ops
        if measurements is None:
            measurements = self.mea
        for op in ops:
            if isinstance(op, BeamSplitter):
                if isinstance(op, MZI):
                    name = 'MZI-PT' if op.phi_first else 'MZI-TP'
                elif isinstance(op, BeamSplitterSingle):
                    name = 'BS-' + op.convention.upper()
                else:
                    name = 'BS'
                theta = op.theta.item()
                try:
                    phi = op.phi.item()
                except Exception:
                    phi = None
                order = max(depth[op.wires[0]], depth[op.wires[1]])
                self.draw_bs(name, order, op.wires, theta, phi)
                order_dic[order] = order_dic[order] + op.wires
                for i in op.wires:
                    depth[i] = depth[i] + 1
                bs_depth = [depth[op.wires[0]], depth[op.wires[1]]][:]
                depth[op.wires[0]] = max(bs_depth)  ## BS 经过后相同线路深度
                depth[op.wires[1]] = max(bs_depth)
            elif isinstance(op, PhaseShift):
                name_ = 'PS'
                theta = op.theta.item()
                order = depth[op.wires[0]]
                self.draw_ps(order, op.wires, theta, name_)
                order_dic[order] = order_dic[order] + op.wires
                for i in op.wires:
                    depth[i] = depth[i] + 1
            elif isinstance(op, (UAnyGate, Squeezing2)):
                order = max(depth[min(op.wires) : max(op.wires) + 1])
                if isinstance(op, UAnyGate):
                    name_ = 'U'
                    self.draw_any(order, op.wires, name_)
                else:
                    name_ = 'S2'
                    para_dic = {'r': op.r.item(), 'θ': op.theta.item()}
                    self.draw_sq(order, op.wires, para_dic, name_)
                order_dic[order] = order_dic[order] + op.wires
                for i in op.wires:
                    depth[i] = order + 1
            elif isinstance(op, (Squeezing, Displacement, OPA)):
                para_dic = {'r': op.r.item(), 'θ': op.theta.item()}
                order = depth[op.wires[0]]
                name_ = 'S' if isinstance(op, Squeezing) else 'D'
                if isinstance(op, OPA):
                    name_ = 'OPA'
                    para_dic['dB'] = op.db.item()
                self.draw_sq(order, op.wires, para_dic, name=name_)
                order_dic[order] = order_dic[order] + op.wires
                for i in op.wires:
                    depth[i] = depth[i] + 1
            elif isinstance(op, DisplacementChannel):
                order = depth[op.wires[0]]
                self.draw_sq(
                    order,
                    op.wires,
                    {'amp': op.amplitude.item(), 'φ': op.phase.item(), 't': op.t.item()},
                    name='Dch',
                )
                order_dic[order] = order_dic[order] + op.wires
                for i in op.wires:
                    depth[i] += 1
            elif isinstance(op, Delay):
                order = depth[op.wires[0]]
                inputs = [op.ntau, op.theta.item(), op.phi.item()]
                self.draw_delay(order, op.wires, inputs=inputs)
                order_dic[order] = order_dic[order] + op.wires
                for i in op.wires:
                    depth[i] = depth[i] + 1
            elif isinstance(op, PhotonLoss):
                order = depth[op.wires[0]]
                t = op.t.item()
                self.draw_loss(order, op.wires, t)
                order_dic[order] = order_dic[order] + op.wires
                for i in op.wires:
                    depth[i] = depth[i] + 1
            elif isinstance(op, Barrier):
                wires = op.wires
                order = int(max(np.array(depth)[wires]))
                self.barrier(order=order, wires=wires)
                for i in wires:
                    depth[i] = order
            elif isinstance(op, (QuadraticPhase, ControlledX, ControlledZ, CubicPhase, Kerr, CrossKerr)):
                if isinstance(op, (QuadraticPhase, CubicPhase, Kerr)):
                    order = depth[op.wires[0]]
                    if isinstance(op, QuadraticPhase):
                        para_dic = {'s': op.s.item()}
                        name_ = 'QP'
                    elif isinstance(op, CubicPhase):
                        para_dic = {'γ': op.gamma.item()}
                        name_ = 'CP'
                    elif isinstance(op, Kerr):
                        para_dic = {'κ': op.kappa.item()}
                        name_ = 'K'
                elif isinstance(op, (ControlledX, ControlledZ, CrossKerr)):
                    order = max(depth[min(op.wires) : max(op.wires) + 1])
                    if isinstance(op, ControlledX):
                        para_dic = {'s': op.s.item()}
                        name_ = 'CX'
                    elif isinstance(op, ControlledZ):
                        para_dic = {'s': op.s.item()}
                        name_ = 'CZ'
                    elif isinstance(op, CrossKerr):
                        para_dic = {'κ': op.kappa.item()}
                        name_ = 'CK'
                self.draw_sq(order, op.wires, para_dic, name=name_)
                order_dic[order] = order_dic[order] + op.wires
                for i in op.wires:
                    depth[i] = order + 1

        if len(measurements) > 0:
            for mea in measurements:
                if isinstance(mea, Homodyne):
                    name_ = 'M'
                    phi = mea.phi.detach()
                    for i in mea.wires:
                        order = depth[i]
                        self.draw_homodyne(order, i, phi.item(), name_)
                        order_dic[order] = order_dic[order] + [i]
                        depth[i] = depth[i] + 1
        for key, value in order_dic.items():
            op_line = value  ## here lines represent for no operation
            line_wires = [i for i in range(nmode) if i not in op_line]
            if len(line_wires) > 0:
                self.draw_lines(key, line_wires)
        self.draw_mode_num()  ## mode draw numbers
        self.order_dic = order_dic
        self.depth = depth
        wid = 3 * (90 * (max(self.depth)) + 40) / 100
        self.draw_['width'] = f'{wid}cm'

    def save(self, filename: str | PathLike[str]) -> None:
        """Save the circuit as svg."""
        self.draw_.saveas(filename)

    def draw_mode_num(self) -> None:
        nmode = self.nmode
        for i in range(nmode):
            self.draw_.add(self.draw_.text(str(i), insert=(25, i * 30 + 30), font_size=12))

    def draw_bs(self, name: str, order: int, wires: list[int], theta: float, phi: float | None = None) -> None:
        """Draw beamsplitter."""
        x = 90 * order + 40
        wires = sorted(wires)
        y_up = wires[0]
        y_down = wires[1]
        y_delta = abs(y_down - y_up)
        shift = -10
        self.draw_.add(
            self.draw_.polyline(
                points=[
                    (x, y_up * 30 + 30),
                    (x + 30 + shift, y_up * 30 + 30),  # need shift
                    (x + 60 + shift, y_up * 30 + 30 + 30 * y_delta),
                    (x + 90, y_up * 30 + 30 + 30 * y_delta),
                ],
                fill='none',
                stroke='black',
                stroke_width=2,
            )
        )
        self.draw_.add(
            self.draw_.polyline(
                points=[
                    (x, y_up * 30 + 30 + 30 * y_delta),
                    (x + 30 + shift, y_up * 30 + 30 + 30 * y_delta),
                    (x + 60 + shift, y_up * 30 + 30),
                    (x + 90, y_up * 30 + 30),
                ],
                fill='none',
                stroke='black',
                stroke_width=2,
            )
        )
        self.draw_.add(
            self.draw_.text(name, insert=(x + 40 - (len(name) - 2) * 3 + shift, y_up * 30 + 25), font_size=9)
        )
        self.draw_.add(
            self.draw_.text(
                'θ=' + str(np.round(theta, 3)), insert=(x + 55 + shift, y_up * 30 + 30 + 20 - 6), font_size=7
            )
        )
        if phi is not None:
            self.draw_.add(
                self.draw_.text(
                    'ϕ=' + str(np.round(phi, 3)), insert=(x + 55 + shift, y_up * 30 + 30 + 26 - 6), font_size=7
                )
            )

    def draw_ps(self, order: int, wires: list[int], theta: float = 0, name: str | None = None) -> None:
        """Draw phaseshift (rotation) gate."""
        fill_c = info_dic[name][0]
        shift = info_dic[name][1]
        x = 90 * order + 40
        y_up = wires[0]
        # y_down = wires[1]
        self.draw_.add(
            self.draw_.polyline(
                points=[(x, y_up * 30 + 30), (x + 90, y_up * 30 + 30)], fill='none', stroke='black', stroke_width=2
            )
        )
        self.draw_.add(
            self.draw_.rect(
                insert=(x + 42.5, y_up * 30 + 25),
                size=(6, 12),
                rx=0,
                ry=0,
                fill=fill_c,
                stroke='black',
                stroke_width=1.5,
            )
        )

        self.draw_.add(self.draw_.text(name, insert=(x + 40 + shift, y_up * 30 + 20), font_size=9))
        self.draw_.add(self.draw_.text('θ=' + str(np.round(theta, 3)), insert=(x + 55, y_up * 30 + 20), font_size=7))

    def draw_homodyne(self, order: int, wire: int, phi: float, name: str | None = None) -> None:
        """Draw homodyne measurement."""
        fill_c = 'black'
        shift = 5
        x = 90 * order + 40
        y_up = wire
        self.draw_.add(
            self.draw_.polyline(
                points=[(x, y_up * 30 + 30), (x + 90, y_up * 30 + 30)], fill='none', stroke='black', stroke_width=2
            )
        )
        self.draw_.add(
            self.draw_.rect(
                insert=(x + 42.5, y_up * 30 + 25),
                size=(14, 14),
                rx=0,
                ry=0,
                fill=fill_c,
                stroke='black',
                stroke_width=1.5,
            )
        )
        self.draw_.add(self.draw_.text(name, insert=(x + 40 + shift, y_up * 30 + 20), font_size=9))
        arc_radius = 6
        arc_center_x = x + 42.5 + 14 / 2
        arc_center_y = y_up * 30 + 25 + 14 / 2
        start_x = arc_center_x - arc_radius
        start_y = arc_center_y + 3
        end_x = arc_center_x + arc_radius
        end_y = arc_center_y + 3
        arc_path = f'M {start_x} {start_y} A {arc_radius} {arc_radius} 0 0 1 {end_x} {end_y}'
        self.draw_.add(self.draw_.path(d=arc_path, stroke='white', fill='none', stroke_width=1.5))
        line_start_x = arc_center_x
        line_start_y = arc_center_y + 3
        line_end_x = arc_center_x
        line_end_y = arc_center_y - arc_radius
        line_path = f'M {line_start_x} {line_start_y} L {line_end_x} {line_end_y}'
        rotation = 45
        self.draw_.add(
            self.draw_.path(
                d=line_path,
                stroke='white',
                fill='none',
                stroke_width=1.5,
                transform=f'rotate({rotation} {arc_center_x} {arc_center_y})',
            )
        )
        self.draw_.add(self.draw_.text('φ=' + str(np.round(phi, 3)), insert=(x + 55, y_up * 30 + 20), font_size=7))

    def draw_sq(self, order: int, wires: list[int], para_dic: dict[str, float], name: str | None = None) -> None:
        """Draw squeezing gate, displacement gate."""
        x = 90 * order + 40
        wires = sorted(wires)
        y_up = wires[0]
        for i in range(len(wires)):
            wire_i = wires[i]
            self.draw_.add(
                self.draw_.polyline(
                    points=[(x, wire_i * 30 + 30), (x + 90, wire_i * 30 + 30)],
                    fill='none',
                    stroke='black',
                    stroke_width=2,
                )
            )
        fill_c = info_dic[name][0]  # squeezing gate or displacement gate
        shift = info_dic[name][1]

        if len(wires) == 1:
            height = 12
        if len(wires) == 2:
            height = 12 * 3 + 3

        self.draw_.add(
            self.draw_.rect(
                insert=(x + 42.5, y_up * 30 + 25),
                size=(10, height),
                rx=0,
                ry=0,
                fill=fill_c,
                stroke='black',
                stroke_width=1.5,
            )
        )
        self.draw_.add(self.draw_.text(name, insert=(x + 40 + shift, y_up * 30 + 20), font_size=9))

        parameter_y = y_up * 30 + 18 - 6 * max(0, len(para_dic) - 2)
        for k, key in enumerate(para_dic):
            self.draw_.add(
                self.draw_.text(
                    key + '=' + str(np.round(para_dic[key], 3)), insert=(x + 55, parameter_y + 6 * k), font_size=7
                )
            )

    def draw_delay(self, order: int, wires: list[int], inputs: list[float] | None = None) -> None:
        """Draw delay loop."""
        x = 90 * order + 40
        y_up = wires[0]
        for i in range(len(wires)):
            wire_i = wires[i]
            self.draw_.add(
                self.draw_.polyline(
                    points=[(x, wire_i * 30 + 30), (x + 90, wire_i * 30 + 30)],
                    fill='none',
                    stroke='black',
                    stroke_width=2,
                )
            )
        self.draw_.add(
            self.draw_.circle(center=(x + 46, y_up * 30 + 25 - 4), r=9, stroke='black', fill='white', stroke_width=1.2)
        )
        self.draw_.add(self.draw_.text('N=' + str(inputs[0]), insert=(x + 40, y_up * 30 + 18), font_size=5))
        self.draw_.add(
            self.draw_.text('θ=' + str(np.round(inputs[1], 2)), insert=(x + 58, y_up * 30 + 18), font_size=6)
        )
        self.draw_.add(
            self.draw_.text('ϕ=' + str(np.round(inputs[2], 2)), insert=(x + 58, y_up * 30 + 24), font_size=6)
        )

    def draw_loss(self, order: int, wires: list[int], t: float) -> None:
        """Draw loss gate."""
        x = 90 * order + 40
        y_up = wires[0]
        self.draw_.add(
            self.draw_.polyline(
                points=[(x, y_up * 30 + 30), (x + 90, y_up * 30 + 30)], fill='none', stroke='black', stroke_width=2
            )
        )

        start = (x + 18, y_up * 30 + 23)
        end = (x + 38, y_up * 30 + 23)
        num_waves = 4
        wave_amplitude = [1.5] * 3 + [3] * 2 + [1.5] * 3
        wave_length = (end[0] - start[0]) / num_waves
        path_d = f'M {start[0]},{start[1]} '
        for i in range(num_waves * 2):
            x = start[0] + i * wave_length / 2
            y = start[1] + (-1) ** i * wave_amplitude[i]
            path_d += f'L {x},{y} '
        path_d += f'L {end[0]},{end[1]}'
        path_d += f'L {end[0] + 12},{end[1]}'
        path = self.draw_.path(d=path_d, fill='none', stroke='gray', stroke_width=2)
        arrow_marker = self.draw_.marker(insert=(3.5, 1.8), size=(10, 5), orient='auto')
        arrow_marker.add(self.draw_.path(d='M 0 0 L 5 1.5 L 0 4 Z', fill='gray'))
        self.draw_.defs.add(arrow_marker)
        path.set_markers((None, None, arrow_marker))
        path.rotate(angle=-45, center=(x + 10, y_up * 30 + 18))
        self.draw_.add(path)
        self.draw_.add(self.draw_.text('T=' + str(np.round(t, 3)), insert=(x - 14, y_up * 30 + 25), font_size=7))

    def draw_any(self, order: int, wires: list[int], name: str, para_dict: dict[str, float] | None = None) -> None:
        """Draw arbitrary unitary gate."""
        fill_c = info_dic[name][0]
        # shift= info_dic[name][1]
        x = 90 * order + 40
        wires = sorted(wires)
        y_up = wires[0]
        h = (int(len(wires)) - 1) * 30 + 20
        width = 50
        for k in wires:
            self.draw_.add(
                self.draw_.polyline(
                    points=[(x, k * 30 + 30), (x + 20, k * 30 + 30)], fill='none', stroke='black', stroke_width=2
                )
            )

            self.draw_.add(
                self.draw_.polyline(
                    points=[(x + 70, k * 30 + 30), (x + 90, k * 30 + 30)], fill='none', stroke='black', stroke_width=2
                )
            )

        self.draw_.add(
            self.draw_.rect(
                insert=(x + 20, y_up * 30 + 20),
                size=(width, h),
                rx=0,
                ry=0,
                fill=fill_c,
                stroke='black',
                stroke_width=2,
            )
        )
        self.draw_.add(self.draw_.text(name, insert=((x + 2 * (10 + width) / 3), y_up * 30 + 15 + h / 2), font_size=10))
        if para_dict is not None:
            for i, key in enumerate(para_dict):
                self.draw_.add(
                    self.draw_.text(
                        key + '=' + str(np.round(para_dict[key], 3)),
                        insert=((x + 2 * (10 + width) / 3 - 2), y_up * 30 + 15 + h / 2 + 8 * (i + 1)),
                        font_size=7,
                    )
                )

    def draw_lines(self, order: int, wires: list[int]) -> None:
        """Act nothing."""
        x = 90 * order + 40
        for k in wires:
            self.draw_.add(
                self.draw_.polyline(
                    points=[(x, k * 30 + 30), (x + 90, k * 30 + 30)], fill='none', stroke='black', stroke_width=2
                )
            )

    def barrier(self, order: int, wires: list[int], cl: str = 'black') -> None:
        x = 90 * order + 40
        y_min = 15
        y_max = self.nmode * 30 + 25
        y_up = wires[0] * (y_max - y_min) / self.nmode + y_min
        y_down = (1 + wires[-1]) * (y_max - y_min) / self.nmode + y_min
        self.draw_.add(
            self.draw_.polyline(
                points=[(x, y_up), (x, y_down)], fill='none', stroke_dasharray='5,5', stroke=cl, stroke_width=2
            )
        )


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
    plt.plot(xvec, marginal[k])
    plt.show()


def plot_wigner(wigner: torch.Tensor, xvec: torch.Tensor, pvec: torch.Tensor, k: int = 0) -> None:
    """Plot a 2D contour and a 3D surface of a discretized Wigner function W(x, p).

    Args:
        wigner (torch.Tensor): Discretized Wigner values with shape (batch, nx, np).
        xvec (torch.Tensor): 1D grid for quadrature x.
        pvec (torch.Tensor): 1D grid for quadrature p.
        k (int, optional): The index of the Wigner function within the batch to plot. Default: 0
    """
    grid_x, grid_y = torch.meshgrid(xvec, pvec, indexing='ij')
    x = grid_x.cpu()
    y = grid_y.cpu()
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
