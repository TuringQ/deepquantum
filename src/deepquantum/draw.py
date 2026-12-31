"""Native qubit circuit drawing and shared layout, styling and output for circuit diagrams."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from fractions import Fraction
from io import BytesIO
from os import PathLike
from pathlib import Path
from typing import Any, NamedTuple, TYPE_CHECKING
from unicodedata import east_asian_width

import torch
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath
from svgwrite import Drawing
from svgwrite.text import TSpan
from torch import Tensor

from . import gate as g
from .channel import GeneralizedAmplitudeDamping, Pauli
from .operation import Channel, Gate, Operation

if TYPE_CHECKING:
    from .circuit import QubitCircuit

_WRAP_WIDTH = 1080


def _period_label(period: int) -> str:
    """Express a loop period in time bins."""
    return 'τ' if period == 1 else f'{period}τ'


def _time_label(step: int) -> str:
    """Label a time bin relative to the first interaction."""
    return 't' if step == 0 else 't + ' + _period_label(step)


def _parameter_mode(show_params: bool | str) -> str:
    """Resolve the amount of parameter detail before reading any tensors."""
    if isinstance(show_params, bool):
        return 'all' if show_params else 'off'
    if show_params not in ('brief', 'all', 'off'):
        raise ValueError("show_params must be a bool or 'brief', 'all', 'off'")
    return show_params


def _number(value: float, angle: bool) -> str:
    if value == 0:
        return '0'
    if angle and math.isfinite(value):
        ratio = Fraction(value / math.pi).limit_denominator(16)
        n, d = ratio.numerator, ratio.denominator
        if 0 < abs(n) <= 32 and math.isclose(value, math.pi * n / d, rel_tol=1e-7):
            return ('−' if n < 0 else '') + (str(abs(n)) if abs(n) != 1 else '') + 'π' + (f'/{d}' if d != 1 else '')
    if 0.01 <= abs(value) < 1 and math.isclose(value, round(value, 2), rel_tol=1e-6):
        return f'{value:.2f}'.replace('-', '−')
    return f'{value:.4g}'.replace('-', '−')


def _parameters(mode: str, **values: Tensor | float) -> tuple[str, ...]:
    """Format scalar parameters, using fractions of pi only for angles."""
    if mode == 'off':
        return ()
    return tuple(f'{key}={_number(float(v), key in ("θ", "φ", "λ"))}' for key, v in values.items())


class _CircuitFigure(Figure):
    """Provide a PNG for notebooks even without a Matplotlib inline formatter."""

    def _repr_png_(self) -> bytes:
        buffer = BytesIO()
        self.savefig(buffer, format='png')
        return buffer.getvalue()


class _Canvas:
    """Draw in pixel coordinates, with the origin at the top left of the diagram."""

    def __init__(self, width: int, height: int, output: str, scale: float, ax: Axes | None, name: str) -> None:
        self.svg = None
        if output == 'svg':
            self.svg = Drawing(name, size=(width * scale, height * scale), debug=False)
            self.svg.viewbox(0, 0, width, height)
            self.svg['font-family'] = 'DejaVu Sans, Arial, sans-serif'
            self.svg['role'] = 'img'
            self.svg.set_desc(title=name.removesuffix('.svg'))
            self.parent = self.svg
            self.result = self.svg
            return
        if ax is None:
            figure = _CircuitFigure(figsize=(width * scale / 100, height * scale / 100), dpi=100)
            FigureCanvasAgg(figure)
            ax = figure.add_axes((0, 0, 1, 1))
        self.ax = ax
        self.result = ax.figure
        ax.set(xlim=(0, width), ylim=(height, 0), aspect='equal')
        ax.set_axis_off()
        # Matplotlib stroke and font sizes are in points, including on supplied axes.
        self.pt = 72 / ax.figure.dpi * min(ax.bbox.width / width, ax.bbox.height / height)

    @contextmanager
    def group(self, title: str, **attributes: Any) -> Iterator[None]:
        """Keep SVG elements addressable and expose their semantics to readers."""
        if self.svg is None:
            yield
            return
        parent = self.parent
        group = self.svg.g()
        group.set_desc(title=title)
        for key, value in attributes.items():
            group['data-' + key] = str(value)
        parent.add(group)
        self.parent = group
        try:
            yield
        finally:
            self.parent = parent

    def line(
        self, x: float, y: float, end_x: float, end_y: float, color: str, width: float = 1.6, dash: bool = False
    ) -> None:
        self.path((x, y), (end_x, end_y), color=color, width=width, dash=dash)

    def path(
        self,
        *segments: tuple[float, ...],
        color: str = 'none',
        width: float = 0,
        fill: str = 'none',
        dash: bool = False,
    ) -> None:
        """Move to the first point, then draw lines, quadratic or cubic curves by point count."""
        if self.svg is not None:
            commands = {2: 'L', 4: 'Q', 6: 'C'}
            path = self.svg.path(
                stroke=color, stroke_width=width, fill=fill, stroke_linecap='round', stroke_linejoin='round'
            )
            for i, segment in enumerate(segments):
                path.push('M' if i == 0 else commands[len(segment)], *(round(x, 2) for x in segment))
            if fill != 'none':
                path.push('Z')
            if dash:
                path['stroke-dasharray'] = '3 5'
            self.parent.add(path)
        else:
            commands = {2: MplPath.LINETO, 4: MplPath.CURVE3, 6: MplPath.CURVE4}
            points, codes = [], []
            for i, segment in enumerate(segments):
                points.extend(zip(segment[::2], segment[1::2], strict=True))
                codes.extend([MplPath.MOVETO if i == 0 else commands[len(segment)]] * (len(segment) // 2))
            if fill != 'none':
                points.append(points[0])
                codes.append(MplPath.CLOSEPOLY)
            patch = PathPatch(
                MplPath(points, codes),
                edgecolor=color,
                facecolor=fill,
                lw=width * self.pt,
                joinstyle='round',
                capstyle='round',
                linestyle=(0, (2, 3)) if dash else 'solid',
            )
            self.ax.add_patch(patch)

    def rect(
        self, x: float, y: float, w: float, h: float, r: float, fill: str, edge: str = 'none', stroke: float = 0
    ) -> None:
        origin = (x - w / 2, y - h / 2)
        if self.svg is not None:
            self.parent.add(self.svg.rect(origin, (w, h), rx=r, fill=fill, stroke=edge, stroke_width=stroke))
        else:
            self.ax.add_patch(
                FancyBboxPatch(
                    origin,
                    w,
                    h,
                    boxstyle=f'round,pad=0,rounding_size={r}',
                    facecolor=fill,
                    edgecolor=edge,
                    lw=stroke * self.pt,
                )
            )

    def dot(self, x: float, y: float, r: float, fill: str, edge: str = 'none', stroke: float = 0) -> None:
        if self.svg is not None:
            self.parent.add(self.svg.circle((x, y), r, fill=fill, stroke=edge, stroke_width=stroke))
        else:
            self.ax.add_patch(Circle((x, y), r, facecolor=fill, edgecolor=edge, lw=stroke * self.pt))

    def text(
        self,
        x: float,
        y: float,
        value: str,
        color: str,
        size: float = 13,
        bold: bool = False,
        align: str = 'center',
        sub: str = '',
    ) -> None:
        weight = 'bold' if bold else 'normal'
        small = size * 0.75
        if self.svg is not None:
            anchor = {'left': 'start', 'center': 'middle', 'right': 'end'}[align]
            text = self.svg.text(
                value, insert=(x, y + size * 0.345), text_anchor=anchor, fill=color, font_size=size, font_weight=weight
            )
            if sub:
                text.add(TSpan(sub, dy=[size * 0.22], font_size=small, font_weight='normal'))
            self.parent.add(text)
        else:
            if sub:
                # Anchor both runs at their shared boundary, including two-letter bases such as BS.
                x += len(value) * size * 0.38 - len(sub) * small * 0.31
                align = 'right'
                self.text(x + 0.3, y + size * 0.29, sub, color, small, align='left')
            self.ax.text(
                x,
                y,
                value,
                va='center',
                ha=align,
                fontsize=size * self.pt,
                color=color,
                family='DejaVu Sans',
                weight=weight,
                parse_math=False,
                usetex=False,
            )


class _Color(NamedTuple):
    ink: str
    edge: str
    fill: str


_COLORS = {
    'active': _Color('#174f97', '#417bc1', '#e9f2ff'),
    'passive': _Color('#075f68', '#20858b', '#def6f3'),
    'nonlinear': _Color('#673b9f', '#8758b7', '#f3edff'),
    'loss': _Color('#904200', '#b45e15', '#fff1df'),
    'read': _Color('#104880', '#4376a7', '#e5f2ff'),
}
_WIRE, _MUTED, _PAPER = '#5f7a96', '#506c85', '#ffffff'


def _width(value: str, size: float) -> int:
    # Allow for font fallback when an SVG is opened on another machine.
    def advance(char: str) -> float:
        if char in '. /ilI·-':
            return 0.38
        if char in 'MWmw' or east_asian_width(char) in ('F', 'W'):
            return 1.04
        if char in '−=':
            return 0.85
        return 0.8 if char.isupper() else 0.66

    return math.ceil(sum(map(advance, value)) * size)


def _title(label: str) -> tuple[str, str]:
    if label in ('Rx', 'Ry', 'Rz', 'Rxx', 'Ryy', 'Rzz', 'Rxy', 'S2') or label.startswith('U') and label[1:].isdigit():
        return label[:1], label[1:]
    if label in ('BSθ', 'BSφ'):
        return label[:2], label[2:]
    return label, ''


@dataclass(frozen=True)
class _Box:
    """Bounds of the face, horizontal pitch and optional waveguide bend."""

    width: int
    height: int
    pitch: int
    bend: int = 0


def _meter(c: _Canvas, x: float, y: float, width: float, height: float, label: str) -> None:
    color = _COLORS['read']
    r = height / 2
    left, right = x - width / 2, x + width / 2
    top, bottom = y - r, y + r
    k = 0.5523 * r
    c.path(
        (left + 5, top),
        (right - r, top),
        (right - r + k, top, right, y - k, right, y),
        (right, y + k, right - r + k, bottom, right - r, bottom),
        (left + 5, bottom),
        (left, bottom, left, bottom - 5),
        (left, top + 5),
        (left, top, left + 5, top),
        color=color.edge,
        width=1.25,
        fill=color.fill,
    )
    cx, cy = left + 15, y + 3
    c.path((cx - 8, cy), (cx - 8, cy - 10.7, cx + 8, cy - 10.7, cx + 8, cy), color=color.ink, width=1.7)
    c.line(cx, cy, cx + 5, cy - 8, color.ink, 1.7)
    c.dot(cx, cy, 1.85, color.ink)
    if label:
        c.text((cx + 6 + right) / 2, y, label, color.ink, 11.8 if height < 30 else 12.6, True)


@dataclass(frozen=True)
class _Symbol:
    """A drawing instruction. Controls precede targets in the original port order."""

    label: str
    wires: tuple[int, ...]
    params: tuple[str, ...] = ()
    family: str = 'active'
    kind: str = 'gate'
    ncontrol: int = 0
    condition: bool = False
    numbered: bool = False

    @property
    def caption(self) -> str:
        """Return the text equivalent of the gate."""
        return ' '.join((self.label, *self.params))

    def box(self, rows: dict[int, int], dense: bool) -> _Box:
        """Measure the face and horizontal space reserved for this operation."""
        if self.kind == 'barrier':
            return _Box(0, 0, 16)
        if self.kind in ('not', 'swap'):
            return _Box(0, 26, 49 if dense else 65)
        ps = 11.6 if dense else 12.4
        if self.kind == 'meter':
            width = max(48, _width((self.params or (self.label,))[0], ps) + 40)
            return _Box(width, 26 if dense else 30, width + 15)
        title, sub = _title(self.label)
        pad = 12 if dense else 16
        font = (13.5 if dense else 15) - (0.9 if len(title) > 4 else 0)
        minimum = 32 if dense else 38
        if len(self.wires) - self.ncontrol > 1:
            minimum = 40 if dense else 46
        width = max(minimum, _width(title, font) + _width(sub, font * 0.75) + pad)
        for value in self.params:
            width = max(width, _width(value, ps) + pad)
        height = 25 if dense else 29
        if self.params:
            height = (23 if dense else 25) + len(self.params) * (14 if dense else 15)
        return _Box(width, height, width + (15 if dense else 26))

    def _tag(self, c: _Canvas, box: _Box, x: float, y: float, dense: bool) -> None:
        color = _COLORS[self.family]
        c.rect(x, y, box.width, box.height, 5 if dense else 6, color.fill, color.edge, 1.22)
        label, sub = _title(self.label)
        size = (13.5 if dense else 15) - (0.9 if len(label) > 4 else 0)
        pitch = 14 if dense else 15
        top = y - len(self.params) * pitch / 2
        c.text(x, top - bool(sub), label, color.ink, size, True, sub=sub)
        for i, value in enumerate(self.params):
            c.text(x, top + (i + 1) * pitch + 1, value, color.ink, 11.6 if dense else 12.4)

    def _ports(self, c: _Canvas, x: float, targets: list[float], dense: bool) -> None:
        color = _COLORS[self.family]
        size = (18 if self.numbered else 13) - (2 if dense else 0)
        for i, y in enumerate(targets):
            wire = self.wires[self.ncontrol + i]
            title = f'Port {i}' if self.numbered else f'Wire {wire}'
            with c.group(title, port=i, wire=wire):
                c.rect(x, y, size, size, 4 if self.numbered else 3, _PAPER, color.edge, 1.45)
                if self.numbered:
                    c.text(x, y, str(i), color.ink, 11 if dense else 12, True)

    def draw(self, c: _Canvas, box: _Box, x: float, ys: list[float], gap: int, dense: bool) -> None:
        """Draw the operation at its assigned column and rows in port order."""
        if self.kind == 'barrier':
            c.line(x, min(ys) - 10, x, max(ys) + 10, '#8ca7bd', 1.4, True)
        elif self.kind == 'meter':
            _meter(c, x, ys[0], box.width, box.height, (self.params or (self.label,))[0])
        elif len(ys) == 1:
            self._tag(c, box, x, ys[0], dense)
        else:
            self._connected(c, box, x, ys, gap, dense)

    def _connected(self, c: _Canvas, box: _Box, x: float, ys: list[float], gap: int, dense: bool) -> None:
        color = _COLORS[self.family]
        ink = color.ink if self.family == 'active' else color.edge
        c.line(x, min(ys), x, max(ys), ink, 1.75, self.condition)
        for y in ys[: self.ncontrol]:
            if self.condition:
                _meter(c, x, y, 30, 26, '')
            else:
                c.dot(x, y, 4.1 if dense else 4.7, ink)
        targets = ys[self.ncontrol :]
        if self.kind == 'not':
            r = 9 if dense else 10.5
            for y in targets:
                c.dot(x, y, r, _PAPER, ink, 1.8)
                c.line(x - r, y, x + r, y, ink, 1.7)
                c.line(x, y - r, x, y + r, ink, 1.7)
        elif self.kind == 'swap':
            for y in targets:
                for sign in (-1, 1):
                    c.line(x - 6.6, y + sign * 6.6, x + 6.6, y - sign * 6.6, ink, 2)
        elif len(targets) == 1:
            self._tag(c, box, x, targets[0], dense)
        else:
            self._ports(c, x, targets, dense)
            # Put the label in a gap, clear of ports, bystanders and intermediate controls.
            lower = min(targets)
            slots = round((max(targets) - lower) / gap)
            middle = lower + ((slots - 1) // 2 + 0.5) * gap
            self._tag(c, box, x, middle, dense)


@dataclass(frozen=True)
class _Step:
    """Column range, fresh ports and gates in circuit order for one time bin."""

    start: int
    stop: int
    spatial: tuple[int, ...]
    gates: tuple[_Symbol, ...]


class _Layout:
    """Pack disjoint spans together while preserving order along every wire."""

    def __init__(
        self,
        order: list[int],
        prefix: str,
        gates: Iterable[_Symbol],
        measurements: Iterable[_Symbol],
        *,
        depth: list[int] | None = None,
        loops: tuple[tuple[int, ...], ...] = (),
        plot_barriers: bool = True,
    ) -> None:
        self.order = order
        self.prefix = prefix
        self.row = {wire: i for i, wire in enumerate(order)}
        self.loops = loops
        self.columns: list[list[_Symbol]] = []
        self.steps: list[_Step] = []
        self.active: dict[int, tuple[int, int]] = {}
        self.depth = [0] * len(order) if depth is None else [depth[wire] for wire in order]
        start = loss_col = 0
        step_gates = []
        for gate in gates:
            if gate.kind == 'step':
                # Synchronize the next bin without adding an empty drawing column.
                stop = len(self.columns)
                self.steps.append(_Step(start, stop, gate.wires, tuple(step_gates)))
                self.active.update(dict.fromkeys(gate.wires, (start, stop)))
                start = loss_col = stop
                step_gates = []
                continue
            if loops:
                step_gates.append(gate)
            if loops and gate.kind == 'loss':
                # Line up an independent spatial loss with the loop loss for comparison.
                loss_col = self._place(gate, loss_col)
            elif gate.kind == 'barrier' and not plot_barriers:
                # Hiding a barrier must not move later gates ahead of it.
                rows = [self.row[w] for w in gate.wires]
                col = max((self.depth[i] for i in rows), default=0)
                for i in rows:
                    self.depth[i] = col
            else:
                self._place(gate, start)
        # Terminals belong to one readout column even on short or otherwise idle wires.
        self.readout = len(self.columns)
        for meter in measurements:
            self._place(meter, self.readout)
        if depth is not None:
            for i, wire in enumerate(order):
                depth[wire] = self.depth[i]

    def _place(self, gate: _Symbol, start: int = 0) -> int:
        if not gate.wires:
            return start
        rows = [self.row[wire] for wire in gate.wires]
        span = slice(min(rows), max(rows) + 1)
        col = max(start, max(self.depth[span]))
        # Reserve the full vertical connector, including rails that pass underneath.
        self.depth[span] = [col + 1] * (span.stop - span.start)
        while len(self.columns) <= col:
            self.columns.append([])
        self.columns[col].append(gate)
        return col

    def time_bins(self) -> Iterator[_Layout]:
        """Keep loop rows fixed and replace each spatial port with the current bin's global wire."""
        first = self.steps[0].spatial
        nrows = sum(map(len, self.loops)) + len(first)
        meters = defaultdict(list)
        for column in self.columns[self.readout :]:
            for meter in column:
                start, _ = self.active[meter.wires[0]]
                meters[start].append(meter)
        for step in self.steps:
            ports = dict(zip(first, step.spatial, strict=True))
            order = [ports.get(w, w) for w in self.order[:nrows]]
            yield _Layout(order, self.prefix, step.gates, meters[step.start], loops=self.loops)

    def time_spans(self, a: int, b: int) -> Iterator[tuple[int, int, int]]:
        """Yield time labels and their visible column spans within a multi-step panel."""
        if len(self.steps) > 1:
            for i, step in enumerate(self.steps):
                if step.start < b and step.stop > a:
                    yield i, max(a, step.start), min(b, step.stop)

    def panels(self, widths: list[int], fold: int | None) -> list[tuple[int, int]]:
        """Return half-open column ranges that fit a panel."""
        if fold is not None and (isinstance(fold, bool) or not isinstance(fold, int) or fold < 1 and fold != -1):
            raise ValueError('fold must be a positive integer, -1 or None')
        n = len(widths)
        if n == 0 or fold == -1:
            return [(0, n)]
        if fold is not None:
            return [(i, min(i + fold, n)) for i in range(0, n, fold)]
        blocks = []
        start = 0
        while start < n:
            stop = start + 1
            width = widths[start]
            while stop < n and width + widths[stop] <= _WRAP_WIDTH:
                width += widths[stop]
                stop += 1
            if stop < n and stop == self.readout and stop > start + 1:
                stop -= 1
            blocks.append((start, stop))
            start = stop
        return blocks

    def text(self, fold: int | None) -> str:
        """Render the same placement as a monospaced Unicode circuit."""
        columns = []
        widths = []
        for gates in self.columns:
            cells = [''] * len(self.order)
            for gate in gates:
                rows = [self.row[w] for w in gate.wires]
                for i in range(min(rows), max(rows) + 1):
                    cells[i] = '│'
                for port, row in enumerate(rows):
                    if gate.kind == 'barrier':
                        mark = '┊'
                    elif port < gate.ncontrol:
                        mark = '[M]' if gate.condition else '●'
                    elif gate.kind == 'not':
                        mark = '⊕'
                    elif gate.kind == 'swap':
                        mark = '×'
                    else:
                        index = f'{port - gate.ncontrol}:' if gate.numbered and len(rows) - gate.ncontrol > 1 else ''
                        mark = f'[{index}{gate.caption}]'
                    cells[row] = mark
            width = max(map(len, cells)) + 2
            widths.append(width)
            columns.append([cell.center(width, '─') for cell in cells])
        if len(self.steps) > 1 and fold is None and sum(widths) * 10 > _WRAP_WIDTH:
            return '\n\n'.join(f'{_time_label(i)}\n{layout.text(fold)}' for i, layout in enumerate(self.time_bins()))
        panels = self.panels([w * 10 for w in widths], fold)
        lines = []
        digits = len(str(max(self.order, default=0)))
        brackets = {}
        for loop in self.loops:
            marks = '─' if len(loop) == 1 else '┌' + '│' * (len(loop) - 2) + '└'
            brackets.update({w: f' {mark} ' for w, mark in zip(loop, marks, strict=True)})
            brackets[loop[0]] = _period_label(len(loop)) + brackets[loop[0]]
        gutter = max(map(len, brackets.values()), default=0)
        for a, b in panels:
            if lines:
                lines.append('')
            labels = ''.join(_time_label(i).ljust(sum(widths[j:k])) for i, j, k in self.time_spans(a, b))
            if labels:
                lines.append(' ' * (gutter + digits + 3) + labels.rstrip())
            for i, wire in enumerate(self.order):
                line = ''.join(col[i] for col in columns[a:b]) or '──'
                prefix = brackets.get(wire, '').rjust(gutter)
                lines.append(f'{prefix}{self.prefix}{wire:<{digits}}: {line}')
        return '\n'.join(lines)


class _Grid:
    """Measure the symbols in one wire order, which may span several rows of panels."""

    def __init__(self, layout: _Layout, dense: bool, fold: int | None, step: int | None = None) -> None:
        self.layout = layout
        self.step = step
        self.boxes = {gate: gate.box(layout.row, dense) for col in layout.columns for gate in col}
        self.widths = [max((self.boxes[g].pitch for g in col), default=48) for col in layout.columns]
        self.panels = layout.panels(self.widths, fold)
        # A manual wrap may leave just a thin barrier under a time label.
        for a, b in self.panels:
            for i, start, stop in layout.time_spans(a, b):
                self.widths[start] += max(0, _width(_time_label(i), 13) + 12 - sum(self.widths[start:stop]))
        if len(self.panels) > 1 and fold is not None and not layout.steps:
            # Repeated columns use the widest face in any panel.
            pitches = [max(self.widths[j::fold]) for j in range(fold)]
            self.widths = [pitches[j % fold] for j in range(len(self.widths))]


def _time_grids(layout: _Layout) -> list[_Grid]:
    """Align repeated operations even when a coupler changes between adjacent and distant ports."""
    grids = [_Grid(part, True, None, i) for i, part in enumerate(layout.time_bins())]
    if len({len(grid.widths) for grid in grids}) == 1:
        pitches = [max(column) for column in zip(*(g.widths for g in grids), strict=True)]
        if sum(pitches) <= _WRAP_WIDTH:
            for grid in grids:
                grid.widths = pitches
    return grids


def _spacing(grids: list[_Grid], dense: bool) -> tuple[int, int, int]:
    """Return the common row pitch and top and bottom margins."""
    labels = any(g.params and g.kind != 'meter' for grid in grids for g in grid.boxes)
    gap = (57 if labels else 42) if dense else (80 if labels else 54)
    padding = 26 if dense else 35
    has_loop = False
    for grid in grids:
        for gate, box in grid.boxes.items():
            multi = len(gate.wires) - gate.ncontrol > 1 and not box.bend
            clearance = 9
            if multi and gate.condition:
                clearance = 30
            elif multi and gate.kind != 'swap':
                # The gate face sits halfway between rows, clear of both port boxes.
                clearance = 23 if gate.numbered else 17
            gap = max(gap, box.height + clearance)
            padding = max(padding, box.height // 2 + 9)
            has_loop |= gate.kind == 'loop'
    if has_loop:
        return max(gap, 92), max(padding, 65), padding
    return gap, padding, padding


def _loop_brackets(c: _Canvas, layout: _Layout, x: int, rows: dict[int, float]) -> None:
    for loop in layout.loops:
        top, bottom = rows[loop[0]] - 11, rows[loop[-1]] + 11
        period = _period_label(len(loop))
        with c.group(f'Delay {period}', period=len(loop), loop=','.join(map(str, loop))):
            c.path((x + 7, top), (x, top), (x, bottom), (x + 7, bottom), color='#68a9ad', width=1.45)
            c.text(x - 9, (top + bottom) / 2, period, _COLORS['passive'].ink, 13, True, 'right')


def _time_header(c: _Canvas, step: int, left: int, right: int, top: int) -> None:
    c.text(left + 4, top + 15, _time_label(step), '#285d91', 13, True, 'left')
    c.line(left, top + 30, right, top + 30, '#cedfeb', 1)


def _timeline(c: _Canvas, layout: _Layout, a: int, b: int, edges: dict[int, int], top: int, bottom: int) -> None:
    for i, start, stop in layout.time_spans(a, b):
        left, right = edges[start], edges[stop]
        with c.group(_time_label(i), step=i):
            _time_header(c, i, left + 3, right - 3, top)
            if stop < min(b, layout.readout):
                c.line(right, top + 35, right, bottom, '#9ab2c6', 1, True)


def _wires(
    c: _Canvas,
    layout: _Layout,
    a: int,
    b: int,
    rows: dict[int, float],
    centers: dict[int, float],
    boxes: dict[_Symbol, _Box],
    edges: dict[int, int],
    label_x: float,
    right: int,
    dense: bool,
) -> None:
    left = edges[a]
    holes = {wire: [] for wire in rows}
    endpoints = dict.fromkeys(rows, right)
    for j in range(a, b):
        x = centers[j]
        for gate in layout.columns[j]:
            box = boxes[gate]
            if gate.kind == 'meter':
                endpoints[gate.wires[0]] = x
            elif box.bend:
                reach = box.width / 2 + box.bend
                for wire in gate.wires:
                    holes[wire].append((x - reach, x + reach))
            elif len(gate.wires) > 1 and gate.kind != 'barrier':
                span = [layout.row[w] for w in gate.wires]
                for wire in layout.order[min(span) : max(span) + 1]:
                    if wire not in gate.wires:
                        holes[wire].append((x - 4.5, x + 4.5))
    loop_wires = {wire for loop in layout.loops for wire in loop}
    for wire, y in rows.items():
        ink = _COLORS['passive'].ink if wire in loop_wires else _MUTED
        c.text(label_x, y - 1, layout.prefix, ink, 14 if dense else 15, sub=str(wire))
        start = left
        entry, exit_ = left, right
        if wire in layout.active:
            first, stop = layout.active[wire]
            entry = edges.get(first, left if first < a else right)
            exit_ = edges.get(stop, left if stop <= a else right)
        if a:
            c.line(left - 12, y, left - 2, y, _WIRE, 1.45, True)
        for x1, x2 in [*holes[wire], (endpoints[wire], right)]:
            if start < entry:
                c.line(start, y, min(entry, x1), y, '#d2dfeb', 1)
            if max(start, entry) < min(exit_, x1):
                c.line(max(start, entry), y, min(exit_, x1), y, _WIRE, 1.5 if dense else 1.65)
            if x1 > exit_:
                c.line(max(start, exit_), y, x1, y, '#92a9bf', 1.32)
            start = x2
        if b < len(layout.columns):
            c.line(right + 3, y, right + 16, y, _WIRE, 1.45, True)


def _draw_gate(
    c: _Canvas, gate: _Symbol, col: int, box: _Box, x: float, ys: list[float], gap: int, dense: bool
) -> None:
    wires = ','.join(map(str, gate.wires))
    title = f'{gate.caption} ({wires})'
    with c.group(title, op=gate.label, wires=wires, col=col, kind=gate.kind, controls=gate.ncontrol):
        gate.draw(c, box, x, ys, gap, dense)


def _render(
    layout: _Layout, output: str, fold: int | None, scale: float, ax: Axes | None, name: str
) -> Drawing | Figure | str:
    """Render text or draw aligned panels using the same wire order and column assignments."""
    if output not in ('svg', 'mpl', 'text'):
        raise ValueError("output must be 'svg', 'mpl' or 'text'")
    if ax is not None and output != 'mpl':
        raise ValueError("ax requires output='mpl'")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('scale must be finite and positive')
    if output == 'text':
        return layout.text(fold)

    dense = len(layout.order) > 8 or len(layout.columns) > 10 or bool(layout.steps)
    full = _Grid(layout, dense, fold)
    timed = len(layout.steps) > 1
    # Keep small circuits continuous. When wrapping, omit ports belonging to other time bins.
    tiled = timed and fold is None and len(full.panels) > 1
    grids = _time_grids(layout) if tiled else [full]
    panels = [(grid, a, b) for grid in grids for a, b in grid.panels]
    folded = any(len(grid.panels) > 1 for grid in grids)
    gap, above, padding = _spacing(grids, dense)
    labels = 48 + max(0, len(str(max(layout.order, default=0))) - 1) * 8
    period = max(map(len, layout.loops), default=0)
    gutter = 44 + 9 * (len(str(period)) - 1) if period else 0
    head = 27 * folded + 32 * timed
    block = head + above + max(0, len(grids[0].layout.order) - 1) * gap + padding
    span = max(74, max(sum(grid.widths[a:b]) for grid, a, b in panels))
    cell = gutter + labels + span + (37 if folded else 16)
    across = 1
    if tiled and not folded:
        across = min(len(panels), max(1, (_WRAP_WIDTH + gutter + labels + 16) // cell))
    width = across * cell
    height = math.ceil(len(panels) / across) * (block + 14) - 14
    c = _Canvas(width, height, output, scale, ax, name)
    c.rect(width / 2, height / 2, width, height, 0, _PAPER)
    offset = 0
    for i, (grid, a, b) in enumerate(panels):
        current = grid.layout
        row, column = divmod(i, across)
        x = column * cell
        top = row * (block + 14)
        left = x + gutter + labels + 12 * folded
        edges = {a: left}
        for j in range(a, b):
            edges[j + 1] = edges[j] + grid.widths[j]
        centers = {j: (edges[j] + edges[j + 1]) / 2 for j in range(a, b)}
        rows = {w: top + head + above + k * gap for k, w in enumerate(current.order)}
        if row and not column:
            c.line(1, top - 7, width - 1, top - 7, '#dce7f0', 1)
        if column:
            c.line(x, top + 5, x, top + block - 5, '#dce7f0', 1)
        if folded:
            c.text(left, top + 14, f'{a + 1}–{b}', _MUTED, 12, True, 'left')
            c.text(width - 14, top + 14, f'{i + 1} / {len(panels)}', _MUTED, 12, align='right')
        group = c.group(_time_label(grid.step), step=grid.step) if grid.step is not None else nullcontext()
        with group:
            if grid.step is not None:
                _time_header(c, grid.step, left, left + span, top + 27 * folded)
            elif timed:
                _timeline(c, current, a, b, edges, top + 27 * folded, top + block - 5)
            _loop_brackets(c, current, x + gutter - 6, rows)
            _wires(c, current, a, b, rows, centers, grid.boxes, edges, x + gutter + labels / 2, left + span, dense)
            for j in range(a, b):
                for gate in current.columns[j]:
                    ys = [rows[w] for w in gate.wires]
                    _draw_gate(c, gate, offset + j, grid.boxes[gate], centers[j], ys, gap, dense)
        if b == len(current.columns):
            offset += b
    return c.result


def _resolve_output(output: str | None, filename: str | PathLike[str] | None, ax: Axes | None) -> str:
    """Use a figure by default and preserve native SVG and text exports by suffix."""
    if output is not None:
        return output
    if filename is None or ax is not None:
        return 'mpl'
    return {'.svg': 'svg', '.txt': 'text'}.get(Path(filename).suffix.lower(), 'mpl')


def _save(drawing: Drawing | Figure | str, filename: str | PathLike[str]) -> None:
    """Save a drawing in its selected format."""
    path = Path(filename)
    if isinstance(drawing, Drawing):
        if path.suffix and path.suffix.lower() != '.svg':
            raise ValueError("output='svg' requires a .svg filename or a path without an extension")
        drawing.saveas(str(filename))
    elif isinstance(drawing, Figure):
        # Use PNG even if the user's Matplotlib configuration defaults to a vector format.
        drawing.savefig(path if path.suffix else path.with_suffix('.png'))
    else:
        path.write_text(drawing + '\n', encoding='utf-8')


_LABELS = {
    g.Hadamard: 'H',
    g.Identity: 'I',
    g.PauliX: 'X',
    g.PauliY: 'Y',
    g.PauliZ: 'Z',
    g.SGate: 'S',
    g.SDaggerGate: 'S†',
    g.TGate: 'T',
    g.TDaggerGate: 'T†',
    g.PhaseShift: 'P',
    g.U3Gate: 'U3',
    g.ReconfigurableBeamSplitter: 'RBS',
    g.ImaginarySwap: 'iSWAP',
    g.WireCut: 'Cut',
}


def _qubit_parameters(op: Operation, mode: str) -> tuple[str, ...]:
    if mode == 'off':
        return ()
    if isinstance(op, Channel):
        prob = op.prob.flatten()
        if isinstance(op, Pauli):
            return _parameters(mode, px=prob[1], py=prob[2], pz=prob[3])
        if isinstance(op, GeneralizedAmplitudeDamping):
            return _parameters(mode, p=prob[0], rate=prob[1])
        return _parameters(mode, p=prob[0])
    if isinstance(op, g.HamiltonianGate):
        return _parameters(mode, t=-op.t if op.inv_mode else op.t)
    if isinstance(op, g.U3Gate):
        if op.inv_mode:
            return _parameters(mode, θ=-op.theta, φ=-op.lambd, λ=-op.phi)
        return _parameters(mode, θ=op.theta, φ=op.phi, λ=op.lambd)
    if isinstance(op, (g.ParametricSingleGate, g.ParametricDoubleGate)):
        return _parameters(mode, θ=-op.theta if op.inv_mode else op.theta)
    return ()


def _qubit_symbols(op: Operation, mode: str, parent: Gate | None = None) -> Iterator[_Symbol]:
    # Combined gates can be remapped as a whole without changing the child modules.
    source = parent if parent is not None else op
    wires = tuple(source.wires)
    controls = tuple(source.controls) if isinstance(source, Gate) else ()
    conditional = isinstance(source, Gate) and source.condition
    if isinstance(op, g.CombinedSingleGate):
        for child in op.gates:
            yield from _qubit_symbols(child, mode, source)
        return
    if isinstance(op, g.Reset):
        for wire in wires:
            yield _Symbol('Reset', (wire,))
        return
    if isinstance(op, g.Barrier) and not isinstance(op, g.WireCut):
        yield _Symbol('Barrier', wires, kind='barrier')
        return

    label = _LABELS.get(type(op), op.name or type(op).__name__)
    kind = 'gate'
    if isinstance(op, (g.CNOT, g.Toffoli)):
        controls += wires[:-1]
        wires = wires[-1:]
    if isinstance(op, (g.PauliX, g.CNOT, g.Toffoli)) and controls:
        label = {1: 'CNOT', 2: 'Toffoli'}.get(len(controls), 'MCX')
        kind = 'not'
    elif isinstance(op, (g.Swap, g.Fredkin)):
        if isinstance(op, g.Fredkin):
            controls += wires[:1]
            wires = wires[1:]
        label = 'CSWAP' if controls else 'SWAP'
        kind = 'swap'
    elif isinstance(op, g.ProjectionJ):
        label = 'J-' + op.plane.upper()
    elif isinstance(op, g.ArbitraryGate):
        if op.inv_mode:
            label = label.removesuffix('_dagger')
        label = {'uany': 'U', 'UAnyGate': 'U', 'HamiltonianGate': 'Ham', 'hamiltonian': 'Ham'}.get(label, label)
        if op.inv_mode and (not isinstance(op, g.HamiltonianGate) or mode == 'off'):
            label += '†'
    elif isinstance(op, GeneralizedAmplitudeDamping):
        label = 'GAD'
    yield _Symbol(
        label,
        controls + wires,
        _qubit_parameters(op, mode),
        family='loss' if isinstance(op, Channel) else 'active',
        kind=kind,
        ncontrol=len(controls),
        condition=conditional,
        numbered=isinstance(op, (g.ArbitraryGate, g.Move, g.ReconfigurableBeamSplitter)),
    )


@torch.no_grad()
def _draw_qubit(
    circuit: QubitCircuit,
    *,
    output: str | None,
    filename: str | PathLike[str] | None,
    show_params: bool | str,
    fold: int | None,
    scale: float,
    ax: Axes | None,
    reverse_bits: bool,
    idle_wires: bool,
    plot_barriers: bool,
) -> Figure | Drawing | str:
    """Draw the current gate buffers without running the circuit or exporting QASM."""
    output = _resolve_output(output, filename, ax)
    mode = _parameter_mode(show_params)
    gates = [symbol for op in circuit.operators for symbol in _qubit_symbols(op, mode)]
    order = list(range(circuit.nqubit))
    if not idle_wires:
        used = set(circuit.wires_measure)
        used.update(w for gate in gates if gate.kind != 'barrier' for w in gate.wires)
        order = sorted(used)
        gates = [
            replace(gate, wires=tuple(w for w in gate.wires if w in used)) if gate.kind == 'barrier' else gate
            for gate in gates
        ]
    if reverse_bits:
        order.reverse()
    meters = [_Symbol('M', (w,), ('Z',), 'read', 'meter') for w in circuit.wires_measure]
    layout = _Layout(order, 'q', gates, meters, plot_barriers=plot_barriers)
    drawing = _render(layout, output, fold, scale, ax, (circuit.name or 'circuit') + '.svg')
    if filename is not None:
        _save(drawing, filename)
    return drawing
