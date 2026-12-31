"""The single DeepQuantum visual style for qubits and optical modes."""

import math
from dataclasses import dataclass
from typing import NamedTuple
from unicodedata import east_asian_width

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from svgwrite import Drawing

from .canvas import Canvas
from .layout import Layout, Symbol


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


def _loop_labels(gate: Symbol) -> tuple[str, str]:
    caption = gate.label + (' · ' + '  '.join(gate.params) if gate.params else '')
    extra = ' · '.join(
        ' '.join(g.params) if g.kind == 'loss' and len(gate.inner) == 1 else g.caption for g in gate.inner
    )
    return caption, extra


@dataclass(frozen=True)
class _Box:
    """Bounds of the face, horizontal pitch and optional waveguide bend."""

    width: int
    height: int
    pitch: int
    bend: int = 0


def _box(gate: Symbol, layout: Layout, dense: bool) -> _Box:
    title, sub = _title(gate.label)
    ps = 11.6 if dense else 12.4
    pad = 12 if dense else 16
    font = (13.5 if dense else 15) - (0.9 if len(title) > 4 else 0)
    minimum = 32 if dense else 38
    if len(gate.wires) - gate.ncontrol > 1:
        minimum = 40 if dense else 46
    width = max(minimum, _width(title, font) + _width(sub, font * 0.75) + pad)
    for value in gate.params:
        width = max(width, _width(value, ps) + pad)
    height = 25 if dense else 29
    if gate.params:
        height = (23 if dense else 25) + len(gate.params) * (14 if dense else 15)
    margin = 15 if dense else 26
    if gate.kind in ('barrier', 'step'):
        return _Box(0, 0, 16 if gate.kind == 'barrier' else 42)
    if gate.kind == 'meter':
        width = max(48, _width((gate.params or (gate.label,))[0], ps) + 40)
        return _Box(width, 26 if dense else 30, width + 15)
    if gate.kind == 'loop':
        caption, extra = _loop_labels(gate)
        width = max(_width(caption, ps), 54 + _width(extra, ps))
        return _Box(width, 68, width + 18)
    if gate.kind == 'loss':
        return _Box(width, 42 if gate.params else 29, max(48, width + 6) if gate.params else 49)
    if gate.kind in ('not', 'swap'):
        return _Box(0, 26, 49 if dense else 65)
    if gate.kind == 'coupler':
        a, b = gate.wires
        if abs(layout.row[a] - layout.row[b]) == 1:
            bend = (16 if gate.params else 11) if dense else 25
            margin = 21 if not gate.phase and layout.row[a] > layout.row[b] else 6
            return _Box(width, height, width + 2 * (bend + margin), bend)
    return _Box(width, height, width + margin)


def _tag(c: Canvas, gate: Symbol, box: _Box, x: float, y: float, dense: bool) -> None:
    color = _COLORS[gate.family]
    c.rect(x, y, box.width, box.height, 5 if dense else 6, color.fill, color.edge, 1.22)
    label, sub = _title(gate.label)
    size = (13.5 if dense else 15) - (0.9 if len(label) > 4 else 0)
    pitch = 14 if dense else 15
    top = y - len(gate.params) * pitch / 2
    c.text(x, top - bool(sub), label, color.ink, size, True, sub=sub)
    for i, value in enumerate(gate.params):
        c.text(x, top + (i + 1) * pitch + 1, value, color.ink, 11.6 if dense else 12.4)


def _phase(c: Canvas, gate: Symbol, x: float, y: float, offset: float) -> None:
    if gate.phase:
        side = 'in' if gate.phase < 0 else 'out'
        with c.group(f'φ · {side}', phase=side, wire=gate.wires[0]):
            c.rect(x + gate.phase * offset, y, 8, 5, 2.5, _COLORS['passive'].ink)


def _port(c: Canvas, gate: Symbol, i: int, x: float, y: float, dense: bool) -> None:
    color = _COLORS[gate.family]
    d = 16 if dense else 18
    with c.group(f'Port {i}', port=i, wire=gate.wires[gate.ncontrol + i]):
        c.rect(x, y, d, d, 4, _PAPER, color.edge, 1.45)
        c.text(x, y, str(i), color.ink, 11 if dense else 12, True)


def _coupler(c: Canvas, gate: Symbol, box: _Box, x: float, ys: list[float], dense: bool) -> None:
    middle = sum(ys) / 2
    reach = box.width / 2 + box.bend
    for y in ys:
        goal = middle + math.copysign(min(7.5, box.height / 4), y - middle)
        for sign in (-1, 1):
            start, end = x + sign * reach, x + sign * box.width / 2
            curve = (start - sign * box.bend * 0.53, y, end + sign * box.bend / 2, goal, end, goal)
            c.path((start, y), curve, color=_COLORS['passive'].edge, width=1.75 if dense else 1.95)
    _phase(c, gate, x, ys[0], reach + 1)
    # An MZI already marks port zero. A reversed BS needs an explicit cue on the input rails.
    if not gate.phase and ys[0] > ys[1]:
        for i, y in enumerate(ys):
            _port(c, gate, i, x - reach - 9, y, dense)
    _tag(c, gate, box, x, middle, dense)


def _meter(c: Canvas, x: float, y: float, width: float, height: float, label: str) -> None:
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


def _radiation(c: Canvas, x: float, y: float, scale: float) -> None:
    def point(u: float, v: float) -> tuple[float, float]:
        return x + (u + v) * scale / math.sqrt(2), y + (v - u) * scale / math.sqrt(2)

    color = _COLORS['loss'].edge
    wave = [0, 0, -1.5, 1.9, -2.9, 3.2, -3.2, 2.9, -1.9, 1.5, 0]
    c.path(*(point(2 * i, v) for i, v in enumerate(wave)), point(25.5, 0), color=color, width=1.8 * scale)
    c.path(point(23.6, -3.4), point(31.2, 0), point(23.6, 3.4), point(24.5, 0), fill=color)


def _loop(c: Canvas, gate: Symbol, x: float, y: float, dense: bool) -> None:
    color = _COLORS['passive']
    caption, extra = _loop_labels(gate)
    size = 11.6 if dense else 12.4
    cx, cy = x - (_width(extra, size) + 8) / 2 if extra else x, y - 19
    c.dot(cx, cy, 19, color.fill, color.edge, 1.75)
    c.path((cx + 3.6, cy - 22.4), (cx - 4.4, cy - 19), (cx + 3.6, cy - 15.6), fill=color.ink)
    c.text(cx, cy, f'N={gate.ntau}', color.ink, min(12.5, 43 / len(f'N={gate.ntau}')), True)
    if any(op.kind == 'loss' for op in gate.inner):
        _radiation(c, cx + 13.4, cy - 13.4, 0.78)
    if extra:
        c.text(cx + 26, cy, extra, _COLORS['loss'].ink, size, align='left')
    c.text(x, y + 15, caption, color.ink, size)


def _connected(c: Canvas, gate: Symbol, box: _Box, x: float, ys: list[float], gap: int, dense: bool) -> None:
    color = _COLORS[gate.family]
    ink = color.ink if gate.family == 'active' else color.edge
    c.line(x, min(ys), x, max(ys), ink, 1.75, gate.condition)
    for y in ys[: gate.ncontrol]:
        if gate.condition:
            _meter(c, x, y, 30, 26, '')
        else:
            c.dot(x, y, 4.1 if dense else 4.7, ink)
    targets = ys[gate.ncontrol :]
    for i, y in enumerate(targets):
        if gate.kind == 'not':
            r = 9 if dense else 10.5
            c.dot(x, y, r, _PAPER, ink, 1.8)
            c.line(x - r, y, x + r, y, ink, 1.7)
            c.line(x, y - r, x, y + r, ink, 1.7)
        elif gate.kind == 'swap':
            for sign in (-1, 1):
                c.line(x - 6.6, y + sign * 6.6, x + 6.6, y - sign * 6.6, ink, 2)
        elif len(targets) == 1:
            _tag(c, gate, box, x, y, dense)
        elif gate.numbered:
            _port(c, gate, i, x, y, dense)
        else:
            c.dot(x, y, 4, _PAPER, ink, 1.7)
    if len(targets) > 1 and gate.kind != 'swap':
        # Put the label in a gap, never on top of a port, bystander or intermediate control.
        lower = min(targets)
        slots = round((max(targets) - lower) / gap)
        middle = lower + ((slots - 1) // 2 + 0.5) * gap
        _phase(c, gate, x, targets[0], 17)
        _tag(c, gate, box, x, middle, dense)


def _time(t: int) -> str:
    return 't' if t == 0 else 't + τ' if t == 1 else f't + {t}τ'


def _timeline(
    c: Canvas, layout: Layout, a: int, b: int, edges: dict[int, int], rows: dict[int, float], top: int, bottom: int
) -> None:
    color = _COLORS['passive']
    for step, (start, stop) in enumerate(layout.steps):
        if start >= b or stop <= a:
            continue
        left, right = edges[max(a, start)], edges[min(b, stop)]
        width = right - left
        with c.group(_time(step), step=step):
            c.rect((left + right) / 2, top + 16, width - 4, 30, 5, '#f1f7fc')
            if width >= 72:
                c.text(left + 10, top + 16, _time(step), '#155ca7', 13, True, 'left')
            pairs = [
                f'u{op.wires[0]} ↔ u{op.wires[1]}'
                for column in layout.columns[start:stop]
                for op in column
                if op.kind == 'coupler' and any(op.wires[0] in loop for loop in layout.loops)
            ]
            label = '   /   '.join(pairs)
            if label and _width(label, 12) + 96 < width:
                c.text(right - 10, top + 16, label, color.ink, 12, align='right')
            if stop > b:
                continue
            c.line(right - 4, top + 35, right - 4, bottom, '#9ab2c6', 1, True)
            for loop in layout.loops:
                period = len(loop)
                if step + period >= len(layout.steps):
                    continue
                wire = loop[step % period]
                x, y = right - 24, rows[wire]
                with c.group('Feedback', wire=wire, start=step, stop=step + period):
                    c.line(x - 14, y, x + 8, y, color.edge, 2)
                    c.path((x + 6, y), (x - 3, y - 4.5), (x - 3, y + 4.5), fill=color.edge)
                    c.text(x, y - 13, 'τ' if period == 1 else f'{period}τ', color.ink, 12, True)
    if b > layout.readout and edges[b] - edges[max(a, layout.readout)] >= 60:
        c.text((edges[max(a, layout.readout)] + edges[b]) / 2, top + 16, 'Readout', _MUTED, 12)


def _wires(
    c: Canvas,
    layout: Layout,
    a: int,
    b: int,
    rows: dict[int, float],
    centers: dict[int, float],
    boxes: dict[Symbol, _Box],
    edges: dict[int, int],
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
            elif len(gate.wires) > 1 and gate.kind not in ('step', 'barrier'):
                span = [layout.row[w] for w in gate.wires]
                for wire in layout.order[min(span) : max(span) + 1]:
                    if wire not in gate.wires:
                        holes[wire].append((x - 4.5, x + 4.5))
    memory = {w: (i or len(loop)) for loop in layout.loops for i, w in enumerate(loop)}
    for wire, y in rows.items():
        ink = _COLORS['passive'].ink if wire in memory else _MUTED
        c.text(
            left / 2 - 6 * (a > 0 or b < len(layout.columns)),
            y - 1,
            layout.prefix,
            ink,
            14 if dense else 15,
            sub=str(wire),
        )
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
        elif wire in memory and len(layout.steps) == 1:
            c.text(right + 7, y, _time(memory[wire]), ink, 12, align='left')


def _draw_gate(c: Canvas, gate: Symbol, col: int, box: _Box, x: float, ys: list[float], gap: int, dense: bool) -> None:
    wires = ','.join(map(str, gate.wires))
    title = f'{gate.caption} ({wires})'
    with c.group(title, op=gate.label, wires=wires, col=col, kind=gate.kind, controls=gate.ncontrol):
        y = ys[0]
        if gate.kind == 'barrier':
            c.line(x, min(ys) - 10, x, max(ys) + 10, '#8ca7bd', 1.4, True)
        elif gate.kind == 'meter':
            _meter(c, x, y, box.width, box.height, (gate.params or (gate.label,))[0])
        elif gate.kind == 'loss':
            _radiation(c, x - (9 if dense else 10.5), y, 0.87 if dense else 1)
            if gate.params:
                c.text(x, y + 14, gate.params[0], _COLORS['loss'].ink, 11.6 if dense else 12.4)
        elif gate.kind == 'loop':
            _loop(c, gate, x, y, dense)
        elif box.bend:
            _coupler(c, gate, box, x, ys, dense)
        elif len(ys) > 1:
            _connected(c, gate, box, x, ys, gap, dense)
        else:
            _tag(c, gate, box, x, y, dense)


def draw(layout: Layout, output: str, fold: int | None, scale: float, ax: Axes | None, name: str) -> Drawing | Figure:
    """Size columns from their widest face and render aligned wires and symbols."""
    dense = len(layout.order) > 8 or len(layout.columns) > 10 or bool(layout.steps)
    boxes = {gate: _box(gate, layout, dense) for col in layout.columns for gate in col}
    widths = [max((boxes[g].pitch for g in col), default=48) for col in layout.columns]
    panels = layout.panels(widths, fold)
    folded = len(panels) > 1
    if folded and fold is not None and not layout.steps:
        # Repeated columns use the widest face in any panel.
        pitches = [max(widths[j::fold]) for j in range(fold)]
        widths = [pitches[j % fold] for j in range(len(widths))]
    labels = any(g.params and g.kind != 'meter' for g in boxes)
    gap = (57 if labels else 42) if dense else (80 if labels else 54)
    for gate, box in boxes.items():
        multi = len(gate.wires) - gate.ncontrol > 1 and not box.bend
        clearance = 23 if multi and gate.numbered else 15 if multi else 9
        if multi and gate.condition:
            clearance = 30
        gap = max(gap, box.height + clearance)
    has_loop = any(g.kind == 'loop' for g in boxes)
    if has_loop:
        gap = max(gap, 92)
    left = 48 + max(0, len(str(max(layout.order, default=0))) - 1) * 8 + 12 * folded
    extra = 78 if len(layout.steps) == 1 else 0
    head = 27 * folded + 38 * bool(layout.steps)
    padding = max(26 if dense else 35, max((box.height // 2 + 9 for box in boxes.values()), default=0))
    above = max(padding, 65) if has_loop else padding
    block = head + above + max(0, len(layout.order) - 1) * gap + padding
    span = max(74, max(sum(widths[a:b]) for a, b in panels))
    width = left + span + extra + (25 if folded else 16)
    height = len(panels) * (block + 14) - 14
    c = Canvas(width, height, output, scale, ax, name)
    c.rect(width / 2, height / 2, width, height, 0, _PAPER)
    for i, (a, b) in enumerate(panels):
        top = (block + 14) * i
        edges = {a: left}
        for j in range(a, b):
            edges[j + 1] = edges[j] + widths[j]
        centers = {j: (edges[j] + edges[j + 1]) / 2 for j in range(a, b)}
        rows = {w: top + head + above + k * gap for k, w in enumerate(layout.order)}
        if folded:
            if i:
                c.line(1, top - 7, width - 1, top - 7, '#dce7f0', 1)
            c.text(left, top + 14, f'{a + 1}–{b}', _MUTED, 12, True, 'left')
            c.text(width - 14, top + 14, f'{i + 1} / {len(panels)}', _MUTED, 12, align='right')
        _wires(c, layout, a, b, rows, centers, boxes, edges, left + span, dense)
        if layout.steps:
            _timeline(c, layout, a, b, edges, rows, top + 27 * folded, top + block - 5)
        for j in range(a, b):
            for gate in layout.columns[j]:
                if gate.kind != 'step':
                    _draw_gate(c, gate, j, boxes[gate], centers[j], [rows[w] for w in gate.wires], gap, dense)
    return c.result
