"""Backend-independent circuit symbols, parameters and wire scheduling."""

import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction

from torch import Tensor

WRAP_WIDTH = 1080


def period_label(period: int) -> str:
    """Express a loop period in time bins."""
    return 'τ' if period == 1 else f'{period}τ'


def time_label(step: int) -> str:
    """Label a time bin relative to the first interaction."""
    return 't' if step == 0 else 't + ' + period_label(step)


def parameter_mode(show_params: bool | str) -> str:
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


def parameters(mode: str, **values: Tensor | float) -> tuple[str, ...]:
    """Format scalar parameters, using fractions of pi only for angles."""
    if mode == 'off':
        return ()
    return tuple(f'{key}={_number(float(v), key in ("θ", "φ", "λ"))}' for key, v in values.items())


@dataclass(frozen=True)
class Symbol:
    """A drawing instruction. Controls precede targets in the original port order."""

    label: str
    wires: tuple[int, ...]
    params: tuple[str, ...] = ()
    family: str = 'active'
    kind: str = 'gate'
    ncontrol: int = 0
    condition: bool = False
    numbered: bool = False
    phase: int = 0  # Input (-1) or output (+1) on port zero of an MZI.
    ntau: int = 0
    inner: tuple['Symbol', ...] = ()

    @property
    def caption(self) -> str:
        """Return the text equivalent, including the contents of a folded loop."""
        title = self.label + (f' N={self.ntau}' if self.ntau else '')
        return ' '.join((title, *self.params, *(g.caption for g in self.inner)))


@dataclass(frozen=True)
class _Step:
    """Column range, fresh ports and gates in circuit order for one time bin."""

    start: int
    stop: int
    spatial: tuple[int, ...]
    gates: tuple[Symbol, ...]


class Layout:
    """Pack disjoint spans together while preserving order along every wire."""

    def __init__(
        self,
        order: list[int],
        prefix: str,
        gates: Iterable[Symbol],
        measurements: Iterable[Symbol],
        *,
        depth: list[int] | None = None,
        loops: tuple[tuple[int, ...], ...] = (),
        plot_barriers: bool = True,
    ) -> None:
        self.order = order
        self.prefix = prefix
        self.row = {wire: i for i, wire in enumerate(order)}
        self.loops = loops
        # Slot zero couples at t, so its next turn is one whole loop later.
        self.next_use = {w: (i or len(loop)) for loop in loops for i, w in enumerate(loop)}
        self.columns: list[list[Symbol]] = []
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

    def _place(self, gate: Symbol, start: int = 0) -> int:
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

    def time_bins(self) -> Iterator['Layout']:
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
            yield Layout(order, self.prefix, step.gates, meters[step.start], loops=self.loops)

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
            while stop < n and width + widths[stop] <= WRAP_WIDTH:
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
                        index = f'{port - gate.ncontrol}:' if len(rows) - gate.ncontrol > 1 else ''
                        mark = f'[{index}{gate.caption}]'
                    cells[row] = mark
            width = max(map(len, cells)) + 2
            widths.append(width)
            columns.append([cell.center(width, '─') for cell in cells])
        if len(self.steps) > 1 and fold is None and sum(widths) * 10 > WRAP_WIDTH:
            return '\n\n'.join(f'{time_label(i)}\n{layout.text(fold)}' for i, layout in enumerate(self.time_bins()))
        panels = self.panels([w * 10 for w in widths], fold)
        lines = []
        digits = len(str(max(self.order, default=0)))
        brackets = {}
        for loop in self.loops:
            marks = '─' if len(loop) == 1 else '┌' + '│' * (len(loop) - 2) + '└'
            brackets.update({w: f' {mark} ' for w, mark in zip(loop, marks, strict=True)})
            brackets[loop[0]] = period_label(len(loop)) + brackets[loop[0]]
        gutter = max(map(len, brackets.values()), default=0)
        for a, b in panels:
            if lines:
                lines.append('')
            labels = ''.join(time_label(i).ljust(sum(widths[j:k])) for i, j, k in self.time_spans(a, b))
            if labels:
                lines.append(' ' * (gutter + digits + 3) + labels.rstrip())
            for i, wire in enumerate(self.order):
                line = ''.join(col[i] for col in columns[a:b]) or '──'
                if b == len(columns) and len(self.steps) == 1 and wire in self.next_use:
                    line += ' ' + time_label(self.next_use[wire])
                prefix = brackets.get(wire, '').rjust(gutter)
                lines.append(f'{prefix}{self.prefix}{wire:<{digits}}: {line}')
        return '\n'.join(lines)
