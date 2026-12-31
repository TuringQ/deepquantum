"""Backend-independent circuit symbols, parameters and wire scheduling."""

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from fractions import Fraction

from torch import Tensor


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
        self.columns: list[list[Symbol]] = []
        self.steps: list[tuple[int, int]] = []
        self.active: dict[int, tuple[int, int]] = {}
        self.depth = [0] * len(order) if depth is None else [depth[wire] for wire in order]
        loss_col = 0
        for gate in gates:
            if gate.kind == 'step':
                # A time boundary spans all rails, but only its own fresh inputs are active in this bin.
                start = self.steps[-1][1] if self.steps else 0
                stop = self._place(replace(gate, wires=tuple(order))) + 1
                self.steps.append((start, stop))
                self.active.update(dict.fromkeys(gate.wires, (start, stop)))
            elif loops and gate.kind == 'loss':
                # Line up an independent spatial loss with the loop loss for comparison.
                loss_col = self._place(gate, loss_col)
            elif gate.kind == 'barrier' and not plot_barriers:
                # Hiding a barrier must not move later gates ahead of it.
                rows = [self.row[w] for w in gate.wires]
                col = max((self.depth[i] for i in rows), default=0)
                for i in rows:
                    self.depth[i] = col
            else:
                self._place(gate)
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

    def panels(self, widths: list[int], fold: int | None) -> list[tuple[int, int]]:
        """Return half-open column ranges. Prefer whole time steps when wrapping automatically."""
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
            while stop < n and width + widths[stop] <= 1080:
                width += widths[stop]
                stop += 1
            if stop < n:
                breaks = [end for _, end in self.steps if start < end <= stop and end < self.readout]
                if breaks:
                    stop = breaks[-1]
                elif stop == self.readout and stop > start + 1:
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
                    if gate.kind in ('barrier', 'step'):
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
        panels = self.panels([w * 10 for w in widths], fold)
        lines = []
        digits = len(str(max(self.order, default=0)))
        for a, b in panels:
            if lines:
                lines.append('')
            for i, wire in enumerate(self.order):
                line = ''.join(col[i] for col in columns[a:b]) or '──'
                lines.append(f'{self.prefix}{wire:<{digits}}: {line}')
        return '\n'.join(lines)
