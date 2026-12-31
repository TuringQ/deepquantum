"""Small vector primitives shared by the SVG and Matplotlib circuit renderers."""

from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from typing import Any

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch
from matplotlib.path import Path
from svgwrite import Drawing
from svgwrite.text import TSpan


class _CircuitFigure(Figure):
    """Provide a PNG for notebooks even without a Matplotlib inline formatter."""

    def _repr_png_(self) -> bytes:
        buffer = BytesIO()
        self.savefig(buffer, format='png')
        return buffer.getvalue()


class Canvas:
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
            commands = {2: Path.LINETO, 4: Path.CURVE3, 6: Path.CURVE4}
            points, codes = [], []
            for i, segment in enumerate(segments):
                points.extend(zip(segment[::2], segment[1::2], strict=True))
                codes.extend([Path.MOVETO if i == 0 else commands[len(segment)]] * (len(segment) // 2))
            if fill != 'none':
                points.append(points[0])
                codes.append(Path.CLOSEPOLY)
            patch = PathPatch(
                Path(points, codes),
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
