"""Native DeepQuantum circuit drawing."""

import math
from os import PathLike
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from svgwrite import Drawing

from .layout import Layout


def resolve_output(output: str | None, filename: str | PathLike[str] | None, ax: Axes | None) -> str:
    """Use a figure by default and preserve native SVG and text exports by suffix."""
    if output is not None:
        return output
    if filename is None or ax is not None:
        return 'mpl'
    return {'.svg': 'svg', '.txt': 'text'}.get(Path(filename).suffix.lower(), 'mpl')


def render(
    layout: Layout, output: str, fold: int | None, scale: float, ax: Axes | None, name: str
) -> Drawing | Figure | str:
    """Render a circuit without importing a third-party circuit model."""
    if output not in ('svg', 'mpl', 'text'):
        raise ValueError("output must be 'svg', 'mpl' or 'text'")
    if ax is not None and output != 'mpl':
        raise ValueError("ax requires output='mpl'")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('scale must be finite and positive')
    if output == 'text':
        return layout.text(fold)
    from .symbols import draw

    return draw(layout, output, fold, scale, ax, name)


def save(drawing: Drawing | Figure | str, filename: str | PathLike[str]) -> None:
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
