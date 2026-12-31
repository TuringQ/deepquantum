"""Native DeepQuantum circuit drawing."""

import math
from os import PathLike
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from svgwrite import Drawing

from .layout import Layout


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
    if isinstance(drawing, Drawing):
        drawing.saveas(str(filename))
    elif isinstance(drawing, Figure):
        drawing.savefig(filename)
    else:
        Path(filename).write_text(drawing + '\n', encoding='utf-8')
