"""A heatmap of every pair of methods: colored by the difference, marked by the test.

The function never prints, never saves and never touches the pyplot state.
"""

from collections.abc import Mapping

from matplotlib import colormaps
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from tslab.lab.analysis.stats.direction import Direction
from tslab.lab.analysis.stats.p_values import NOT_AVAILABLE, NOT_SIGNIFICANT
from tslab.lab.analysis.style import centered_color_scale, FULL_WIDTH, is_dark_cell

__all__ = ['pairwise_heatmap']

_BLANK_MARKS = frozenset({NOT_SIGNIFICANT, NOT_AVAILABLE, ''})
_HEIGHT_PER_WIDTH = 0.85


def _cells(*, pairs: pd.DataFrame, mark: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Methods, and the full matrices of row-minus-column differences and of marks."""
    names = pd.concat([pairs['method_a'], pairs['method_b']]).unique()
    codes = pd.Index(names)
    first = codes.get_indexer(pd.Index(pairs['method_a']))
    second = codes.get_indexer(pd.Index(pairs['method_b']))
    unordered = pd.DataFrame({'low': np.minimum(first, second), 'high': np.maximum(first, second)})
    if unordered.duplicated().any():
        repeated = pairs[unordered.duplicated().to_numpy()].iloc[0]
        message = (
            f'more than one row for the pair {repeated["method_a"]!r}, '
            f'{repeated["method_b"]!r}; pass the table of one metric'
        )
        raise ValueError(message)
    differences = np.full((len(names), len(names)), np.nan)
    marks = np.full((len(names), len(names)), '', dtype=object)
    values = pairs['median_diff'].to_numpy(dtype=float)
    differences[first, second], differences[second, first] = values, -values
    marks[first, second] = marks[second, first] = pairs[mark].fillna('').to_numpy()
    return [str(name) for name in names], differences, marks


def pairwise_heatmap(  # noqa: PLR0913 # why: keyword-only public API; each option is documented
    *,
    pairs: pd.DataFrame,
    direction: Direction,
    mark: str = 'significance',
    labels: Mapping[str, str] | None = None,
    value_label: str = 'Median difference, row minus column',
    width: float = FULL_WIDTH,
) -> Figure:
    """Draw the lower triangle of a method-by-method matrix of median differences.

    A cell is the row method minus the column method, blue when the row method is better.

    Args:
        pairs: The table of :func:`~tslab.lab.analysis.pairwise_wilcoxon`, or of
            :func:`~tslab.lab.analysis.pairwise_consistency` with ``mark='mark'``.
        direction: Whether a larger score is better.
        mark: Column whose text is written in the cells; ``n.s.``, ``n/a`` and empty
            marks are left blank.
        labels: Display names of the methods; a missing one is shown as is.
        value_label: Label of the color bar.
        width: Figure width in inches.

    Returns:
        The figure.

    Raises:
        ValueError: If ``pairs`` is empty or holds a pair twice.
    """
    if pairs.empty:
        message = 'there are no pairs to draw; the table needs two methods or more'
        raise ValueError(message)
    methods, differences, marks = _cells(pairs=pairs, mark=mark)
    # rows are the methods 2 to k and columns 1 to k-1, so no row or column is empty
    values = np.where(np.tri(len(methods) - 1, dtype=bool), differences[1:, :-1], np.nan)
    marks = marks[1:, :-1]
    cmap, norm = centered_color_scale(values=values, center=0, direction=direction)
    figure = Figure(figsize=(width, width * _HEIGHT_PER_WIDTH), layout='constrained')
    axis = figure.subplots()
    # why: EPS drops transparency, and the default empty cell is transparent black
    white_empty = colormaps[cmap].with_extremes(bad=(1, 1, 1, 0))
    image = axis.imshow(values, cmap=white_empty, norm=norm, aspect='auto')
    for (row, column), value in np.ndenumerate(values):
        if np.isnan(value) or marks[row, column] in _BLANK_MARKS:
            continue
        color = 'white' if is_dark_cell(image=image, value=value) else 'black'
        axis.text(column, row, marks[row, column], ha='center', va='center', color=color)
    names = [(labels or {}).get(method, method) for method in methods]
    axis.set_xticks(range(len(names) - 1), names[:-1], rotation=60, ha='right')
    axis.set_yticks(range(len(names) - 1), names[1:])
    # why: above the matrix, where the bar has the whole width for a long label
    figure.colorbar(image, ax=axis, location='top', label=value_label)
    return figure
