"""A forest plot: one row per method, with the median score and its bootstrap interval.

The functions never print, never save and never touch the pyplot state.
"""

from collections.abc import Mapping
import zlib

from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from tslab.lab.analysis.results import require_unique
from tslab.lab.analysis.stats.bootstrap import (
    bootstrap_median,
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_CONFIDENCE,
)
from tslab.lab.analysis.style import FULL_WIDTH

__all__ = ['forest_plot', 'median_intervals']

_INTERVAL_COLUMNS = ('method', 'series', 'n', 'estimate', 'lower', 'upper')
_MARKERS = ('o', 's', '^', 'D', 'v', 'P', 'X')
# Height in inches of one marker and of the axis labels around the rows.
_MARKER_HEIGHT = 0.2
_MARGIN_HEIGHT = 0.9
# Markers of one method spread over this share of the row on each side of its middle.
_SPREAD = 0.3
_LEGEND_COLUMNS = 3


def median_intervals(  # noqa: PLR0913 # why: keyword-only public API; each option is documented
    *,
    frame: pd.DataFrame,
    unit: str,
    method: str,
    value: str,
    seed: int,
    series: str | None = None,
    samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
) -> pd.DataFrame:
    """Return the median over units and its bootstrap interval for each method.

    Every interval has its own random generator, made from ``seed`` and the names of the
    method and series, so adding a method leaves the other intervals unchanged.

    With 5 units or fewer, the 95% interval is in practice the range from the lowest to the
    highest score; call it the range in a caption.

    Args:
        frame: One row per unit, method and series.
        unit: Column of the units that are resampled, such as the dataset.
        method: Column of the methods.
        value: Score column.
        seed: Seed of the resampling.
        series: Column that splits each method into several markers, or ``None``.
        samples: Number of resamples.
        confidence: Coverage of the intervals.

    Returns:
        A frame with the columns ``method, series, n, estimate, lower, upper``, in order of
        first appearance. ``series`` is empty without a series column, and ``n`` counts the
        scores that are not NaN.

    Raises:
        ValueError: If two rows share the unit, method and series, or a method or series is
            missing.
    """
    keys = [unit, method] if series is None else [unit, method, series]
    require_unique(frame=frame, keys=keys, hint='average the seeds first')
    scores = pd.DataFrame(
        {
            'method': frame[method],
            'series': '' if series is None else frame[series],
            'value': frame[value],
        }
    )
    if scores[['method', 'series']].isna().any(axis=None):
        message = f'missing value in {keys[1:]}; name every method and series, or drop those rows'
        raise ValueError(message)
    rows = []
    for (name, group), values in scores.groupby(['method', 'series'], sort=False)['value']:
        marker_seed = zlib.crc32(f'{name}|{group}'.encode())
        estimate, lower, upper = bootstrap_median(
            values=values,
            rng=np.random.default_rng([seed, marker_seed]),
            samples=samples,
            confidence=confidence,
        )
        rows.append((name, group, int(values.count()), estimate, lower, upper))
    return pd.DataFrame(rows, columns=list(_INTERVAL_COLUMNS))


def forest_plot(  # noqa: PLR0913 # why: keyword-only public API; each option is documented
    *,
    intervals: pd.DataFrame,
    value_label: str,
    reference: float | None = None,
    labels: Mapping[str, str] | None = None,
    series_labels: Mapping[str, str] | None = None,
    width: float = FULL_WIDTH,
) -> Figure:
    """Draw one row per method with a marker and interval for each series.

    Args:
        intervals: The frame of :func:`median_intervals`, or any frame with the columns
            ``method, series, estimate, lower, upper``.
        value_label: Label of the score axis.
        reference: Score to mark with a dashed line, such as the baseline.
        labels: Display names of the methods; a missing one is shown as is.
        series_labels: Display names of the series in the legend.
        width: Figure width in inches.

    Returns:
        The figure. The first method is on top; NaN estimates draw nothing.

    Raises:
        ValueError: If ``intervals`` is empty or holds a method and series twice.
    """
    if intervals.empty:
        message = 'there are no intervals to draw'
        raise ValueError(message)
    # an empty series name comes back from a CSV file as NaN
    intervals = intervals.assign(series=intervals['series'].astype(object).fillna(''))
    require_unique(
        frame=intervals, keys=['method', 'series'], hint='pass the intervals of one metric'
    )
    methods = list(intervals['method'].unique())
    series = list(intervals['series'].unique())
    offsets = np.linspace(-_SPREAD, _SPREAD, len(series)) if len(series) > 1 else np.zeros(1)
    height = _MARKER_HEIGHT * len(series) * len(methods) + _MARGIN_HEIGHT
    figure = Figure(figsize=(width, height), layout='constrained')
    axis = figure.subplots()
    for index, (name, offset) in enumerate(zip(series, offsets, strict=True)):
        # a method that lacks this series keeps its row, with nothing drawn
        rows = intervals[intervals['series'] == name].set_index('method').reindex(methods)
        positions = np.arange(len(methods)) + offset
        color = f'C{index}'
        axis.hlines(positions, rows['lower'], rows['upper'], colors=color)
        axis.plot(
            rows['estimate'],
            positions,
            linestyle='none',
            marker=_MARKERS[index % len(_MARKERS)],
            color=color,
            label=(series_labels or {}).get(name, name),
        )
    for boundary in np.arange(len(methods) - 1) + 0.5:
        axis.axhline(boundary, color='lightgray', linewidth=0.6)
    if reference is not None:
        axis.axvline(reference, color='gray', linestyle='--', linewidth=0.8)
    axis.set_yticks(range(len(methods)), [(labels or {}).get(name, name) for name in methods])
    axis.set_ylim(len(methods) - 0.5, -0.5)
    axis.set_xlabel(value_label)
    if len(series) > 1:
        columns = min(len(series), _LEGEND_COLUMNS)
        figure.legend(loc='outside upper center', ncols=columns, frameon=False)
    return figure
