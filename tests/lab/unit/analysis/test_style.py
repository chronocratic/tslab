import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pytest

from tslab.lab.analysis.stats.direction import Direction
from tslab.lab.analysis.style import (
    centered_color_scale,
    ColorScale,
    is_dark_cell,
    paper_style,
    plain_log_ticks,
)


def test_paper_style_sets_and_restores() -> None:
    before = mpl.rcParams['axes.labelsize']
    with paper_style(font_size=7):
        assert mpl.rcParams['axes.labelsize'] == 7
        assert mpl.rcParams['figure.dpi'] == 150
    assert mpl.rcParams['axes.labelsize'] == before


def test_is_dark_cell_on_gray_ends() -> None:
    image = Figure().add_subplot().imshow([[0.0, 1.0]], cmap='gray', vmin=0, vmax=1)
    assert is_dark_cell(image=image, value=0.0)
    assert not is_dark_cell(image=image, value=1.0)


def log_axes(*, low: float, high: float) -> Axes:
    axes = Figure().add_subplot()
    axes.set_xscale('log')
    axes.set_xlim(low, high)
    return axes


def shown_labels(*, axes: Axes) -> list[str]:
    axes.figure.canvas.draw()
    return [label.get_text() for label in axes.get_xticklabels()]


def test_plain_log_ticks_labels_nice_values_without_minor_labels() -> None:
    axes = log_axes(low=0.7, high=2.7)
    plain_log_ticks(axis=axes.xaxis)
    assert shown_labels(axes=axes) == ['0.75', '1', '1.5', '2']
    assert all(label.get_text() == '' for label in axes.get_xticklabels(minor=True))


def test_plain_log_ticks_labels_two_ticks_in_a_narrow_view() -> None:
    axes = log_axes(low=1.05, high=1.4)
    plain_log_ticks(axis=axes.xaxis)
    ticks = axes.get_xticks()
    assert len(ticks) >= 2
    assert all(1.05 <= tick <= 1.4 for tick in ticks)
    assert all(shown_labels(axes=axes))


@pytest.mark.parametrize(
    ('low', 'high', 'labels'),
    [
        (9e4, 1.1e7, ['100000', '200000', '500000', '1000000', '2000000', '5000000', '10000000']),
        (0.9e-5, 1.1e-4, ['0.00001', '0.00002', '0.00003', '0.00005', '0.0001']),
    ],
)
def test_plain_log_ticks_never_writes_an_exponent(
    low: float, high: float, labels: list[str]
) -> None:
    axes = log_axes(low=low, high=high)
    plain_log_ticks(axis=axes.xaxis)
    assert shown_labels(axes=axes) == labels


def test_plain_log_ticks_rejects_a_linear_axis() -> None:
    with pytest.raises(ValueError, match='log'):
        plain_log_ticks(axis=Figure().add_subplot().xaxis)


@pytest.mark.parametrize(
    ('direction', 'name'),
    [(Direction.HIGHER_IS_BETTER, 'RdBu'), (Direction.LOWER_IS_BETTER, 'RdBu_r')],
)
def test_centered_color_scale_picks_blue_for_better(direction: Direction, name: str) -> None:
    cmap, _ = centered_color_scale(values=np.array([1.0]), center=0, direction=direction)
    assert cmap == name


def test_centered_color_scale_linear_limits_are_symmetric() -> None:
    _, norm = centered_color_scale(
        values=pd.Series([0.5, 1.2, np.nan, np.inf]), center=1, direction=Direction.HIGHER_IS_BETTER
    )
    assert (norm.vmin, norm.vmax) == pytest.approx((0.5, 1.5))


def test_centered_color_scale_log_limits_are_a_common_factor() -> None:
    _, norm = centered_color_scale(
        values=np.array([2.0, 0.8]),
        center=1,
        direction=Direction.LOWER_IS_BETTER,
        scale=ColorScale.LOG,
    )
    assert isinstance(norm, LogNorm)
    assert (norm.vmin, norm.vmax) == pytest.approx((0.5, 2.0))
    assert float(norm(2.0)) - 0.5 == pytest.approx(0.5 - float(norm(0.5)))


@pytest.mark.parametrize('scale', list(ColorScale))
@pytest.mark.parametrize('values', [[1.0, 1.0], [np.nan, np.nan], []])
def test_centered_color_scale_is_valid_without_spread(
    values: list[float], scale: ColorScale
) -> None:
    _, norm = centered_color_scale(
        values=np.array(values), center=1, direction=Direction.HIGHER_IS_BETTER, scale=scale
    )
    assert norm.vmin is not None
    assert norm.vmax is not None
    assert norm.vmin < 1 < norm.vmax


@pytest.mark.parametrize(('values', 'center'), [([1.0, 0.0], 1.0), ([1.0], 0.0), ([-2.0], 1.0)])
def test_centered_color_scale_log_needs_positive_numbers(
    values: list[float], center: float
) -> None:
    with pytest.raises(ValueError, match='positive'):
        centered_color_scale(
            values=np.array(values),
            center=center,
            direction=Direction.HIGHER_IS_BETTER,
            scale=ColorScale.LOG,
        )
