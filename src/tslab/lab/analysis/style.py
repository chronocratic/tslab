"""Figure style for a paper page: widths, one font size, log ticks and color scales."""

from collections.abc import Callable, Generator, Mapping
import contextlib
from enum import StrEnum
import math
from typing import Any

import matplotlib as mpl
from matplotlib.axis import Axis
from matplotlib.colors import LogNorm, Normalize
from matplotlib.image import AxesImage
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter
import numpy as np
import pandas as pd

from tslab.lab.analysis.stats.direction import Direction

__all__ = [
    'DARK_LUMINANCE',
    'DEFAULT_FONT_SIZE',
    'FULL_WIDTH',
    'PAPER_DPI',
    'ColorScale',
    'centered_color_scale',
    'is_dark_cell',
    'paper_style',
    'plain_log_ticks',
]

#: Text width of a journal page in inches (13.1 cm), to pass as a figure ``width``.
FULL_WIDTH = 13.1 / 2.54
DEFAULT_FONT_SIZE = 8
PAPER_DPI = 150
#: Perceived luminance below this counts as a dark cell.
DARK_LUMINANCE = 0.5
_FONT_KEYS = (
    'font.size',
    'axes.titlesize',
    'axes.labelsize',
    'xtick.labelsize',
    'ytick.labelsize',
    'legend.fontsize',
    'figure.labelsize',
)
_RED_WEIGHT = 0.299
_GREEN_WEIGHT = 0.587
_BLUE_WEIGHT = 0.114
# Tick values per decade on a log axis, by the decades the view spans: fewer as it widens.
_LOG_TICK_SUBS: tuple[tuple[float, tuple[float, ...]], ...] = (
    (0.8, (1, 1.5, 2, 3, 5, 7.5)),
    (1.5, (1, 2, 3, 5)),
    (2.5, (1, 2, 5)),
    (math.inf, (1,)),
)
_MIN_LABELED_TICKS = 2
# Spread used when every value sits on the center, so the scale still has two ends.
_DEFAULT_REACH = 1.0
_DEFAULT_LOG_FACTOR = 2.0
# Blue is the better end in both maps.
_CENTERED_CMAPS: Mapping[Direction, str] = {
    Direction.HIGHER_IS_BETTER: 'RdBu',
    Direction.LOWER_IS_BETTER: 'RdBu_r',
}


class ColorScale(StrEnum):
    """How values map to colors on each side of the center."""

    LINEAR = 'linear'
    LOG = 'log'


def _linear_norm(values: np.ndarray, center: float) -> Normalize:
    reach = float(np.abs(values - center).max(initial=0.0)) or _DEFAULT_REACH
    return Normalize(center - reach, center + reach)


def _log_norm(values: np.ndarray, center: float) -> Normalize:
    if center <= 0 or (values <= 0).any():
        message = 'a log color scale needs positive values and a positive center'
        raise ValueError(message)
    reach = float(np.abs(np.log(values / center)).max(initial=0.0))
    factor = math.exp(reach) if reach else _DEFAULT_LOG_FACTOR
    return LogNorm(center / factor, center * factor)


_NORMS: Mapping[ColorScale, Callable[[np.ndarray, float], Normalize]] = {
    ColorScale.LINEAR: _linear_norm,
    ColorScale.LOG: _log_norm,
}


@contextlib.contextmanager
def paper_style(*, font_size: float = DEFAULT_FONT_SIZE) -> Generator[None]:
    """Use one font size for every text element, so figures read at print size.

    Args:
        font_size: Size in points of every text element.

    Yields:
        Nothing; the settings apply inside the ``with`` block and are restored after.
    """
    settings: dict[Any, Any] = dict.fromkeys(_FONT_KEYS, font_size)
    settings['figure.dpi'] = PAPER_DPI
    with mpl.rc_context():
        mpl.rcParams.update(settings)
        yield


def is_dark_cell(*, image: AxesImage, value: float) -> bool:
    """Tell whether a heatmap cell is dark, to choose a light or dark text color.

    Args:
        image: The heatmap image, whose colormap and norm give the cell color.
        value: The cell value.

    Returns:
        ``True`` when the perceived luminance of the cell is below 0.5.
    """
    red, green, blue, _alpha = image.cmap(image.norm(np.asarray(value)))
    return bool(_RED_WEIGHT * red + _GREEN_WEIGHT * green + _BLUE_WEIGHT * blue < DARK_LUMINANCE)


def _plain_decimal(value: float, _position: int | None = None) -> str:
    return np.format_float_positional(value, precision=6, fractional=False, trim='-')


def plain_log_ticks(*, axis: Axis) -> None:
    """Label a log axis with plain decimals (1, 1.5, 2) instead of powers of ten.

    Call it once the limits are final: the ticks are chosen for the current view.

    Args:
        axis: The log-scaled axis, such as ``axes.yaxis``.

    Raises:
        ValueError: If the axis scale is not log.
    """
    if axis.get_scale() != 'log':
        message = f'plain_log_ticks needs a log axis, not {axis.get_scale()!r}'
        raise ValueError(message)
    low, high = sorted(float(limit) for limit in axis.get_view_interval())
    decades = math.log10(high / low)
    subs = next(subs for most, subs in _LOG_TICK_SUBS if decades < most)
    exponents = range(math.floor(math.log10(low)), math.ceil(math.log10(high)) + 1)
    ticks = [sub * 10.0**exponent for exponent in exponents for sub in subs]
    shown = [tick for tick in ticks if low <= tick <= high]
    if len(shown) < _MIN_LABELED_TICKS:
        # a narrow view holds too few of the usual values
        shown = [tick for tick in MaxNLocator().tick_values(low, high) if low <= tick <= high]
    axis.set_major_locator(FixedLocator(shown))
    axis.set_major_formatter(FuncFormatter(_plain_decimal))
    axis.set_minor_formatter(NullFormatter())


def centered_color_scale(
    *,
    values: pd.Series | np.ndarray,
    center: float,
    direction: Direction,
    scale: ColorScale = ColorScale.LINEAR,
) -> tuple[str, Normalize]:
    """Return a diverging color map and a norm symmetric about a center, blue for better.

    With ``ColorScale.LOG`` the limits are ``center / f`` and ``center * f``, so for a ratio
    around 1 the values 2 and 0.5 are equally far from the center.

    Args:
        values: The cell values; non-finite entries are ignored.
        center: The value that gets the neutral color.
        direction: Whether a larger value is better.
        scale: Linear or log distance from the center.

    Returns:
        The color map name and its norm.

    Raises:
        ValueError: If ``scale`` is log and the center or a value is not positive.
    """
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return _CENTERED_CMAPS[direction], _NORMS[scale](finite, center)
