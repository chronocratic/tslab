"""Multiple-comparison correction and significance markers for p-values."""

import numpy as np
import pandas as pd

__all__ = [
    'DEFAULT_ALPHA',
    'NOT_AVAILABLE',
    'NOT_SIGNIFICANT',
    'annotate_tests',
    'holm_adjust',
    'stars',
]

DEFAULT_ALPHA = 0.05
NOT_SIGNIFICANT = 'n.s.'
NOT_AVAILABLE = 'n/a'
# A p-value strictly below alpha / divisor earns the marker, strongest first.
_STAR_LEVELS = ((50, '***'), (5, '**'), (1, '*'))


def holm_adjust(*, p_values: pd.Series) -> pd.Series:
    """Adjust p-values with the Holm step-down method.

    Args:
        p_values: Raw p-values. NaN entries stay NaN and are not counted.

    Returns:
        Adjusted p-values with the same index and order, capped at 1.
    """
    values = p_values.to_numpy(dtype=float)
    valid = np.flatnonzero(~np.isnan(values))
    order = valid[np.argsort(values[valid], kind='stable')]
    count = len(order)
    adjusted = np.full(len(values), np.nan)
    running = 0.0
    for position, index in enumerate(order):
        running = max(running, (count - position) * values[index])
        adjusted[index] = min(running, 1.0)
    return pd.Series(adjusted, index=p_values.index, dtype=float)


def stars(*, p_value: float, alpha: float = DEFAULT_ALPHA) -> str:
    """Return the significance marker for a p-value.

    Args:
        p_value: The (usually adjusted) p-value.
        alpha: Significance level; ``*`` below alpha, ``**`` below alpha / 5,
            ``***`` below alpha / 50.

    Returns:
        ``***``, ``**``, ``*``, ``n.s.``, or ``n/a`` for NaN.
    """
    if np.isnan(p_value):
        return NOT_AVAILABLE
    return next(
        (marker for divisor, marker in _STAR_LEVELS if p_value < alpha / divisor), NOT_SIGNIFICANT
    )


def annotate_tests(*, table: pd.DataFrame, alpha: float = DEFAULT_ALPHA) -> pd.DataFrame:
    """Add Holm-adjusted p-values and significance markers to a table of tests.

    Args:
        table: A frame with a ``p_value`` column.
        alpha: Significance level for the markers.

    Returns:
        A new frame with the extra columns ``p_holm`` and ``significance``.
    """
    adjusted = holm_adjust(p_values=table['p_value'])
    markers = [stars(p_value=float(value), alpha=alpha) for value in adjusted]
    return table.assign(p_holm=adjusted, significance=pd.Series(markers, index=table.index))
