"""Correction, significance markers and combination of p-values."""

import numpy as np
import pandas as pd
import scipy.stats

__all__ = [
    'DEFAULT_ALPHA',
    'NOT_AVAILABLE',
    'NOT_SIGNIFICANT',
    'annotate_tests',
    'holm_adjust',
    'stars',
    'stouffer',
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


def _group_means(*, scores: pd.Series, names: np.ndarray) -> pd.Series:
    if pd.isna(names).any():
        message = 'every p-value needs a group'
        raise ValueError(message)
    return scores.groupby(names).mean()


def stouffer(*, p_values: pd.Series, groups: pd.Series | None = None) -> float:
    """Combine one-sided p-values for the same direction into one two-sided p-value.

    Args:
        p_values: One-sided p-values strictly between 0 and 1; NaN entries are skipped.
        groups: Group of each p-value, with the same index. The z-scores of one group are
            averaged first, which treats dependent tests as one.

    Returns:
        The two-sided combined p-value, NaN when no p-value is valid.

    Raises:
        ValueError: If a p-value is not strictly between 0 and 1, the index of ``groups``
            differs from that of ``p_values``, or a used p-value has no group.
    """
    if groups is not None and not groups.index.equals(p_values.index):
        message = 'groups must have the same index as p_values'
        raise ValueError(message)
    used = p_values.notna().to_numpy()
    values = p_values.to_numpy(dtype=float)[used]
    if ((values <= 0) | (values >= 1)).any():
        message = 'p-values must lie strictly between 0 and 1; use mid-p-values'
        raise ValueError(message)
    scores = pd.Series(scipy.stats.norm.isf(values))
    if groups is not None:
        scores = _group_means(scores=scores, names=groups.to_numpy()[used])
    if scores.empty:
        return float('nan')
    combined = float(scores.sum()) / np.sqrt(len(scores))
    return float(2 * scipy.stats.norm.sf(abs(combined)))
