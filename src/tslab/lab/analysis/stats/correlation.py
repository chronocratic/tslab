"""Correlations between score columns and between score tables."""

from collections.abc import Sequence

import pandas as pd
import scipy.stats

from tslab.lab.analysis.stats.p_values import annotate_tests, DEFAULT_ALPHA
from tslab.lab.analysis.stats.paired import DEFAULT_MIN_PAIRS

__all__ = ['correlations', 'rank_agreement']


def rank_agreement(*, left: pd.DataFrame, right: pd.DataFrame) -> pd.Series:
    """Return the Kendall tau between two score tables for each shared row.

    Args:
        left: Rows by unit, columns by method.
        right: Same layout; only shared rows and columns are compared.

    Returns:
        Kendall tau per shared row. Rows with a missing value are dropped.
    """
    columns = left.columns.intersection(right.columns)
    rows = left.index.intersection(right.index)
    first = left.loc[rows, columns].dropna()
    second = right.loc[first.index, columns].dropna()
    first = first.loc[second.index]
    taus = {
        row: float(scipy.stats.kendalltau(first.loc[row], second.loc[row]).statistic)
        for row in first.index
    }
    return pd.Series(taus, index=first.index, dtype=float)


def correlations(
    *,
    frame: pd.DataFrame,
    columns: Sequence[str],
    target: str,
    alpha: float = DEFAULT_ALPHA,
    min_pairs: int = DEFAULT_MIN_PAIRS,
) -> pd.DataFrame:
    """Return the Spearman correlation of each column with a target column.

    Args:
        frame: The observations.
        columns: Columns to correlate with ``target``.
        target: The column they are compared against.
        alpha: Significance level for the markers.
        min_pairs: Fewer complete pairs (or a constant column) give NaN.

    Returns:
        A frame with columns ``column, n, rho, p_value, p_holm, significance``.

    Raises:
        ValueError: If ``target`` is one of ``columns``.
    """
    if target in columns:
        message = f'target {target!r} must not be one of the columns'
        raise ValueError(message)
    rows = []
    for column in columns:
        pairs = frame[[column, target]].dropna()
        usable = len(pairs) >= min_pairs and (pairs.min() < pairs.max()).all()
        result = scipy.stats.spearmanr(pairs[column], pairs[target]) if usable else None
        rows.append(
            {
                'column': column,
                'n': len(pairs),
                'rho': float(result.statistic) if result else float('nan'),
                'p_value': float(result.pvalue) if result else float('nan'),
            }
        )
    table = pd.DataFrame(rows, columns=['column', 'n', 'rho', 'p_value'])
    return annotate_tests(table=table, alpha=alpha)
