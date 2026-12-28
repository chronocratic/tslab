"""Ranks of methods over units and the Friedman test.

Only complete rows are used: missing cells are never filled.
"""

from dataclasses import dataclass

import pandas as pd
import scipy.stats

from tslab.lab.analysis.stats.direction import Direction

__all__ = [
    'MIN_FRIEDMAN_DATASETS',
    'MIN_FRIEDMAN_METHODS',
    'FriedmanTest',
    'average_ranks',
    'complete_row_count',
    'friedman',
    'per_unit_ranks',
]

MIN_FRIEDMAN_METHODS = 3
MIN_FRIEDMAN_DATASETS = 2


@dataclass(frozen=True, kw_only=True)
class FriedmanTest:
    """The outcome of a Friedman test over complete rows.

    Attributes:
        statistic: The chi-square statistic, NaN when the test was skipped.
        p_value: The p-value, NaN when the test was skipped.
        datasets: Number of complete rows used.
        methods: Number of method columns.
    """

    statistic: float
    p_value: float
    datasets: int
    methods: int


def friedman(*, matrix: pd.DataFrame) -> FriedmanTest:
    """Run a Friedman test across method columns, using only complete rows.

    Args:
        matrix: Rows by unit (for example dataset), columns by method.

    Returns:
        The test. With fewer than 3 methods, fewer than 2 complete rows, or every
        score tied in every row, the statistic and p-value are NaN.
    """
    complete = matrix.dropna()
    methods = matrix.shape[1]
    all_tied = bool((complete.max(axis=1) == complete.min(axis=1)).all())
    if methods < MIN_FRIEDMAN_METHODS or len(complete) < MIN_FRIEDMAN_DATASETS or all_tied:
        return FriedmanTest(
            statistic=float('nan'), p_value=float('nan'), datasets=len(complete), methods=methods
        )
    result = scipy.stats.friedmanchisquare(*(complete[column] for column in complete.columns))
    return FriedmanTest(
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        datasets=len(complete),
        methods=methods,
    )


def complete_row_count(*, matrix: pd.DataFrame) -> int:
    """Count the rows that have a score for every method.

    These are the rows that ``friedman``, ``per_unit_ranks`` and ``average_ranks`` use.

    Args:
        matrix: Rows by unit, columns by method.

    Returns:
        The number of rows without a missing value.
    """
    return len(matrix.dropna())


def per_unit_ranks(*, matrix: pd.DataFrame, direction: Direction) -> pd.DataFrame:
    """Rank the methods within each complete row; 1 is best and ties share the average.

    Args:
        matrix: Rows by unit, columns by method.
        direction: Which end of the scale is best.

    Returns:
        Ranks for the complete rows only (``complete_row_count`` of them), same columns.
    """
    complete = matrix.dropna()
    ranks = scipy.stats.rankdata(-direction.sign * complete.to_numpy(dtype=float), axis=1)
    return pd.DataFrame(ranks, index=complete.index, columns=complete.columns)


def average_ranks(*, matrix: pd.DataFrame, direction: Direction) -> pd.Series:
    """Return the mean rank of each method over complete rows, best first.

    Args:
        matrix: Rows by unit, columns by method.
        direction: Which end of the scale is best.

    Returns:
        Mean ranks over the complete rows only (``complete_row_count`` of them),
        sorted ascending (the best method first).
    """
    return per_unit_ranks(matrix=matrix, direction=direction).mean().sort_values(kind='stable')
