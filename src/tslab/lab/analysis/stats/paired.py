"""Paired tests between two methods and their effect sizes.

Missing cells are never filled: a test uses the pairs both methods have.
"""

import dataclasses
from dataclasses import dataclass
import itertools

import numpy as np
import pandas as pd
import scipy.stats

from tslab.lab.analysis.stats.p_values import annotate_tests, DEFAULT_ALPHA

__all__ = [
    'DEFAULT_MIN_PAIRS',
    'PairedTest',
    'pairwise_consistency',
    'pairwise_wilcoxon',
    'rank_biserial',
    'wilcoxon_paired',
]

DEFAULT_MIN_PAIRS = 3
_PAIR_COLUMNS = ('method_a', 'method_b', 'n', 'median_diff', 'statistic', 'p_value', 'effect_size')
_CONSISTENCY_COLUMNS = (
    'method_a',
    'method_b',
    'n',
    'median_diff',
    'n_positive',
    'n_negative',
    'consistent',
    'mark',
)
_CONSISTENT_MARK = '\N{BULLET}'


@dataclass(frozen=True, kw_only=True)
class PairedTest:
    """The outcome of a paired Wilcoxon signed-rank test.

    Attributes:
        n: Number of complete pairs.
        median_diff: Median of left minus right.
        statistic: The Wilcoxon statistic, NaN when the test was skipped.
        p_value: The two-sided p-value, NaN when the test was skipped.
        effect_size: Matched-pairs rank-biserial correlation in [-1, 1].
    """

    n: int
    median_diff: float
    statistic: float
    p_value: float
    effect_size: float


def rank_biserial(*, differences: np.ndarray) -> float:
    """Return the matched-pairs rank-biserial correlation of paired differences.

    Args:
        differences: Left minus right for each pair. Zeros are ignored.

    Returns:
        ``(W+ - W-) / (W+ + W-)``, or 0.0 when no non-zero difference is left.
    """
    nonzero = differences[differences != 0]
    if nonzero.size == 0:
        return 0.0
    ranks = scipy.stats.rankdata(np.abs(nonzero))
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    return (positive - negative) / (positive + negative)


def wilcoxon_paired(
    *, left: pd.Series, right: pd.Series, min_pairs: int = DEFAULT_MIN_PAIRS
) -> PairedTest:
    """Run a two-sided paired Wilcoxon signed-rank test on the shared, complete pairs.

    Args:
        left: Scores of the first method, indexed by unit.
        right: Scores of the second method, indexed by unit.
        min_pairs: Fewer complete pairs than this skip the test.

    Returns:
        The test. When it is skipped (too few pairs, or every difference is zero)
        the statistic and p-value are NaN and the effect size is 0.0.
    """
    pairs = pd.concat([left, right], axis=1, join='inner').dropna()
    differences = (pairs.iloc[:, 0] - pairs.iloc[:, 1]).to_numpy(dtype=float)
    median_diff = float(np.median(differences)) if differences.size else float('nan')
    if differences.size < min_pairs or not differences.any():
        return PairedTest(
            n=int(differences.size),
            median_diff=median_diff,
            statistic=float('nan'),
            p_value=float('nan'),
            effect_size=0.0,
        )
    result = scipy.stats.wilcoxon(differences)
    return PairedTest(
        n=int(differences.size),
        median_diff=median_diff,
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        effect_size=rank_biserial(differences=differences),
    )


def pairwise_wilcoxon(
    *, matrix: pd.DataFrame, alpha: float = DEFAULT_ALPHA, min_pairs: int = DEFAULT_MIN_PAIRS
) -> pd.DataFrame:
    """Test every pair of method columns with a paired Wilcoxon test.

    Args:
        matrix: Rows by unit (for example dataset), columns by method.
        alpha: Significance level for the markers.
        min_pairs: Fewer complete pairs than this skip a test.

    Returns:
        One row per column pair, with Holm-adjusted p-values and markers.
    """
    rows = [
        {
            'method_a': method_a,
            'method_b': method_b,
            **dataclasses.asdict(
                wilcoxon_paired(left=matrix[method_a], right=matrix[method_b], min_pairs=min_pairs)
            ),
        }
        for method_a, method_b in itertools.combinations(matrix.columns, 2)
    ]
    return annotate_tests(table=pd.DataFrame(rows, columns=list(_PAIR_COLUMNS)), alpha=alpha)


def _sign_counts(*, differences: pd.Series, min_units: int) -> dict[str, object]:
    count = len(differences)
    positive = int((differences > 0).sum())
    negative = int((differences < 0).sum())
    consistent = count >= min_units and count in {positive, negative}
    return {
        'n': count,
        'median_diff': float(differences.median()),
        'n_positive': positive,
        'n_negative': negative,
        'consistent': consistent,
        'mark': _CONSISTENT_MARK if consistent else '',
    }


def pairwise_consistency(
    *, matrix: pd.DataFrame, min_units: int = DEFAULT_MIN_PAIRS
) -> pd.DataFrame:
    """Tell for every pair of methods whether one is ahead on every unit.

    Use it when there are few units: with 5 pairs the two-sided Wilcoxon p-value cannot go
    below 0.0625, and with 3 pairs not below 0.25, so no pair can pass a 0.05 level.

    Args:
        matrix: Rows by unit (for example dataset), columns by method.
        min_units: Fewer complete pairs than this are never consistent.

    Returns:
        One row per column pair: ``method_a, method_b, n, median_diff, n_positive,
        n_negative, consistent, mark``. Differences are ``a - b`` over the complete pairs.
        ``consistent`` means they all have the same nonzero sign, and ``mark`` is a bullet
        for a consistent pair, else empty.
    """
    rows = [
        {
            'method_a': method_a,
            'method_b': method_b,
            **_sign_counts(
                differences=(matrix[method_a] - matrix[method_b]).dropna(), min_units=min_units
            ),
        }
        for method_a, method_b in itertools.combinations(matrix.columns, 2)
    ]
    return pd.DataFrame(rows, columns=list(_CONSISTENCY_COLUMNS)).astype({'consistent': bool})
