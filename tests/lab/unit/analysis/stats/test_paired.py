import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.stats

from tslab.lab.analysis.stats.paired import (
    pairwise_consistency,
    pairwise_wilcoxon,
    rank_biserial,
    wilcoxon_paired,
)


@pytest.mark.parametrize(
    ('differences', 'expected'),
    [
        ([1.0, 2.0, 3.0], 1.0),
        ([1.0, 2.0, -3.0], 0.0),
        ([-1.0, 2.0, 3.0], 4 / 6),
        ([0.0, 0.0], 0.0),
        ([0.0, 1.0], 1.0),
    ],
)
def test_rank_biserial(differences: list[float], expected: float) -> None:
    assert rank_biserial(differences=np.array(differences)) == pytest.approx(expected)


def test_wilcoxon_paired_matches_scipy() -> None:
    rng = np.random.default_rng(0)
    left = pd.Series(rng.normal(size=12))
    right = left - rng.normal(0.5, 0.2, size=12)
    result = wilcoxon_paired(left=left, right=right)
    reference = scipy.stats.wilcoxon(left - right)
    assert (result.statistic, result.p_value) == pytest.approx(
        (reference.statistic, reference.pvalue)
    )
    assert result.n == 12
    assert result.median_diff == pytest.approx(float(np.median(left - right)))


def test_wilcoxon_paired_skips_few_pairs_and_all_zero() -> None:
    few = wilcoxon_paired(left=pd.Series([1.0, 2.0]), right=pd.Series([0.0, 1.0]))
    zero = wilcoxon_paired(left=pd.Series([1.0] * 5), right=pd.Series([1.0] * 5))
    for result in (few, zero):
        assert np.isnan(result.statistic)
        assert np.isnan(result.p_value)
        assert result.effect_size == 0.0


def test_wilcoxon_paired_pairs_on_shared_index_without_nan() -> None:
    left = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0], index=list('abcde'))
    right = pd.Series([0.0, 1.0, 1.0, 3.0], index=list('abcd'))
    assert wilcoxon_paired(left=left, right=right).n == 3


def test_pairwise_wilcoxon_rows() -> None:
    matrix = pd.DataFrame(np.random.default_rng(1).normal(size=(8, 4)), columns=list('wxyz'))
    table = pairwise_wilcoxon(matrix=matrix)
    assert len(table) == 6
    assert list(table.columns) == [
        'method_a',
        'method_b',
        'n',
        'median_diff',
        'statistic',
        'p_value',
        'effect_size',
        'p_holm',
        'significance',
    ]
    assert (table['method_a'].iloc[0], table['method_b'].iloc[0]) == ('w', 'x')


@pytest.mark.parametrize(
    ('differences', 'consistent', 'positive', 'negative'),
    [
        ([1.0, 2.0, 3.0], True, 3, 0),
        ([-1.0, -2.0, -3.0], True, 0, 3),
        ([1.0, -2.0, 3.0], False, 2, 1),
        ([1.0, 0.0, 3.0], False, 2, 0),
        ([1.0], False, 1, 0),
        ([1.0, 2.0], False, 2, 0),
    ],
)
def test_pairwise_consistency_needs_one_nonzero_sign(
    *, differences: list[float], consistent: bool, positive: int, negative: int
) -> None:
    matrix = pd.DataFrame({'a': differences, 'b': [0.0] * len(differences)})
    row = pairwise_consistency(matrix=matrix).iloc[0]
    assert (row['method_a'], row['method_b'], row['n']) == ('a', 'b', len(differences))
    assert (row['n_positive'], row['n_negative']) == (positive, negative)
    assert bool(row['consistent']) is consistent
    assert row['mark'] == ('\N{BULLET}' if consistent else '')
    assert row['median_diff'] == pytest.approx(float(np.median(differences)))


def test_pairwise_consistency_drops_incomplete_rows_per_pair() -> None:
    matrix = pd.DataFrame(
        {'a': [1.0, 2.0, 3.0, np.nan], 'b': [0.0, 0.0, 0.0, 0.0], 'c': [np.nan] * 4}
    )
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        table = pairwise_consistency(matrix=matrix)
    assert table['n'].tolist() == [3, 0, 0]
    assert table['consistent'].tolist() == [True, False, False]
    assert table['median_diff'].isna().tolist() == [False, True, True]


def test_pairwise_consistency_of_one_method_is_empty() -> None:
    table = pairwise_consistency(matrix=pd.DataFrame({'a': [1.0]}))
    assert table.empty
    assert list(table.columns) == [
        'method_a',
        'method_b',
        'n',
        'median_diff',
        'n_positive',
        'n_negative',
        'consistent',
        'mark',
    ]
