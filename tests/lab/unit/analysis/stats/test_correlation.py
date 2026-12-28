import itertools
import math
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.stats

from tslab.lab.analysis.stats.correlation import (
    clustered_spearman,
    ClusteredCorrelation,
    correlations,
    kendall_permutation_test,
    partial_kendall,
    rank_agreement,
)


def test_rank_agreement_identical_and_reversed() -> None:
    left = pd.DataFrame({'a': [1.0, 1.0], 'b': [2.0, 2.0], 'c': [3.0, 3.0]}, index=['d1', 'd2'])
    assert rank_agreement(left=left, right=left).tolist() == [1.0, 1.0]
    assert rank_agreement(left=left, right=-left).tolist() == [-1.0, -1.0]


def test_correlations_columns_and_holm() -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({'x': np.arange(10.0), 'y': rng.normal(size=10), 't': np.arange(10.0)})
    table = correlations(frame=frame, columns=['x', 'y'], target='t')
    assert table['column'].tolist() == ['x', 'y']
    assert table.loc[0, 'rho'] == pytest.approx(1.0)
    assert (table['p_holm'] >= table['p_value']).all()


def test_correlations_rejects_target_in_columns() -> None:
    frame = pd.DataFrame({'x': [1.0, 2.0, 3.0], 't': [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="'t'"):
        correlations(frame=frame, columns=['x', 't'], target='t')


def clustered_rows(*, within: float, seed: int) -> pd.DataFrame:
    """9 models on 40 datasets; x and y share a dataset effect, y also follows x within one."""
    rng = np.random.default_rng(seed)
    rows = pd.MultiIndex.from_product(
        [[f'm{i}' for i in range(9)], [f'd{j}' for j in range(40)]], names=['model', 'dataset']
    ).to_frame(index=False)
    effect = rows['dataset'].map(
        dict(zip(rows['dataset'].unique(), rng.normal(size=40), strict=True))
    )
    rows['x'] = effect + rng.normal(size=len(rows))
    rows['y'] = effect + within * rows['x'] + rng.normal(size=len(rows))
    return rows


def clustered(*, rows: pd.DataFrame, seed: int = 0) -> ClusteredCorrelation:
    return clustered_spearman(
        frame=rows,
        x='x',
        y='y',
        strata=['dataset'],
        label='model',
        keys=['dataset'],
        rng=np.random.default_rng(seed),
        resamples=199,
    )


def test_clustered_spearman_ignores_a_shared_dataset_effect() -> None:
    rows = clustered_rows(within=0.0, seed=0)
    assert scipy.stats.spearmanr(rows['x'], rows['y']).pvalue < 1e-6
    result = clustered(rows=rows)
    assert result.n == len(rows)
    assert result.rho == pytest.approx(scipy.stats.spearmanr(rows['x'], rows['y']).statistic)
    assert result.p_value > 0.05


def test_clustered_spearman_finds_a_within_dataset_association() -> None:
    assert clustered(rows=clustered_rows(within=0.5, seed=0)).p_value < 0.01


def test_clustered_spearman_repeats_with_the_same_seed() -> None:
    rows = clustered_rows(within=0.05, seed=1)
    assert clustered(rows=rows, seed=4) == clustered(rows=rows, seed=4)


def test_clustered_spearman_drops_missing_values() -> None:
    rows = clustered_rows(within=0.5, seed=0)
    rows.loc[0, 'y'] = np.nan
    assert clustered(rows=rows).n == len(rows) - 1


def test_clustered_spearman_rejects_a_repeated_row() -> None:
    rows = clustered_rows(within=0.0, seed=0)
    with pytest.raises(ValueError, match=r"'d0'.*'m0'"):
        clustered(rows=pd.concat([rows, rows.iloc[[0]]]))


def test_clustered_spearman_has_no_p_value_without_exchangeable_labels() -> None:
    rows = clustered_rows(within=0.5, seed=0)
    result = clustered(rows=rows[rows['model'] == 'm0'])
    assert not math.isnan(result.rho)
    assert math.isnan(result.p_value)


def test_clustered_spearman_is_nan_for_a_constant_variable() -> None:
    rows = clustered_rows(within=0.0, seed=0).assign(x=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = clustered(rows=rows)
    assert math.isnan(result.rho)
    assert math.isnan(result.p_value)


def normal_series(*, size: int, seed: int) -> list[pd.Series]:
    rng = np.random.default_rng(seed)
    return [pd.Series(rng.normal(size=size)) for _ in range(3)]


@pytest.mark.parametrize('size', [8, 30])
def test_kendall_statistics_match_scipy_with_ties(size: int) -> None:
    rng = np.random.default_rng(size)
    x, y, z = (pd.Series(rng.integers(0, 4, size=size).astype(float)) for _ in range(3))
    plain = kendall_permutation_test(x=x, y=y, rng=np.random.default_rng(0), resamples=99)
    partial = kendall_permutation_test(x=x, y=y, z=z, rng=np.random.default_rng(0), resamples=99)
    assert (plain.n, partial.n) == (size, size)
    assert plain.tau == pytest.approx(scipy.stats.kendalltau(x, y).statistic)
    assert partial.tau == partial_kendall(x=x, y=y, z=z)


def test_partial_kendall_follows_the_formula() -> None:
    x, y, z = normal_series(size=12, seed=3)
    t_xy, t_xz, t_yz = (scipy.stats.kendalltau(a, b).statistic for a, b in ((x, y), (x, z), (y, z)))
    expected = (t_xy - t_xz * t_yz) / math.sqrt((1 - t_xz**2) * (1 - t_yz**2))
    assert partial_kendall(x=x, y=y, z=z) == pytest.approx(expected)


def test_partial_kendall_is_nan_when_z_ranks_x_perfectly() -> None:
    x = pd.Series([1.0, 2.0, 3.0, 4.0])
    y = pd.Series([2.0, 1.0, 4.0, 3.0])
    assert math.isnan(partial_kendall(x=x, y=y, z=2 * x))


def test_kendall_without_z_uses_x_and_y_alone() -> None:
    x = pd.Series([1.0, 3.0, 2.0, 5.0, 4.0, np.nan])
    y = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    result = kendall_permutation_test(x=x, y=y, rng=np.random.default_rng(0))
    assert result.n == 5
    assert result.tau == pytest.approx(scipy.stats.kendalltau(x[:5], y[:5]).statistic)


def test_kendall_missing_z_value_reduces_n_only_with_z() -> None:
    x, y, z = normal_series(size=8, seed=4)
    z.iloc[0] = np.nan
    assert kendall_permutation_test(x=x, y=y, rng=np.random.default_rng(0)).n == 8
    assert kendall_permutation_test(x=x, y=y, z=z, rng=np.random.default_rng(0)).n == 7


@pytest.mark.parametrize('use_z', [False, True])
def test_kendall_perfect_ranking_of_nine_is_half_the_identity_weight(*, use_z: bool) -> None:
    ranks = pd.Series(np.arange(9.0))
    z = normal_series(size=9, seed=1)[0] if use_z else None
    result = kendall_permutation_test(x=ranks, y=ranks, z=z, rng=np.random.default_rng(0))
    # the orderings that rank x like z, or in reverse, have no partial tau and are left out
    counted = math.factorial(9) - (2 if use_z else 0)
    assert result.p_value == pytest.approx(0.5 / counted, rel=1e-9)


def test_kendall_exact_p_equals_a_loop_over_the_orderings() -> None:
    x, y, _ = normal_series(size=5, seed=5)
    observed = scipy.stats.kendalltau(x, y).statistic
    null = np.array(
        [
            scipy.stats.kendalltau(x.to_numpy()[list(order)], y).statistic
            for order in itertools.permutations(range(5))
        ]
    )
    ties = np.isclose(null, observed)
    expected = np.mean((null > observed) & ~ties) + 0.5 * np.mean(ties)
    result = kendall_permutation_test(x=x, y=y, rng=np.random.default_rng(0))
    assert result.p_value == pytest.approx(expected)


@pytest.mark.parametrize('use_z', [False, True])
def test_kendall_random_orderings_never_give_zero(*, use_z: bool) -> None:
    ranks = pd.Series(np.arange(30.0))
    z = normal_series(size=30, seed=1)[0] if use_z else None
    result = kendall_permutation_test(
        x=ranks, y=ranks, z=z, rng=np.random.default_rng(0), resamples=4999
    )
    assert 0 < result.p_value < 0.001


def test_kendall_independent_values_are_not_significant() -> None:
    x, y, _ = normal_series(size=30, seed=2)
    result = kendall_permutation_test(x=x, y=y, rng=np.random.default_rng(0), resamples=999)
    assert 0.05 < result.p_value < 0.95


def test_kendall_agreement_through_z_vanishes_after_partialling() -> None:
    z, first, second = normal_series(size=30, seed=1)
    x, y = z + 0.3 * first, z + second
    plain = kendall_permutation_test(x=x, y=y, rng=np.random.default_rng(0), resamples=999)
    partial = kendall_permutation_test(x=x, y=y, z=z, rng=np.random.default_rng(0), resamples=999)
    assert plain.p_value < 0.01
    assert partial.p_value > 0.5


@pytest.mark.parametrize('use_z', [False, True])
def test_kendall_pairs_series_on_their_index(*, use_z: bool) -> None:
    x, y, z = normal_series(size=8, seed=6)
    shuffled = z.sample(frac=1, random_state=0)
    first = kendall_permutation_test(x=x, y=y, z=z if use_z else None, rng=np.random.default_rng(0))
    second = kendall_permutation_test(
        x=x, y=y.iloc[::-1], z=shuffled if use_z else None, rng=np.random.default_rng(0)
    )
    assert first == second


@pytest.mark.parametrize(
    ('x', 'z'),
    [
        ([1.0, 2.0, np.nan, 4.0], [1.0, 3.0, 2.0, np.nan]),
        ([1.0] * 4, [1.0, 3.0, 2.0, 4.0]),
        ([1.0] * 4, None),
        ([1.0, 2.0, np.nan, np.nan], None),
    ],
)
def test_kendall_is_nan_without_rows_or_spread(x: list[float], z: list[float] | None) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = kendall_permutation_test(
            x=pd.Series(x),
            y=pd.Series([2.0, 1.0, 4.0, 3.0]),
            z=None if z is None else pd.Series(z),
            rng=np.random.default_rng(0),
        )
    assert math.isnan(result.tau)
    assert math.isnan(result.p_value)


def test_kendall_constant_z_makes_only_the_partial_test_undefined() -> None:
    x, y, _ = normal_series(size=6, seed=0)
    plain = kendall_permutation_test(x=x, y=y, rng=np.random.default_rng(0))
    partial = kendall_permutation_test(
        x=x, y=y, z=pd.Series([1.0] * 6), rng=np.random.default_rng(0)
    )
    assert not math.isnan(plain.p_value)
    assert math.isnan(partial.p_value)
