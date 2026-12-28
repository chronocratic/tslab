import numpy as np
import pandas as pd
import pytest
import scipy.stats

from tslab.lab.analysis.stats.p_values import annotate_tests, holm_adjust, stars, stouffer


def test_holm_adjust_keeps_order_and_nan() -> None:
    p_values = pd.Series([0.01, 0.04, 0.03, np.nan], index=list('abcd'))
    result = holm_adjust(p_values=p_values)
    assert list(result.index) == list('abcd')
    assert result.iloc[:3].tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(result['d'])
    assert holm_adjust(p_values=pd.Series([0.6, 0.7])).max() <= 1.0


@pytest.mark.parametrize(
    ('p_value', 'marker'),
    [(0.0005, '***'), (0.005, '**'), (0.03, '*'), (0.05, 'n.s.'), (np.nan, 'n/a')],
)
def test_stars(p_value: float, marker: str) -> None:
    assert stars(p_value=p_value) == marker


def test_annotate_tests_returns_a_new_frame() -> None:
    table = pd.DataFrame({'p_value': [0.01, 0.2]})
    result = annotate_tests(table=table)
    assert list(table.columns) == ['p_value']
    assert result['significance'].tolist() == ['*', 'n.s.']


def test_holm_adjust_with_duplicate_index_labels() -> None:
    p_values = pd.Series([0.01, 0.04, 0.03, 0.5], index=[0, 1, 0, 1])
    assert holm_adjust(p_values=p_values).tolist() == pytest.approx([0.04, 0.09, 0.09, 0.5])


def test_stouffer_is_the_two_sided_scipy_combination() -> None:
    p_values = pd.Series([0.01, 0.2, 0.6, np.nan])
    one_sided = scipy.stats.combine_pvalues([0.01, 0.2, 0.6], method='stouffer').pvalue
    assert stouffer(p_values=p_values) == pytest.approx(2 * min(one_sided, 1 - one_sided))


def test_stouffer_counts_a_group_of_equal_p_values_once() -> None:
    p_values = pd.Series([0.01, 0.01], index=['a', 'b'])
    groups = pd.Series(['g', 'g'], index=['a', 'b'])
    grouped = stouffer(p_values=p_values, groups=groups)
    assert grouped == pytest.approx(stouffer(p_values=p_values.iloc[:1]))
    assert grouped > stouffer(p_values=p_values)


def test_stouffer_of_one_half_is_one() -> None:
    assert stouffer(p_values=pd.Series([0.5])) == pytest.approx(1.0)


@pytest.mark.parametrize('bad', [0.0, 1.0, -0.1, 1.5, np.inf])
def test_stouffer_rejects_p_values_without_a_finite_z_score(bad: float) -> None:
    with pytest.raises(ValueError, match='mid-p'):
        stouffer(p_values=pd.Series([0.2, bad]))


def test_stouffer_rejects_groups_with_another_index() -> None:
    with pytest.raises(ValueError, match='index'):
        stouffer(p_values=pd.Series([0.2, 0.3]), groups=pd.Series(['g', 'h'], index=[1, 2]))


def test_stouffer_needs_a_group_for_every_used_p_value() -> None:
    with pytest.raises(ValueError, match='group'):
        stouffer(p_values=pd.Series([0.2, 0.3]), groups=pd.Series(['g', None]))
    skipped = stouffer(p_values=pd.Series([0.2, np.nan]), groups=pd.Series(['g', None]))
    assert skipped == pytest.approx(stouffer(p_values=pd.Series([0.2])))


def test_stouffer_without_valid_p_values_is_nan() -> None:
    assert np.isnan(stouffer(p_values=pd.Series([np.nan, np.nan])))
