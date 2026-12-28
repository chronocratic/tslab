import numpy as np
import pandas as pd
import pytest

from tslab.lab.analysis.stats.p_values import annotate_tests, holm_adjust, stars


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
