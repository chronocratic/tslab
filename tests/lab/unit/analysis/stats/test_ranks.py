import numpy as np
import pandas as pd

from tslab.lab.analysis.stats.direction import Direction
from tslab.lab.analysis.stats.ranks import (
    average_ranks,
    complete_row_count,
    friedman,
    per_unit_ranks,
)


def test_friedman_uses_complete_rows() -> None:
    matrix = pd.DataFrame(
        {'a': [1, 2, 3, 4, np.nan], 'b': [2, 3, 4, 5, 1], 'c': [3, 4, 5, 6, 1]}, dtype=float
    )
    result = friedman(matrix=matrix)
    assert (result.datasets, result.methods) == (4, 3)
    assert result.p_value < 0.05


def test_friedman_nan_when_too_small() -> None:
    assert np.isnan(friedman(matrix=pd.DataFrame({'a': [1.0, 2.0], 'b': [2.0, 3.0]})).p_value)
    assert np.isnan(friedman(matrix=pd.DataFrame({'a': [1.0], 'b': [2.0], 'c': [3.0]})).p_value)


def test_average_ranks_with_ties() -> None:
    matrix = pd.DataFrame({'a': [0.9, 0.8], 'b': [0.9, 0.7], 'c': [0.1, 0.1]})
    higher = average_ranks(matrix=matrix, direction=Direction.HIGHER_IS_BETTER)
    assert higher.to_dict() == {'a': 1.25, 'b': 1.75, 'c': 3.0}
    assert list(higher.index) == ['a', 'b', 'c']
    lower = average_ranks(matrix=matrix, direction=Direction.LOWER_IS_BETTER)
    assert lower.index[0] == 'c'


def test_per_unit_ranks_skip_incomplete_rows() -> None:
    matrix = pd.DataFrame({'a': [1.0, np.nan], 'b': [2.0, 1.0]}, index=['d1', 'd2'])
    ranks = per_unit_ranks(matrix=matrix, direction=Direction.HIGHER_IS_BETTER)
    assert list(ranks.index) == ['d1']
    assert ranks.loc['d1'].to_dict() == {'a': 2.0, 'b': 1.0}


def test_complete_row_count() -> None:
    matrix = pd.DataFrame({'a': [1.0, np.nan, 3.0], 'b': [1.0, 2.0, 3.0]})
    assert complete_row_count(matrix=matrix) == 2
