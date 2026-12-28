import numpy as np
import pandas as pd
import pytest

from tslab.lab.analysis.stats.correlation import correlations, rank_agreement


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
