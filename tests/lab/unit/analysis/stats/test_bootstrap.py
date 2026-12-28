import numpy as np

from tslab.lab.analysis.stats.bootstrap import bootstrap_median


def test_bootstrap_median_repeats_and_handles_empty() -> None:
    values = np.arange(20.0)
    first = bootstrap_median(values=values, rng=np.random.default_rng(3))
    assert first == bootstrap_median(values=values, rng=np.random.default_rng(3))
    assert first[1] <= first[0] <= first[2]
    assert first[0] == 9.5
    empty = bootstrap_median(values=np.array([np.nan]), rng=np.random.default_rng(0))
    assert all(np.isnan(empty))
