"""Bootstrap confidence intervals."""

import numpy as np
import pandas as pd

__all__ = ['DEFAULT_BOOTSTRAP_SAMPLES', 'DEFAULT_CONFIDENCE', 'bootstrap_median']

DEFAULT_BOOTSTRAP_SAMPLES = 2000
DEFAULT_CONFIDENCE = 0.95


def bootstrap_median(
    *,
    values: pd.Series | np.ndarray,
    rng: np.random.Generator,
    samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float, float]:
    """Return the median and a percentile bootstrap confidence interval.

    Args:
        values: The observations. NaN entries are dropped.
        rng: Random generator, so a seed makes the result repeatable.
        samples: Number of resamples.
        confidence: Coverage of the interval.

    Returns:
        ``(median, lower, upper)``; all NaN when there are no observations.
    """
    data = np.asarray(values, dtype=float)
    data = data[~np.isnan(data)]
    if data.size == 0:
        nan = float('nan')
        return nan, nan, nan
    medians = np.median(rng.choice(data, size=(samples, data.size), replace=True), axis=1)
    tail = (1 - confidence) / 2 * 100
    lower, upper = np.percentile(medians, [tail, 100 - tail])
    return float(np.median(data)), float(lower), float(upper)
