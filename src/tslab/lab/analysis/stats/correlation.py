"""Correlations between score columns and tables, and tests that respect dependent rows."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cache
import itertools

import numpy as np
import pandas as pd
import scipy.stats

from tslab.lab.analysis.stats.p_values import annotate_tests, DEFAULT_ALPHA
from tslab.lab.analysis.stats.paired import DEFAULT_MIN_PAIRS

__all__ = [
    'ClusteredCorrelation',
    'KendallTest',
    'clustered_spearman',
    'correlations',
    'kendall_permutation_test',
    'partial_kendall',
    'rank_agreement',
]

DEFAULT_CLUSTERED_RESAMPLES = 999
DEFAULT_KENDALL_RESAMPLES = 99_999
# Rounding in a resampled rho must not break a tie with the observed one.
_TIE_TOLERANCE = 1e-12
# Up to this many rows every ordering is enumerated (9! = 362,880).
_MAX_EXACT_ROWS = 9
_MIN_KENDALL_ROWS = 3
# Pair signs held at once when orderings are drawn at random, to bound memory.
_BLOCK_CELLS = 4_000_000


def rank_agreement(*, left: pd.DataFrame, right: pd.DataFrame) -> pd.Series:
    """Return the Kendall tau between two score tables for each shared row.

    Args:
        left: Rows by unit, columns by method.
        right: Same layout; only shared rows and columns are compared.

    Returns:
        Kendall tau per shared row. Rows with a missing value are dropped.
    """
    columns = left.columns.intersection(right.columns)
    rows = left.index.intersection(right.index)
    first = left.loc[rows, columns].dropna()
    second = right.loc[first.index, columns].dropna()
    first = first.loc[second.index]
    taus = {
        row: float(scipy.stats.kendalltau(first.loc[row], second.loc[row]).statistic)
        for row in first.index
    }
    return pd.Series(taus, index=first.index, dtype=float)


def correlations(
    *,
    frame: pd.DataFrame,
    columns: Sequence[str],
    target: str,
    alpha: float = DEFAULT_ALPHA,
    min_pairs: int = DEFAULT_MIN_PAIRS,
) -> pd.DataFrame:
    """Return the Spearman correlation of each column with a target column.

    Args:
        frame: The observations.
        columns: Columns to correlate with ``target``.
        target: The column they are compared against.
        alpha: Significance level for the markers.
        min_pairs: Fewer complete pairs (or a constant column) give NaN.

    Returns:
        A frame with columns ``column, n, rho, p_value, p_holm, significance``.

    Raises:
        ValueError: If ``target`` is one of ``columns``.
    """
    if target in columns:
        message = f'target {target!r} must not be one of the columns'
        raise ValueError(message)
    rows = []
    for column in columns:
        pairs = frame[[column, target]].dropna()
        usable = len(pairs) >= min_pairs and (pairs.min() < pairs.max()).all()
        result = scipy.stats.spearmanr(pairs[column], pairs[target]) if usable else None
        rows.append(
            {
                'column': column,
                'n': len(pairs),
                'rho': float(result.statistic) if result else float('nan'),
                'p_value': float(result.pvalue) if result else float('nan'),
            }
        )
    table = pd.DataFrame(rows, columns=['column', 'n', 'rho', 'p_value'])
    return annotate_tests(table=table, alpha=alpha)


@dataclass(frozen=True, kw_only=True)
class ClusteredCorrelation:
    """A Spearman correlation tested with whole blocks of rows moved together.

    Attributes:
        n: Number of complete rows.
        rho: Spearman correlation over all rows, NaN when a variable is constant.
        p_value: Two-sided permutation p-value, NaN when it cannot be computed.
    """

    n: int
    rho: float
    p_value: float


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size == 0 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float('nan')
    return float(scipy.stats.spearmanr(x, y).statistic)


def _group_codes(*, rows: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """Number the distinct value combinations of ``columns``, in order of first appearance."""
    if not columns:
        return np.zeros(len(rows), dtype=int)
    return rows.groupby(list(columns), sort=False).ngroup().to_numpy()


def clustered_spearman(  # noqa: PLR0913 # why: keyword-only public API; each option is documented
    *,
    frame: pd.DataFrame,
    x: str,
    y: str,
    strata: Sequence[str],
    label: str,
    keys: Sequence[str],
    rng: np.random.Generator,
    resamples: int = DEFAULT_CLUSTERED_RESAMPLES,
) -> ClusteredCorrelation:
    """Test a Spearman correlation when rows share strata and labels.

    Rows with the same stratum and label form a block (for example the rows of one model
    on one dataset). Each resample permutes the labels within every stratum and moves whole
    blocks of ``y``: the row of a (stratum, label, key) takes the ``y`` of the permuted
    label with the same key. A row whose counterpart is missing is left out of that
    resample.

    Args:
        frame: One row per stratum, label and key.
        x: First score column.
        y: Second score column, the one that is permuted.
        strata: Columns whose values labels never cross, such as the dataset.
        label: Column of the labels that are exchangeable under the null, such as the model.
        keys: Columns that tell the rows of one block apart, such as the seed.
        rng: Random generator, so a seed makes the result repeatable.
        resamples: Number of random relabelings.

    Returns:
        The correlation. The p-value is ``(1 + exceed) / (resamples + 1)``, where a resample
        with an undefined rho counts as exceeding. It is NaN when rho is undefined or when no
        stratum has two labels.

    Raises:
        ValueError: If two rows share the strata, label and keys.
    """
    identity = list(dict.fromkeys([*strata, label, *keys]))
    rows = frame[list(dict.fromkeys([*identity, x, y]))].dropna()
    repeated = rows[rows.duplicated(subset=identity)]
    if not repeated.empty:
        first = repeated.iloc[0][identity].to_dict()
        message = f'more than one row for {first}; add a column to keys or average the rows'
        raise ValueError(message)
    x_values, y_values = rows[x].to_numpy(dtype=float), rows[y].to_numpy(dtype=float)
    rho = _spearman(x_values, y_values)
    block_of_row = _group_codes(rows=rows, columns=[*strata, label])
    key_of_row = _group_codes(rows=rows, columns=keys)
    first_rows = np.unique(block_of_row, return_index=True)[1]
    stratum_of_block = _group_codes(rows=rows, columns=strata)[first_rows]
    positions = [np.flatnonzero(stratum_of_block == s) for s in np.unique(stratum_of_block)]
    if np.isnan(rho) or all(len(members) == 1 for members in positions):
        return ClusteredCorrelation(n=len(rows), rho=rho, p_value=float('nan'))
    table = np.full((len(first_rows), key_of_row.max() + 1), np.nan)
    table[block_of_row, key_of_row] = y_values

    def exceeds() -> bool:
        target = np.arange(len(first_rows))
        for members in positions:
            target[members] = rng.permutation(members)
        permuted = table[target[block_of_row], key_of_row]
        present = ~np.isnan(permuted)
        resampled = _spearman(x_values[present], permuted[present])
        return bool(np.isnan(resampled) or abs(resampled) >= abs(rho) - _TIE_TOLERANCE)

    exceed = sum(exceeds() for _ in range(resamples))
    return ClusteredCorrelation(n=len(rows), rho=rho, p_value=(1 + exceed) / (resamples + 1))


@dataclass(frozen=True, kw_only=True)
class KendallTest:
    """A Kendall tau, plain or partial, with its one-sided permutation p-value.

    Attributes:
        n: Number of complete rows.
        tau: Kendall tau-b, or the partial tau when the test had a ``z``; NaN when undefined.
        p_value: One-sided mid-p of ``tau`` for a positive association, NaN when undefined.
    """

    n: int
    tau: float
    p_value: float


def _complete_rows(series: Sequence[pd.Series]) -> np.ndarray:
    return pd.concat(series, axis=1, join='inner').dropna().to_numpy(dtype=float).T


def _sign_matrix(values: np.ndarray) -> np.ndarray:
    return np.sign(values[:, None] - values[None, :]).astype(np.int8)


def _observed_signs(values: np.ndarray) -> np.ndarray:
    return _sign_matrix(values)[np.triu_indices(len(values), k=1)]


def _pair_codes(orderings: np.ndarray) -> np.ndarray:
    """Flat index into an ``n x n`` sign matrix of every pair ``i < j`` of each ordering."""
    n = orderings.shape[1]
    first, second = np.triu_indices(n, k=1)
    return orderings[:, first] * n + orderings[:, second]


@cache
def _every_pair_codes(n: int) -> np.ndarray:
    # why: cached because the same small sizes recur across datasets
    orderings = np.array(list(itertools.permutations(range(n))), dtype=np.int16)
    return _pair_codes(orderings)


def _random_pair_codes(*, n: int, rng: np.random.Generator, resamples: int) -> Iterator[np.ndarray]:
    identity = np.arange(n)
    # why: the observed ordering belongs to the null, so a p-value is never 0
    yield _pair_codes(identity[None, :])
    block = max(1, _BLOCK_CELLS // (n * (n - 1) // 2))
    for start in range(0, resamples, block):
        rows = min(block, resamples - start)
        yield _pair_codes(rng.permuted(np.tile(identity, (rows, 1)), axis=1))


def _tau_b(*, signs: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Tau-b from pair signs, for one variable or one row per ordering of it."""
    # reordering a variable keeps its number of untied pairs
    untied = np.count_nonzero(np.atleast_2d(signs)[0]) * np.count_nonzero(other)
    # why: int64 signs widen the int8 product, so the sum cannot overflow
    with np.errstate(divide='ignore', invalid='ignore'):
        return (signs @ other.astype(np.int64)) / np.sqrt(untied)


def _kendall_statistic(
    *, permuted_x: np.ndarray, y: np.ndarray, z: np.ndarray | None
) -> np.ndarray:
    """Tau of every ordering of ``x`` with ``y``, partial when ``z`` is given.

    Args:
        permuted_x: Pair signs of ``x``, one row per ordering.
        y: Pair signs of ``y``.
        z: Pair signs of ``z``, or ``None`` for the plain tau.

    Returns:
        One statistic per ordering.
    """
    t_xy = _tau_b(signs=permuted_x, other=y)
    if z is None:
        return t_xy
    t_xz = _tau_b(signs=permuted_x, other=z)
    t_yz = _tau_b(signs=y, other=z)
    with np.errstate(divide='ignore', invalid='ignore'):
        denominator = np.sqrt((1 - t_xz**2) * (1 - t_yz**2))
        return np.where(denominator > 0, (t_xy - t_xz * t_yz) / denominator, np.nan)


def partial_kendall(*, x: pd.Series, y: pd.Series, z: pd.Series) -> float:
    """Return the partial Kendall tau of ``x`` and ``y`` given ``z``.

    Args:
        x: First score, indexed by unit.
        y: Second score.
        z: The score whose influence is taken out.

    Returns:
        ``(t_xy - t_xz t_yz) / sqrt((1 - t_xz^2)(1 - t_yz^2))`` over the shared, complete
        rows; NaN when ``z`` ranks ``x`` or ``y`` perfectly or a tau is undefined.
    """
    signs_x, signs_y, signs_z = (_observed_signs(values) for values in _complete_rows([x, y, z]))
    return float(_kendall_statistic(permuted_x=signs_x[None, :], y=signs_y, z=signs_z)[0])


def kendall_permutation_test(
    *,
    x: pd.Series,
    y: pd.Series,
    z: pd.Series | None = None,
    rng: np.random.Generator,
    resamples: int = DEFAULT_KENDALL_RESAMPLES,
) -> KendallTest:
    """Permutation test of the Kendall tau of ``x`` and ``y``, or of their partial tau.

    ``x`` is permuted with the other variables fixed. Up to 9 rows every ordering is counted,
    so the test is exact; above that ``resamples`` random orderings and the observed one form
    the null. The p-value is one-sided, for a positive association: the mid-p
    ``P(T > t) + P(T = t) / 2``, which is never 0 or 1, so it can be combined with
    :func:`~tslab.lab.analysis.stouffer`.

    With ``z`` the null is that ``x`` is unrelated to both ``y`` and ``z``. It is not a test of
    independence given ``z``: when ``z`` drives ``x`` and ``y`` with some noise, their partial
    tau is above 0 and the p-value is often small although nothing else links them.

    Args:
        x: First score, indexed by unit.
        y: Second score.
        z: A score whose influence is taken out, which makes the test one of the partial tau.
        rng: Random generator, used above 9 rows.
        resamples: Number of random orderings above 9 rows.

    Returns:
        The test over the rows that are complete in the given variables. Values that are
        undefined (fewer than 3 such rows or a constant variable) are NaN.
    """
    values = _complete_rows([series for series in (x, y, z) if series is not None])
    n = values.shape[1]
    if n < _MIN_KENDALL_ROWS:
        return KendallTest(n=n, tau=float('nan'), p_value=float('nan'))
    signs_x = _sign_matrix(values[0]).ravel()
    signs_y = _observed_signs(values[1])
    signs_z = None if z is None else _observed_signs(values[2])

    def statistics(codes: np.ndarray) -> np.ndarray:
        return _kendall_statistic(permuted_x=signs_x[codes], y=signs_y, z=signs_z)

    observed = float(statistics(_pair_codes(np.arange(n)[None, :]))[0])
    if np.isnan(observed):
        return KendallTest(n=n, tau=observed, p_value=observed)
    blocks = (
        iter([_every_pair_codes(n)])
        if n <= _MAX_EXACT_ROWS
        else _random_pair_codes(n=n, rng=rng, resamples=resamples)
    )
    above = tied = total = 0
    for codes in blocks:
        null = statistics(codes)
        ties = np.isclose(null, observed)
        above += int(((null > observed) & ~ties).sum())
        tied += int(ties.sum())
        total += int((~np.isnan(null)).sum())
    return KendallTest(n=n, tau=observed, p_value=(above + tied / 2) / total)
