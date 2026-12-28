import io
from pathlib import Path
import subprocess
import sys
import textwrap

from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pytest

from tslab.lab.analysis.forest_plot import forest_plot, median_intervals


def scores(*, methods: tuple[str, ...] = ('a', 'b')) -> pd.DataFrame:
    rows = [
        {'dataset': f'd{unit}', 'method': method, 'attack': attack, 'score': float(unit + shift)}
        for shift, method in enumerate(methods)
        for attack in ('x', 'y')
        for unit in range(9)
    ]
    return pd.DataFrame(rows)


def intervals_of(frame: pd.DataFrame, *, series: str | None = 'attack') -> pd.DataFrame:
    return median_intervals(
        frame=frame, unit='dataset', method='method', value='score', series=series, seed=0
    )


def table(*, rows: list[tuple[str, str, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=['method', 'series', 'estimate', 'lower', 'upper'])


ONE_SERIES = table(rows=[('b', '', 1.0, 0.5, 2.0), ('a', '', 3.0, 2.5, 3.5)])
TWO_SERIES = table(
    rows=[('a', 'x', 1.0, 0.5, 1.5), ('b', 'x', 2.0, 1.5, 2.5), ('a', 'y', 3.0, 2.5, 3.5)]
)


def axes_of(figure: Figure) -> Axes:
    return figure.axes[0]


def markers(axis: Axes) -> list[np.ndarray]:
    """Marker x positions per series, leaving the reference and separator lines out."""
    return [
        np.asarray(line.get_xdata(), dtype=float)
        for line in axis.lines
        if line.get_marker() != 'None'
    ]


def test_median_intervals_bracket_the_median() -> None:
    result = intervals_of(scores())
    assert list(result.columns) == ['method', 'series', 'n', 'estimate', 'lower', 'upper']
    row = result.iloc[0]
    assert (row['method'], row['series'], row['n'], row['estimate']) == ('a', 'x', 9, 4.0)
    assert 0 <= row['lower'] < 4.0 < row['upper'] <= 8


def test_median_intervals_without_series_count_only_values() -> None:
    frame = scores()
    frame = frame[frame['attack'] == 'x'].reset_index(drop=True)
    frame.loc[0, 'score'] = np.nan
    result = intervals_of(frame, series=None)
    assert result['series'].tolist() == ['', '']
    assert result['n'].tolist() == [8, 9]


def test_median_intervals_do_not_change_when_a_method_is_added() -> None:
    before = intervals_of(scores())
    after = intervals_of(scores(methods=('a', 'b', 'c')))
    kept = after[after['method'] != 'c'].reset_index(drop=True)
    pd.testing.assert_frame_equal(kept, before)


def test_median_intervals_reject_unaveraged_seeds() -> None:
    frame = scores()
    with pytest.raises(ValueError, match='average the seeds'):
        intervals_of(pd.concat([frame, frame.iloc[[0]]]))


def test_median_intervals_reject_a_missing_series() -> None:
    frame = scores()
    frame['attack'] = frame['attack'].where(frame['attack'] != 'x')
    with pytest.raises(ValueError, match='missing value'):
        intervals_of(frame)


def test_forest_plot_draws_a_table_read_back_from_csv() -> None:
    restored = pd.read_csv(io.StringIO(ONE_SERIES.to_csv(index=False)))
    axis = axes_of(forest_plot(intervals=restored, value_label='Error'))
    np.testing.assert_allclose(markers(axis)[0], [1.0, 3.0])


def test_forest_plot_draws_estimates_and_bounds() -> None:
    axis = axes_of(forest_plot(intervals=ONE_SERIES, value_label='Error'))
    np.testing.assert_allclose(markers(axis)[0], [1.0, 3.0])
    intervals = axis.collections[0]
    assert isinstance(intervals, LineCollection)
    segments = intervals.get_segments()
    assert [(segment[0][0], segment[1][0]) for segment in segments] == [(0.5, 2.0), (2.5, 3.5)]
    assert axis.get_xlabel() == 'Error'


def test_forest_plot_puts_the_first_method_on_top() -> None:
    axis = axes_of(forest_plot(intervals=ONE_SERIES, value_label='Error', labels={'b': 'Beta'}))
    assert [label.get_text() for label in axis.get_yticklabels()] == ['Beta', 'a']
    bottom, top = axis.get_ylim()
    assert bottom > top


@pytest.mark.parametrize(('reference', 'dashed'), [(None, 0), (2.0, 1)])
def test_forest_plot_draws_the_reference(reference: float | None, dashed: int) -> None:
    figure = forest_plot(intervals=ONE_SERIES, value_label='Error', reference=reference)
    lines = [line for line in axes_of(figure).lines if line.get_linestyle() == '--']
    assert len(lines) == dashed
    assert all(np.asarray(line.get_xdata())[0] == reference for line in lines)


def test_forest_plot_keeps_the_row_of_a_method_without_a_series() -> None:
    figure = forest_plot(intervals=TWO_SERIES, value_label='Error', series_labels={'x': 'Mean'})
    axis = axes_of(figure)
    assert [label.get_text() for label in axis.get_yticklabels()] == ['a', 'b']
    first, second = markers(axis)
    np.testing.assert_allclose(first, [1.0, 2.0])
    np.testing.assert_allclose(second, [3.0, np.nan])
    assert [text.get_text() for text in figure.legends[0].get_texts()] == ['Mean', 'y']


def test_forest_plot_has_no_legend_for_one_series() -> None:
    figure = forest_plot(intervals=ONE_SERIES, value_label='Error')
    assert not figure.legends
    assert axes_of(figure).get_legend() is None


@pytest.mark.parametrize(
    ('intervals', 'message'),
    [
        (table(rows=[('a', '', 1, 0, 2), ('a', '', 1, 0, 2)]), 'more than one row'),
        (table(rows=[]), 'no intervals'),
    ],
)
def test_forest_plot_rejects_bad_tables(intervals: pd.DataFrame, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        forest_plot(intervals=intervals, value_label='Error')


def test_forest_plot_saves() -> None:
    nan = float('nan')
    buffer = io.BytesIO()
    forest_plot(intervals=table(rows=[('a', '', nan, nan, nan)]), value_label='e').savefig(
        buffer, format='png'
    )
    assert buffer.getvalue().startswith(b'\x89PNG')


def test_forest_plot_uses_no_pyplot(tmp_path: Path) -> None:
    script = tmp_path / 'check.py'
    script.write_text(
        textwrap.dedent(
            """
            import sys
            import pandas as pd
            from tslab.lab.analysis.forest_plot import forest_plot

            intervals = pd.DataFrame(
                {'method': ['a'], 'series': [''], 'estimate': [1.0], 'lower': [0.0], 'upper': [2.0]}
            )
            assert forest_plot(intervals=intervals, value_label='Error')
            assert 'matplotlib.pyplot' not in sys.modules
            """
        ),
        encoding='utf-8',
    )
    subprocess.run([sys.executable, str(script)], check=True)  # noqa: S603 # why: runs this interpreter on a fixed script
