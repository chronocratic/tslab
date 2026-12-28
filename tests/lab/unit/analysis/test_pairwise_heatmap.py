import io
from pathlib import Path
import subprocess
import sys
import textwrap

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pytest

from tslab.lab.analysis.pairwise_heatmap import pairwise_heatmap
from tslab.lab.analysis.stats.direction import Direction


def pair_table(*, rows: list[tuple[str, str, float, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=['method_a', 'method_b', 'median_diff', 'significance'])


THREE = pair_table(rows=[('a', 'b', 0.3, '***'), ('a', 'c', 0.5, 'n.s.'), ('c', 'b', 0.2, 'n/a')])


def draw(*, pairs: pd.DataFrame = THREE, **options: object) -> Figure:
    return pairwise_heatmap(pairs=pairs, direction=Direction.HIGHER_IS_BETTER, **options)  # ty: ignore[invalid-argument-type]


def cells(figure: Figure) -> np.ndarray:
    array = figure.axes[0].images[0].get_array()
    assert array is not None
    return np.ma.filled(array.astype(float), np.nan)


def test_pairwise_heatmap_cells_are_row_minus_column() -> None:
    values = cells(draw())
    # first appearance gives a, c, b: rows c, b and columns a, c
    np.testing.assert_allclose(values, [[-0.5, np.nan], [-0.3, -0.2]])


def test_pairwise_heatmap_names_the_triangle() -> None:
    axis = draw().axes[0]
    assert [label.get_text() for label in axis.get_yticklabels()] == ['c', 'b']
    assert [label.get_text() for label in axis.get_xticklabels()] == ['a', 'c']


def test_pairwise_heatmap_writes_only_real_marks() -> None:
    assert [text.get_text() for text in draw().axes[0].texts] == ['***']
    bullets = THREE.rename(columns={'significance': 'mark'}).assign(mark=['\N{BULLET}', '', ''])
    figure = draw(pairs=bullets, mark='mark')
    assert [text.get_text() for text in figure.axes[0].texts] == ['\N{BULLET}']


def test_pairwise_heatmap_uses_labels_with_a_fallback() -> None:
    axis = draw(labels={'a': 'Alpha', 'c': 'Gamma'}, value_label='Gap').axes[0]
    assert [label.get_text() for label in axis.get_yticklabels()] == ['Gamma', 'b']
    assert [label.get_text() for label in axis.get_xticklabels()] == ['Alpha', 'Gamma']
    assert axis.figure.axes[1].get_xlabel() == 'Gap'


@pytest.mark.parametrize(
    'rows',
    [[('a', 'b', 0.1, ''), ('a', 'b', 0.2, '')], [('a', 'b', 0.1, ''), ('b', 'a', -0.1, '')]],
)
def test_pairwise_heatmap_rejects_a_repeated_pair(rows: list[tuple[str, str, float, str]]) -> None:
    with pytest.raises(ValueError, match='more than one row'):
        draw(pairs=pair_table(rows=rows))


def test_pairwise_heatmap_rejects_an_empty_table() -> None:
    with pytest.raises(ValueError, match='no pairs'):
        draw(pairs=pair_table(rows=[]))


def test_pairwise_heatmap_renders_all_zero_differences() -> None:
    figure = draw(pairs=pair_table(rows=[('a', 'b', 0.0, '')]))
    figure.savefig(io.BytesIO(), format='png')
    norm = figure.axes[0].images[0].norm
    assert float(np.asarray(norm(np.asarray(0.0)))) == pytest.approx(0.5)


def test_pairwise_heatmap_leaves_a_nan_pair_blank() -> None:
    figure = draw(pairs=pair_table(rows=[('a', 'b', np.nan, '***')]))
    assert np.isnan(cells(figure)).all()
    assert not figure.axes[0].texts


def test_pairwise_heatmap_empty_cells_are_transparent_white() -> None:
    # EPS drops transparency, so the color under it has to be white
    assert draw().axes[0].images[0].cmap(np.nan) == (1.0, 1.0, 1.0, 0.0)


@pytest.mark.parametrize(('file_format', 'magic'), [('pdf', b'%PDF'), ('png', b'\x89PNG')])
def test_pairwise_heatmap_saves(file_format: str, magic: bytes) -> None:
    buffer = io.BytesIO()
    draw().savefig(buffer, format=file_format)
    assert buffer.getvalue().startswith(magic)


def test_pairwise_heatmap_uses_no_pyplot(tmp_path: Path) -> None:
    script = tmp_path / 'check.py'
    script.write_text(
        textwrap.dedent(
            """
            import sys
            import pandas as pd
            from tslab.lab.analysis.pairwise_heatmap import pairwise_heatmap
            from tslab.lab.analysis.stats.direction import Direction

            pairs = pd.DataFrame(
                {'method_a': ['a'], 'method_b': ['b'], 'median_diff': [1.0], 'significance': ['*']}
            )
            assert pairwise_heatmap(pairs=pairs, direction=Direction.HIGHER_IS_BETTER)
            assert 'matplotlib.pyplot' not in sys.modules
            """
        ),
        encoding='utf-8',
    )
    subprocess.run([sys.executable, str(script)], check=True)  # noqa: S603 # why: runs this interpreter on a fixed script
