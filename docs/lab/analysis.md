# Analyze study results

`tslab.lab.analysis` turns the results of a study into tests, figures, a
numbers file for a paper and an organized folder of tables and figures. It needs the
`analysis` extra:

```bash
pip install "tslab[analysis]"
```

Only this package imports pandas, SciPy and matplotlib. Library functions never print and
never save: the caller passes tables and figures to an output tree.

## Load the results

```python
from pathlib import Path
import os

from tslab.lab.analysis import load_results

results = load_results(
    study=example,
    machine=Path('machines/local.toml'),
    project_root=Path('..'),
    environment=os.environ,
)
```

The frame has one row per run and instance: the axes of the study as columns, `run_path`,
the states, and one `metric/<name>` column per metric. A notebook usually starts in
`notebooks/`, but the machine profile and its relative `output_root` are read against the
working folder of the command line. `load_results` therefore reads inside `project_root`
and restores the working folder after. The working folder is process wide, so do not call
it from two threads at once.

`missing_runs(results=results)` lists every run that has no finished instance. A metric is
described by `AnalysisMetric(name=..., label=..., direction=...)`, where the direction says
whether a larger value is better.

## Label the axes

Write `label` as lowercase running text and, if there is a short name, pass it as `symbol`.
The metric then builds the labels of the axes:

```python
from tslab.lab.analysis import AnalysisMetric, Direction

mse = AnalysisMetric(
    name='mse', label='mean squared error', symbol='MSE', direction=Direction.LOWER_IS_BETTER
)
mse.axis_label  # Mean squared error (MSE)
mse.difference_label  # Difference in mean squared error ($\Delta$MSE)
mse.change_label  # Change in mean squared error ($\Delta$MSE), negative = worse
```

`axis_label` is for the score itself, `difference_label` for one method minus another, and
`change_label` for the `delta` column of `against_baseline`.

## Compare methods

One run has several metric rows: the template evaluates once on clean data and once per
noise level, under the same metric names. Pick the `instance` first, then build the matrix:

```python
from tslab.lab.analysis import cd_diagram, method_matrix, pairwise_wilcoxon

scores = results[results['instance'] == 'evaluate[default]']
matrix = method_matrix(
    frame=scores, unit='dataset', method='recipe', value='metric/accuracy', average_over=['seed']
)
diagram = cd_diagram(matrix=matrix, direction=metric.direction)
tests = pairwise_wilcoxon(matrix=matrix)
```

`method_matrix` raises when two rows share the same dataset, method and seed, so clean and
noisy scores are never averaged silently. `cd_diagram` and the Friedman test use only the
datasets that every method finished, and the caption says how many that is. `diagram.figure`
is `None`, with the reason in `diagram.caption`, when there are too few complete datasets or
the methods do not differ. Pass `reverse=True` to put rank 1 on the right, and a `CdStyle` as `style=` to change the room for method names (`text_space`, in inches), tick lengths, spacing and line widths. `average_ranks`, `friedman`, `bootstrap_median`,
`rank_agreement` and `correlations` cover the rest of the usual comparison, and
`against_baseline` compares each condition with a baseline condition.

## Few datasets

With 5 datasets or fewer, use `pairwise_consistency` instead of `pairwise_wilcoxon`. With 5
pairs the two-sided Wilcoxon p-value cannot go below 0.0625, and with 3 pairs not below 0.25,
so no difference can pass a 0.05 level. The consistency table says for every pair whether
one method is ahead on every dataset:

```python
from tslab.lab.analysis import pairwise_consistency

consistency = pairwise_consistency(matrix=matrix)
```

## Pairwise heatmap and forest plot

`pairwise_heatmap` shows the median difference of every pair of methods, blue where the row
method is better. Pass the table of `pairwise_wilcoxon`, or the one of
`pairwise_consistency` with `mark='mark'`:

```python
from tslab.lab.analysis import pairwise_heatmap

heatmap = pairwise_heatmap(
    pairs=tests,
    direction=metric.direction,
    value_label=f'{metric.difference_label}, row minus column',
)
consistency_heatmap = pairwise_heatmap(pairs=consistency, direction=metric.direction, mark='mark')
```

`forest_plot` shows one row per method: the median over datasets and its bootstrap interval.
With 5 datasets or fewer, the 95% interval is in practice the range from the lowest to the
highest score, so call it the range in a caption.

`median_intervals` wants one row per dataset and method, so average the seeds first. A
`series=` column gives each method several markers:

```python
from tslab.lab.analysis import forest_plot, median_intervals

seed_means = scores.groupby(['dataset', 'recipe'], as_index=False)['metric/accuracy'].mean()
intervals = median_intervals(
    frame=seed_means, unit='dataset', method='recipe', value='metric/accuracy', seed=0
)
forest = forest_plot(intervals=intervals, value_label=metric.axis_label)
```

For a log axis, `plain_log_ticks(axis=axes.xaxis)` writes plain decimals; call it once the
limits are final. For your own heatmaps, `centered_color_scale(values=..., center=1,
direction=..., scale=ColorScale.LOG)` returns a colormap and a norm that are blue for better
and place 2 and 0.5 equally far from 1:

```python
from matplotlib.figure import Figure

from tslab.lab.analysis import centered_color_scale, ColorScale, plain_log_ticks

ratios = matrix / matrix.mean()
cmap, norm = centered_color_scale(
    values=ratios.to_numpy(), center=1, direction=metric.direction, scale=ColorScale.LOG
)
figure = Figure()
axes = figure.subplots()
image = axes.imshow(ratios, cmap=cmap, norm=norm)
bar = figure.colorbar(image, ax=axes, location='bottom')
plain_log_ticks(axis=bar.ax.xaxis)
```

## Correlations between scores

When the rows share datasets, seeds or models, they are not independent, and the p-value of a
plain Spearman correlation is too small. `clustered_spearman` permutes the labels within each
stratum and moves whole blocks of rows. Here the two scores are two metric columns of the
results, the models are exchanged within each dataset, and the seeds tell the rows of one
block apart:

```python
import numpy as np

from tslab.lab.analysis import clustered_spearman

correlation = clustered_spearman(
    frame=scores,
    x='metric/accuracy',
    y='metric/f1',
    strata=['dataset'],
    label='recipe',
    keys=['seed'],
    rng=np.random.default_rng(0),
)
```

`kendall_permutation_test` asks whether two scores rank the methods of one dataset alike.
It tests the Kendall tau, and `p_value` is one-sided, for a positive association. Combine the
tests of the datasets with `stouffer`; `groups` names datasets that are not independent, such as
two sampling rates of one source, so they count once:

```python
import pandas as pd

from tslab.lab.analysis import kendall_permutation_test, stouffer

rng = np.random.default_rng(0)
p_values = {}
for dataset, rows in scores.groupby('dataset'):
    means = rows.groupby('recipe')[['metric/accuracy', 'metric/f1']].mean()
    p_values[dataset] = kendall_permutation_test(
        x=means['metric/accuracy'], y=means['metric/f1'], rng=rng
    ).p_value

groups = pd.Series({dataset: dataset.split('-')[0] for dataset in p_values})
combined = stouffer(p_values=pd.Series(p_values), groups=groups)
```

To ask whether score `x` ranks the methods like `y` better than a score `z` does, take one
tau per dataset for each and compare them in pairs. `z` may rank in the reverse direction, so
its tau counts by size:

```python
from tslab.lab.analysis import rank_agreement, wilcoxon_paired

x, y, z = (
    scores.pivot_table(index='dataset', columns='recipe', values=column)
    for column in ('metric/accuracy', 'metric/f1', 'metric/clean')
)
tau_x = rank_agreement(left=x, right=y)
tau_z = rank_agreement(left=z, right=y)
predictors = wilcoxon_paired(left=tau_x, right=tau_z.abs())
```

This compares two predictors of `y`; it does not show that `x` agrees with `y` beyond `z`.
With 5 datasets or fewer the test cannot reach a 0.05 level, so count the datasets where
`tau_x` is larger than `tau_z.abs()` instead.

## Save into the output tree

```python
from tslab.lab.analysis import AnalysisOutput, FigureFormat, OutputFolder

output = AnalysisOutput(root=Path('analysis'), formats=(FigureFormat.PDF, FigureFormat.PNG))
output.save_figure(figure=diagram.figure, category='critical_difference', name='cd_accuracy')
output.save_table(frame=tests, folder=OutputFolder.STATS, name='pairwise_wilcoxon_accuracy')
```

The tree is the same every time:

```
analysis/
  results_numbers.tex, results_numbers.csv   the only files at the top
  stats/<name>.csv                           test results
  tables/<name>.csv                          metrics and summaries
  coverage/<name>.csv                        missing and failed runs
  plots/<category>/<format>/<name>.<format>  one folder per chosen format
  <child>/                                   a nested tree, from output.child(name=...)
```

Names are lowercase slugs (`[a-z0-9][a-z0-9_.-]*`), general to specific: `<what>_<slice>`.
A bad name raises, so no file lands outside the tree. Files are written atomically, and a
figure that fails to render leaves no file. Pass `formats=` to `save_figure` to override the
file types for one figure; use `paper_style()` around the plotting code for one font size.

## Numbers for a paper

```python
from datetime import datetime, UTC

from tslab.lab.analysis import NumberKind, number_key, numbers_frame, write_numbers

numbers = numbers_frame(
    records=[(number_key(parts=['friedman', 'accuracy', 'p']), 1.2e-5, NumberKind.P)]
)
write_numbers(numbers=numbers, output=output, source='analysis.ipynb', now=datetime.now(tz=UTC))
```

In LaTeX, `\input{results_numbers}` and then `\res{friedman-accuracy-p}`. Text values (`NumberKind.TEXT`) are escaped for LaTeX, and `number_key` raises on a part that TeX cannot take in a macro name (`% \ { } # & ~ ^`). A rerun updates
the paper and no number is copied by hand.

`NumberKind.PERCENT` takes a ratio and writes a whole percentage: 0.873 becomes 87, and the
`raw` column keeps 0.873. The percent sign is not written, so type `\%` after `\res{...}`.

## The template notebook

A project made by `tslab new` has `notebooks/analysis.ipynb`. It loads the results, lists the
missing runs and then compares methods. The example study has too little data for a
comparison, so those sections run on made-up data. Every table, figure and caption made from
it says `SYNTHETIC DATA`, its files start with `synthetic_` and go to `analysis/synthetic/`,
and the notebook shows the one line that swaps in the real results.
