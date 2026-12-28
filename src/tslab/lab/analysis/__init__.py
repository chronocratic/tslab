"""Post-hoc analysis of study results: tests, diagrams, numbers and an organized output tree.

Needs the ``analysis`` extra.
"""

from tslab.lab.analysis.cd_diagram import cd_diagram, CdDiagram, CdStyle, critical_difference
from tslab.lab.analysis.forest_plot import forest_plot, median_intervals
from tslab.lab.analysis.numbers import (
    number_key,
    NumberKind,
    numbers_frame,
    NUMBERS_STEM,
    write_numbers,
)
from tslab.lab.analysis.output import AnalysisOutput, FigureFormat, OutputFolder
from tslab.lab.analysis.pairwise_heatmap import pairwise_heatmap
from tslab.lab.analysis.report import Block, Caption, show
from tslab.lab.analysis.results import (
    against_baseline,
    AnalysisMetric,
    load_results,
    method_matrix,
    missing_runs,
)
from tslab.lab.analysis.stats.bootstrap import bootstrap_median
from tslab.lab.analysis.stats.correlation import (
    clustered_spearman,
    ClusteredCorrelation,
    correlations,
    kendall_permutation_test,
    KendallTest,
    partial_kendall,
    rank_agreement,
)
from tslab.lab.analysis.stats.direction import Direction
from tslab.lab.analysis.stats.p_values import annotate_tests, holm_adjust, stouffer
from tslab.lab.analysis.stats.paired import (
    PairedTest,
    pairwise_consistency,
    pairwise_wilcoxon,
    rank_biserial,
    wilcoxon_paired,
)
from tslab.lab.analysis.stats.ranks import average_ranks, friedman, FriedmanTest, per_unit_ranks
from tslab.lab.analysis.style import centered_color_scale, ColorScale, paper_style, plain_log_ticks

__all__ = [
    'NUMBERS_STEM',
    'AnalysisMetric',
    'AnalysisOutput',
    'Block',
    'Caption',
    'CdDiagram',
    'CdStyle',
    'ClusteredCorrelation',
    'ColorScale',
    'Direction',
    'FigureFormat',
    'FriedmanTest',
    'KendallTest',
    'NumberKind',
    'OutputFolder',
    'PairedTest',
    'against_baseline',
    'annotate_tests',
    'average_ranks',
    'bootstrap_median',
    'cd_diagram',
    'centered_color_scale',
    'clustered_spearman',
    'correlations',
    'critical_difference',
    'forest_plot',
    'friedman',
    'holm_adjust',
    'kendall_permutation_test',
    'load_results',
    'median_intervals',
    'method_matrix',
    'missing_runs',
    'number_key',
    'numbers_frame',
    'pairwise_consistency',
    'pairwise_heatmap',
    'pairwise_wilcoxon',
    'paper_style',
    'partial_kendall',
    'per_unit_ranks',
    'plain_log_ticks',
    'rank_agreement',
    'rank_biserial',
    'show',
    'stouffer',
    'wilcoxon_paired',
    'write_numbers',
]
