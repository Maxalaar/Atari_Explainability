"""Space Invaders: the manuscript's latent space figures (chapter "Experiments", figures
latent_space_curves_by_layer_depth and latent_space_curves_by_metric) beside this reproduction's, on the same axes.

Run from the repository's root:
    python documentation/figures/space_invaders_against_the_manuscript.py [latent space analysis folder]
It writes documentation/figures/space_invaders_by_layer_depth.{pdf,png} and
space_invaders_by_number_of_clusters.{pdf,png}.

The manuscript's values are copied from its figures' sources
(../../Latex/Explainability_Reinforcement_Learning_Manuscript/figures/experiments/latent_space_curves_by_*.tex).
Its network had 4 convolutions then a dense layer of 128 units; it counted Flatten as a layer (its depth 5, the same
values as its depth 4): dropped here, as this repository numbers the representations. This reproduction's network:
3 convolutions then 512 units (configurations/atari_protocol.py).
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ANALYSIS = Path('experiments/ultralisk/space_invaders/base/version_0/surrogate_policies/base/version_0/'
                'latent_space_analysis/base/version_0')
OUTPUT = Path('documentation/figures')
METRICS = {'clustering_universality': 'CU', 'abstraction_score': 'AS', 'adjusted_clustering_universality': 'ACU'}

# The manuscript, Space Invaders. By layer depth (mean over K from 2 to 20), its depth 5 (Flatten) dropped.
MANUSCRIPT_LAYERS = ['conv 1', 'conv 2', 'conv 3', 'conv 4', 'dense 128']
MANUSCRIPT_BY_DEPTH = {
    'clustering_universality': [0.75, 0.81, 0.74, 0.63, 0.49],
    'abstraction_score': [0.28, 0.45, 0.54, 0.72, 0.74],
    'adjusted_clustering_universality': [0.03, 0.25, 0.28, 0.35, 0.24],
}
# Its best layer (depth 4, conv 4), K from 2 to 20.
MANUSCRIPT_BEST = 'conv 4'
MANUSCRIPT_BY_K = {
    'clustering_universality': [0.31, 0.73, 0.92, 0.69, 0.61, 0.57, 0.64, 0.61, 0.61, 0.66, 0.58, 0.52, 0.56, 0.63,
                                0.67, 0.63, 0.63, 0.68, 0.64],
    'abstraction_score': [0.94, 0.80, 0.69, 0.71, 0.71, 0.75, 0.74, 0.74, 0.75, 0.69, 0.67, 0.68, 0.71, 0.68, 0.68,
                          0.70, 0.69, 0.74, 0.69],
    'adjusted_clustering_universality': [0.26, 0.53, 0.61, 0.40, 0.32, 0.32, 0.38, 0.36, 0.35, 0.35, 0.26, 0.20, 0.27,
                                         0.31, 0.36, 0.33, 0.32, 0.43, 0.34],
}
REPRODUCTION_LAYERS = ['conv 1', 'conv 2', 'conv 3', 'dense 512']

# Reference palette, light mode, categorical slots 1 and 2 (validated adjacent pair); text inks.
MANUSCRIPT_COLOR, REPRODUCTION_COLOR = '#257de0', '#f47230'
TEXT_PRIMARY, TEXT_SECONDARY, GRID = '#191919', '#666666', '#e6e6e6'


def style(axis, ylabel: str, ylimits) -> None:
    axis.set_ylabel(ylabel, color=TEXT_PRIMARY)
    axis.set_ylim(*ylimits)
    axis.grid(True, axis='y', color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        axis.spines[side].set_color(TEXT_SECONDARY)
    axis.tick_params(colors=TEXT_SECONDARY)


def line(axis, x, y, color, label, **keywords):
    axis.plot(x, y, color=color, linewidth=2, marker='o', markersize=6, markeredgecolor='white',
              markeredgewidth=1.5, label=label, **keywords)


def by_layer_depth(summary: dict) -> None:
    numbers = sorted(int(number) for number in summary['representations'])
    figure, axes = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
    for axis, (metric, short) in zip(axes, METRICS.items(), strict=True):
        ours = [summary['representations'][str(number)][metric]['mean'] for number in numbers]
        line(axis, range(1, len(MANUSCRIPT_LAYERS) + 1), MANUSCRIPT_BY_DEPTH[metric], MANUSCRIPT_COLOR,
             'Manuscript (4 convolutions, dense 128)')
        line(axis, numbers, ours, REPRODUCTION_COLOR, 'This reproduction (3 convolutions, dense 512)')
        style(axis, f'{short}, mean over K', (-0.2, 1) if short == 'ACU' else (0, 1))
        best = max(range(len(ours)), key=lambda index: ours[index]) if short == 'ACU' else None
        if best is not None:
            axis.annotate(f'{ours[best]:.2f}', (numbers[best], ours[best]), textcoords='offset points',
                          xytext=(0, 9), ha='center', color=TEXT_PRIMARY, fontsize=9)
            manuscript_best = max(range(5), key=lambda index: MANUSCRIPT_BY_DEPTH[metric][index])
            axis.annotate(f'{MANUSCRIPT_BY_DEPTH[metric][manuscript_best]:.2f}',
                          (manuscript_best + 1, MANUSCRIPT_BY_DEPTH[metric][manuscript_best]),
                          textcoords='offset points', xytext=(0, 9), ha='center', color=TEXT_PRIMARY, fontsize=9)
    axes[-1].set_xticks(range(1, 6))
    axes[-1].set_xticklabels([f'{depth}\n{MANUSCRIPT_LAYERS[depth - 1]}\n'
                              f'{REPRODUCTION_LAYERS[depth - 1] if depth <= len(REPRODUCTION_LAYERS) else ""}'
                              for depth in range(1, 6)], color=TEXT_SECONDARY, fontsize=8)
    axes[-1].set_xlabel('Layer depth (manuscript\'s layer, then this reproduction\'s)', color=TEXT_PRIMARY)
    axes[0].legend(frameon=False, loc='lower left', labelcolor=TEXT_PRIMARY, fontsize=9)
    figure.suptitle('Space Invaders: CU, AS and ACU averaged over K = 2 to 20, by layer depth', color=TEXT_PRIMARY)
    figure.tight_layout()
    save(figure, 'space_invaders_by_layer_depth')


def by_number_of_clusters(summary: dict, analysis: Path) -> None:
    best = int(summary['best_representation'])
    curves = json.loads((analysis / f'representation_{best}' / 'summary.json').read_text())
    numbers_clusters = curves['numbers_clusters']
    figure, axes = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
    for axis, (metric, short) in zip(axes, METRICS.items(), strict=True):
        line(axis, range(2, 21), MANUSCRIPT_BY_K[metric], MANUSCRIPT_COLOR,
             f'Manuscript, its best layer (depth 4, {MANUSCRIPT_BEST})')
        line(axis, numbers_clusters, curves['curves'][metric], REPRODUCTION_COLOR,
             f'This reproduction, its best layer (depth {best}, {REPRODUCTION_LAYERS[best - 1]})')
        style(axis, short, (-0.2, 1) if short == 'ACU' else (0, 1))
    axes[-1].set_xticks(range(2, 21, 2))
    axes[-1].set_xlabel('Number of clusters K', color=TEXT_PRIMARY)
    axes[0].legend(frameon=False, loc='lower right', labelcolor=TEXT_PRIMARY, fontsize=9)
    figure.suptitle('Space Invaders, best layer by mean ACU: CU, AS and ACU against K',
                    color=TEXT_PRIMARY)
    figure.tight_layout()
    save(figure, 'space_invaders_by_number_of_clusters')


def save(figure, name: str) -> None:
    for extension in ('pdf', 'png'):
        figure.savefig(OUTPUT / f'{name}.{extension}', dpi=160)
    plt.close(figure)


if __name__ == '__main__':
    analysis = Path(sys.argv[1]) if len(sys.argv) > 1 else ANALYSIS
    summary = json.loads((analysis / 'summary.json').read_text())
    by_layer_depth(summary)
    by_number_of_clusters(summary, analysis)
