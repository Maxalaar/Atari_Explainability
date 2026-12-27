"""A game's latent space figures of the manuscript (chapter "Experiments", figures latent_space_curves_by_layer_depth
and latent_space_curves_by_metric) beside this reproduction's, on the same axes.

Run from the repository's root:
    python scripts/figures/against_the_manuscript.py <game> [latent space analysis folder]
<game> names its configuration (configurations/<game>.py: breakout, mario_bros, ms_pacman, pong, space_invaders,
surround); the analysis is by default the configuration's last one (its last surrogate policies of 'base'). It writes
documentation/figures/<game>/by_layer_depth.{pdf,png} and <game>/by_number_of_clusters.{pdf,png}.

The manuscript's values are copied from its figures' sources
(../../Latex/Explainability_Reinforcement_Learning_Manuscript/figures/experiments/latent_space_curves_by_*.tex).
Its surrogate networks had 4 convolutions then dense layers of 128 units (Pong, Space Invaders) or of 512, 256 and 128
units (the other games); it counted Flatten as a layer (its depth 5, the same values as its depth 4): dropped here,
as this repository numbers the representations. This reproduction's network, in every game: the largest of them, 4
convolutions then 512, 256 and 128 units (configurations/atari_protocol.py).
"""

import json
import sys
from pathlib import Path

import matplotlib
from maxalaar_reinforcement_learning.utilities.save.get_configuration_class import get_configuration_class

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

OUTPUT = Path('documentation/figures')
METRICS = {'clustering_universality': 'CU', 'abstraction_score': 'AS', 'adjusted_clustering_universality': 'ACU'}
SHORT_DENSE = ['conv 1', 'conv 2', 'conv 3', 'conv 4', 'dense 128']
LONG_DENSE = ['conv 1', 'conv 2', 'conv 3', 'conv 4', 'dense 512', 'dense 256', 'dense 128']
REPRODUCTION_LAYERS = LONG_DENSE
REPRODUCTION_NETWORK = '4 convolutions, dense 512, 256, 128'

# The manuscript, per game: its layers (Flatten dropped), CU, AS and ACU by layer depth (mean over K from 2 to 20,
# its depth 5 dropped), its best layer (by mean ACU; an index in its layers) and its CU, AS and ACU for K from 2 to 20.
MANUSCRIPT = {
    'breakout': {
        'title': 'Breakout',
        'layers': LONG_DENSE,
        'by_depth': {
            'clustering_universality': [0.85, 0.73, 0.57, 0.50, 0.59, 0.50, 0.51],
            'abstraction_score': [0.15, 0.28, 0.44, 0.76, 0.82, 0.79, 0.76],
            'adjusted_clustering_universality': [0.00, 0.01, 0.01, 0.27, 0.41, 0.29, 0.27],
        },
        'best': 4,
        'by_k': {
            'clustering_universality': [0.66, 0.57, 0.65, 0.79, 0.59, 0.62, 0.56, 0.56, 0.58, 0.64, 0.59, 0.55, 0.55,
                                        0.54, 0.59, 0.60, 0.53, 0.55, 0.55],
            'abstraction_score': [0.62, 0.83, 0.74, 0.82, 0.85, 0.85, 0.85, 0.85, 0.83, 0.82, 0.85, 0.85, 0.84, 0.83,
                                  0.83, 0.83, 0.84, 0.85, 0.83],
            'adjusted_clustering_universality': [0.28, 0.40, 0.39, 0.61, 0.43, 0.47, 0.41, 0.41, 0.42, 0.46, 0.45,
                                                 0.40, 0.39, 0.37, 0.42, 0.43, 0.36, 0.40, 0.38],
        },
    },
    'mario_bros': {
        'title': 'Mario Bros',
        'layers': LONG_DENSE,
        'by_depth': {
            'clustering_universality': [0.62, 0.68, 0.62, 0.55, 0.48, 0.40, 0.37],
            'abstraction_score': [0.44, 0.54, 0.62, 0.66, 0.71, 0.83, 0.68],
            'adjusted_clustering_universality': [0.06, 0.22, 0.24, 0.21, 0.19, 0.23, 0.05],
        },
        'best': 2,
        'by_k': {
            'clustering_universality': [0.99, 0.84, 0.58, 0.75, 0.54, 0.57, 0.57, 0.66, 0.62, 0.62, 0.58, 0.62, 0.59,
                                        0.55, 0.50, 0.56, 0.59, 0.54, 0.52],
            'abstraction_score': [0.00, 0.66, 0.63, 0.65, 0.64, 0.62, 0.63, 0.62, 0.69, 0.69, 0.64, 0.66, 0.62, 0.64,
                                  0.67, 0.65, 0.66, 0.64, 0.69],
            'adjusted_clustering_universality': [0.00, 0.50, 0.21, 0.40, 0.18, 0.20, 0.20, 0.27, 0.31, 0.31, 0.23,
                                                 0.28, 0.21, 0.19, 0.16, 0.22, 0.25, 0.18, 0.21],
        },
    },
    'ms_pacman': {
        'title': 'Ms. Pac-Man',
        'layers': LONG_DENSE,
        'by_depth': {
            'clustering_universality': [0.78, 0.72, 0.68, 0.70, 0.58, 0.51, 0.58],
            'abstraction_score': [0.19, 0.27, 0.35, 0.41, 0.55, 0.64, 0.60],
            'adjusted_clustering_universality': [-0.04, -0.01, 0.04, 0.10, 0.14, 0.15, 0.17],
        },
        'best': 6,
        'by_k': {
            'clustering_universality': [0.66, 0.78, 0.58, 0.60, 0.67, 0.64, 0.64, 0.62, 0.59, 0.59, 0.53, 0.62, 0.61,
                                        0.48, 0.48, 0.45, 0.49, 0.48, 0.46],
            'abstraction_score': [0.56, 0.59, 0.47, 0.57, 0.56, 0.54, 0.55, 0.56, 0.60, 0.58, 0.62, 0.59, 0.59, 0.65,
                                  0.65, 0.68, 0.66, 0.66, 0.67],
            'adjusted_clustering_universality': [0.22, 0.37, 0.05, 0.16, 0.23, 0.18, 0.19, 0.19, 0.19, 0.17, 0.15,
                                                 0.21, 0.20, 0.13, 0.12, 0.13, 0.15, 0.14, 0.13],
        },
    },
    'pong': {
        'title': 'Pong',
        'layers': SHORT_DENSE,
        'by_depth': {
            'clustering_universality': [0.62, 0.65, 0.48, 0.50, 0.31],
            'abstraction_score': [0.33, 0.59, 0.91, 0.95, 0.94],
            'adjusted_clustering_universality': [-0.05, 0.24, 0.39, 0.45, 0.26],
        },
        'best': 3,
        'by_k': {
            'clustering_universality': [0.60, 0.52, 0.58, 0.49, 0.44, 0.51, 0.58, 0.48, 0.50, 0.52, 0.49, 0.46, 0.50,
                                        0.45, 0.46, 0.47, 0.48, 0.47, 0.53],
            'abstraction_score': [0.99, 0.99, 0.98, 0.99, 0.97, 0.96, 0.97, 0.96, 0.93, 0.94, 0.96, 0.93, 0.93, 0.93,
                                  0.93, 0.91, 0.90, 0.90, 0.91],
            'adjusted_clustering_universality': [0.59, 0.51, 0.56, 0.48, 0.41, 0.48, 0.56, 0.44, 0.44, 0.46, 0.45,
                                                 0.40, 0.43, 0.38, 0.39, 0.38, 0.38, 0.38, 0.44],
        },
    },
    'space_invaders': {
        'title': 'Space Invaders',
        'layers': SHORT_DENSE,
        'by_depth': {
            'clustering_universality': [0.75, 0.81, 0.74, 0.63, 0.49],
            'abstraction_score': [0.28, 0.45, 0.54, 0.72, 0.74],
            'adjusted_clustering_universality': [0.03, 0.25, 0.28, 0.35, 0.24],
        },
        'best': 3,
        'by_k': {
            'clustering_universality': [0.31, 0.73, 0.92, 0.69, 0.61, 0.57, 0.64, 0.61, 0.61, 0.66, 0.58, 0.52, 0.56,
                                        0.63, 0.67, 0.63, 0.63, 0.68, 0.64],
            'abstraction_score': [0.94, 0.80, 0.69, 0.71, 0.71, 0.75, 0.74, 0.74, 0.75, 0.69, 0.67, 0.68, 0.71, 0.68,
                                  0.68, 0.70, 0.69, 0.74, 0.69],
            'adjusted_clustering_universality': [0.26, 0.53, 0.61, 0.40, 0.32, 0.32, 0.38, 0.36, 0.35, 0.35, 0.26,
                                                 0.20, 0.27, 0.31, 0.36, 0.33, 0.32, 0.43, 0.34],
        },
    },
    'surround': {
        'title': 'Surround',
        'layers': LONG_DENSE,
        'by_depth': {
            'clustering_universality': [0.70, 0.58, 0.66, 0.65, 0.59, 0.49, 0.54],
            'abstraction_score': [0.27, 0.45, 0.56, 0.49, 0.57, 0.72, 0.71],
            'adjusted_clustering_universality': [-0.02, 0.03, 0.22, 0.14, 0.16, 0.20, 0.25],
        },
        'best': 6,
        'by_k': {
            'clustering_universality': [0.77, 0.75, 0.67, 0.54, 0.52, 0.55, 0.52, 0.58, 0.61, 0.59, 0.51, 0.52, 0.50,
                                        0.46, 0.50, 0.45, 0.43, 0.43, 0.43],
            'abstraction_score': [0.66, 0.53, 0.71, 0.70, 0.71, 0.70, 0.71, 0.69, 0.68, 0.71, 0.74, 0.74, 0.73, 0.74,
                                  0.73, 0.75, 0.76, 0.75, 0.76],
            'adjusted_clustering_universality': [0.42, 0.28, 0.38, 0.24, 0.23, 0.24, 0.23, 0.27, 0.29, 0.30, 0.24,
                                                 0.26, 0.23, 0.20, 0.23, 0.20, 0.18, 0.18, 0.19],
        },
    },
}

# Reference palette, light mode, categorical slots 1 and 2 (validated adjacent pair); text inks.
MANUSCRIPT_COLOR, REPRODUCTION_COLOR = '#257de0', '#f47230'
TEXT_PRIMARY, TEXT_SECONDARY, GRID = '#191919', '#666666', '#e6e6e6'


def manuscript_network(manuscript: dict) -> str:
    return '4 convolutions, ' + ', '.join(layer for layer in manuscript['layers'] if layer.startswith('dense'))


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


def annotate_maximum(axis, x, y) -> None:
    best = max(range(len(y)), key=lambda index: y[index])
    axis.annotate(f'{y[best]:.2f}', (x[best], y[best]), textcoords='offset points', xytext=(0, 9), ha='center',
                  color=TEXT_PRIMARY, fontsize=9)


def by_layer_depth(game: str, summary: dict) -> None:
    manuscript = MANUSCRIPT[game]
    layers = manuscript['layers']
    # The layers; the deep latent space (all of them side by side, 'deep'), if analysed, as a dashed line.
    numbers = sorted(int(number) for number in summary['representations'] if number.isdigit())
    deep = summary['representations'].get('deep')
    depths = range(1, max(len(layers), len(numbers)) + 1)
    figure, axes = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
    for axis, (metric, short) in zip(axes, METRICS.items(), strict=True):
        ours = [summary['representations'][str(number)][metric]['mean'] for number in numbers]
        theirs = manuscript['by_depth'][metric]
        line(axis, range(1, len(layers) + 1), theirs, MANUSCRIPT_COLOR,
             f'Manuscript ({manuscript_network(manuscript)})')
        line(axis, numbers, ours, REPRODUCTION_COLOR, f'This reproduction ({REPRODUCTION_NETWORK})')
        if deep is not None:
            axis.axhline(deep[metric]['mean'], color=REPRODUCTION_COLOR, linewidth=1.5, linestyle='--',
                         label='This reproduction, deep latent space (every layer, each of the same weight)')
            if short == 'ACU':
                axis.annotate(f"deep {deep[metric]['mean']:.2f}", (max(depths), deep[metric]['mean']),
                              textcoords='offset points', xytext=(0, 5), ha='right', color=TEXT_PRIMARY, fontsize=9)
        style(axis, f'{short}, mean over K', (-0.2, 1) if short == 'ACU' else (0, 1))
        if short == 'ACU':
            annotate_maximum(axis, numbers, ours)
            annotate_maximum(axis, list(range(1, len(layers) + 1)), theirs)
    axes[-1].set_xticks(list(depths))
    axes[-1].set_xticklabels([f'{depth}\n{layers[depth - 1] if depth <= len(layers) else ""}\n'
                              f'{REPRODUCTION_LAYERS[depth - 1] if depth <= len(REPRODUCTION_LAYERS) else ""}'
                              for depth in depths], color=TEXT_SECONDARY, fontsize=8)
    axes[-1].set_xlabel('Layer depth (manuscript\'s layer, then this reproduction\'s)', color=TEXT_PRIMARY)
    axes[0].legend(frameon=False, loc='lower left', labelcolor=TEXT_PRIMARY, fontsize=9)
    figure.suptitle(f'{manuscript["title"]}: CU, AS and ACU averaged over K = 2 to 20, by layer depth',
                    color=TEXT_PRIMARY)
    figure.tight_layout()
    save(figure, f'{game}/by_layer_depth')


def by_number_of_clusters(game: str, summary: dict, analysis: Path) -> None:
    manuscript = MANUSCRIPT[game]
    manuscript_best = manuscript['best']
    # The best layer (the deep latent space is in the figure by layer depth).
    best = max((number for number in summary['representations'] if number.isdigit()),
               key=lambda number: summary['representations'][number]['adjusted_clustering_universality']['mean'])
    best = int(best)
    curves = json.loads((analysis / f'representation_{best}' / 'summary.json').read_text())
    figure, axes = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
    for axis, (metric, short) in zip(axes, METRICS.items(), strict=True):
        line(axis, range(2, 21), manuscript['by_k'][metric], MANUSCRIPT_COLOR,
             f'Manuscript, its best layer (depth {manuscript_best + 1}, {manuscript["layers"][manuscript_best]})')
        line(axis, curves['numbers_clusters'], curves['curves'][metric], REPRODUCTION_COLOR,
             f'This reproduction, its best layer (depth {best}, {REPRODUCTION_LAYERS[best - 1]})')
        style(axis, short, (-0.2, 1) if short == 'ACU' else (0, 1))
    axes[-1].set_xticks(range(2, 21, 2))
    axes[-1].set_xlabel('Number of clusters K', color=TEXT_PRIMARY)
    axes[0].legend(frameon=False, loc='lower right', labelcolor=TEXT_PRIMARY, fontsize=9)
    figure.suptitle(f'{manuscript["title"]}, best layer by mean ACU: CU, AS and ACU against K', color=TEXT_PRIMARY)
    figure.tight_layout()
    save(figure, f'{game}/by_number_of_clusters')


def save(figure, name: str) -> None:
    """documentation/figures/<name>.pdf and .png; name: '<game>/<figure>'."""
    (OUTPUT / name).parent.mkdir(parents=True, exist_ok=True)
    for extension in ('pdf', 'png'):
        # Without the PDF's creation date: a figure drawn again from the same results is then the same file.
        metadata = {'CreationDate': None} if extension == 'pdf' else None
        figure.savefig(OUTPUT / f'{name}.{extension}', dpi=160, metadata=metadata)
    plt.close(figure)


if __name__ == '__main__':
    game = sys.argv[1]
    if len(sys.argv) > 2:
        analysis = Path(sys.argv[2])
    else:
        analysis = get_configuration_class(f'configurations/{game}.py').latent_space_analysis_path()
    summary = json.loads((analysis / 'summary.json').read_text())
    by_layer_depth(game, summary)
    by_number_of_clusters(game, summary, analysis)
