"""Each layer's adjusted clustering universality over the training of the surrogate policies, one layer highlighted
(by default the best of the analysis of the best checkpoints), the others in grey behind it.

Run from the repository's root, after Maxalaar_Explainability's scripts/analyse_latent_space_over_training.py:
    python documentation/figures/layers_over_training.py <game> [highlighted layer number]
It writes documentation/figures/<game>_layers_over_training.{pdf,png}.
"""

import json
import sys

import matplotlib
from maxalaar_reinforcement_learning.utilities.save.get_configuration_class import get_configuration_class

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from against_the_manuscript import (  # noqa: E402
    GRID,
    MANUSCRIPT,
    REPRODUCTION_COLOR,
    REPRODUCTION_LAYERS,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    save,
)

METRIC = 'adjusted_clustering_universality'
OTHER_LAYERS = '#c3c3c3'


def plot(game: str, summary: dict, highlighted: str) -> None:
    epochs = sorted(summary, key=int)
    x = [int(epoch) + 1 for epoch in epochs]
    layers = sorted({number for epoch in epochs for number in summary[epoch]['representations'] if number.isdigit()},
                    key=int)
    figure, axis = plt.subplots(figsize=(7.5, 4.2))
    labels = []
    span = x[-1] - x[0]
    for number in layers:
        values = [summary[epoch]['representations'][number][METRIC] for epoch in epochs]
        main = number == highlighted
        axis.plot(x, values, color=REPRODUCTION_COLOR if main else OTHER_LAYERS, linewidth=2.5 if main else 1.5,
                  marker='o' if main else None, markersize=7, markeredgecolor='white', markeredgewidth=1.5,
                  zorder=3 if main else 2)
        labels.append([values[-1], values[-1], number, main])
        if main:
            axis.annotate(f'{values[0]:.2f}', (x[0], values[0]), textcoords='offset points', xytext=(0, -16),
                          ha='center', color=TEXT_PRIMARY, fontsize=9)
    # The labels at the curves' ends, moved apart where they would overlap (at least 0.018 of ACU between two).
    labels.sort(key=lambda label: label[0])
    for index in range(1, len(labels)):
        labels[index][1] = max(labels[index][1], labels[index - 1][1] + 0.018)
    for value, position, number, main in labels:
        axis.annotate(f'{REPRODUCTION_LAYERS[int(number) - 1]}' + (f'  {value:.2f}' if main else ''),
                      (x[-1], value), xytext=(x[-1] + 0.03 * span, position), va='center', ha='left',
                      color=TEXT_PRIMARY if main else TEXT_SECONDARY, fontsize=9 if main else 8,
                      fontweight='bold' if main else 'normal')
    axis.set_xlim(x[0] - 0.03 * span, x[-1] + 0.22 * span)
    axis.set_xticks(sorted({epoch for epoch in x if epoch % 50 == 0} | {x[0], x[-1]}))
    axis.set_ylim(-0.05, 0.4)
    axis.set_xlabel('Epoch of the surrogate policies', color=TEXT_PRIMARY)
    axis.set_ylabel('ACU, mean over K', color=TEXT_PRIMARY)
    axis.grid(True, axis='y', color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        axis.spines[side].set_color(TEXT_SECONDARY)
    axis.tick_params(colors=TEXT_SECONDARY)
    axis.set_title(f'{MANUSCRIPT[game]["title"]}: each layer\'s ACU over the training of the surrogate policies',
                   color=TEXT_PRIMARY, fontsize=11)
    figure.tight_layout()
    save(figure, f'{game}_layers_over_training')


if __name__ == '__main__':
    game = sys.argv[1]
    configuration = get_configuration_class(f'configurations/{game}.py')
    analyses = configuration.surrogate_policies_path / 'latent_space_analysis'
    summary = json.loads((analyses / 'base_over_training' / 'summary.json').read_text())
    if len(sys.argv) > 2:
        highlighted = sys.argv[2]
    else:
        best = json.loads((configuration.latent_space_analysis_path() / 'summary.json').read_text())['representations']
        highlighted = max((number for number in best if number.isdigit()),
                          key=lambda number: best[number][METRIC]['mean'])
    print('highlighted layer:', REPRODUCTION_LAYERS[int(highlighted) - 1])
    plot(game, summary, highlighted)
