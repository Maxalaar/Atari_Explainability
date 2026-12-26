"""The adjusted clustering universality of the best layer at each periodic checkpoint of the surrogate policies: how
the best representation's ACU evolves over their training, and which layer it is.

Run from the repository's root, after Maxalaar_Explainability's scripts/analyse_latent_space_over_training.py:
    python documentation/figures/best_layer_over_training.py <game> [over training folder]
The folder is by default latent_space_analysis/base_over_training/ of the configuration's last surrogate policies. It
writes documentation/figures/<game>_best_layer_over_training.{pdf,png}. The best layer of an epoch: the highest mean
ACU over K among the layers (the deep latent space, if analysed, left out).
"""

import json
import sys
from pathlib import Path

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


def best_layers(summary: dict) -> list[tuple[int, str, float]]:
    """(epoch counted from 1, layer name, its ACU) for each analysed epoch, in order."""
    points = []
    for epoch in sorted(summary, key=int):
        layers = {number: values for number, values in summary[epoch]['representations'].items() if number.isdigit()}
        best = max(layers, key=lambda number: layers[number]['adjusted_clustering_universality'])
        points.append((int(epoch) + 1, REPRODUCTION_LAYERS[int(best) - 1],
                       layers[best]['adjusted_clustering_universality']))
    return points


def plot(game: str, points: list[tuple[int, str, float]]) -> None:
    epochs = [epoch for epoch, _, _ in points]
    values = [value for _, _, value in points]
    figure, axis = plt.subplots(figsize=(7, 3.6))
    axis.plot(epochs, values, color=REPRODUCTION_COLOR, linewidth=2, marker='o', markersize=7,
              markeredgecolor='white', markeredgewidth=1.5, zorder=3)
    # The layer's name where the best layer changes (and at the first point); the value at the last point.
    previous = None
    for epoch, layer, value in points:
        if layer != previous:
            axis.annotate(layer, (epoch, value), textcoords='offset points', xytext=(0, 10), ha='center',
                          color=TEXT_PRIMARY, fontsize=9)
            previous = layer
    axis.annotate(f'{values[-1]:.2f}', (epochs[-1], values[-1]), textcoords='offset points', xytext=(8, -4),
                  ha='left', color=TEXT_SECONDARY, fontsize=9)
    low, high = min(values), max(values)
    margin = max(0.05, (high - low) * 0.4)
    axis.set_ylim(max(-0.2, low - margin), min(1, high + margin))
    span = epochs[-1] - epochs[0]
    axis.set_xlim(epochs[0] - 0.04 * span, epochs[-1] + 0.1 * span)
    axis.set_xticks(sorted({epoch for epoch in epochs if epoch % 50 == 0} | {epochs[0], epochs[-1]}))
    axis.set_xlabel('Epoch of the surrogate policies', color=TEXT_PRIMARY)
    axis.set_ylabel('ACU of the best layer,\nmean over K', color=TEXT_PRIMARY)
    axis.grid(True, axis='y', color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        axis.spines[side].set_color(TEXT_SECONDARY)
    axis.tick_params(colors=TEXT_SECONDARY)
    axis.set_title(f'{MANUSCRIPT[game]["title"]}: the best layer\'s ACU over the training of the surrogate policies',
                   color=TEXT_PRIMARY, fontsize=11)
    figure.tight_layout()
    save(figure, f'{game}_best_layer_over_training')


if __name__ == '__main__':
    game = sys.argv[1]
    if len(sys.argv) > 2:
        folder = Path(sys.argv[2])
    else:
        configuration = get_configuration_class(f'configurations/{game}.py')
        folder = configuration.surrogate_policies_path / 'latent_space_analysis' / 'base_over_training'
    points = best_layers(json.loads((folder / 'summary.json').read_text()))
    for epoch, layer, value in points:
        print(f'epoch {epoch}: {layer}, ACU {value:.3f}')
    plot(game, points)
