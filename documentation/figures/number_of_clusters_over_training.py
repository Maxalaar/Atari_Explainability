"""One layer's metric for each number of clusters K and each periodic checkpoint of the surrogate policies (a grid: K
in rows, epochs in columns): whether the coarse partitions (small K) or the fine ones (large K) settle first.

Run from the repository's root, after Maxalaar_Explainability's scripts/analyse_latent_space_over_training.py:
    python documentation/figures/number_of_clusters_over_training.py <game> [layer number] [metric]
The layer is by default the best of the analysis of the best checkpoints; the metric, by default
adjusted_clustering_universality (or clustering_universality, abstraction_score). It writes
documentation/figures/<game>_number_of_clusters_over_training.{pdf,png} (with the metric's short name after
"training_" when it is not the ACU).
"""

import json
import sys

import matplotlib
from maxalaar_reinforcement_learning.utilities.save.get_configuration_class import get_configuration_class

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from against_the_manuscript import MANUSCRIPT, METRICS, REPRODUCTION_LAYERS, TEXT_PRIMARY, TEXT_SECONDARY, save  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

# Reference palette's diverging pair: blue (below the baselines) and red (above), a neutral gray midpoint at 0.
DIVERGING = LinearSegmentedColormap.from_list('diverging', ['#257de0', '#efefef', '#ec4647'])


def grid(folder, layer: str, metric: str) -> tuple[list[int], list[int], np.ndarray]:
    """(epochs counted from 1, numbers of clusters, values: one row per K, one column per epoch)."""
    epochs = sorted(int(path.name.removeprefix('epoch_')) for path in folder.glob('epoch_*'))
    columns, numbers = [], None
    for epoch in epochs:
        version = sorted((folder / f'epoch_{epoch}').glob('version_*'))[-1]
        summary = json.loads((version / f'representation_{layer}' / 'summary.json').read_text())
        numbers = summary['numbers_clusters']
        columns.append(summary['curves'][metric])
    return [epoch + 1 for epoch in epochs], numbers, np.array(columns).T


def plot(game: str, layer: str, metric: str, epochs: list[int], numbers: list[int], values: np.ndarray) -> None:
    short = METRICS[metric]
    figure, axis = plt.subplots(figsize=(9, 7))
    limit = max(0.05, float(np.abs(values).max()))
    if metric == 'adjusted_clustering_universality':
        norm = TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit)
        colormap = DIVERGING
    else:
        norm = plt.Normalize(0, 1)
        colormap = LinearSegmentedColormap.from_list('sequential', ['#efefef', '#ec4647'])
    image = axis.imshow(values, cmap=colormap, norm=norm, aspect='auto')
    for row, _ in enumerate(numbers):
        for column, _ in enumerate(epochs):
            value = values[row, column]
            dark = abs(norm(value) - 0.5) > 0.35 if metric == 'adjusted_clustering_universality' else norm(value) > 0.7
            axis.text(column, row, f'{value:.2f}', ha='center', va='center', fontsize=6.5,
                      color='white' if dark else TEXT_PRIMARY)
    axis.set_xticks(range(len(epochs)), [str(epoch) for epoch in epochs], color=TEXT_SECONDARY, fontsize=8)
    axis.set_yticks(range(len(numbers)), [str(number) for number in numbers], color=TEXT_SECONDARY, fontsize=8)
    axis.set_xlabel('Epoch of the surrogate policies (not to scale)', color=TEXT_PRIMARY)
    axis.set_ylabel('Number of clusters K', color=TEXT_PRIMARY)
    for side in axis.spines.values():
        side.set_visible(False)
    axis.tick_params(length=0)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.03, pad=0.02)
    colorbar.set_label(short, color=TEXT_PRIMARY)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    axis.set_title(f'{MANUSCRIPT[game]["title"]}, {REPRODUCTION_LAYERS[int(layer) - 1]}: {short} for each number of '
                   f'clusters over the training of the surrogate policies', color=TEXT_PRIMARY, fontsize=10)
    figure.tight_layout()
    suffix = '' if metric == 'adjusted_clustering_universality' else f'_{short.lower()}'
    save(figure, f'{game}_number_of_clusters_over_training{suffix}')


if __name__ == '__main__':
    game = sys.argv[1]
    configuration = get_configuration_class(f'configurations/{game}.py')
    metric = sys.argv[3] if len(sys.argv) > 3 else 'adjusted_clustering_universality'
    if len(sys.argv) > 2:
        layer = sys.argv[2]
    else:
        best = json.loads((configuration.latent_space_analysis_path() / 'summary.json').read_text())['representations']
        layer = max((number for number in best if number.isdigit()),
                    key=lambda number: best[number]['adjusted_clustering_universality']['mean'])
    folder = configuration.surrogate_policies_path / 'latent_space_analysis' / 'base_over_training'
    epochs, numbers, values = grid(folder, layer, metric)
    print(f'{REPRODUCTION_LAYERS[int(layer) - 1]}, {METRICS[metric]}: {len(numbers)} numbers of clusters, '
          f'{len(epochs)} epochs')
    plot(game, layer, metric, epochs, numbers, values)
