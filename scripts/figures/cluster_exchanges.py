"""At an equal distance, does an exchange within a cluster change the next layers less than one between clusters? The
three games side by side, from their last cluster_exchanges (labels in French: the figures of
documentation/reports/exchanges_at_equal_distance.pdf).

python scripts/figures/cluster_exchanges.py"""

from functools import partial

import matplotlib.pyplot as plt
from games_side_by_side import GAMES, NETWORKS, read_configurations, read_summary, save_figure
from maxalaar_explainability.clustering_agent_representation.latent_space_analysis.cluster_exchanges.plot_cluster_exchanges import (  # noqa: E501
    draw_reductions,
    draw_slices,
)
from maxalaar_explainability.clustering_agent_representation.latent_space_analysis.figure_style import TEXT

# The layer of each game's cluster transitions, as in the test procedure.
finish = partial(save_figure, 'exchanges_at_equal_distance')
SHOWN_LAYERS = {'space_invaders': 5, 'breakout': 2, 'mario_bros': 6}
MEASURES = {'next_cluster': 'Cluster suivant', 'next_distance': 'Distance dans la couche suivante',
            'action_divergence': 'Actions'}
PARTITIONS = {'clusters': 'clusters', 'random_partition': 'découpage au hasard'}


def main() -> None:
    configurations = read_configurations()
    results = {game: read_summary(configuration.cluster_exchanges_path())['results']
               for game, configuration in configurations.items()}
    # The same in every game (atari_protocol.py).
    names = configurations['breakout'].cluster_exchanges_configuration.representation_names
    layers = [str(number) for number in range(1, len(names) + 1)]

    figure, axes = plt.subplots(len(MEASURES), 3, figsize=(16, 11), sharey='row')
    for row, (measure, label) in zip(axes, MEASURES.items(), strict=True):
        for axis, (game, title) in zip(row, GAMES.items(), strict=True):
            draw_reductions(axis, results[game], measure, layers, names, NETWORKS, PARTITIONS)
            axis.set_title(f'{title} : {label.lower()}', loc='left', fontsize=12, color=TEXT)
        row[0].set_ylabel('Réduction (%)', color=TEXT)
    axes[1, 0].set_ylim(-20, 20)
    finish(figure, 'À distance égale, un échange dans le même cluster change-t-il moins la suite du réseau ?\n'
           'Au-dessus de 0 : oui. À 0 : le cluster ne dit rien de plus que la distance. En dessous : non, plus.',
           'exchange_reductions', axes[0, 0], 4)

    figure, axes = plt.subplots(2, 3, figsize=(16, 8.4), sharey=True)
    for row, (group, label) in zip(axes, NETWORKS.items(), strict=True):
        for axis, (game, title) in zip(row, GAMES.items(), strict=True):
            layer = SHOWN_LAYERS[game]
            draw_slices(axis, results[game][group][str(layer)]['clusters']['next_cluster']['slices'],
                        'échange dans le même cluster', 'échange avec un autre cluster')
            axis.set_title(f'{title}, {names[layer - 1]} : {label.lower()}', loc='left', fontsize=12, color=TEXT)
        row[0].set_ylabel('Cluster suivant changé (%)', color=TEXT)
    for axis in axes[-1]:
        axis.set_xlabel('Distance (dixièmes, du plus proche au plus lointain)', color=TEXT)
    finish(figure, 'Le cluster de la couche suivante change-t-il ? À distance égale, selon la distance',
           'exchange_distances', axes[0, 0], 2)


if __name__ == '__main__':
    main()
