"""Is the trained network deaf to a noise strictly outside its representations, and do its actions change? The three
games side by side, from version_2 of their cluster_perturbations: unseen games (labels in French).

python scripts/figures/noise_outside_the_cloud.py [--tables: print the numbers of documentation/experiments.md too]"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from games_side_by_side import GAMES, NETWORKS, read_configurations
from maxalaar_explainability.clustering_agent_representation.latent_space_analysis.figure_style import TEXT_SECONDARY
from noise_transmission import AMPLITUDE, LABELS, Game, draw_changes, draw_sizes, finish, style

COLORS = {'shaped_noise': '#257de0', 'noise': '#666666', 'outside_noise': '#f47230'}
MARKERS = {'shaped_noise': 'o', 'noise': 'D', 'outside_noise': 's'}


def actions(game: Game, group: str, kind: str, amplitude: str, layer: str, measure: str) -> np.ndarray:
    """What the noise changes of the actions (%), one value per network."""
    return 100 * np.array([network[layer][f'{kind}_actions'][amplitude][measure] for network in game.groups[group]])


def anyone(game: Game, group: str, measure: str) -> np.ndarray:
    """The same for an exchange with any observation."""
    return 100 * np.array([network['1']['anyone_actions'][measure] for network in game.groups[group]])


def relative_output(game: Game, group: str, kind: str, layer: str) -> np.ndarray:
    """What the noise changes of the action probabilities, as a percentage of what an exchange with any observation
    changes of them: comparable between the trained networks and the untrained ones, whose probabilities hardly move."""
    return (100 * actions(game, group, kind, AMPLITUDE, layer, 'total_variation')
            / anyone(game, group, 'total_variation'))


def draw_outputs(games: dict[str, Game], names: list[str]) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(17, 9.5), sharex=True, sharey=True)
    for row, (group, group_label) in zip(axes, NETWORKS.items(), strict=True):
        for axis, (name, title) in zip(row, GAMES.items(), strict=True):
            game = games[name]
            for kind, color in COLORS.items():
                values = np.stack([relative_output(game, group, kind, layer) for layer in game.layers], axis=1)
                axis.plot(range(len(names)), values.mean(axis=0), color=color, marker=MARKERS[kind], linewidth=2,
                          markersize=7, label=LABELS[kind].capitalize())
                axis.fill_between(range(len(names)), values.min(axis=0), values.max(axis=0), color=color, alpha=0.12,
                                  linewidth=0)
            style(axis, f'{title}, {group_label.lower()}')
            axis.set_xticks(range(len(names)), names, fontsize=8)
        row[0].set_ylabel('Changement de la sortie\n(% de celui d\'un échange d\'observations)')
    for axis in axes[1]:
        axis.set_xlabel('Couche où le bruit est ajouté', color=TEXT_SECONDARY)
    axes[0, 0].set_ylim(bottom=0)  # once every game is drawn: the axis is shared
    finish(figure, 'De combien le bruit change-t-il les probabilités des actions ? (10 % de la dispersion, parties '
           'jamais vues)', 'noise_outputs', axes[0, 0])


def draw_actions(games: dict[str, Game], names: list[str]) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
    for axis, (name, title) in zip(axes, GAMES.items(), strict=True):
        game = games[name]
        for kind, color in COLORS.items():
            values = np.stack([actions(game, 'surrogate_policies', kind, AMPLITUDE, layer, 'most_likely')
                               for layer in game.layers], axis=1)
            axis.plot(range(len(names)), values.mean(axis=0), color=color, marker=MARKERS[kind], linewidth=2,
                      markersize=7, label=LABELS[kind].capitalize())
            axis.fill_between(range(len(names)), values.min(axis=0), values.max(axis=0), color=color, alpha=0.12,
                              linewidth=0)
        style(axis, title)
        axis.set_xticks(range(len(names)), names, fontsize=8)
        axis.set_xlabel('Couche où le bruit est ajouté', color=TEXT_SECONDARY)
    axes[0].set_ylim(bottom=0)  # once every game is drawn: the axis is shared
    axes[0].set_ylabel('Changements d\'action (%)')
    finish(figure, 'Le bruit change-t-il l\'action la plus probable ? (réseau entraîné, 10 % de la dispersion, parties '
           'jamais vues)', 'noise_actions', axes[0])


def print_tables(games: dict[str, Game], names: list[str]) -> None:
    def cell(values: np.ndarray, digits: int = 1) -> str:
        return f'{values.mean():.{digits}f} [{" ".join(f"{own:.{digits}f}" for own in values)}]'

    for name, game in games.items():
        last = game.layers[-1]
        for group in NETWORKS:
            print(f'\n## {name}, {group}; exchange with anyone: most likely action '
                  f'{cell(anyone(game, group, "most_likely"))}, total variation '
                  f'{cell(anyone(game, group, "total_variation"))}')
            for layer, layer_name in zip(game.layers, names, strict=True):
                print(f'{layer_name}: main directions {game.space(group, layer, "main_directions")} of '
                      f'{game.space(group, layer, "dimension")[0]}, variance outside '
                      f'{cell(100 * game.space(group, layer, "variance_outside"))} %')
                for kind in COLORS:
                    print(f'   {kind}: size last {cell(100 * game.size(group, kind, AMPLITUDE, layer, last), 0)}, '
                          f'clusters last {cell(game.changes(group, kind, AMPLITUDE, layer, last).mean(axis=1))}, '
                          f'action {cell(actions(game, group, kind, AMPLITUDE, layer, "most_likely"))}, variation '
                          f'{cell(actions(game, group, kind, AMPLITUDE, layer, "total_variation"))}, of an exchange '
                          f'{cell(relative_output(game, group, kind, layer))}; action at '
                          + ', '.join(f'{own}: {actions(game, group, kind, own, layer, "most_likely").mean():.1f}'
                                      for own in game.amplitudes))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables', action='store_true')
    arguments = parser.parse_args()
    configurations = read_configurations()
    games = {game: Game(configuration, 2) for game, configuration in configurations.items()}
    names = configurations['breakout'].cluster_perturbations_configuration.representation_names
    draw_sizes(games, names, 'outside_noise', 'noise_transmission_outside')
    draw_changes(games, names, 'outside_noise', None, 'noise_clusters_outside')
    draw_actions(games, names)
    draw_outputs(games, names)
    if arguments.tables:
        print_tables(games, names)


if __name__ == '__main__':
    main()
