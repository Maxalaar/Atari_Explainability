"""How much of a noise added to a layer reaches the next ones, and their clusters, in trained and untrained networks?
The three games side by side, from version_1 of their cluster_perturbations (labels in French).

python scripts/figures/noise_transmission.py [--tables: print the numbers of documentation/experiments.md too]"""

import argparse
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
from games_side_by_side import GAMES, NETWORKS, read_configurations, save_figure
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from maxalaar_explainability.clustering_agent_representation.latent_space_analysis.clustering.latent_space_clustering import (  # noqa: E501
    read_json,
)
from maxalaar_explainability.clustering_agent_representation.latent_space_analysis.figure_style import (
    GRID,
    GROUPS,
    TEXT,
    TEXT_SECONDARY,
    remove_frame,
)

NOISES = {'shaped_noise': 'bruit de la forme du nuage', 'noise': 'bruit blanc'}
LABELS = {**NOISES, 'outside_noise': 'bruit hors du nuage'}
STYLES = {'shaped_noise': '-', 'noise': '--'}
AMPLITUDE = '0.1'
finish = partial(save_figure, 'noise_in_the_representations')
SMALLER_LARGER = LinearSegmentedColormap.from_list('sizes', ['#257de0', '#f0f0f0', '#f47230'])


class Game:
    """The results of a game: arrays of (networks, ...) for each group of networks."""

    def __init__(self, configuration, version: int):
        path = configuration.cluster_perturbations_path(version)
        summary, networks = read_json(path / 'summary.json'), read_json(path / 'perturbations.json')
        self.numbers_clusters = summary['numbers_clusters']
        self.layers = [str(number) for number in summary['representations']]
        self.amplitudes = list(networks['surrogate_policy_0']['1']['noise'])
        self.groups = {group: [own for name, own in networks.items() if name.startswith(prefix)]
                       for group, prefix in (('surrogate_policies', 'surrogate_policy'),
                                             ('untrained_networks', 'untrained_network'))}

    def space(self, group: str, layer: str, name: str) -> np.ndarray:
        return np.array([network[layer]['space'][name] for network in self.groups[group]])

    def size(self, group: str, kind: str, amplitude: str, layer: str, other: str) -> np.ndarray:
        """The noise in the layer other, relative to its size where it is added; one value per network."""
        sizes = [network[layer][f'{kind}_size'][amplitude] for network in self.groups[group]]
        return np.array([own[other] / own[layer] for own in sizes])

    def changes(self, group: str, kind: str, amplitude: str, layer: str, other: str) -> np.ndarray:
        """(networks, K): the observations that change of cluster (%)."""
        return 100 * np.array([network[layer][kind][amplitude][other] for network in self.groups[group]])

    def chances(self, group: str, layer: str, other: str) -> np.ndarray:
        """(networks, K): those of an exchange with any observation (%)."""
        return 100 * np.array([network[layer]['anyone'][other] for network in self.groups[group]])

    def places(self, number_clusters: int | None) -> list[int]:
        """Of a number of clusters among those of the clustering (None: of every one)."""
        return [place for place, own in enumerate(self.numbers_clusters) if number_clusters in (None, own)]

    def relative_changes(self, group: str, kind: str, layer: str, other: str,
                         number_clusters: int | None) -> np.ndarray:
        """One value per network: the changes in the layer other, 100 as many as when a shaped noise of the same
        relative size is added to this layer itself (the same reference for both noises: a white one changes nearly no
        cluster of the first layers, and cannot be divided by)."""
        places = self.places(number_clusters)
        changes, reference = (self.changes(group, own_kind, AMPLITUDE, own_layer, other)[:, places].mean(axis=1)
                              for own_kind, own_layer in ((kind, layer), ('shaped_noise', other)))
        return 100 * changes / reference

    def scores(self, group: str, kind: str, amplitude: str, layer: str, other: str) -> np.ndarray:
        """(networks, K): the changes, 100 as many as by chance."""
        return 100 * self.changes(group, kind, amplitude, layer, other) / self.chances(group, layer, other)

    def quarters(self, group: str, kind: str, amplitude: str, layer: str, other: str, margin: str) -> np.ndarray:
        """(networks, quarters): the changes (%), mean over K, from the closest to a boundary to the farthest."""
        return 100 * np.array([network[layer][f'{kind}_by_{margin}_margin'][amplitude][other]
                               for network in self.groups[group]]).mean(axis=2)


def style(axis, title: str) -> None:
    axis.set_title(title, loc='left', fontsize=13, color=TEXT)
    axis.grid(axis='y', color=GRID)
    axis.set_axisbelow(True)
    remove_frame(axis)


def line(axis, places, values: np.ndarray, group, kind: str) -> None:
    """values: (networks, places); the mean, and the networks' range around it."""
    axis.plot(places, values.mean(axis=0), color=group.color, marker=group.marker, linestyle=STYLES[kind], linewidth=2,
              markersize=6, label=f'{NETWORKS[group.name]}, {NOISES[kind]}')
    axis.fill_between(places, values.min(axis=0), values.max(axis=0), color=group.color, alpha=0.12, linewidth=0)


def draw_map(axis, layers: list[str], names: list[str], cell, title: str, norm: TwoSlopeNorm, text: str) -> None:
    """Layer perturbed x layer observed; cell(layer, other): the value; text: its format."""
    values = np.full((len(layers), len(layers)), np.nan)
    for place, layer in enumerate(layers):
        for column, other in enumerate(layers[place:], start=place):
            value = values[place, column] = cell(layer, other)
            written = '0' if round(value) == 0 else f'{value:{text}}'.replace('-', '\N{MINUS SIGN}')
            axis.text(column, place, written, ha='center', va='center', fontsize=10,
                      color='white' if value < norm.vmin + 20 else TEXT)
    axis.imshow(np.ma.masked_invalid(values), cmap=SMALLER_LARGER, norm=norm, aspect='auto')
    axis.set_xticks(range(len(names)), names, fontsize=8)
    axis.set_yticks(range(len(names)), names, fontsize=8)
    axis.set_title(title, loc='left', fontsize=12, color=TEXT)
    axis.set_xlabel('Couche observée', color=TEXT_SECONDARY)
    remove_frame(axis)


def draw_maps(games: dict[str, Game], names: list[str], cell, title: str, name: str, lowest: int = 30) -> None:
    """The trained networks above the untrained ones; cell(game, group, layer, other): the value (100: unchanged);
    lowest: that of the darkest blue."""
    figure, axes = plt.subplots(2, 3, figsize=(17, 9.6))
    for row, (group, label) in zip(axes, NETWORKS.items(), strict=True):
        for axis, (game, game_title) in zip(row, GAMES.items(), strict=True):
            draw_map(axis, games[game].layers, names, partial(cell, games[game], group),
                     f'{game_title}, {label.lower()}', TwoSlopeNorm(100, lowest, 170), '.0f')
        row[0].set_ylabel('Couche perturbée', color=TEXT_SECONDARY)
    finish(figure, title, name)


def draw_differences(games: dict[str, Game], names: list[str], cell, title: str, name: str) -> None:
    """The same values, those of the trained networks less those of the untrained ones."""
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    for axis, (game, game_title) in zip(axes, GAMES.items(), strict=True):
        def difference(layer: str, other: str, own=games[game]) -> float:
            return cell(own, 'surrogate_policies', layer, other) - cell(own, 'untrained_networks', layer, other)

        draw_map(axis, games[game].layers, names, difference, game_title, TwoSlopeNorm(0, -70, 70), '+.0f')
    axes[0].set_ylabel('Couche perturbée', color=TEXT_SECONDARY)
    finish(figure, f'{title}\nRéseau entraîné moins réseau non entraîné, en points. Orange : plus dans le réseau '
           'entraîné. Bleu : moins.', f'{name}_difference')


def draw_sizes(games: dict[str, Game], names: list[str], kind: str, name: str) -> None:
    def cell(game: Game, group: str, layer: str, other: str) -> float:
        return 100 * game.size(group, kind, AMPLITUDE, layer, other).mean()

    title = f'Taille du bruit dans les couches suivantes ({LABELS[kind]}, 10 % de la dispersion)'
    draw_maps(games, names, cell, f'{title}\n100 : la même part de la dispersion qu\'à l\'injection. Orange : '
              'amplifié. Bleu : absorbé.', name)
    draw_differences(games, names, cell, title, name)


def draw_changes(games: dict[str, Game], names: list[str], kind: str, number_clusters: int | None, name: str) -> None:
    """number_clusters: None, the mean over every K."""
    def cell(game: Game, group: str, layer: str, other: str) -> float:
        return game.relative_changes(group, kind, layer, other, number_clusters).mean()

    which = 'moyenne sur K de 2 à 20' if number_clusters is None else f'K = {number_clusters}'
    title = (f'Changements de cluster dans les couches suivantes ({LABELS[kind]}, 10 % de la dispersion ; '
             f'{which})')
    draw_maps(games, names, cell, f'{title}\n100 : autant qu\'un bruit de la forme du nuage ajouté directement dans la '
              'couche observée. Orange : plus. Bleu : moins.', name, lowest=0)
    if number_clusters is None:
        draw_differences(games, names, cell, title, name)


def three_games(draw, title: str, name: str, x_label: str, y_label: str, height: float = 5) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(17, height), sharey=True)
    for axis, (game, game_title) in zip(axes, GAMES.items(), strict=True):
        draw(axis, game)
        style(axis, game_title)
        axis.set_xlabel(x_label, color=TEXT_SECONDARY)
    axes[0].set_ylabel(y_label, color=TEXT)
    finish(figure, title, name, axes[0], legend_columns=2)


def draw_figures(games: dict[str, Game], names: list[str]) -> None:
    first, last = '1', str(len(names))
    draw_sizes(games, names, 'shaped_noise', 'noise_transmission_shaped')
    draw_sizes(games, names, 'noise', 'noise_transmission_white')
    for kind, name in (('shaped_noise', 'noise_clusters_shaped'), ('noise', 'noise_clusters_white')):
        draw_changes(games, names, kind, None, name)
        for number_clusters in (5, 10, 20):
            draw_changes(games, names, kind, number_clusters, f'{name}_{number_clusters}_clusters')

    def same_layer(axis, game: str) -> None:
        for group in GROUPS:
            for kind in NOISES:
                line(axis, range(len(names)), np.stack(
                    [games[game].changes(group.name, kind, AMPLITUDE, layer, layer).mean(axis=1)
                     for layer in games[game].layers], axis=1), group, kind)
        axis.set_xticks(range(len(names)), names, fontsize=8)

    three_games(same_layer, 'Le même bruit relatif (10 % de la dispersion) pèse-t-il autant dans chaque couche ?\n'
                'Observations qui changent de cluster dans la couche même où le bruit est ajouté', 'noise_same_layer',
                'Couche perturbée', 'Changements de cluster (%)')

    def by_number_clusters(axis, game: str) -> None:
        for group in GROUPS:
            for kind in NOISES:
                line(axis, games[game].numbers_clusters, games[game].scores(group.name, kind, AMPLITUDE, first, last),
                     group, kind)
        axis.set_xticks(range(2, 21, 3))

    three_games(by_number_clusters, 'Bruit dans conv 1 (10 % de la dispersion) : son effet sur les clusters de dense '
                '128 selon leur nombre\n0 : aucune observation ne change de cluster. 100 : autant de changements que '
                'le hasard.', 'noise_number_of_clusters', 'Nombre de clusters K', 'Score')

    def by_amplitude(axis, game: str) -> None:
        for group in GROUPS:
            for kind in NOISES:
                line(axis, [100 * float(own) for own in games[game].amplitudes], np.stack(
                    [games[game].changes(group.name, kind, own, first, last).mean(axis=1)
                     for own in games[game].amplitudes], axis=1), group, kind)
        axis.set_xscale('log')
        axis.set_yscale('log')
        axis.set_xticks([1, 2, 5, 10, 25, 50, 100], ['1', '2', '5', '10', '25', '50', '100'])
        axis.set_yticks([0.1, 0.3, 1, 3, 10, 30, 100], ['0,1', '0,3', '1', '3', '10', '30', '100'])
        axis.minorticks_off()

    three_games(by_amplitude, 'Bruit dans conv 1 : changements de cluster dans dense 128 selon sa taille (moyenne sur '
                'K)', 'noise_small_amplitudes', 'Taille du bruit (% de la dispersion de conv 1)',
                'Changements de cluster (%)')

    def by_margin(axis, game: str) -> None:
        for group in GROUPS:
            for kind, margin in (('shaped_noise', 'later'), ('shaped_noise', 'own')):
                values = games[game].quarters(group.name, kind, AMPLITUDE, first, last, margin)
                axis.plot(range(4), values.mean(axis=0), color=group.color, marker=group.marker, linewidth=2,
                          markersize=6, linestyle='-' if margin == 'later' else ':',
                          label=f'{NETWORKS[group.name]}, frontières de '
                                f'{"dense 128 (arrivée)" if margin == "later" else "conv 1 (départ)"}')
        axis.set_xticks(range(4), ['le plus\nproche', '2e', '3e', 'le plus\nloin'])

    three_games(by_margin, 'Bruit de la forme du nuage dans conv 1 (10 %) : qui change de cluster dans dense 128 ?\n'
                'Les observations en quatre quarts, selon leur distance à une frontière entre clusters',
                'noise_boundaries', 'Quart des observations', 'Changements de cluster (%)')


def print_tables(games: dict[str, Game], names: list[str]) -> None:
    """The numbers behind the figures: means over the networks, and each network's in brackets."""
    def cell(values: np.ndarray, digits: int = 1) -> str:
        return f'{values.mean():.{digits}f} [{" ".join(f"{own:.{digits}f}" for own in values)}]'

    for game, own in games.items():
        last = own.layers[-1]
        for group in NETWORKS:
            print(f'\n## {game}, {group}')
            for layer, name in zip(own.layers, names, strict=True):
                print(f'{name}: dimension {own.space(group, layer, "dimension")[0]}, effective '
                      f'{cell(own.space(group, layer, "effective_dimension"))}, spread '
                      f'{cell(own.space(group, layer, "spread"), 2)}')
                for kind in NOISES:
                    following = str(min(int(layer) + 1, int(last)))
                    print(f'   {kind}: size next {cell(own.size(group, kind, AMPLITUDE, layer, following), 2)}, last '
                          f'{cell(own.size(group, kind, AMPLITUDE, layer, last), 2)}; changes here '
                          f'{cell(own.changes(group, kind, AMPLITUDE, layer, layer).mean(axis=1))}, next '
                          f'{cell(own.changes(group, kind, AMPLITUDE, layer, following).mean(axis=1))}, last '
                          f'{cell(own.changes(group, kind, AMPLITUDE, layer, last).mean(axis=1))}')
            for kind in NOISES:
                for number in (None, 5, 10, 20):
                    print(f'{kind}, relative changes in the last layer, K = {number}:', '; '.join(
                        f'{name} {cell(own.relative_changes(group, kind, layer, last, number), 0)}'
                        for layer, name in zip(own.layers, names, strict=True)))
            for kind in NOISES:
                print(f'{kind} in conv 1, changes in the last layer by amplitude:',
                      {amplitude: round(float(own.changes(group, kind, amplitude, "1", last).mean()), 2)
                       for amplitude in own.amplitudes}, 'size there:',
                      {amplitude: round(float(own.size(group, kind, amplitude, "1", last).mean()), 2)
                       for amplitude in own.amplitudes})
                places = [own.numbers_clusters.index(number) for number in (2, 3, 5, 10, 20)]
                print('   by K 2 3 5 10 20: changes',
                      own.changes(group, kind, AMPLITUDE, '1', last).mean(axis=0)[places].round(1), 'score',
                      own.scores(group, kind, AMPLITUDE, '1', last).mean(axis=0)[places].round(1))
                for margin in ('own', 'later'):
                    print(f'   quarters by {margin} margin:',
                          own.quarters(group, kind, AMPLITUDE, '1', last, margin).mean(axis=0).round(2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables', action='store_true')
    arguments = parser.parse_args()
    configurations = read_configurations()
    games = {game: Game(configuration, 1) for game, configuration in configurations.items()}
    # The same in every game (atari_protocol.py).
    names = configurations['breakout'].cluster_perturbations_configuration.representation_names
    draw_figures(games, names)
    if arguments.tables:
        print_tables(games, names)


if __name__ == '__main__':
    main()
