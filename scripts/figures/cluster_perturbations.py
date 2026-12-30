"""Does a perturbation in one layer spread to the next ones? The three games side by side, from their last
cluster_links and cluster_perturbations (labels in French: the figures of documentation/links_between_layers.pdf).

python scripts/figures/cluster_perturbations.py"""

import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from maxalaar_explainability.clustering_agent_representation.latent_space_analysis.cluster_perturbations.plot_cluster_perturbations import (  # noqa: E402, E501
    draw_scores,
)
from maxalaar_reinforcement_learning.utilities.save.get_configuration_class import get_configuration_class  # noqa: E402

GAMES = {'space_invaders': 'Space Invaders', 'breakout': 'Breakout', 'mario_bros': 'Mario Bros'}
FIGURES = Path('documentation/figures')
TEXT, TEXT_SECONDARY, GRID, TRAINED, UNTRAINED = '#191919', '#666666', '#e6e6e6', '#257de0', '#f47230'
GROUPS = (('surrogate_policies', 'Réseau entraîné', TRAINED, 'o'),
          ('untrained_networks', 'Réseau non entraîné', UNTRAINED, 's'))
SCORE = '0 : aucune observation ne change de cluster. 100 : autant de changements que le hasard.'


def save(figure, name: str) -> None:
    figure.savefig(FIGURES / f'{name}.pdf', metadata={'CreationDate': None}, bbox_inches='tight')
    figure.savefig(FIGURES / f'{name}.png', dpi=130, bbox_inches='tight')
    plt.close(figure)


def draw_lines(axis, lines, names: list[str], title: str, top: float) -> None:
    """lines: (values, color, marker, label), one value per name."""
    lasts = [values[-1] for values, _, _, _ in lines]
    for values, color, marker, label in lines:
        # Two values close together: their labels moved apart.
        close = max(abs(last - values[-1]) for last in lasts) < 0.05 * top
        shift = (6 if values[-1] == max(lasts) else -6) if close else 0
        axis.plot(range(len(values)), values, color=color, marker=marker, linewidth=2, markersize=7, label=label)
        axis.annotate(f'{values[-1]:.0f}', (len(values) - 1, values[-1]), xytext=(8, shift), textcoords='offset points',
                      va='center', fontsize=10, color=TEXT)
    axis.set_title(title, loc='left', fontsize=13, color=TEXT)
    axis.set_xticks(range(len(names)), names, fontsize=8)
    axis.set_xlim(-0.3, len(names) - 0.5)
    axis.set_ylim(0, top)
    axis.grid(axis='y', color=GRID)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, labelcolor=TEXT_SECONDARY)
    for spine in axis.spines.values():
        spine.set_visible(False)


def finish(figure, title: str, name: str, legend_axis=None) -> None:
    figure.suptitle(title, x=0.01, ha='left', fontsize=14, color=TEXT)
    figure.tight_layout()
    if legend_axis is not None:
        handles, labels = legend_axis.get_legend_handles_labels()
        figure.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.03, 0.0), ncol=3, frameon=False,
                      fontsize=11)
    save(figure, name)


def main() -> None:
    links, scores = {}, {}
    for game in GAMES:
        configuration = get_configuration_class(f'configurations/{game}.py')
        links[game] = json.loads((configuration.cluster_links_path() / 'summary.json').read_text())['pairs']
        scores[game] = json.loads((configuration.cluster_perturbations_path() / 'summary.json').read_text())['scores']
        names = configuration.cluster_perturbations_configuration.representation_names
    layers = [str(number) for number in range(1, len(names) + 1)]
    pairs = [f'{first}\n↓\n{second}' for first, second in zip(names, names[1:], strict=False)]

    def row(game, group, layer, kind, strength) -> list[float]:
        own = scores[game][group][layer]
        own = own[kind] if strength is None else own[kind][strength]
        return [own[other]['mean'] if other in own else np.nan for other in layers]

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    for axis, (game, title) in zip(axes, GAMES.items(), strict=True):
        draw_lines(axis, [([100 * pair[group]['next_from_previous']['mean'] for pair in links[game].values()], color,
                           marker, label) for group, label, color, marker in GROUPS], pairs, title, 100)
    axes[0].set_ylabel('Information conservée (%)', color=TEXT)
    finish(figure, "Le cluster dans une couche dit-il le cluster dans la suivante ? (100 : entièrement)",
           'links_between_layers', axes[0])

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    for axis, (game, title) in zip(axes, GAMES.items(), strict=True):
        following = [[row(game, 'surrogate_policies', layer, kind, strength)[index + 1]
                      for index, layer in enumerate(layers[:-1])]
                     for kind, strength in (('same_cluster', None), ('neighbour', '1'))]
        draw_lines(axis, [(following[0], UNTRAINED, 's', 'échange avec une observation du même cluster'),
                          (following[1], TRAINED, 'o', 'échange avec le plus proche voisin')], pairs, title, 100)
    axes[0].set_ylabel('Score', color=TEXT)
    finish(figure, f'Effet d\'un échange sur la couche suivante (réseau entraîné)\n{SCORE}', 'exchange_next_layer',
           axes[0])

    for name, kind, strength, title in (
            ('exchange_spread', 'neighbour', '1', 'Échange avec le plus proche voisin'),
            ('noise_spread', 'noise', '1.0', 'Bruit gaussien, amplitude 1')):
        figure, axes = plt.subplots(2, 3, figsize=(17, 9.6))
        for line, (group, label, _, _) in zip(axes, GROUPS, strict=True):
            for axis, (game, game_title) in zip(line, GAMES.items(), strict=True):
                draw_scores(axis, [row(game, group, layer, kind, strength) for layer in layers], names, names)
                axis.set_title(f'{game_title}, {label.lower()}', loc='left', fontsize=12, color=TEXT)
                axis.set_xlabel('Couche observée', color=TEXT_SECONDARY)
            line[0].set_ylabel('Couche perturbée', color=TEXT_SECONDARY)
        finish(figure, f'{title} : la perturbation se répand-elle ?\n{SCORE}', name)

    amplitudes = list(scores['breakout']['surrogate_policies']['1']['noise'])[::-1]
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for axis, (game, title) in zip(axes, GAMES.items(), strict=True):
        draw_scores(axis, [[row(game, 'surrogate_policies', layer, 'noise', amplitude)[-1] for layer in layers]
                           for amplitude in amplitudes], names, [own.replace('.', ',') for own in amplitudes])
        axis.set_title(title, loc='left', fontsize=12, color=TEXT)
        axis.set_xlabel('Couche où le bruit est ajouté', color=TEXT_SECONDARY)
    axes[0].set_ylabel('Amplitude du bruit', color=TEXT_SECONDARY)
    finish(figure, f'Effet du bruit sur les clusters de la dernière couche (réseau entraîné)\n{SCORE}',
           'noise_amplitudes')

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    for axis, (game, title) in zip(axes, GAMES.items(), strict=True):
        draw_lines(axis, [([100 * own for own in scores[game][group]['1']['noise_size']['1.0'].values()], color, marker,
                           label) for group, label, color, marker in GROUPS], names, title, 200)
        axis.axhline(100, color=TEXT_SECONDARY, linestyle='--', linewidth=1.2)
    axes[0].set_ylabel('Taille du bruit (%)', color=TEXT)
    finish(figure, 'Bruit ajouté dans conv 1 : sa taille dans les couches suivantes, relative à chaque couche\n'
           'Au-dessus de 100 : amplifié. En dessous : absorbé.', 'noise_size', axes[0])


if __name__ == '__main__':
    main()
