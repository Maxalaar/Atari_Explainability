"""The accuracy of predicting the next cluster visited against the memory (the number of clusters visited before it
that the prediction knows: a Markov chain of that order), one line per game.

Run from the repository's root, after Maxalaar_Explainability's scripts/analyse_memory_prediction.py on each game:
    python scripts/figures/memory_prediction.py [game ...]
The games default to Breakout, Space Invaders and Mario Bros; each one's results are its configuration's last cluster
transitions (memory_prediction.json). It writes documentation/figures/three_games/memory_prediction.{pdf,png}.
"""

import json
import sys

import matplotlib
from maxalaar_reinforcement_learning.utilities.save.get_configuration_class import get_configuration_class

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from against_the_manuscript import GRID, MANUSCRIPT, TEXT_PRIMARY, TEXT_SECONDARY, save  # noqa: E402

GAMES = ['breakout', 'space_invaders', 'mario_bros']
COLORS = ['#257de0', '#f47230', '#2a9d6f']
LABEL_GAP = 0.045  # the smallest vertical gap between two games' labels, in accuracy


def spread(values: list[float], gap: float) -> list[float]:
    """The labels' heights: the values, moved apart (upwards, from the lowest) so that two are at least gap apart."""
    heights = list(values)
    order = sorted(range(len(values)), key=values.__getitem__)
    for previous, current in zip(order, order[1:], strict=False):
        heights[current] = max(heights[current], heights[previous] + gap)
    return heights


def read_accuracies(game: str) -> dict[int, float]:
    """Memory → accuracy on the test episodes, from the game's last cluster transitions."""
    configuration = get_configuration_class(f'configurations/{game}.py')
    results = json.loads((configuration.cluster_transitions_path() / 'memory_prediction.json').read_text())
    return {int(memory): values['accuracy'] for memory, values in results['memories'].items()}


def plot(games: list[str]) -> None:
    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    lasts = []
    for game, color in zip(games, COLORS, strict=False):
        accuracies = read_accuracies(game)
        memories = sorted(accuracies)
        values = [accuracies[memory] for memory in memories]
        axis.plot(memories, values, color=color, linewidth=2, marker='o', markersize=5)
        lasts.append(values[-1])
    for game, color, height in zip(games, COLORS, spread(lasts, LABEL_GAP), strict=False):
        axis.text(memories[-1] + 0.15, height, MANUSCRIPT[game]['title'], va='center', color=color, fontsize=10)
    axis.set_xticks(memories)
    axis.set_xlim(-0.2, memories[-1] + 1.3)
    axis.set_ylim(0, 1)
    axis.set_xlabel('Memory (clusters visited before, known to the prediction)', color=TEXT_PRIMARY)
    axis.set_ylabel('Accuracy on the test episodes', color=TEXT_PRIMARY)
    axis.grid(axis='y', color=GRID)
    axis.tick_params(colors=TEXT_SECONDARY)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    axis.set_title('Predicting the next cluster visited from the clusters visited before', color=TEXT_PRIMARY,
                   fontsize=11)
    figure.tight_layout()
    save(figure, 'three_games/memory_prediction')


if __name__ == '__main__':
    plot(sys.argv[1:] or GAMES)
