"""Each layer's ACU against the imitation quality of the surrogate policies, over their training: whether a layer's
ACU follows how well the surrogate policies imitate the initial policy, or goes on rising once the imitation stops
improving.

The imitation quality of a periodic checkpoint: the share of the initial policy's action distribution inputs'
variance the surrogate policy explains (1 - mean squared error / variance), on the first 20 validation episodes, mean
over the surrogate policies; computed once (the graphics processor if there is one) into
latent_space_analysis/base_over_training/imitation_against_acu.json.

Run from the repository's root, after Maxalaar_Explainability's scripts/analyse_latent_space_over_training.py:
    python documentation/figures/imitation_against_acu.py <game> [layer number ...]
The layers are by default conv 3, dense 512 and dense 256. It writes documentation/figures/<game>_imitation_against_acu
.{pdf,png} and prints, for each layer, the Pearson correlation of its ACU with the imitation (its error's logarithm) and
with the epoch, from epoch 10 on.
"""

import json
import sys

import matplotlib
import numpy as np
import torch
from maxalaar_explainability.clustering_agent_representation.surrogate_policy.train_surrogate_policies import (
    load_surrogate_policy,
    surrogate_policy_directories,
)
from maxalaar_explainability.dataset.trajectory_files import read_episode
from maxalaar_reinforcement_learning.utilities.save.get_configuration_class import get_configuration_class
from scipy.stats import pearsonr

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from against_the_manuscript import GRID, MANUSCRIPT, REPRODUCTION_LAYERS, TEXT_PRIMARY, TEXT_SECONDARY, save  # noqa: E402

NUMBER_VALIDATION_EPISODES = 20
# Reference palette, light mode, categorical slots 1 to 3 (validated, in this order).
COLORS = ['#257de0', '#f47230', '#00b894']


def imitation(configuration) -> dict:
    """The imitation quality of each analysed checkpoint and each layer's ACU (cached beside the analyses)."""
    path = configuration.surrogate_policies_path
    folder = path / 'latent_space_analysis' / 'base_over_training'
    cache = folder / 'imitation_against_acu.json'
    if cache.exists():
        return json.loads(cache.read_text())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = configuration.trajectory_dataset_path(configuration.trajectory_dataset_configuration)
    names = json.loads((path / 'dataset_split.json').read_text())['validation_episodes'][:NUMBER_VALIDATION_EPISODES]
    episodes = [read_episode(dataset / name, ['observations', 'action_distribution_inputs']) for name in names]
    observations = np.concatenate([episode['observations'] for episode in episodes])
    targets = torch.from_numpy(np.concatenate([episode['action_distribution_inputs'] for episode in episodes])
                               .reshape(len(observations), -1)).float().to(device)
    variance = float(((targets - targets.mean(0)) ** 2).mean())
    summary = json.loads((folder / 'summary.json').read_text())
    epochs = sorted(summary, key=int)
    explained = []
    for epoch in epochs:
        values = []
        for directory in surrogate_policy_directories(path):
            policy = load_surrogate_policy(directory / 'epochs' / f'epoch_{epoch}.ckpt', device)
            with torch.no_grad():
                predictions = torch.cat([policy(torch.from_numpy(observations[start:start + 4096]).to(device))
                                         for start in range(0, len(observations), 4096)])
            values.append(1 - float(((predictions - targets) ** 2).mean()) / variance)
        explained.append(float(np.mean(values)))
    result = {
        'epochs': [int(epoch) + 1 for epoch in epochs],
        'explained': explained,
        'number_validation_steps': len(observations),
        'layers': {number: [summary[epoch]['representations'][number]['adjusted_clustering_universality']
                            for epoch in epochs]
                   for number in sorted(summary[epochs[0]]['representations'], key=int) if number.isdigit()},
    }
    cache.write_text(json.dumps(result, indent=4))
    return result


def plot(game: str, result: dict, layers: list[str]) -> None:
    epochs = np.array(result['epochs'])
    keep = epochs >= 10  # the initialization explains less than nothing (negative share): off a logarithmic axis
    error = 1 - np.array(result['explained'])[keep]
    figure, axis = plt.subplots(figsize=(7.5, 4.6))
    for color, number in zip(COLORS, layers, strict=False):
        values = np.array(result['layers'][number])[keep]
        axis.plot(error, values, color=color, linewidth=2, marker='o', markersize=6, markeredgecolor='white',
                  markeredgewidth=1.5, label=REPRODUCTION_LAYERS[int(number) - 1])
        axis.annotate(REPRODUCTION_LAYERS[int(number) - 1], (error[-1], values[-1]), textcoords='offset points',
                      xytext=(8, 0), va='center', color=TEXT_PRIMARY, fontsize=9)
    # Some epochs written along the bottom of the plot, at their imitation error.
    for epoch, value in zip(epochs[keep], error, strict=True):
        if epoch in (10, 20, 50, 100, 200, 500):
            axis.annotate(f'epoch {epoch}', (value, 0), xycoords=('data', 'axes fraction'), xytext=(0, 4),
                          textcoords='offset points', rotation=90, ha='center', va='bottom', color=TEXT_SECONDARY,
                          fontsize=7)
    axis.set_xscale('log')
    axis.invert_xaxis()  # better imitation to the right
    axis.set_xlabel('Share of the initial policy\'s logits\' variance left unexplained '
                    '(log scale, better to the right)',
                    color=TEXT_PRIMARY)
    axis.set_ylabel('ACU, mean over K', color=TEXT_PRIMARY)
    axis.grid(True, axis='y', color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        axis.spines[side].set_color(TEXT_SECONDARY)
    axis.tick_params(colors=TEXT_SECONDARY)
    axis.legend(frameon=False, loc='upper left', labelcolor=TEXT_PRIMARY, fontsize=9)
    axis.set_title(f'{MANUSCRIPT[game]["title"]}: ACU against the imitation quality, epochs 10 to {epochs[-1]}',
                   color=TEXT_PRIMARY, fontsize=11)
    figure.tight_layout()
    save(figure, f'{game}_imitation_against_acu')


if __name__ == '__main__':
    game = sys.argv[1]
    layers = sys.argv[2:] or ['3', '5', '6']
    result = imitation(get_configuration_class(f'configurations/{game}.py'))
    epochs = np.array(result['epochs'])
    keep = epochs >= 10
    logarithm = -np.log10(1 - np.array(result['explained'])[keep])
    print('layer: Pearson correlation of the ACU, epochs 10 on, with -log10(unexplained share) | with the epoch')
    for number, values in result['layers'].items():
        values = np.array(values)[keep]
        with_imitation, with_epoch = pearsonr(logarithm, values), pearsonr(epochs[keep], values)
        print(f'  {REPRODUCTION_LAYERS[int(number) - 1]:9s} {with_imitation.statistic:5.2f} '
              f'(p {with_imitation.pvalue:.3f}) | {with_epoch.statistic:5.2f} (p {with_epoch.pvalue:.3f})')
    plot(game, result, layers)
