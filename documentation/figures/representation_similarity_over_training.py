"""How close each layer's representation is to its final one over the training of the surrogate policies: linear CKA
(centered kernel alignment) between a periodic checkpoint's representation and the last checkpoint's, on the same
observations, mean over the surrogate policies. Whether the layers settle from the bottom up (hypotheses.md, 6).

Linear CKA of two representations X and Y of the same n observations (centered): ||X^T Y||_F^2 / (||X^T X||_F
||Y^T Y||_F), computed with the n x n Gram matrices; 1 for the same representation up to a rotation and a scale.
Computed once (the graphics processor if there is one) on the first observations of the validation episodes, into
latent_space_analysis/base_over_training/representation_similarity.json.

Run from the repository's root:
    python documentation/figures/representation_similarity_over_training.py <game>
It writes documentation/figures/<game>_representation_similarity_over_training.{pdf,png} and prints, for each layer,
the first epoch from which its CKA with the final representation stays at or above 0.9.
"""

import json
import sys

import matplotlib
import numpy as np
import torch
from maxalaar_explainability.clustering_agent_representation.surrogate_policy.train_surrogate_policies import (
    load_surrogate_policy,
    periodic_checkpoint_epochs,
    surrogate_policy_directories,
)
from maxalaar_explainability.dataset.trajectory_files import read_episode
from maxalaar_reinforcement_learning.utilities.save.get_configuration_class import get_configuration_class

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from against_the_manuscript import GRID, MANUSCRIPT, REPRODUCTION_LAYERS, TEXT_PRIMARY, TEXT_SECONDARY, save  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

NUMBER_OBSERVATIONS = 3_000
THRESHOLD = 0.9
# Ordinal: one hue (the reference palette's blue), light for the first layer to dark for the last.
DEPTH = LinearSegmentedColormap.from_list('depth', ['#9cc5f2', '#257de0', '#0b3a73'])


def centered_gram(points: torch.Tensor) -> torch.Tensor:
    points = points.double()
    points = points - points.mean(dim=0, keepdim=True)
    return points @ points.T


def linear_cka(gram_x: torch.Tensor, gram_y: torch.Tensor) -> float:
    return float((gram_x * gram_y).sum() / (gram_x.norm() * gram_y.norm()))


def representations(policy, observations: np.ndarray, numbers: list[int], device) -> dict[int, torch.Tensor]:
    parts: dict[int, list[torch.Tensor]] = {number: [] for number in numbers}
    for start in range(0, len(observations), 500):
        batch = torch.from_numpy(observations[start:start + 500]).to(device)
        for number, values in policy.representations(batch, numbers).items():
            parts[number].append(values)
    return {number: torch.cat(values) for number, values in parts.items()}


def similarity(configuration) -> dict:
    path = configuration.surrogate_policies_path
    cache = path / 'latent_space_analysis' / 'base_over_training' / 'representation_similarity.json'
    if cache.exists():
        return json.loads(cache.read_text())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = configuration.trajectory_dataset_path(configuration.trajectory_dataset_configuration)
    observations = []
    for name in json.loads((path / 'dataset_split.json').read_text())['validation_episodes']:
        observations.append(read_episode(dataset / name, ['observations'])['observations'])
        if sum(len(part) for part in observations) >= NUMBER_OBSERVATIONS:
            break
    observations = np.concatenate(observations)[:NUMBER_OBSERVATIONS]
    epochs = periodic_checkpoint_epochs(path)
    analysed = sorted({int(epoch) for epoch in json.loads(
        (path / 'latent_space_analysis' / 'base_over_training' / 'summary.json').read_text())} & set(epochs))
    last = epochs[-1]
    directories = surrogate_policy_directories(path)
    numbers = list(range(1, load_surrogate_policy(directories[0] / 'best.ckpt', device).number_representations + 1))
    values = {str(number): [] for number in numbers}  # [epoch][surrogate policy]
    for epoch in analysed:
        per_policy = {str(number): [] for number in numbers}
        for directory in directories:
            final = representations(load_surrogate_policy(directory / 'epochs' / f'epoch_{last}.ckpt', device),
                                    observations, numbers, device)
            current = representations(load_surrogate_policy(directory / 'epochs' / f'epoch_{epoch}.ckpt', device),
                                      observations, numbers, device)
            for number in numbers:
                per_policy[str(number)].append(linear_cka(centered_gram(current[number]),
                                                          centered_gram(final[number])))
        for number in numbers:
            values[str(number)].append(per_policy[str(number)])
        print(f'epoch {epoch + 1}: ' + ' '.join(f'{np.mean(per_policy[str(number)]):.3f}' for number in numbers),
              flush=True)
    result = {'epochs': [epoch + 1 for epoch in analysed], 'final_epoch': last + 1,
              'number_observations': len(observations), 'linear_cka': values}
    cache.write_text(json.dumps(result, indent=4))
    return result


def settled(epochs: list[int], values: list[float]) -> int | None:
    """The first epoch from which the CKA stays at or above THRESHOLD."""
    for index, epoch in enumerate(epochs):
        if all(value >= THRESHOLD for value in values[index:]):
            return epoch
    return None


def plot(game: str, result: dict) -> None:
    epochs = result['epochs']
    numbers = sorted(result['linear_cka'], key=int)
    figure, axis = plt.subplots(figsize=(7.5, 4.6))
    starts = []
    for index, number in enumerate(numbers):
        means = [float(np.mean(values)) for values in result['linear_cka'][number]]
        color = DEPTH(index / (len(numbers) - 1))
        axis.plot(epochs, means, color=color, linewidth=2, marker='o', markersize=4, markeredgecolor='white',
                  markeredgewidth=1)
        starts.append([means[0], means[0], REPRODUCTION_LAYERS[int(number) - 1]])
    # The layers' names at the start of their curves, moved apart where they would overlap.
    starts.sort(key=lambda start: -start[0])
    for index in range(1, len(starts)):
        starts[index][1] = min(starts[index][1], starts[index - 1][1] - 0.035)
    for value, position, name in starts:
        axis.annotate(name, (epochs[0], value), xytext=(epochs[0] - 1.2, position), va='center', ha='right',
                      color=TEXT_PRIMARY, fontsize=8)
    axis.axhline(THRESHOLD, color=TEXT_SECONDARY, linewidth=1, linestyle='--')
    axis.annotate(f'{THRESHOLD}', (epochs[-1], THRESHOLD), textcoords='offset points', xytext=(4, 0), va='center',
                  color=TEXT_SECONDARY, fontsize=8)
    axis.set_xscale('symlog', linthresh=10)
    axis.set_xticks([0, 10, 20, 50, 100, 200, 500], ['0', '10', '20', '50', '100', '200', '500'])
    axis.set_xlim(-7, epochs[-1] * 1.25)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel('Epoch of the surrogate policies (linear to 10, logarithmic after)', color=TEXT_PRIMARY)
    axis.set_ylabel(f'Linear CKA with epoch {result["final_epoch"]}', color=TEXT_PRIMARY)
    axis.grid(True, axis='y', color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        axis.spines[side].set_color(TEXT_SECONDARY)
    axis.tick_params(colors=TEXT_SECONDARY)
    axis.set_title(f'{MANUSCRIPT[game]["title"]}: each layer\'s representation against its final one '
                   f'(light: first layers, dark: last)', color=TEXT_PRIMARY, fontsize=10)
    figure.tight_layout()
    save(figure, f'{game}_representation_similarity_over_training')


if __name__ == '__main__':
    game = sys.argv[1]
    result = similarity(get_configuration_class(f'configurations/{game}.py'))
    print(f'first epoch from which the linear CKA with epoch {result["final_epoch"]} stays >= {THRESHOLD}:')
    for number, values in sorted(result['linear_cka'].items(), key=lambda item: int(item[0])):
        means = [float(np.mean(per_policy)) for per_policy in values]
        print(f'  {REPRODUCTION_LAYERS[int(number) - 1]:9s} {settled(result["epochs"], means)}  '
              f'(epoch 0: {means[0]:.2f}, epoch 10: {means[1]:.2f}, epoch 50: {means[5]:.2f})')
    plot(game, result)
