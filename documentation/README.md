# Documentation

What was run, what came out, what it means.

| Where | What it holds |
|---|---|
| `reports/` | **To read or share**: the documents of a few pages, in French (below). |
| `experiments.md` | The notebook: every run, in order: date, machine, game, settings, results against the manuscript's targets. |
| `hypotheses.md` | The hypotheses discussed, how each was tested, the verdict, what is left to test. |
| `figures/<game>/` | The figures of one game (`breakout`, `mario_bros`, `space_invaders`). |
| `figures/three_games/` | The figures of the three games side by side, one folder per report. |

## Reports

| Report | The question | Date |
|---|---|---|
| [`noise_in_the_representations.pdf`](reports/noise_in_the_representations.pdf) | A noise added to a layer: what do its effects owe to training, against untrained networks? | 2026-12-31 |
| [`exchanges_at_equal_distance.pdf`](reports/exchanges_at_equal_distance.pdf) | At an equal distance, do the clusters matter? | 2026-12-30 |
| [`links_between_layers.pdf`](reports/links_between_layers.pdf) | Does a perturbation spread from a layer to the next ones? | 2026-12-29 |
| [`research_directions.pdf`](reports/research_directions.pdf) | The five directions of the research to come. | 2026-12-29 |

Their sources are in `reports/sources/`. To make one again, from the repository's root:

```bash
typst compile --root documentation documentation/reports/sources/<report>.typ documentation/reports/<report>.pdf
```

## Figures of one game

| Figure | What it shows | Made by |
|---|---|---|
| `by_layer_depth`, `by_number_of_clusters` | CU, AS and ACU by layer and by K, against the manuscript's | `scripts/figures/against_the_manuscript.py` |
| `best_layer_over_training` | the best layer's ACU over the training of the surrogate policies | `scripts/figures/best_layer_over_training.py` |
| `layers_over_training` | each layer's CU, AS and ACU over the training | `scripts/figures/layers_over_training.py` |
| `number_of_clusters_over_training` (`_cu`) | one layer's ACU (CU) for each K and each epoch | `scripts/figures/number_of_clusters_over_training.py` |
| `imitation_against_acu` | each layer's ACU against the imitation quality | `scripts/figures/imitation_against_acu.py` |
| `representation_similarity_over_training` | each layer's linear CKA with its final representation | `scripts/figures/representation_similarity_over_training.py` |
| `transition_graph` | the agent's transitions between named clusters | Maxalaar_Explainability's `scripts/plot_cluster_transitions.py` (copied from the run's folder) |
| `cluster_flows`, `cluster_links_predictability` | the clusters of each layer against the next one's, trained and untrained networks | Maxalaar_Explainability's `scripts/plot_cluster_links.py` (copied from the run's folder: `flows`, `predictability`) |

## Figures of the three games side by side

In `figures/three_games/`, in French but `memory_prediction`:

| Folder | Figures | Made by |
|---|---|---|
| (none) | `memory_prediction`: the accuracy of predicting the next cluster against the memory (0 to 4) | `scripts/figures/memory_prediction.py` |
| `links_between_layers/` | `links_between_layers`, `exchange_next_layer`, `exchange_spread`, `noise_spread`, `noise_amplitudes`, `noise_size`: a layer perturbed (exchange with a neighbour, noise), the clusters of the next ones | `scripts/figures/cluster_perturbations.py` |
| `exchanges_at_equal_distance/` | `exchange_reductions`, `exchange_distances`: exchanges within a cluster against between clusters | `scripts/figures/cluster_exchanges.py` |
| `noise_in_the_representations/` | `noise_transmission_shaped`, `_white`: the size of a noise in the next layers; `noise_clusters_shaped`, `_white` (and `_5_clusters`, `_10_clusters`, `_20_clusters`): the clusters it changes; `noise_same_layer`, `noise_small_amplitudes`, `noise_number_of_clusters`, `noise_boundaries`: by layer, amplitude, K and distance to a boundary | `scripts/figures/noise_transmission.py` |
| `noise_in_the_representations/` | `noise_transmission_outside`, `noise_clusters_outside`: the noise outside the layer's main directions; `noise_actions`, `noise_outputs` (against the untrained networks): what the noises change of the actions | `scripts/figures/noise_outside_the_cloud.py` |

`_difference`: the trained networks less the untrained ones.

Being tried, not conclusive yet: memory prediction, cluster links, cluster perturbations and cluster exchanges (their
code is on the branch `experimental` of Maxalaar_Explainability only).

Run the scripts from the repository's root (`python scripts/figures/<script>.py <game>`); each reads the results in
`experiments/` and writes here.

## What is versioned

- Versioned: the code (`configurations/`, `scripts/`, `tests/`), these notes, and the figures they cite (small, a few
  megabytes): the only trace of the results in the repository, since the results themselves are not.
- Not versioned (`.gitignore`): `experiments/` (datasets, checkpoints, analyses: tens of gigabytes per game) and
  `legacy/`. A figure is drawn again from them with its script; the results themselves are kept on the machine (or,
  for a publication, archived elsewhere, as the thesis's on Zenodo).
