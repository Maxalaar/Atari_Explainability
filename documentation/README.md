# Documentation

The notebook of the reproduction: what was run, what came out, what it means.

| File | What it holds |
|---|---|
| `experiments.md` | Every run, in order: date, machine, game, settings, results against the manuscript's targets. |
| `hypotheses.md` | The hypotheses discussed, how each was tested, the verdict, what is left to test. |
| `research_directions.pdf` (`.typ`) | The five directions of the research to come, in French (2026-12-29); drawn again with `typst compile documentation/research_directions.typ`. |
| `links_between_layers.pdf` (`.typ`) | A perturbation in one layer followed in the next ones, in French, for discussion (2026-12-29); drawn again with `typst compile documentation/links_between_layers.typ`. |
| `exchanges_at_equal_distance.pdf` (`.typ`) | Exchanges within and between clusters at an equal distance, in French, for discussion (2026-12-30); drawn again with `typst compile documentation/exchanges_at_equal_distance.typ`. |
| `figures/<game>/` | The figures these two files cite, one folder per game (`breakout`, `mario_bros`, `space_invaders`). |

The figures by name, in each game's folder:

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

Across the games, in `figures/` itself:

| Figure | What it shows | Made by |
|---|---|---|
| `memory_prediction` | the accuracy of predicting the next cluster against the memory (0 to 4), one line per game | `scripts/figures/memory_prediction.py` |
| `links_between_layers`, `exchange_next_layer`, `exchange_spread`, `noise_spread`, `noise_amplitudes`, `noise_size` | a layer perturbed (exchange with a neighbour, noise), the clusters of the next ones (in French, for `links_between_layers.pdf`) | `scripts/figures/cluster_perturbations.py` |
| `exchange_reductions`, `exchange_distances` | exchanges within a cluster against between clusters, at an equal distance (in French, for `exchanges_at_equal_distance.pdf`) | `scripts/figures/cluster_exchanges.py` |

The analyses being tried (memory prediction, cluster links, cluster perturbations, cluster exchanges) and the scripts of
their figures are on the branch `experimental` of the two repositories, since 2026-12-30; their results stay noted here:
`memory_prediction`, `cluster_flows`, `cluster_links_predictability` and the figures of the two notes in French.

Run the scripts from the repository's root (`python scripts/figures/<script>.py <game>`); each reads the results in
`experiments/` and writes here.

## What is versioned

- Versioned: the code (`configurations/`, `scripts/`, `tests/`), these notes, and the figures they cite (small, a few
  megabytes): the only trace of the results in the repository, since the results themselves are not.
- Not versioned (`.gitignore`): `experiments/` (datasets, checkpoints, analyses: tens of gigabytes per game) and
  `legacy/`. A figure is drawn again from them with its script; the results themselves are kept on the machine (or,
  for a publication, archived elsewhere, as the thesis's on Zenodo).
