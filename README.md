# Atari Explainability

Clustering Agent Representation on six Atari games (Breakout, Mario Bros, Ms. Pac-Man, Pong, Space Invaders,
Surround): the thesis's experiments, with
[Maxalaar_Reinforcement_Learning](https://github.com/Maxalaar/Maxalaar_Reinforcement_Learning) (training of the
initial policy) and Maxalaar_Explainability (explanation). The protocol, the targets and what differs from the
thesis: [documentation/experiments.md](documentation/experiments.md).

Not a package, nothing imports it: `configurations/atari_protocol.py` holds the settings shared by the six games,
and each game's file (`configurations/<game>.py`) only names its game.

## Installation

The three repositories side by side in the same parent folder:

```bash
conda create -n Maxalaar_Explainability python=3.13
conda activate Maxalaar_Explainability
pip install -e "../Maxalaar_Reinforcement_Learning[atari,development]" -e ../Maxalaar_Explainability
python ../Maxalaar_Reinforcement_Learning/scripts/install_ray_patch.py
```

## Run, from this folder (example: Space Invaders)

```bash
# 1. Initial policy (PPO, 75 M steps), then its videos (30 whole games)
python ../Maxalaar_Reinforcement_Learning/scripts/train.py --experimentation_configuration_file configurations/space_invaders.py
python ../Maxalaar_Reinforcement_Learning/scripts/record_videos.py --experimentation_configuration_file configurations/space_invaders.py

# 2. Every stage after it: datasets, surrogate policies, behavior reconstruction, cluster metrics
python ../Maxalaar_Explainability/scripts/run_clustering_agent_representation.py --experimentation_configuration_file configurations/space_invaders.py
```

Or stage by stage, with the scripts of `../Maxalaar_Explainability/scripts/`: `generate_trajectory_datasets.py`,
`train_surrogate_policies.py`, `evaluate_surrogate_policies.py`, `analyse_cluster_metrics.py`,
`analyse_cluster_transitions.py`, `analyse_cluster_links.py`, `analyse_cluster_perturbations.py`,
`analyse_cluster_exchanges.py` (each takes only `--experimentation_configuration_file`).

Results in `experiments/<machine>/<game>/base/version_0/`, one folder per initial policy holding everything made
from it:

```
base/version_0/
├── training/                       the initial policy (its best checkpoint by evaluation)
├── videos/                         its videos
├── datasets/                       steps/, steps_with_renderings/
└── surrogate_policies/<name>/       'base', or a variation of the protocol
    └── version_0/, version_1/...   a new one at each training
        ├── surrogate_policy_<i>/
        ├── evaluation/             behavior reconstruction
        └── latent_space_analysis/base/
            └── version_0/...       a clustering: a new one for other settings
                ├── baselines/          the clusters of the observations, the action inputs, untrained networks
                ├── best_checkpoint/    (or epoch_<E>/) of the surrogate policies
                │   ├── clusters/           the clusters, read by every analysis
                │   ├── cluster_metrics/    CU, AS, ACU
                │   ├── cluster_transitions/version_<P>/    the agent from cluster to cluster
                │   ├── cluster_links/version_<P>/          from a layer's clusters to the next one's
                │   ├── cluster_perturbations/version_<P>/  a layer perturbed, the clusters of the next ones
                │   └── cluster_exchanges/version_<P>/      exchanges within and between clusters, at equal distance
                └── over_training/      the metrics of the checkpoints epoch_<E>, together
```

The tables to compare with the manuscript, in `base/version_0/surrogate_policies/base/version_0/`:
`latent_space_analysis/base/version_<M>/best_checkpoint/cluster_metrics/summary.md` and `evaluation/behavior_reconstruction.json`.

To follow every stage (the training of the initial policy, the datasets, the surrogate policies, their evaluation, the
cluster metrics, and the state of each stage in the Text tab): `python ../Maxalaar_Explainability/scripts/monitoring.py`
(stop the library's `monitoring.py` first: they share the page).

## Branch of Maxalaar_Explainability

`../Maxalaar_Explainability` must be on its branch `experimental` (`git checkout experimental` there): this repository
also uses the analyses being tried (memory prediction, cluster links, cluster perturbations, cluster exchanges), which
its `main` does not have.

## Tests

```bash
pytest            # the configurations (seconds)
pytest -m slow    # the whole pipeline on Space Invaders with small settings (minutes)
```
