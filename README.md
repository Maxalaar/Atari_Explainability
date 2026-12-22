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
# 1. Initial policy (PPO, 40 M steps), then its videos (30 whole games)
python ../Maxalaar_Reinforcement_Learning/scripts/train.py --experimentation_configuration_file configurations/space_invaders.py
python ../Maxalaar_Reinforcement_Learning/scripts/record_videos.py --experimentation_configuration_file configurations/space_invaders.py

# 2. Every stage after it: datasets, surrogate policies, behavior reconstruction, latent space analysis
python ../Maxalaar_Explainability/scripts/run_clustering_agent_representation.py --experimentation_configuration_file configurations/space_invaders.py
```

Or stage by stage, with the scripts of `../Maxalaar_Explainability/scripts/`: `generate_trajectory_datasets.py`,
`train_surrogate_policies.py`, `evaluate_surrogate_policies.py`, `analyse_latent_space.py` (each takes only
`--experimentation_configuration_file`).

Results in `experiments/<machine>/<game>/base/version_0/`, one folder per initial policy holding everything made
from it:

```
base/version_0/
├── training/                       the initial policy (its last checkpoint)
├── videos/                         its videos
├── datasets/                       observations/, renderings/
└── surrogate_policies/<name>/       'base', or a variation of the protocol (manuscript_architecture...)
    └── version_0/, version_1/...   a new one at each training
        ├── surrogate_policy_<i>/
        ├── evaluation/             behavior reconstruction
        └── latent_space_analysis/base/   version_0/, version_1/...: a new one at each analysis
```

The tables to compare with the manuscript, in `base/version_0/surrogate_policies/base/version_0/`:
`latent_space_analysis/base/version_<M>/summary.md` and `evaluation/behavior_reconstruction.json`.

To follow every stage (the training of the initial policy, the datasets, the surrogate policies, their evaluation, the
latent space analyses, and the state of each stage in the Text tab): `python ../Maxalaar_Explainability/scripts/monitoring.py`
(stop the library's `monitoring.py` first: they share the page).

## Tests

```bash
pytest            # the configurations (seconds)
pytest -m slow    # the whole pipeline on Space Invaders with small settings (minutes)
```
