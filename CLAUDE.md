# Atari_Explainability

Clustering Agent Representation on the six Atari games of the thesis. Created on 2026-12-21: the application of
Maxalaar_Explainability, as Beyond_All_Reason_Reinforcement_Learning is Maxalaar_Reinforcement_Learning's.

## Conventions
- Discuss with the user in French. Names in full, no acronyms in file, folder and identifier names.
- Conda environment `Maxalaar_Explainability` (Python 3.13), the three repositories installed with `pip install -e`.
- Scripts of the two libraries run from this repository root (experiments/ is relative to the working directory).
- Configuration files define a variable named like the file; every game's comes from configurations/atari_protocol.py,
  imported by its name (the library's get_configuration_class puts the configurations' folder on the path; pytest:
  pythonpath in pyproject.toml).
- Branches (the user's choice, 2026-12-30), the same in Maxalaar_Explainability and Atari_Explainability, both checked
  out on the same one: main holds what has proved conclusive, experimental everything in main and the analyses being
  tried (since that day: memory prediction, cluster links, cluster perturbations, cluster exchanges), with their
  results, notes and figures (Atari_Explainability's documentation/). A new analysis starts on experimental; a correction of shared code goes to main, then `git merge main` on experimental. A
  conclusive analysis is brought to main alone (its files, `git checkout experimental -- <files>`, and its lines in the
  shared ones), never by merging experimental, which would bring every one; then main is merged into experimental.
- Not a package (the user's choice, 2026-12-21): an application, nothing imports it; pyproject.toml only configures
  ruff and pytest.

## Repositories (decided with the user, 2026-12-21)
- Maxalaar_Reinforcement_Learning: the generic reinforcement learning library (the Atari environment is there);
  Maxalaar_Explainability: the generic explainability library; this one: depends on both, holds the Atari
  configurations, their tests and their results. Game code goes to the environment, generic code to the libraries.

## Decisions (with the user, 2026-12-21)
- Reproduction from scratch (initial policies trained again), Space Invaders first; results inconsistent with the
  manuscript mean a problem. Targets and protocol changes: documentation/experiments.md (keep it up to date, add each
  run there).
- The same protocol in every game (the thesis's differed by accident): one network for the initial and the surrogate
  policies (the largest of the thesis's surrogate networks, 4 convolutions then 512, 256, 128 units, LeakyReLU: the
  user's choice, 2026-12-22, replacing the Nature DQN one; CNN / HIDDEN_LAYERS / ACTIVATION of atari_protocol.py), the
  same PPO (the usual Atari
  settings rather than the thesis's), a fixed budget of 75 M steps, a constant learning rate of 1e-4, the best
  checkpoint by the evaluation's return as the initial policy (2026-12-23, as the thesis: 40 M steps and the last
  checkpoint gave a weaker Space Invaders policy, whose representations abstracted less).
- Rewards for learning: multiplied by a constant per game (REWARD_SCALE_FACTORS, the thesis's), never clipped to
  their sign: the user prefers a scale to a clip (2026-12-21).
- Never start a real training before the user says so.
- Layout (2026-12-27): documentation/ holds the notes (experiments.md, hypotheses.md, an index in README.md) and the
  figures they cite, in documentation/figures/<game>/<figure>.{pdf,png}, versioned (small; the only trace of the
  results in git); the scripts that draw them in scripts/figures/ (run from the root); results in experiments/, never
  versioned. A figure's PDF is saved without its creation date, so that drawing it again changes nothing.
- legacy/ (beside experiments/, not versioned; 2026-12-22): the runs of the former protocol (Nature DQN network), set
  aside, with their figures and the experiments.md of then.
