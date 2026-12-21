# Experiments

Reproduction from scratch of the thesis's Atari results (manuscript, chapter "Experiments"): the initial policies
are trained again, then every stage of Clustering Agent Representation. Results that disagree with the manuscript's
mean a problem, in the extraction or in the thesis.

## Targets (manuscript)

Behavior reconstruction (table `behavior_reconstruction`):

| Game | Behavior reconstruction |
|---|---|
| Breakout | 0.83 ± 0.03 |
| Mario Bros | 0.99 ± 0.03 |
| Ms. Pac-Man | 1.00 ± 0.03 |
| Pong | 0.95 ± 0.01 |
| Space Invaders | 0.97 ± 0.07 |
| Surround | 1.00 ± 0.01 |

Representation of highest mean ACU over K in [2, 20], with its mean CU, AS and ACU over K (table
`latent_space_best_layer`; the manuscript's 6b, 7b, 8b are this repository's 6, 7, 8):

| Game | Representation | CU | AS | ACU |
|---|---|---|---|---|
| Breakout | 6b | 0.59 ± 0.06 | 0.82 ± 0.05 | 0.41 ± 0.06 |
| Mario Bros | 3 | 0.62 ± 0.12 | 0.62 ± 0.15 | 0.24 ± 0.10 |
| Ms. Pac-Man | 8b | 0.58 ± 0.08 | 0.60 ± 0.05 | 0.17 ± 0.06 |
| Pong | 4 | 0.50 ± 0.04 | 0.95 ± 0.03 | 0.45 ± 0.06 |
| Space Invaders | 4 | 0.63 ± 0.11 | 0.73 ± 0.06 | 0.35 ± 0.09 |
| Surround | 8b | 0.54 ± 0.10 | 0.71 ± 0.05 | 0.25 ± 0.06 |

## What differs from the thesis, on purpose

The thesis's settings were not the same from one game to the next; here they are (configurations/atari_protocol.py):

- One network for every policy, the initial one and the surrogate ones, in every game: the Nature DQN convolutions
  (32 8 x 8 stride 4, 64 4 x 4 stride 2, 64 3 x 3 stride 1), then 512 units, ReLU (the thesis: surrogate networks
  different from the initial policy's and from game to game, [128] for Pong and Space Invaders, [512, 256, 128] for
  the others). Representations 1 to 4: 32 x 15 x 15, 64 x 6 x 6, 64 x 4 x 4, 512 (the thesis also counted Flatten,
  the same values as the last convolution).
- The same PPO in every game, with the usual Atari settings (CleanRL's ppo_atari) but more environments: 64
  environments (16 processes x 4) x 128 steps, 4 epochs of minibatches of 512, a constant learning rate of 1e-4, a
  fixed budget of 40 M steps in every game, the last checkpoint as the initial policy, clip 0.1, entropy 0.01, value
  loss coefficient 0.5, gradient norm 0.5, no KL penalty, the network above. The thesis
  used RLlib's Atari example (learning rate 1.5e-4, 10 epochs, KL coefficient 0.5, gradient clip 100) with a
  different network per game.
- Rewards: multiplied for learning by the thesis's factor per game (0.05, 0.001 or 0.1), no clipping to their sign;
  Breakout, which had none in the thesis's run, gets 0.05.
- Datasets and evaluation on whole games with the game's own score (the thesis: one life per episode when the
  training used it, scaled rewards).
- The validation loss of the surrogate policies is computed on episodes kept apart (the thesis validated on the
  training data), and their batches mix episodes (the thesis's were runs of consecutive steps).
- The 20 000 analysed observations are drawn from every episode of the dataset (the thesis's came from the first
  chunks read, a handful of episodes); the observation baseline is clustered on the same 20 000 observations as the
  latent spaces (the thesis: fitted on 10 000, then assigned).
- k-means in torch on the GPU (the thesis: cuML), with scikit-learn's k-means++ seeding, 10 restarts and tolerance.

Kept as in the manuscript: 64 x 64 grayscale, 4 frames, frameskip 5, sticky actions 0.05, 3 surrogate policies,
at least 10^6 steps per dataset, batch 2048, learning rate 1e-4, mean squared error on the logits, 20 000
observations, k-means with the Euclidean distance, K from 2 to 20, 3 untrained networks.

## Runs

Add each run here: date, machine, game, what was run, and its results against the targets.

### 2026-12-21, ultralisk, Space Invaders: initial policy, first training (superseded, deleted)

PPO as above but 16 environments (8 x 2), learning rate 2.5e-4 decayed linearly to 0 over 10 M steps, checkpoint
ranked by the training return. 10 M steps in 67 min (about 2500 steps per second). Best checkpoint (46) on 96 whole
games: 541 ± 130 (stochastic), 576 ± 156 (deterministic); the PPO paper reports about 940 after 10 M steps. Its
training return was still rising: the user judged it could play better; trained again with a larger budget
(below).

Throughput benchmark (400 000 steps each, minibatches of 512): 8 x 2: 2482 steps/s; 8 x 4: 3012; 8 x 8: 3575;
16 x 2: 3488; 16 x 4: 4119; 18 x 4: 4286 (processes x environments per process).

### 2026-12-21, ultralisk, Space Invaders: initial policy, training/version_0

Trained as version_1 of the former layout, renamed version_0 when the first training was deleted and the experiments
were laid out by policy (training/, videos/, datasets/... at the root of the game).

The protocol above: 40 M steps, 16 x 4 environments, constant learning rate 1e-4, last checkpoint. About 3900 steps
per second, 2 h 50 of training. Stopped once at 33.5 M steps (Ray killed the trainer to reclaim memory: an
evaluation of 16 environments was run beside it, with the training at 67 % of the memory), resumed from checkpoint
39 (about 32 M steps) with continue_training.py: the iterations 3901 to 4082 are twice in its result.json. Never run
anything heavy beside a training.

On 96 whole games (scored by the game):

| Checkpoint | Stochastic | Deterministic |
|---|---|---|
| first training, best (10 M steps) | 541 ± 130 | 576 ± 156 |
| this training, 39 (about 32 M steps) | 667 ± 222 | 747 ± 173 |
| this training, 48, the last (40 M steps): the initial policy | 643 ± 226 | 745 ± 221 |
