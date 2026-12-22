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
`latent_space_best_layer`; the manuscript's 6b, 7b, 8b are this repository's 5, 6, 7):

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

- One network for every policy, the initial one and the surrogate ones, in every game: the largest of the thesis's
  surrogate networks (its Breakout, Mario Bros, Ms. Pac-Man and Surround ones), convolutions (16, 4, 2), (32, 4, 2),
  (64, 4, 2), (128, 4, 2) with no padding, then dense layers of 512, 256 and 128 units, LeakyReLU, no normalization
  (the thesis: surrogate networks of a single dense layer for Pong ([64]) and Space Invaders ([128]), and initial
  policies of other networks). Representations 1 to 7: 16 x 31 x 31, 32 x 14 x 14, 64 x 6 x 6, 128 x 2 x 2, 512, 256,
  128; the manuscript's depths 1 to 4 and 6 to 8 (it also counted Flatten, its depth 5, the same values as its depth
  4): its 6b, 7b, 8b are this repository's 5, 6, 7.
- The same PPO in every game, with the usual Atari settings (CleanRL's ppo_atari) but more environments: 64
  environments (16 processes x 4) x 128 steps, 4 epochs of minibatches of 512, a constant learning rate of 1e-4, a
  fixed budget of 40 M steps in every game, the last checkpoint as the initial policy, clip 0.1, entropy 0.01, value
  loss coefficient 0.5, gradient norm 0.5, no KL penalty, the network above (actor and critic sharing its
  convolutions). The thesis
  used RLlib's Atari example (learning rate 1.5e-4, 10 epochs, KL coefficient 0.5, gradient clip 100) with a
  different network per game.
- Rewards: multiplied for learning by the thesis's factor per game (0.05, 0.001 or 0.1), no clipping to their sign;
  Breakout, which had none in the thesis's run, gets 0.05.
- Datasets and evaluation on whole games with the game's own score (the thesis: one life per episode when the
  training used it, scaled rewards).
- Breakout: the datasets' and the evaluation's episodes are cut at 13 000 steps (configurations/breakout.py). The
  Arcade Learning Environment's documented bug (openai/gym #833): after 65 535 frames the game no longer accepts FIRE
  and the ball is no longer served; with a frameskip of 5, near step 13 100, before the environment's limit of 108 000
  frames.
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

### 2026-12-21 to 2026-12-22, ultralisk: the former protocol, set aside (legacy/)

Space Invaders was first run with the Nature DQN network (convolutions (32, 8, 4), (64, 4, 2), (64, 3, 1), then 512
units, ReLU) for the initial and the surrogate policies. Its runs, figures and the experiments.md of then (every
incident and measurement) are in legacy/ (beside experiments/, not versioned; the commits up to d80c5f7 hold that
experiments.md). What was learnt:

- Initial policy (40 M steps, 2 h 50): 643 ± 226 on 96 whole games (stochastic). Ray killed one training out of
  memory when an evaluation ran beside it: never run anything heavy beside a training.
- Surrogate policies: the step cache brought their training from about 4 h to about 35 min each; a run started from a
  Claude Code session died with it: every stage is now started detached (setsid nohup).
- Behavior reconstruction 1.012 ± 0.016 (target 0.97 ± 0.07).
- Latent space: best representation 2, CU 0.84, AS 0.48, ACU 0.32 (target: representation 4, 0.63, 0.73, 0.35); CU
  above and AS below the manuscript's at every depth, the same trends with depth. The thesis's surrogate network for
  Space Invaders (4 convolutions, dense 128) gave the same gap (best ACU 0.31, behavior reconstruction 0.945): judged
  consistent with the thesis by the user.
- The user then chose one network, the largest of the thesis's, for every policy and every game (2026-12-22): every
  game is trained again with it, Space Invaders included. A Breakout training with the former network was stopped
  after about an hour (in legacy/).
