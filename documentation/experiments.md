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

### 2026-12-21, ultralisk, Space Invaders: initial policy, base/version_0

Trained as version_1 of the former layout, renamed version_0 when the first training was deleted and the experiments
were laid out by policy (base/version_0/ holding training/, videos/, datasets/...).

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

### 2026-12-21, ultralisk, Space Invaders: datasets and surrogate policies, base/version_0

Datasets of the initial policy (checkpoint 48): observations, 1331 episodes, 1 000 443 steps (19 MB on disk: zstd
compresses the mostly black, repeated frames); renderings, 7 episodes, 5280 steps.

Surrogate policies, three attempts:
1. Killed by the system, out of memory: 8 data loader workers with a shuffle buffer of 32 768 steps in float32 each
   (31 GB). Corrected: buffer of 16 384 steps, observations kept in float16 up to the graphics processor, 6 workers.
2. Stopped at epoch 15 by a SIGTERM, not by an error: started in the background by a Claude Code session, it was
   stopped when the session closed. Training runs are now started detached (setsid nohup).
3. Restarted at 19:45, detached. Data loading measured: 20 000 steps per second (48 s per epoch), 6 cores at 100 %,
   the graphics processor at 1 to 2 %: the decoding of the Parquet files was the bottleneck (4 600 steps per second
   per core). The validation loss still fell at epoch 80 (0.57 at 9, 0.29 at 49, 0.23 at 79): the cap of 300 epochs
   rather than the early stopping would end it, about 4 h per surrogate policy.

Data loading replaced (Maxalaar_Explainability, step cache, same day), on this dataset with the protocol's network:

| Loading | Steps per second | Epoch | Memory | Graphics processor memory |
|---|---|---|---|---|
| before: Parquet, 6 workers, buffer 16 384 | 19 700 | 51 s | 17.6 GB | 0.5 GB |
| in the graphics processor (this dataset) | 121 600 | 8.2 s | 6.4 GB (while reading) | 4.7 GB |
| in the memory (larger datasets) | 100 800 | 9.9 s | 10.6 GB | 0.5 GB |
| blocks of 1 GB from the disk (very large datasets) | 118 300 | 8.5 s | 7.6 GB | 1.6 GB |

The step cache: 3.9 GB, built in 55 s; 134 grey levels (uint8 palette), every episode's stacks consistent (each frame
stored once). Values read equal to the Parquet files', bit for bit. The blocks were read from the system's file cache
(the cache had just been built): from the disk, they need about 480 MB per second of sequential reading.

Surrogate policies trained again, all three with the step cache (2026-12-22, 00:37 to 02:17, 1 h 40 in all; about
8 s per epoch, the graphics processor at 98 %). Each stopped early (10 epochs without improvement):

| Surrogate policy | Epochs | Best validation loss (epoch) |
|---|---|---|
| 0 (seed 0) | 275 | 0.1550 (264) |
| 1 (seed 1) | 250 | 0.1585 (239) |
| 2 (seed 2) | 234 | 0.1586 (223) |

The surrogate policy 0 of the interrupted run with the former loading had reached 0.1549 (epoch 247, early stopping at
257): the same loss, in 37 minutes instead of about 3 h 30.

Behavior reconstruction (2026-12-22, 100 whole games each, scored by the game, sampled actions, the same environment
seeds; about 10 minutes): **1.012 ± 0.016**, target 0.97 ± 0.07: consistent with the manuscript.

| Policy | Return over 100 games | Ratio to the initial policy |
|---|---|---|
| initial (checkpoint 48) | 629.7 ± 216.4 | |
| surrogate 0 | 651.5 ± 219.3 | 1.035 |
| surrogate 1 | 627.5 ± 216.1 | 0.996 |
| surrogate 2 | 632.6 ± 216.0 | 1.005 |

Over 100 games the mean return is known within about ± 22 (216 / 10), ± 0.034 of the ratio: the three surrogate
policies play as the initial policy.

### 2026-12-22, ultralisk, Space Invaders: latent space analysis, base/version_0 (of surrogate_policies/base/version_0)

Before it, the analysis was measured and optimized (Maxalaar_Explainability): k-means 5.3 times faster (the runs
together, the points' norms once), the observations sampled from the step cache (1 s instead of 187 s), one network's
representation in memory at a time. The whole analysis: 3 min 54 s (estimated about 20 min before); peak 2.7 GB of
memory for the process, 4.0 GB on the graphics processor.

20 000 observations, K from 2 to 20, 3 surrogate policies, 3 untrained networks:

| Representation | Dimension | CU | AS | ACU | Silhouette |
|---|---|---|---|---|---|
| 1 (first convolution) | 7200 | 0.87 ± 0.08 | 0.24 ± 0.08 | 0.12 ± 0.09 | 0.19 ± 0.01 |
| 2 **(best)** | 2304 | 0.84 ± 0.07 | 0.48 ± 0.12 | 0.32 ± 0.16 | 0.22 ± 0.02 |
| 3 | 1024 | 0.76 ± 0.11 | 0.52 ± 0.09 | 0.28 ± 0.15 | 0.20 ± 0.01 |
| 4 (dense layer) | 512 | 0.71 ± 0.10 | 0.55 ± 0.08 | 0.26 ± 0.11 | 0.22 ± 0.01 |

Target: representation 4, CU 0.63 ± 0.11, AS 0.73 ± 0.06, ACU 0.35 ± 0.09. The best ACU is close (0.32), but CU is
higher and AS lower than in the manuscript: to be understood. The triviality comes from the observations and the
untrained networks (mean ARI over K: 0.73, 0.50, 0.43, 0.39 with the observations' clustering for the representations
1 to 4; 0.73, 0.50, 0.47, 0.45 with the untrained networks'; 0.08 to 0.12 with the actions'): the representations still
cluster the observations much as the pixels do. The network is not the thesis's (the protocol's Nature DQN network for
every game), so its representation 4 is not the thesis's.

Against the manuscript's figures (documentation/figures/space_invaders_against_the_manuscript.py):
[by layer depth](figures/space_invaders_by_layer_depth.png), [best layer against K](figures/space_invaders_by_number_of_clusters.png).
CU, AS and ACU follow the manuscript's on the first three convolutions; the gap is at the last layers: the
manuscript's fourth convolution reached AS 0.72, this network has no fourth convolution and its dense layer only 0.55.

### 2026-12-22: the surrogate policies in families and versions

As the analyses: surrogate_policies/<training_name>/version_K/ (surrogate_policy_<i>/, evaluation/,
latent_space_analysis/<analysis_name>/version_M/), a new K at each training. The runs above were moved to
surrogate_policies/base/version_0/ (with their analysis). The untrained networks of an analysis now take the
architecture of the checkpoints analysed, not the configuration's.

### 2026-12-22, ultralisk, Space Invaders: surrogate policies of the manuscript's architecture, surrogate_policies/manuscript_architecture/version_0

Does the architecture explain the gap at the last layers? configurations/space_invaders_manuscript_architecture.py:
the thesis's surrogate network (convolutions (16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2), dense 128, LeakyReLU;
representations of 15376, 6272, 2304, 512 and 128 dimensions), everything else as base/version_0 (same initial
policy and datasets, learning rate 1e-4, batches of 2048, at most 300 epochs, patience 10). Estimated: about 2 h 40 of
training (82 000 steps/s measured, 12 s an epoch), 10 min of evaluation, 6 min of analysis. Launched at 09:30, the
three stages in a row (train, evaluate, analyse; logs in the version's folder parent).

Done at 12:35 (training 2 h 56, evaluation 3 min, analysis 8 min: surrogate policy 0 reached the 300 epochs, 1 and 2 stopped early; best validation
losses 0.155, 0.157, 0.165 against 0.155, 0.159, 0.159 for base). Behavior reconstruction 0.945 ± 0.040 (target
0.97 ± 0.07; base 1.012 ± 0.016).

| Layer | Dimension | CU | AS | ACU | Manuscript CU / AS / ACU |
|---|---|---|---|---|---|
| conv 1 | 15376 | 0.90 ± 0.07 | 0.16 ± 0.07 | 0.06 ± 0.07 | 0.75 / 0.28 / 0.03 |
| conv 2 | 6272 | 0.84 ± 0.10 | 0.27 ± 0.09 | 0.10 ± 0.09 | 0.81 / 0.45 / 0.25 |
| conv 3 | 2304 | 0.88 ± 0.07 | 0.33 ± 0.10 | 0.21 ± 0.11 | 0.74 / 0.54 / 0.28 |
| conv 4 | 512 | 0.77 ± 0.08 | 0.52 ± 0.09 | 0.29 ± 0.13 | 0.63 / 0.72 / 0.35 (its best) |
| dense 128 **(best)** | 128 | 0.68 ± 0.05 | 0.63 ± 0.06 | 0.31 ± 0.09 | 0.49 / 0.74 / 0.24 |

The architecture does not explain the gap: with the manuscript's network, at every layer CU is higher (+0.03 to
+0.19) and AS lower (-0.10 to -0.20) than the manuscript's, as with the protocol's network; the best ACU is about the
same (0.31 against 0.32 for base). The representations stay closer to the clustering of the observations than in the
thesis: the cause is upstream of the surrogate network (the initial policy and its data, from the protocol's PPO) or in
the analysis.

Judged consistent with the thesis by the user (2026-12-22): the same orders of magnitude, the same trends with depth;
the remaining gap is not investigated further. base stays the protocol's surrogate network.
