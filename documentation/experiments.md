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
  fixed budget of 75 M steps in every game (the thesis's Space Invaders: 75.4 M), the best checkpoint by the
  evaluation's return as the initial policy (as the thesis; 40 M and the last checkpoint until 2026-12-23), clip 0.1, entropy 0.01, value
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
at least 10^6 steps per dataset (3 M since 2026-12-23), batch 2048, learning rate 1e-4 (at most 500 epochs, early
stopping after 50 without improvement of the validation loss), mean squared error on the logits, 20 000
observations, k-means with the Euclidean distance, K from 2 to 20, 3 untrained networks.

## Later (the user's ideas, 2026-12-24)

- The metrics over the training of the surrogate policies: does the adjusted clustering universality rise as they
  train? A checkpoint every 10 epochs (the protocol, from Mario Bros; Maxalaar_Explainability's
  scripts/analyse_cluster_metrics_over_training.py analyses each).
- The deep latent space: every representation concatenated and analysed as one, in case concepts form across layers
  rather than in one. The representations' dimensions differ (conv 1: 15 376, dense 128: 128): each must be weighted
  (same total variance, or reduced to the same dimension) or the largest dominates the Euclidean k-means. After the
  analyses of Space Invaders and Breakout.

## Runs

Layout of the results since 2026-12-29 (the user's choice; the results of before moved into it, none computed again):
datasets/steps/ and datasets/steps_with_renderings/ (before: observations/, renderings/); a latent space analysis is a
clustering, latent_space_analysis/<name>/version_M/, its clusters saved once and read by every analysis
(best_checkpoint/clusters/, baselines/; before, each analysis fitted its own), with in best_checkpoint/ the cluster_metrics/
(before: the latent space analysis itself), the cluster_transitions/ and the cluster_links/; the periodic checkpoints
beside it, epoch_<E>/, and together in over_training/ (before: latent_space_analysis/base_over_training/).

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

### 2026-12-22, ultralisk, Space Invaders: initial policy, base/version_0

The protocol above, the network of 4 convolutions and dense 512, 256, 128. A first start, at 13:37, was stopped at
3.0 M steps (13 min) by the system's out-of-memory guard (earlyoom: SIGTERM to the trainer when the available memory
fell from 11.5 GB to 1.2 GB in a minute): Beyond All Reason games (spring-headless) had started on the machine. Deleted
and started again at 17:25, nothing beside it: 40 M steps in 2 h 53 (about 3850 steps per second; the training holds
about 12 GB of memory), no incident.

Training return (one life per episode, rewards x 0.05), against the former network at the same steps: 8.0 M: 4.7
(7.2); 16 M: 11.8 (11.2); 24 M: 11.3 (9.7); 36 M: 24.8; 40 M: 18.9 (10.3).

On 96 whole games, scored by the game, the last checkpoint (48), the initial policy:

| Actions | Return | Length (steps) |
|---|---|---|
| sampled | 751.9 ± 276.6 (175 to 1355) | 802 |
| most likely | 1052.1 ± 395.7 (300 to 2060) | 1009 |

Better than the former network's (643 ± 226 and 745 ± 221).

Its 30 videos (whole games) in videos/. Datasets (20:25 to 20:35): observations, 1130 episodes, 1 000 442 steps,
return 842 ± 333 (sampled actions), none truncated (155 MB on disk); renderings, 7 episodes, 5572 steps.

### 2026-12-22, ultralisk, Space Invaders: surrogate policies and behavior reconstruction, base/version_0 (of base/version_0)

Surrogate policies (20:36 to 21:52, 1 h 16; about 12.6 s per epoch, the graphics processor at 98 %), each stopped
early (10 epochs without improvement):

| Surrogate policy | Epochs | Best validation loss (epoch) | Training loss at the end | Behavior reconstruction |
|---|---|---|---|---|
| 0 | 113 | 0.4105 (102) | 0.194 | 0.854 |
| 1 | 90 | 0.3806 (79) | | 0.845 |
| 2 | 151 | 0.3538 (140) | 0.155 | 0.901 |

The former network's: 234 to 275 epochs, best validation losses 0.155 to 0.159 (training 0.10).

Behavior reconstruction (21:52 to 21:56, 100 whole games each, sampled actions): **0.867 ± 0.025**, target 0.97 ± 0.07
(the former network: 1.012 ± 0.016). Initial policy 870 ± 327; surrogate policies 743 ± 309, 735 ± 268, 784 ± 300.
Over 100 games a ratio is known within about ± 0.04: the three surrogate policies play below the initial policy.

Diagnosis: the surrogate policies fit the initial policy less well (validation loss 2.5 times the former's), not
because of the logits' scale (similar: entropy of the initial policy's distribution 1.28, former 1.21; variance of
the centred logits 2.6, former 3.3). Their validation loss still fell slowly when the early stopping ended them
(noisy, a patience of 10 epochs), and the gap between training and validation is larger (0.19 against 0.41; the
former: 0.10 against 0.155); the dataset is more varied (155 MB compressed, the former 19 MB, for the same million
steps: longer and more varied games). The lower the validation loss, the better the reconstruction (0.354: 0.901;
0.411: 0.854). The latent space analysis is not run until this is settled.

### 2026-12-22/23, ultralisk, Space Invaders: surrogate policies with a patience of 30 epochs, base/version_1 (of base/version_0)

The user's choice after base/version_0's diagnosis: the early stopping's patience from 10 to 30 epochs (in the
protocol, for every game), nothing else changed. Trained from 23:05 to 01:50 (2 h 45). Started twice at first by
mistake (two processes writing in version_1 and version_2): both stopped within seconds, their folders deleted, started
again once.

| Surrogate policy | Epochs | Best validation loss (epoch) | Training loss at the end | Behavior reconstruction |
|---|---|---|---|---|
| 0 | 220 | 0.3777 (189) | 0.126 | 0.957 |
| 1 | 285 | 0.3460 (254) | 0.102 | 0.965 |
| 2 | 271 | 0.3487 (240) | 0.111 | 0.979 |

Behavior reconstruction (01:50 to 01:53): **0.967 ± 0.009**, target 0.97 ± 0.07: consistent with the manuscript.
Initial policy 841 over the 100 games; surrogate policies 805, 811, 823. The validation loss fell only a little
(0.35 to 0.38 against 0.35 to 0.41), the training loss much more (0.10 to 0.13 against 0.16 to 0.19), yet the
reconstruction rose from 0.87 to 0.97: the mean squared error on held-out logits measures the behavior only roughly.

### 2026-12-23, ultralisk, Space Invaders: latent space analysis, base/version_0 (of surrogate_policies/base/version_1)

01:53 to 02:03 (about 9 min). 20 000 observations, K from 2 to 20, 3 surrogate policies, 3 untrained networks:

| Representation | Dimension | CU | AS | ACU | Silhouette | Manuscript CU / AS / ACU |
|---|---|---|---|---|---|---|
| 1 (conv 1) | 15376 | 0.92 ± 0.06 | 0.11 ± 0.07 | 0.03 ± 0.06 | 0.23 ± 0.02 | 0.75 / 0.28 / 0.03 |
| 2 (conv 2) | 6272 | 0.82 ± 0.10 | 0.26 ± 0.11 | 0.09 ± 0.06 | 0.23 ± 0.02 | 0.81 / 0.45 / 0.25 |
| 3 (conv 3) | 2304 | 0.81 ± 0.09 | 0.36 ± 0.14 | 0.17 ± 0.09 | 0.20 ± 0.02 | 0.74 / 0.54 / 0.28 |
| 4 (conv 4) **(best)** | 512 | 0.76 ± 0.08 | 0.44 ± 0.10 | 0.20 ± 0.06 | 0.15 ± 0.01 | 0.63 / 0.72 / 0.35 (its best) |
| 5 (dense 512) | 512 | 0.63 ± 0.12 | 0.54 ± 0.10 | 0.17 ± 0.10 | 0.14 ± 0.01 | dense 128: 0.49 / 0.74 / 0.24 |
| 6 (dense 256) | 256 | 0.60 ± 0.12 | 0.59 ± 0.09 | 0.19 ± 0.06 | 0.14 ± 0.01 | |
| 7 (dense 128) | 128 | 0.41 ± 0.12 | 0.73 ± 0.05 | 0.14 ± 0.09 | 0.12 ± 0.02 | |

Target: representation 4 (conv 4), CU 0.63 ± 0.11, AS 0.73 ± 0.06, ACU 0.35 ± 0.09. The same best layer, the same
trends with depth (CU falls, AS rises, ACU highest at the last convolution); but CU is higher (+0.02 to +0.17) and AS
lower (-0.17 to -0.28) at every convolution, and the best ACU is 0.20 instead of 0.35. The gap in AS is larger than
with the former network (best ACU 0.32 there): the representations stay closer to the clustering of the observations
than in the thesis. Figures: documentation/figures/space_invaders/by_layer_depth.png and
space_invaders/by_number_of_clusters.png (AS at the best layer: 0.16 to 0.55 over K, the manuscript's 0.67 to 0.94).

### 2026-12-23: the latent space analysis against the thesis's code (Clustering_Agent_Latent_Space)

Read side by side (executables/latent_space_analysis.py, utilities/latent_space_analysis/latent_space_analysis_result.py,
utilities/clustering/k_means.py, lightning_repertory/): the same CU, AS (maximum per surrogate policy, then mean) and
ACU, the same ARI, the same untrained networks (the surrogate's architecture, PyTorch's initialization, 3 seeds; the
thesis's deepcopy and hooks give the right activations), an equivalent k-means (cuML, k-means++, 10 restarts, 300
iterations, tolerance 1e-4), the action baseline on the action distribution inputs, sampled actions in the dataset
(explore True). Two differences:
- the analysed observations: the thesis's ParquetIterableDataset shuffled its files (one per episode, one life each
  in Space Invaders) and took the first 20 000 rows: whole episodes, a few dozen; here 20 000 steps drawn uniformly
  from every episode;
- the observation baseline: fitted on the first 10 000 observations then assigned to the 20 000; here fitted on the
  20 000.

Both tried on this run's data and surrogate policies (surrogate_policies/base/version_1; the thesis's sampling took 20
of its whole games), means over K from 2 to 20:

| Variant | Representation 2: CU / AS / ACU | 4 | 6 |
|---|---|---|---|
| this repository | 0.82 / 0.26 / 0.09 | 0.75 / 0.44 / 0.20 | 0.60 / 0.59 / 0.19 |
| observation baseline fitted on 10 000 | 0.82 / 0.25 / 0.08 | 0.75 / 0.44 / 0.20 | 0.60 / 0.58 / 0.19 |
| whole episodes | 0.82 / 0.29 / 0.11 | 0.73 / 0.48 / 0.21 | 0.61 / 0.59 / 0.20 |
| both, as the thesis | 0.82 / 0.29 / 0.11 | 0.73 / 0.50 / 0.23 | 0.61 / 0.59 / 0.20 |

At most +0.06 of AS, against a gap of 0.28 at conv 4 (manuscript: 0.63 / 0.72 / 0.35): the analysis does not explain
the gap. The ARI with the baselines at conv 4: observations 0.51, untrained networks 0.49, actions 0.02. The thesis's
analysed dataset was also another one: regenerated for the manuscript (configurations/experimentation/manuscrit/), about
60 000 steps of one-life episodes, from its initial policy, with surrogate policies trained before on another dataset
(and validated on their training data). The thesis's datasets and checkpoints are not on ultralisk.

### 2026-12-23: this repository's analysis on the thesis's Space Invaders models and data

Downloaded from the thesis's machine (PO-8PYNHX3, Clustering_Agent_Latent_Space/experiments/, 292 MB, into legacy/thesis/
space_invaders/, not versioned): its three surrogate policies (atari/space_invaders/surrogate_policy/base, 4
convolutions and dense 128, 200 epochs on another dataset of 1.16 M steps), the dataset its final analysis used
(manuscrit/space_invaders/.../trajectory: 60 one-life episodes, 57 425 steps) and that analysis's results
(final/space_invaders/latent_space_analysis, without its k-means models). The surrogate policies loaded into this
repository's SurrogatePolicy (the same layers, model.* renamed network.*); mean squared error to the dataset's logits
0.59 to 0.63.

| Representation | Thesis's results: CU / AS / ACU (ARI obs., untrained) | This code, the thesis's sampling | This code, uniform sampling | The thesis's surrogate policies on this run's data |
|---|---|---|---|---|
| 1 (conv 1) | 0.75 / 0.28 / 0.03 (0.66, 0.69) | 0.75 / 0.28 / 0.03 (0.69, 0.67) | 0.86 / 0.24 / 0.10 | 0.93 / 0.12 / 0.05 (0.85, 0.83) |
| 2 (conv 2) | 0.81 / 0.45 / 0.25 (0.49, 0.53) | 0.87 / 0.44 / 0.31 (0.48, 0.55) | 0.84 / 0.42 / 0.27 | 0.88 / 0.26 / 0.14 (0.71, 0.71) |
| 3 (conv 3) | 0.74 / 0.54 / 0.28 (0.40, 0.45) | 0.79 / 0.48 / 0.27 (0.42, 0.50) | 0.81 / 0.46 / 0.27 | 0.79 / 0.39 / 0.18 (0.57, 0.58) |
| 4 (conv 4) | 0.63 / 0.73 / 0.35 (0.27, 0.26) | 0.66 / 0.68 / 0.34 (0.29, 0.32) | 0.70 / 0.66 / 0.36 | 0.74 / 0.53 / 0.27 (0.43, 0.40) |
| 5 (dense 128) | 0.49 / 0.75 / 0.24 (0.25, 0.22) | 0.49 / 0.73 / 0.22 (0.25, 0.26) | 0.50 / 0.71 / 0.21 | 0.56 / 0.54 / 0.10 (0.44, 0.40) |

This repository's analysis gives the thesis's results on the thesis's models and data (within the k-means' and the
untrained networks' randomness): the analysis is right, the gap is in what is analysed. On this run's data, the
thesis's surrogate policies fall from AS 0.68 to 0.53 at conv 4 (this run's own surrogate policies: 0.44): the data
make most of the gap, the surrogate policies the rest.

The data differ by the initial policy: the thesis's scores about 957 points per life in its dataset (sampled actions;
lives of 957 steps on average), about 2900 per game of 3 lives; this run's 842 per whole game (885 steps). The
thesis's was trained for 75.4 M steps (4604 iterations of 16 384, 23 h; learning rate 1.5e-4, minibatches of 2048)
and its dataset made from its best checkpoint by evaluation return (checkpoint_score_attribute
evaluation/env_runners/episode_return_mean); this protocol: 40 M steps, the last checkpoint. A better policy goes
further in the game, and its states cluster less as the pixels do.

Correction (2026-12-23): the thesis's dataset episodes are whole games, not lives (its initial policy was trained on
whole games: no use_life_equal_episode in its env_config; its lives last about 386 steps): 957 points per game, not
per life. Its initial policy: 75.4 M steps (4604 iterations of 16 384, 23.3 h), its training return 17.8 and
evaluation return 19.8 at the end (scaled, per game), best evaluation 21.1 at iteration 4500 (checkpoint_000089, the
one its dataset was made from); the network as this protocol's but GroupNorm after each convolution
(use_layer_normalization_cnn), learning rate 1.5e-4.

### 2026-12-23: the thesis's initial policy played by this repository's pipeline

Its checkpoint_000089 module (4.2 MB, legacy/thesis/space_invaders/initial_policy/) loaded into this repository's
CnnPPO (the same keys): its logits equal its dataset's within 0.012 (float16). Played by this repository's rollouts in
this repository's environment (whole games, sampled actions, 16 environments): 56 games, 60 000 steps, **1088 ± 426**
points, 1090 steps (this run's initial policy: 752 ± 277, 802 steps). Those steps analysed (20 000 drawn uniformly)
with the thesis's surrogate policies:

| Representation | CU / AS / ACU (ARI obs., untrained) | Same surrogate policies on the thesis's data | on this run's data |
|---|---|---|---|
| 1 (conv 1) | 0.81 / 0.25 / 0.06 (0.73, 0.72) | 0.86 / 0.24 / 0.10 | 0.93 / 0.12 / 0.05 |
| 2 (conv 2) | 0.88 / 0.39 / 0.27 (0.59, 0.59) | 0.84 / 0.42 / 0.27 | 0.88 / 0.26 / 0.14 |
| 3 (conv 3) | 0.83 / 0.45 / 0.29 (0.51, 0.52) | 0.81 / 0.46 / 0.27 | 0.79 / 0.39 / 0.18 |
| 4 (conv 4) | 0.67 / 0.64 / 0.31 (0.34, 0.34) | 0.70 / 0.66 / 0.36 | 0.74 / 0.53 / 0.27 |
| 5 (dense 128) | 0.51 / 0.69 / 0.20 (0.28, 0.29) | 0.50 / 0.71 / 0.21 | 0.56 / 0.54 / 0.10 |

This repository's environment, rollouts and analysis give the thesis's results with the thesis's initial policy: the
gap comes from the initial policy, which plays about 1.45 times better than this run's (sampled actions).

### 2026-12-23: the protocol's initial policy, 75 M steps and the best checkpoint

The user's choice after the tests above: a budget of 75 M steps (the thesis's Space Invaders) and the best checkpoint
by the evaluation's return as the initial policy (as the thesis; the last checkpoint was a mistake), the 10 best kept;
regular checkpoints analysed one by one (the metrics over training) left for later. Space Invaders: base/version_0
(40 M steps) continued to 75 M in base/version_1 (configurations/space_invaders.py: from the weights of its checkpoint
48, the optimizer's state not restored, 35 M more steps); version_0 and its results kept.

### 2026-12-23, ultralisk, Space Invaders: initial policy, base/version_1 (base/version_0 continued to 75 M steps)

10:41 to 13:17 (155 min, 35.0 M steps, 4259 iterations, about 3760 steps/s), no failure. Training return (scaled, per
life) 43.6 near the end against about 18 at the end of version_0. The evaluation (10 episodes every 100 iterations)
went from 4 to 33 from one evaluation to the next: best 32.7 at iteration 3300.

Incident: Tune kept the 10 last checkpoints (iterations 3400 to 4259), not the 10 best; iteration 3300's was deleted.
Tune looks checkpoint_score_attribute up at the top level of the result, unflattened, and silently orders by time
when it is missing; the score is nested there (evaluation → env_runners → episode_return_mean). Fixed in
Maxalaar_Reinforcement_Learning (report_checkpoint_score: the score copied to the top level of each result; a test
trains CartPole and checks the kept checkpoints). The protocol's evaluation raised to 50 episodes on 2 runners (the
user's choice: 10 were too few to pick the best checkpoint).

The three best kept checkpoints by the evaluation, on 96 whole games (16 environments, seed 1):

| Checkpoint (iteration) | Evaluation (10 episodes) | Sampled actions | Most likely actions |
|---|---|---|---|
| 36 (3700) | 25.6 | 1242 ± 590 | 1399 ± 607 |
| 38 (3900) | 19.7 | 1205 ± 595 | 1416 ± 643 |
| 40 (4100) | 17.9 | 1311 ± 643 | 1548 ± 620 |

Within the noise of one another (standard error about 60): the protocol's rule kept, checkpoint 36 (the best by the
evaluation) is the initial policy. It plays 1.65 times better than version_0's (752 ± 277) and above the thesis's in
this pipeline (1088 ± 426).

Its 30 videos (whole games, most likely actions) in videos/ (13:34 to 13:35). Datasets (13:35 to 13:46): observations,
835 episodes, 1 000 296 steps, return 1188 ± 579 (sampled actions), none truncated (154 MB on disk); renderings,
5 episodes, 6940 steps.

### 2026-12-23, ultralisk, Space Invaders: surrogate policies, base/version_0 (of base/version_1), 1 M steps

13:47 to 16:18 (2 h 31). Epochs 300 (the maximum), 151 and 257; best validation losses 0.988, 1.106 and 1.034
(version_0's initial policy: 0.378, 0.346, 0.349). Behavior reconstruction (100 whole games): **0.763 ± 0.043**
(0.762, 0.815, 0.710; initial policy 1207 ± 525, surrogate policies 920, 985, 858), far from the target 0.97: stopped
before the analysis. The policy is harder to imitate: the validation loss relative to the logits' variance (the loss
of predicting their mean) 0.27 against version_0's 0.13 (the logits' scale explains little: variance 3.5 against 2.7),
the training loss about 0.25 against 1.0 in validation (overfitting); its games are longer (1198 steps against 885),
1 M steps hold 835 of them against 1130. The user's choice: datasets of 3 M steps, at most 500 epochs, early stopping
after 50 (the protocol, every game); the 1 M steps dataset replaced.

Datasets of 3 M steps (17:00 to 17:18): observations, 2536 episodes, 3 000 940 steps, return 1159 ± 572 (sampled
actions), none truncated (459 MB on disk). Surrogate policies: the first launch (17:18) stopped out of the graphics
processor's memory at its first batch: the steps (12.4 GB) read in blocks of 80 % of its free memory (5 GB) left too
little room for the network on 8 GB; relaunched (17:25) with blocks of 50 % (3.1 GB,
data_device_memory_fraction = 0.5 in the protocol), about 40 s an epoch.
The relaunch stopped at its 22nd epoch, out of the graphics processor's memory again: the freed block stayed in
PyTorch's cache in pieces where the next, larger block (2.86 GB) did not fit (3.09 GB reserved but unallocated).
Fixed in Maxalaar_Explainability (step_batches: the cache emptied between two blocks); relaunched at 17:40.

### 2026-12-23/24, ultralisk, Space Invaders: surrogate policies, base/version_1 (of base/version_1), 3 M steps

17:40 to 01:34 (7 h 54, about 40 s an epoch). Epochs 182, 280 and 255 (early stopping after 50); best validation
losses 0.659, 0.643 and 0.645 (1 M steps: 0.988, 1.106, 1.034), training losses about 0.23; relative to the
logits' variance about 0.18 (1 M steps: 0.27; version_0's policy: 0.13).
Behavior reconstruction (100 whole games, 01:34 to 01:39): **0.899 ± 0.079** (1.005, 0.816, 0.877; initial policy
1226, surrogate policies 1232, 1000, 1075), against 0.763 from 1 M steps. Below the target 0.97, but by about the
noise of the measure (a ratio of two means over 100 games returning about 1200 ± 500: about ± 0.06 for each
surrogate policy); the best validation loss does not order them (surrogate policy 0, the highest, reconstructs best).
The analysis run to see the latent space.

### 2026-12-24, ultralisk, Space Invaders: latent space analysis, base/version_0 (of surrogate_policies/base/version_1, of base/version_1)

01:39 to 01:49. 20 000 observations, K from 2 to 20, 3 surrogate policies, 3 untrained networks:

| Representation | Dimension | CU | AS | ACU | Silhouette | Manuscript CU / AS / ACU |
|---|---|---|---|---|---|---|
| 1 (conv 1) | 15376 | 0.85 ± 0.10 | 0.16 ± 0.07 | 0.01 ± 0.09 | 0.19 ± 0.02 | 0.75 / 0.28 / 0.03 |
| 2 (conv 2) | 6272 | 0.88 ± 0.08 | 0.23 ± 0.08 | 0.11 ± 0.08 | 0.18 ± 0.02 | 0.81 / 0.45 / 0.25 |
| 3 (conv 3) | 2304 | 0.77 ± 0.10 | 0.40 ± 0.09 | 0.17 ± 0.05 | 0.15 ± 0.01 | 0.74 / 0.54 / 0.28 |
| 4 (conv 4) | 512 | 0.68 ± 0.10 | 0.65 ± 0.04 | 0.33 ± 0.09 | 0.11 ± 0.01 | 0.63 / 0.72 / 0.35 (its best) |
| 5 (dense 512) **(best)** | 512 | 0.64 ± 0.10 | 0.73 ± 0.05 | 0.37 ± 0.10 | 0.09 ± 0.01 | dense 128: 0.49 / 0.74 / 0.24 |
| 6 (dense 256) | 256 | 0.55 ± 0.10 | 0.80 ± 0.03 | 0.35 ± 0.09 | 0.09 ± 0.01 | |
| 7 (dense 128) | 128 | 0.34 ± 0.13 | 0.80 ± 0.07 | 0.14 ± 0.18 | 0.11 ± 0.13 | |

The manuscript's results found again: at conv 4, CU 0.68 / AS 0.65 / ACU 0.33 against 0.63 / 0.73 / 0.35 (within
one standard deviation over K); the best ACU 0.37 at the first dense layer (the thesis's Space Invaders network had
one dense layer of 128 after conv 4: its 0.24). AS still a little lower in the first convolutions (-0.05 to -0.22).
Against version_0 (40 M steps, 752 points a game): AS at conv 4 0.65 instead of 0.44, best ACU 0.37 instead of 0.20:
the policy that plays better abstracts more (as the thesis's own policy in this pipeline, 1088 points: AS 0.64 at
conv 4). Figures regenerated (documentation/figures/space_invaders/).

### 2026-12-24, ultralisk, Breakout: initial policy, base/version_0

01:50 to 07:22 (5 h 30, 75.0 M steps, 9129 iterations, about 3790 steps/s), no failure. Evaluation (50 episodes, one
life each, rewards scaled by 0.05) from 0.02 to 1.78 at its best, iteration 9000 (checkpoint_000089: the initial
policy); the 10 best checkpoints kept (report_checkpoint_score works). Episode lengths far from any limit (training:
about 250 steps on average, at most 986; whole games below: at most 1761 of the 13 000 allowed). On 96 whole games
(sampled actions): **162 ± 116** points (19 to 391), 1209 steps. The most likely actions not scored: their games
reached the 13 000 steps (the ball no longer served) and the scoring script, which keeps every observation, was killed
by earlyoom at 26.5 GB (a script outside the pipeline; no training was running).
Videos (07:27 to 07:37, most likely actions): 18 of the 30 asked, no error in their log (probably games where the
ball is no longer served, which RLlib's 10 minutes' timeout ends; not checked).
Videos again (2026-12-29, sampled actions, videos.explore in atari_protocol.py): 7 of the 18 lasted 30 minutes
(21 601 steps, the environment's limit): a ball lost, the screen frozen, so the same most likely action for ever,
never FIRE. The 30 new ones last 606 to 1881 steps, none frozen; the 18 former deleted. The datasets, sampled, are not
affected: 0.07 % of their steps on a frozen screen, 53 steps in a row at most.
Datasets (07:37 to 08:06):
observations, 2534 episodes, 3 001 073 steps, return 146 ± 110 (sampled actions), 1 truncated at 13 000 steps
(239 MB on disk); renderings, 5 episodes, 5639 steps.
Surrogate policies (08:08 to 11:04): surrogate policy 0 done (269 epochs, best validation loss 0.527 at epoch 234),
then out of the graphics processor's memory when surrogate policy 1 read its first block: Lightning validates (and
stops early) before the iteration of a block goes past its last batch, so the block of surrogate policy 0 stayed in
PyTorch's cache, unreleased (3.4 GB reserved but unallocated; an Electron application also held 0.2 GB). Fixed in
Maxalaar_Explainability (the cache emptied before each block, and the training's objects freed between two surrogate
policies); surrogate policies 1 and 2 trained again in the same version (11:25; --indexes 1 2, with the periodic
checkpoints the protocol now asks for; surrogate policy 0 has none).
Surrogate policies 1 and 2 (11:25 to 18:33, no failure): surrogate policy 1, about 305 epochs, best validation loss
0.516 at epoch 255; surrogate policy 2, about 277 epochs, 0.503 at epoch 227. Periodic checkpoints (every 10 epochs):
about 7 MB each, 207 MB for surrogate policy 1.
Behavior reconstruction (18:35 to 18:41, 100 whole games): **1.095 ± 0.061** (1.141, 1.009, 1.136; the thesis's
0.83): the surrogate policies 161, 142 and 160 points a game against 141 for the initial policy. Above 1 within the
noise: the returns' standard deviation (about 110 points) gives a standard error of about 8 % on each mean.

### 2026-12-24, ultralisk, Breakout: latent space analysis, base/version_0 (of surrogate_policies/base/version_0)

18:42 to 19:10, no failure. Mean over K = 2 to 20 (manuscript, then this reproduction):

| Representation | CU | AS | ACU |
|---|---|---|---|
| conv 1 | 0.85 / 0.83 | 0.15 / 0.16 | 0.00 / -0.00 |
| conv 2 | 0.73 / 0.74 | 0.28 / **0.92** | 0.01 / **0.66** |
| conv 3 | 0.57 / 0.71 | 0.44 / 0.94 | 0.01 / 0.66 |
| conv 4 | 0.50 / 0.63 | 0.76 / 0.96 | 0.27 / 0.59 |
| dense 512 | 0.59 / 0.56 | 0.82 / 0.95 | **0.41** / 0.51 |
| dense 256 | 0.50 / 0.39 | 0.79 / 0.85 | 0.29 / 0.24 |
| dense 128 | 0.51 / 0.54 | 0.76 / 0.63 | 0.27 / 0.17 |

CU found again; the abstraction rises from conv 2 instead of conv 4: best ACU 0.66 at conv 2 (the manuscript's 0.41 at
dense 512), above it from conv 2 to dense 512, below it after. At conv 2 the clusters are nearly independent of the
observations' and the untrained networks' (adjusted Rand index about 0.07 each at K = 5; the manuscript's AS 0.28
means about 0.7). Not a bug of the pipeline, as far as checked: the same code found the manuscript's results for Space
Invaders, the three surrogate policies agree (CU 0.99 at K = 2), and the clusters mean something: at K = 2, conv 2
separates the start of a game (full walls of bricks, scores 3 to 86) from its end (walls dug through, scores 148 to
229). Cause of the gap with the manuscript not established (the initial policy, the 3 M steps of data, the network
trained longer?). Figures: documentation/figures/breakout/.

### 2026-12-24, ultralisk, Space Invaders and Breakout: the deep latent space (latent_space_analysis/base/version_1)

The analysis again (21:06 to 22:32, both games, no failure), with the deep latent space: the 7 representations side by
side (25 360 dimensions), each divided by the square root of its total variance over the 20 000 observations (for each
network, the untrained ones too), so that each weighs 1/7 of the distances. The 7 layers give again version_0's
values to the second decimal (the analysis is deterministic). Mean over K = 2 to 20 (CU / AS / ACU):

| Game | Best layer | Deep latent space |
|---|---|---|
| Space Invaders | dense 512: 0.64 / 0.73 / **0.37** | 0.79 / 0.51 / 0.30 |
| Breakout | conv 2: 0.74 / 0.92 / **0.66** | 0.74 / 0.84 / 0.58 |

The deep latent space is not better than the best layer: in between the layers, its clusters more universal (Space
Invaders: CU 0.79) but less abstract, drawn towards the observations and the untrained networks by the first layers
(Space Invaders, adjusted Rand index with the observations 0.45, against 0.26 for dense 512 and 0.71 for conv 2;
Breakout, 0.14 against 0.05 to 0.08 for its layers). The same weight for every layer gives the first ones, close to
the pixels, as much say as the abstract ones. Figures (documentation/figures/*/by_layer_depth): the deep latent space
as a dashed line.
The deep latent space of the dense layers only (the user's proposal: the convolutions keep too much of the input's
structure; 2026-12-25, 00:39 to 00:46, latent_space_analysis/dense_layers/version_0, a script outside the protocol:
representations [5, 6, 7], 896 dimensions, each layer of the same weight):

| Game | Best layer | Deep latent space, dense layers |
|---|---|---|
| Space Invaders | dense 512: 0.64 / 0.73 / **0.37** | 0.53 / 0.79 / 0.32 |
| Breakout | dense 512 (of the dense layers): 0.56 / 0.95 / **0.51** | 0.47 / 0.83 / 0.29 |

Not better either: the abstraction of the dense layers kept (Space Invaders AS 0.79), but the clusters less universal
than in dense 512 (CU 0.53), the weakest layer (dense 128: ACU 0.14 and 0.17) pulling the whole down. With or without
the convolutions, the concatenation gives something between its layers, never above the best: the concepts shared by
the surrogate policies are found in one layer, not spread over several.

### 2026-12-25, ultralisk, Mario Bros: initial policy, base/version_0

First run (00:48 to 01:58) stopped after 15.1 M steps (1833 iterations), training return rising (0 to about 1.4,
scaled): at 01:54 the Wi-Fi changed access point, and Ray, though asked to bind to 127.0.0.1 (ray_bind_to_localhost),
was on the network interface's address (Ray 2.54 turns 127.0.0.1 into it unless its clusters are disabled): its
controller (GCS) lost its raylet and the training ended. No earlyoom kill. Fixed in Maxalaar_Reinforcement_Learning
(644f6f3: the clusters disabled, Ray's processes on 127.0.0.1 only; a test). The run set aside
(legacy/mario_bros_interrupted_2026-12-25/), the training started again from scratch at 03:21 (only 127.0.0.1 in
Ray's logs).
Second run (03:21 to 08:45, 5 h 23, 75.0 M steps, 9128 iterations), no failure, Ray on 127.0.0.1 only. Evaluation
(50 episodes, one life each, rewards scaled by 0.001) at its best 3.49 at iteration 7900 (checkpoint_000078: the
initial policy); episodes at most 1627 steps. Videos (08:50 to 08:52): 30 of 30. Datasets (08:52 to 09:23):
observations, 2342 episodes, 3 000 478 steps, return **17 863 ± 4094** (whole games, sampled actions), none truncated
(611 MB on disk); renderings, 5 episodes, 6390 steps. Surrogate policies from 09:23 (periodic checkpoints for the
three). Their loss (mean squared error on the action distribution inputs) about 50 times Breakout's at the start (42,
then 24 in the first epoch): the initial policy's 18 logits spread much more (variance 35 a logit, against 8 for
Breakout and 4 for Space Invaders); compare the share of the variance explained, not the loss.
Surrogate policies, first run (09:23 to 10:46): out of the graphics processor's memory at the 120th epoch of surrogate
policy 0 (validation loss then 1.25, 96 % of the logits' variance explained), loading a data block: 3.5 GB reserved
but unallocated, pinned by small allocations carved out of the freed block (emptying the cache cannot give such
segments back; reproduced in a few lines). Fixed in Maxalaar_Explainability (12372a4: the allocator in expandable
segments, which passes the same sequence); the run set aside (legacy/mario_bros_surrogate_policies_out_of_memory_
2026-12-25/), the three surrogate policies trained again from 10:48.
Surrogate policies, second run (10:48 to 2026-12-26 04:55, 18 h, no failure): each to the 500 epochs' limit (the
validation loss still falling slowly; early stopping never reached): best validation loss 0.885, 0.879 and 0.866
(epochs 494, 477, 492; 97.4 to 97.5 % of the logits' variance explained); 50 periodic checkpoints each (1.1 GB in all).
Behavior reconstruction (09:32 to 09:37, 100 whole games): **0.977 ± 0.022** (0.951, 1.005, 0.975): the surrogate
policies 17 256, 18 232 and 17 688 points a game against 18 144 for the initial policy.

### 2026-12-26, ultralisk, Mario Bros: latent space analysis, base/version_0 (of surrogate_policies/base/version_0)

09:37 to 10:18, no failure, with the deep latent space. Mean over K = 2 to 20 (manuscript, then this reproduction):

| Representation | CU | AS | ACU |
|---|---|---|---|
| conv 1 | 0.62 / 0.70 | 0.44 / 0.32 | 0.06 / 0.01 |
| conv 2 | 0.68 / 0.74 | 0.54 / 0.44 | 0.22 / 0.18 |
| conv 3 | 0.62 / 0.72 | 0.62 / 0.54 | **0.24** / 0.25 |
| conv 4 | 0.55 / 0.71 | 0.66 / 0.53 | 0.21 / 0.24 |
| dense 512 | 0.48 / 0.58 | 0.71 / 0.66 | 0.19 / 0.23 |
| dense 256 | 0.40 / 0.49 | 0.83 / 0.76 | 0.23 / **0.26** |
| dense 128 | 0.37 / 0.55 | 0.68 / 0.52 | 0.05 / 0.07 |
| deep latent space | – / 0.72 | – / 0.57 | – / **0.29** |

The manuscript's ACU found again layer by layer (within 0.04): CU higher everywhere, AS a little lower. The deep
latent space is for once the best (0.29 against 0.26), by less than the spread over K (± 0.10). Figures:
documentation/figures/mario_bros/.

### 2026-12-26, ultralisk, Mario Bros: the metrics over the training of the surrogate policies

10:18 to 12:33 (scripts/analyse_cluster_metrics_over_training.py, from a script outside the protocol: the periodic
checkpoints of epochs 50, 100, ..., 500, without the deep latent space; latent_space_analysis/base/version_0/, epoch_<E>/ and over_training/).
ACU (mean over K) by epoch:

| Epoch | conv 1 | conv 2 | conv 3 | conv 4 | dense 512 | dense 256 | dense 128 |
|---|---|---|---|---|---|---|---|
| 50 | 0.02 | 0.17 | 0.23 | 0.20 | 0.18 | 0.15 | 0.02 |
| 100 | 0.03 | 0.18 | 0.23 | 0.20 | 0.18 | 0.17 | 0.04 |
| 150 | 0.06 | 0.18 | 0.25 | 0.23 | 0.18 | 0.19 | 0.05 |
| 200 | 0.07 | 0.19 | 0.26 | 0.24 | 0.18 | 0.21 | 0.05 |
| 250 | 0.07 | 0.17 | 0.26 | 0.23 | 0.21 | 0.22 | 0.07 |
| 300 | 0.06 | 0.21 | 0.25 | 0.24 | 0.20 | 0.22 | 0.07 |
| 350 | 0.04 | 0.20 | 0.25 | 0.24 | 0.21 | 0.23 | 0.06 |
| 400 | 0.08 | 0.19 | 0.25 | 0.23 | 0.22 | 0.24 | 0.07 |
| 450 | 0.01 | 0.16 | 0.26 | 0.23 | 0.23 | 0.25 | 0.07 |
| 500 | 0.02 | 0.18 | 0.26 | 0.23 | 0.21 | 0.25 | 0.06 |

The ACU rises with the training, in the dense layers above all: dense 256 from 0.15 to 0.25 (still rising at
epoch 450), dense 512 from 0.18 to about 0.22; the convolutions' settled from epoch 150 (conv 3 0.23 to 0.26). The
best layer of each epoch is conv 3 (0.23 at epoch 50, 0.26 from epoch 200, 0.25 between 300 and 400; figure
documentation/figures/mario_bros/best_layer_over_training: a rise of 0.04, small beside the spread over K, ± 0.10);
dense 256 comes close at the end (0.25), and is the best of the best checkpoints (0.26 against 0.25 for conv 3).
Epoch 500 agrees with the analysis of the best checkpoints (epochs 477 to 494) to 0.01.

The same from the initialization (2026-12-26/27, 23:27 to 00:36): the surrogate policies' initializations built again
after the training's seeds (none was saved then; each the closest to its own surrogate policy's epoch 10, cosine
similarity 0.50 against 0.00 to the others'; the library now saves them, epochs/epoch_-1.ckpt), and epochs 10 to 40.
ACU (mean over K), with the share of the logits' variance the surrogate policy 0 explains (validation):

| Epoch | Explained | conv 1 | conv 2 | conv 3 | conv 4 | dense 512 | dense 256 | dense 128 |
|---|---|---|---|---|---|---|---|---|
| 0 | – | -0.10 | -0.11 | -0.07 | -0.04 | -0.05 | -0.06 | -0.08 |
| 10 | 77 % | 0.04 | 0.17 | 0.18 | 0.19 | 0.13 | 0.18 | 0.10 |
| 20 | 87 % | 0.08 | 0.16 | 0.19 | 0.19 | 0.15 | 0.17 | 0.04 |
| 30 | 91 % | 0.05 | 0.16 | 0.23 | 0.19 | 0.17 | 0.16 | 0.02 |
| 40 | 93 % | 0.04 | 0.16 | 0.22 | 0.17 | 0.18 | 0.16 | 0.01 |
| 50 | 94 % | 0.02 | 0.17 | 0.23 | 0.20 | 0.18 | 0.15 | 0.02 |
| 500 | 97 % | 0.02 | 0.18 | 0.26 | 0.23 | 0.21 | 0.25 | 0.06 |

At the initialization the ACU is slightly negative in every layer: the shared structure is learned, not given by the
architecture. Most of it comes in the first 10 epochs (conv 3: 0.18 of its 0.26; dense 256: 0.18), while the
surrogate policies explain 77 % of the logits' variance, the rest slowly; dense 256 dips to 0.15 at epoch 50, then
rises to 0.25. Its AS goes from 0.56 to 0.74 in the first 10 epochs, then hardly moves (0.76 at epoch 500); its CU
(0.37, 0.44 at epoch 10, 0.40 at epoch 50, 0.49 at epoch 500) makes the later rise. Figures:
documentation/figures/mario_bros/layers_over_training (CU, AS and ACU of every layer) and
mario_bros/best_layer_over_training.
By number of clusters (the user's hypothesis, 2026-12-27: the coarse partitions, small K, settle first, the fine ones
later; documentation/figures/mario_bros/number_of_clusters_over_training, dense 256, ACU for each K and epoch, and
..._cu for the CU): the reverse. From K = 5 to 20 the ACU is at about 0.20 from epoch 10 on and hardly moves (0.15
to 0.25 at epoch 10, 0.18 to 0.27 at epoch 500). The small K settle late and by jumps: K = 2 from -0.29 (epoch 50; the
three surrogate policies split the observations in two differently, CU 0.27) to 0.29 at epoch 100 and 0.44 at
epoch 500 (CU 0.72); K = 3 at about 0.12 until epoch 350, then 0.33 at 400 and 0.45 at 500; K = 4 down to 0.07 around
epochs 50 to 150, 0.27 at 500. The late rise of the mean ACU of dense 256 comes from these: the fine distinctions
shared early, the main split of the observations shared late (three surrogate policies only: the jumps' timing may
not be general).
Against the imitation quality (2026-12-27; documentation/figures/mario_bros/imitation_against_acu, hypotheses.md 4b):
the share of the logits' variance explained, on 20 validation episodes, mean over the three surrogate policies:
-0.34 at the initialization, 0.79 at epoch 10, 0.94 at 50, 0.97 from 200 (0.973 at 500). Pearson correlation of the
ACU with -log10 of the unexplained share, then with the epoch (epochs 10 to 500): conv 3 0.95 / 0.78, conv 4 0.83 /
0.81, dense 512 0.91 / 0.89, dense 256 0.70 / 0.96. The convolutions' ACU follows the imitation; dense 256's goes on
rising after it (0.21 to 0.25 from epoch 200 to 500, the unexplained share 0.030 to 0.027).
The layers' representations against their final ones (2026-12-27; hypotheses.md 6; documentation/figures/
mario_bros/representation_similarity_over_training): linear CKA between each checkpoint's representation and epoch
500's, 3 000 validation observations, mean over the three surrogate policies. At epoch 0: conv 1 0.995, conv 2 0.975,
conv 3 0.905, conv 4 0.741, dense 512 0.716, dense 256 0.486, dense 128 0.175; at epoch 10: 0.999 to 0.810; above
0.99 from epochs 0, 10, 40, 150, 200, 250 and 300 (conv 1 to dense 128): the layers settle from the bottom up.

### 2026-12-27, ultralisk, Breakout: cluster transitions (latent_space_analysis/base/version_1/best_checkpoint/cluster_transitions/version_3)

(The stage was called cluster dynamics until 2026-12-29: renamed cluster transitions, the user's choice, the clusters being
fixed and the agent moving between them; the folders and files of the results renamed too.)

The user's goal (2026-12-27): a graph of the agent's transitions between clusters, from the point of view of its
representation; staying in a cluster is not a transition, the start and the end of the episode are markers, not
clusters; memory 1 first (the next cluster given the current one), memories 0 to 4 later, then naming clusters with a
language model. Maxalaar_Explainability's new stage, scripts/analyse_cluster_transitions.py: the clustering of surrogate
policy 0, in the representation of highest mean ACU (deep latent space left out), with its K of highest ACU from 4 on
(the user's rule: 2 and 3 say little), fitted again with the analysis's own settings (inertia 91 977.5, the same as
the analysis's), then every step of the 2 534 episodes (3 001 073 steps) assigned; about 3.5 minutes.

Representation 2 (conv 2, mean ACU 0.66), K = 7 (ACU 0.89). The clusters, named from their images and from measures
on 20 000 observations (configurations/breakout.py):

| Cluster | Name | Steps | Mean visit (steps) | Paddle's median column (on 64) |
|---|---|---|---|---|
| 1 | Paddle against the left wall | 20 % | 3.7 | 6 |
| 6 | Paddle on the left | 16 % | 1.9 | 16 |
| 3 | Paddle left of centre | 11 % | 1.3 | 23 |
| 5 | Paddle at the centre | 14 % | 1.9 | 28 |
| 2 | Paddle right of centre | 14 % | 1.9 | 36 |
| 0 | Paddle on the right | 17 % | 5.4 | 50 |
| 4 | Wall broken, ball behind it | 8 % | 112 | 34 (half the bricks: 0.17 of the brick rows lit, against 0.35) |

- Six of the seven clusters are the paddle's position, in bands from left to right: conv 2 clusters by where the
  paddle is, the main thing the policy acts on. Their transitions go almost only to the neighbouring bands (1 to 6
  98 %; 0 to 2 75 %, to 5 23 %): the graph is the paddle's movement.
- Every game starts in cluster 0 (the paddle's place at the serve).
- Cluster 4 is a phase of the game, not a position: the wall broken, the ball below it only 39 % of its steps,
  4 to 8 times the others' reward per step (0.49 a step): the ball works behind the wall. Reached in 778 games of 2 534
  (median return 299, against 75 for the others); 775 of them end there; 31 % of all ends.
- Ends: cluster 4 31 %, then 0 25 %, 2 17 %, 5 11 %, 6 7 %, 1 6 %, 3 5 %.

So the best ACU clustering of Breakout is mostly spatial (the paddle), with one strategic state (the broken wall); a
graph of game phases may need another layer or another K. Versions 0 to 2 of cluster_transitions: the same
clustering, drafts of the names and of the figure.

The figures are drawn apart from the results since (the user's choice, 2026-12-27: a drawing change must not compute
anything again; Maxalaar_Explainability's scripts/plot_cluster_transitions.py): from each state at most its 3 most likely
transitions of at least 5 % (maximum_arrows_per_cluster, a drawing setting), the end of the episode as any other
state, START and END inside the circle.

### 2026-12-27, ultralisk, Space Invaders: cluster transitions (latent_space_analysis/base/version_1/best_checkpoint/cluster_transitions/version_0)

Representation 5 (dense 512, mean ACU 0.37), K = 6 (ACU 0.58), surrogate policy 0, the analysis's inertia found again;
2 536 episodes, 3 000 940 steps. Names from the images and from measures on the renderings dataset (6 940 steps, its
colours; medians):

| Cluster | Name | Steps | Mean visit (steps) | Aliens left | Shields left | Mothership |
|---|---|---|---|---|---|---|
| 5 | New wave, full formation | 4 % | 18 | 1.00 | 1.00 | 0 % |
| 1 | Early wave, shields intact | 19 % | 52 | 0.91 | 0.90 | 0 % |
| 0 | Half the wave left, mothership | 27 % | 49 | 0.59 | 0.82 | 48 % |
| 2 | A quarter of the wave left | 19 % | 22 | 0.28 | 0 | 27 % |
| 3 | A sixth of the wave left | 16 % | 15 | 0.17 | 0 | 11 % |
| 4 | Last aliens of the wave | 15 % | 27 | 0.06 | 0 | 9 % |

Unlike Breakout's, these clusters are the phases of a wave: every game starts in 5, then 5 to 1 (86 %), 1 to 0 (81 %),
then 0, 2, 3 and 4 among themselves as the wave thins, and 4 back to 5 (15 %) when a wave is cleared. The games end
from 4 (41 %), 2 (25 %), 3 (21 %).

### 2026-12-27, ultralisk, Mario Bros: cluster transitions (latent_space_analysis/base/version_0/best_checkpoint/cluster_transitions/version_0)

Representation 6 (dense 256, set by the configuration: the best single layer, mean ACU 0.26), K = 12 by the rule (ACU
0.27; K = 4 within 0.01), surrogate policy 0, the analysis's inertia found again; 2 342 episodes, 3 000 478 steps.
Names from the images and from measures on the renderings dataset (6 390 steps): Mario's floor (from the top: top
floor, second floor, ground) and column, the POW block intact or not, the enemies on screen; with the reward per step:

- Ground: 6 (POW block intact; every game starts there) and 3 (under the POW block), a loop (6 to 3 87 %, 3 to 6 78 %).
- Second floor: 2 (left), 5 (centre), 10 (right).
- Top floors: 4 (left, going right), 11 (going left), 0 (right of centre), and 7 and 8 (left and right, about 75 points
  a step against 1 to 26 for the others: where Mario kicks the enemies).
- Not a place: 1, no enemy on screen (18 % of the steps); 9, many enemies, late in the game, where 44 % of the games
  end.

Provisional: dense 256's clusters are weakly universal (ACU 0.27) and 12 clusters is many to name by hand.

Figures: documentation/figures/breakout/transition_graph.png, space_invaders/transition_graph.png,
mario_bros/transition_graph.png (copies of each run's transition_graph.png).

### 2026-12-27, ultralisk, Breakout, Space Invaders and Mario Bros: memory prediction (in each game's cluster transitions above)

Does knowing the clusters visited before help to predict the next one? Each game's sequences of visits (repetitions
merged, the episode's start and end as markers: the same sequences as the transition graphs), split by whole episodes,
80 % to learn and 20 % to test (seed 0). A Markov chain of order k (the memory, 0 to 4) learns, for each context of the
last k states, the most frequent next state; memory 0 predicts the most frequent state. A context never seen while
learning falls back to a shorter memory (about 0 % of the predictions here). One metric: the accuracy on the test
episodes (memory_prediction.json; Maxalaar_Explainability's scripts/analyse_memory_prediction.py).

| Game | Memory 0 | 1 | 2 | 3 | 4 | States predicted |
|---|---|---|---|---|---|---|
| Breakout | 0.217 | 0.563 | 0.619 | 0.623 | 0.625 | 244 839 |
| Space Invaders | 0.283 | 0.551 | 0.721 | 0.732 | 0.738 | 21 790 |
| Mario Bros | 0.153 | 0.370 | 0.529 | 0.569 | 0.604 | 110 810 |

Memory 1 (the transition graph) doubles memory 0's accuracy; memory 2 adds 6 points (Breakout) to 17 (Space Invaders,
Mario Bros); beyond it, little, except Mario Bros (+7.5 points from 2 to 4).

Caution, memory 2's gain: a large share of the transitions go straight back to the cluster visited before (A, B, A):
39 % in Breakout, 66 % in Space Invaders, 46 % in Mario Bros, and about a third of these return after a single step in
B (of all the visits, 51 %, 24 % and 31 % last one step). Memory 2 then mostly learns the back and forth at the
clusters' boundaries: information the clustering loses (where the agent comes from), not evidence that the agent uses a
memory. Left to test: the same with the visits of one step dropped (or merged into their neighbours).

Figure: documentation/figures/three_games/memory_prediction.png (scripts/figures/memory_prediction.py).

### 2026-12-29, ultralisk, Breakout, Space Invaders and Mario Bros: the clusters made again and saved

The clusters of the best checkpoint of the three games, now saved and read by every analysis, give the former
metrics exactly (152 of 152 scores identical in each game). Not checked: those of the periodic checkpoints.

### 2026-12-29, ultralisk, Space Invaders: cluster links (latent_space_analysis/base/version_1/best_checkpoint/cluster_links/version_0)

The clusters of each layer against the next one's, on the same 20 000 observations, the same K in both; means over K
from 2 to 20 and over 3 networks. Next | this: the share of the entropy of the next layer's clusters explained by this
layer's (Theil's uncertainty coefficient); kept, merged, split, mixed: the share of the observations whose cluster
becomes so (threshold 80 %).

| Layers | Networks | Next \| this | This \| next | ARI | Kept | Merged | Split | Mixed |
|---|---|---|---|---|---|---|---|---|
| conv 1 → conv 2 | trained | 0.79 | 0.80 | 0.79 | 55% | 10% | 2% | 33% |
| conv 1 → conv 2 | untrained | 0.83 | 0.83 | 0.81 | 63% | 9% | 4% | 24% |
| conv 2 → conv 3 | trained | 0.78 | 0.82 | 0.68 | 39% | 11% | 9% | 41% |
| conv 2 → conv 3 | untrained | 0.84 | 0.84 | 0.84 | 64% | 9% | 4% | 23% |
| conv 3 → conv 4 | trained | 0.64 | 0.66 | 0.50 | 16% | 11% | 3% | 70% |
| conv 3 → conv 4 | untrained | 0.78 | 0.77 | 0.76 | 55% | 12% | 6% | 26% |
| conv 4 → dense 512 | trained | 0.69 | 0.69 | 0.60 | 34% | 15% | 1% | 50% |
| conv 4 → dense 512 | untrained | 0.82 | 0.81 | 0.83 | 70% | 7% | 3% | 20% |
| dense 512 → dense 256 | trained | 0.64 | 0.63 | 0.52 | 25% | 17% | 1% | 57% |
| dense 512 → dense 256 | untrained | 0.76 | 0.77 | 0.79 | 64% | 10% | 2% | 24% |
| dense 256 → dense 128 | trained | 0.29 | 0.25 | 0.16 | 2% | 12% | 0% | 86% |
| dense 256 → dense 128 | untrained | 0.71 | 0.72 | 0.71 | 53% | 7% | 3% | 37% |

- The trained networks reorganise the clusters from layer to layer, more than the untrained ones, at every pair; from
  conv 3 on, most observations are in mixed clusters: neither kept, nor merged, nor split.
- The untrained networks mostly carry the same clusters through: a strong link is not a sign of learning.
- Dense 256 to dense 128 stands out (0.29 against 0.71), but its clusters are doubtful: at K = 2, one of dense 128's
  holds 98 % of the observations in each surrogate policy, and its CU is the lowest (0.34). The gap remains at K = 20
  (0.41 against 0.74).

Is it the k-means's own instability? The same k-means run again on each layer with another seed (1 instead of 0; K = 2,
4, 6, 10, 15, 20; 3 networks of each), its clusters against the saved ones, beside the link to the next layer over the
same K (share of the entropy explained; a one-off script, not in the library):

| Layer | Trained: other seed | Trained: next layer | Untrained: other seed | Untrained: next layer |
|---|---|---|---|---|
| conv 1 | 0.92 | 0.81 | 0.91 | 0.84 |
| conv 2 | 0.94 | 0.84 | 0.86 | 0.84 |
| conv 3 | 0.93 | 0.64 | 0.95 | 0.74 |
| conv 4 | 0.90 | 0.70 | 0.88 | 0.83 |
| dense 512 | 0.92 | 0.60 | 0.93 | 0.73 |
| dense 256 | 0.95 | 0.25 | 0.93 | 0.69 |
| dense 128 | 0.89 | - | 0.85 | - |

Mostly not: another seed gives back about 0.9 of the clusters in every layer, trained or not. The gap between the two
columns is what the layer changes: small from conv 1 to conv 3, large from conv 3 on in the trained networks, largest
from dense 256 to dense 128. The untrained networks' links at conv 2 and conv 4 are close to the k-means's own limit.
The mixed form is stricter than this measure: its shares are not corrected for the seed.

Figures: documentation/figures/space_invaders/cluster_flows (K = 6, surrogate policy 0 and untrained network 0) and
cluster_links_predictability (copies of the run's flows and predictability).

### 2026-12-29, ultralisk, Breakout and Mario Bros: cluster links (latent_space_analysis/base/version_1 and version_0, best_checkpoint/cluster_links/version_0)

As for Space Invaders above (share of the entropy of the next layer's clusters explained by this layer's), with the
control by another seed of the k-means; K = 2, 4, 6, 10, 15, 20, 3 networks of each. Over every K from 2 to 20: each
run's summary.md.

Breakout:

| Layers | Trained: other seed | Trained: next layer | Untrained: other seed | Untrained: next layer |
|---|---|---|---|---|
| conv 1 → conv 2 | 0.90 | 0.20 | 0.87 | 0.75 |
| conv 2 → conv 3 | 0.89 | 0.71 | 0.90 | 0.68 |
| conv 3 → conv 4 | 0.94 | 0.46 | 0.92 | 0.63 |
| conv 4 → dense 512 | 0.91 | 0.64 | 0.90 | 0.70 |
| dense 512 → dense 256 | 0.91 | 0.30 | 0.92 | 0.67 |
| dense 256 → dense 128 | 0.91 | 0.43 | 0.93 | 0.59 |

Mario Bros:

| Layers | Trained: other seed | Trained: next layer | Untrained: other seed | Untrained: next layer |
|---|---|---|---|---|
| conv 1 → conv 2 | 0.88 | 0.77 | 0.85 | 0.81 |
| conv 2 → conv 3 | 0.89 | 0.71 | 0.85 | 0.80 |
| conv 3 → conv 4 | 0.90 | 0.71 | 0.87 | 0.78 |
| conv 4 → dense 512 | 0.93 | 0.55 | 0.90 | 0.80 |
| dense 512 → dense 256 | 0.93 | 0.52 | 0.93 | 0.76 |
| dense 256 → dense 128 | 0.91 | 0.42 | 0.90 | 0.64 |

- Common to the three games: from conv 3 on, the trained networks keep less of the clusters than the untrained ones, and
  the k-means is stable (0.88 to 0.95 in the trained networks): training reorganises the clusters.
- Where it does so depends on the game: gradually in Mario Bros, mostly at the last layer in Space Invaders, and in
  Breakout at several places, the first being conv 1 to conv 2 (0.20 against 0.75 untrained). Not explained yet.

### 2026-12-29, ultralisk, Space Invaders, Breakout and Mario Bros: cluster perturbations (best_checkpoint/cluster_perturbations/version_0, in the clusterings of the cluster links above)

The representation of 4 000 observations perturbed in one layer (exchanged whole with that of the nearest neighbour of
another episode, or white Gaussian noise added), their clusters compared in every later layer. Score: the changes of
cluster, mean over K from 2 to 20, as a percentage of those of an exchange with any observation (0 none, 100 chance);
means over 3 networks. In the last layer (dense 128):

| Game | Neighbour in conv 1: trained | untrained | Noise 1 in conv 1: trained | untrained | Size of that noise: trained | untrained |
|---|---|---|---|---|---|---|
| Space Invaders | 57 | 13 | 53 | 20 | 76 % | 82 % |
| Breakout | 80 | 38 | 101 | 34 | 143 % | 87 % |
| Mario Bros | 48 | 34 | 34 | 35 | 49 % | 82 % |

- The working hypothesis (the network damps the noise layer after layer) is not confirmed: the effect on the clusters
  grows with depth in the three games, whichever layer is perturbed, even where the noise itself shrinks.
- Training strengthens it for the exchange with a neighbour (before dense 256), and for the noise in Space Invaders and
  Breakout, not for the noise from conv 1 in Mario Bros.
- To the next layer alone, the neighbour changes the cluster little (scores of 2 to 35), 2 to 13 times less than any
  observation of the same cluster; but it is also much closer.

Not done, of the procedure of 2026-12-27: its main test, the exchange within a cluster against between clusters at an
equal distance (nothing here says whether the clusters matter beyond distance); partial exchanges; the observations near
a boundary apart; unseen observations; bootstrap intervals. The untrained dense 128 clusters of Mario Bros are unstable
(0.72 with another seed).

Note in French: documentation/reports/links_between_layers.pdf. Figures (documentation/figures/three_games/links_between_layers/, by
scripts/figures/cluster_perturbations.py): links_between_layers, exchange_next_layer, exchange_spread, noise_spread,
noise_amplitudes, noise_size.

### 2026-12-30, ultralisk, Space Invaders, Breakout and Mario Bros: exchanges at an equal distance (best_checkpoint/cluster_exchanges/version_1, in the clusterings above)

The main test of the procedure of 2026-12-27: is an exchange within a cluster less disturbing than one between clusters,
the distance in the layer being equal? On games never seen (datasets/steps_unseen, 300 000 steps a game, seed 1000:
neither learned from nor clustered): 2 000 observations of 235 to 254 episodes, each against 20 000 others (its own
episode left out), ranked by distance and compared within hundredths of the partners (matched distances: equal within
1 %). Every pair rather than three partners drawn for each. K from 2 to 20, 3 networks of each kind.

Reduction (%): how much less an exchange within a cluster changes than one between clusters; 0: the cluster says nothing
more than the distance. Random: the layer cut in the regions closest to K observations drawn at random. Actions:
the Kullback-Leibler divergence, and whether the most likely action changes. (version_0: the same without the last
measure, before the code was made reusable; the same results within 0.005 point.)

| Game | Layer | Next cluster: trained | untrained | random (trained) | Next distance: trained | untrained | Divergence of the actions: trained | Most likely action: trained |
|---|---|---|---|---|---|---|---|---|
| Space Invaders | conv 1 | 59 | 67 | 3 | 2 | 0 | 0 | 1 |
| Space Invaders | conv 2 | 51 | 72 | 7 | 0 | 0 | -10 | 0 |
| Space Invaders | conv 3 | 26 | 59 | 6 | -2 | -2 | -12 | 0 |
| Space Invaders | conv 4 | 48 | 71 | 8 | -2 | 0 | -17 | 0 |
| Space Invaders | dense 512 | 43 | 62 | 9 | 0 | 1 | -34 | 0 |
| Space Invaders | dense 256 | 6 | 53 | 3 | -5 | 0 | -35 | -1 |
| Space Invaders | dense 128 | - | - | - | - | - | 3 | 6 |
| Breakout | conv 1 | -4 | 60 | 0 | -4 | -1 | -23 | -2 |
| Breakout | conv 2 | 50 | 49 | 8 | 1 | -1 | -32 | -1 |
| Breakout | conv 3 | 28 | 41 | 7 | -4 | 0 | -45 | -1 |
| Breakout | conv 4 | 50 | 56 | 7 | 0 | 0 | -40 | -1 |
| Breakout | dense 512 | 15 | 49 | 4 | -1 | 0 | -48 | -1 |
| Breakout | dense 256 | 10 | 37 | 1 | 4 | 0 | -29 | -1 |
| Breakout | dense 128 | - | - | - | - | - | -29 | -2 |
| Mario Bros | conv 1 | 53 | 61 | 7 | 1 | 1 | -1 | 1 |
| Mario Bros | conv 2 | 54 | 62 | 8 | 2 | 1 | -18 | 1 |
| Mario Bros | conv 3 | 49 | 63 | 8 | -1 | 3 | -36 | 0 |
| Mario Bros | conv 4 | 34 | 71 | 6 | -1 | 0 | -42 | 0 |
| Mario Bros | dense 512 | 34 | 58 | 6 | 0 | 0 | -43 | 1 |
| Mario Bros | dense 256 | 16 | 40 | 4 | -5 | 0 | -60 | 0 |
| Mario Bros | dense 128 | - | - | - | - | - | -14 | 0 |

95 % intervals (bootstrap over the episodes) within about 1 point for the next cluster and distance, 5 for the divergence;
the three surrogate policies agree.

- The next cluster does change less within a cluster (6 to 59 % less, but for Breakout's conv 1), mostly far more than with a
  random partition; but nearly as much or more in the untrained networks: by the procedure's own reading, an effect of
  the architecture, not of the learning. A layer that only carries the same regions through is enough for it.
- The representation of the next layer moves as much in both cases (-5 to 4 %).
- The most likely action changes as often in both cases (-2 to 1 %), but for Space Invaders' dense 128 (6 %, of which
  a random partition already gives 3).
- The divergence is often larger within a cluster (down to -60 %). Not read as an effect of the clusters: the most likely
  action does not show it, and a random partition gives part of it; probably the few very confident outputs, that weigh
  much in it (not tested).

So the hypothesis (the clusters gather what the next layers need not tell apart) is not supported, in any layer of the
three games. Limits: k-means and the Euclidean distance only; whole exchanges; the intervals do not count the differences
between networks (3 of each).

Not done, of the procedure: the partial exchanges; the noise near and far from a boundary.

Note in French: documentation/reports/exchanges_at_equal_distance.pdf. Figures
(documentation/figures/three_games/exchanges_at_equal_distance/, by scripts/figures/cluster_exchanges.py):
exchange_reductions, exchange_distances.

### 2026-12-30, ultralisk, Space Invaders, Breakout and Mario Bros: small and shaped noises (best_checkpoint/cluster_perturbations/version_1, in the clusterings above)

The noise of version_0 again (the user's questions: smaller noises, comparable from one layer to another, against the
untrained networks, for each K), on the 20 000 observations, 3 draws each, amplitudes 0.01 to 1 (1: as large as the
layer's spread, the root of its total variance). Two noises of the same size: white (the same in every direction, that
of version_0) and shaped (Gaussian, of the layer's own covariance). About 6 minutes a game.

Why a shaped noise: conv 1 has 15 376 dimensions, but its points spread in about 10 to 28 of them (participation ratio
of the covariance), dense 128 in 3 to 14 of 128. A white noise of 0.1 falls almost whole beside the points in conv 1
(0.0 % of the observations change of cluster there, against 0.7 to 1.6 % in dense 128). The shaped one weighs more
alike, though not equally: 0.8 to 3.5 % in conv 1, 2.5 to 7.0 % in dense 128.

Noise of 0.1 in conv 1, seen in dense 128. Size: relative to the layer's spread, 100 as where it is added; changes: the
observations that change of cluster, mean over K. Means over 3 networks (each network's in brackets).

| Game | Noise | Size: trained | untrained | Changes: trained | untrained |
|---|---|---|---|---|---|
| Space Invaders | shaped | 321 (354, 298, 312) | 108 | 15.3 % (17.6, 13.6, 14.6) | 2.5 % |
| Space Invaders | white | 103 (108, 100, 101) | 85 | 5.1 % | 1.2 % |
| Breakout | shaped | 181 (191, 185, 167) | 109 | 9.0 % (9.6, 9.1, 8.4) | 6.1 % |
| Breakout | white | 164 (152, 228, 113) | 91 | 8.1 % (7.8, 11.1, 5.4) | 2.6 % |
| Mario Bros | shaped | 119 (103, 133, 121) | 107 | 6.3 % (5.4, 7.0, 6.5) | 4.7 % (5.0, 4.1, 4.8) |
| Mario Bros | white | 52 (58, 57, 40) | 84 | 2.5 % | 3.1 % |

- The untrained networks pass both noises on almost unchanged, whatever the layer (84 to 110). The trained ones sort
  them: a shaped noise is amplified (up to 321 in Space Invaders), a white one mostly absorbed when added to conv 1, 2 or
  3 (52 to 103 in dense 128), but in Breakout's conv 1 (164, the three policies far apart). The amplification comes
  mostly from the convolutions and dense 512; from dense 256 to dense 128 there is none (97 to 105).
- Shaped noise in the clusters of dense 128: more changes in the trained networks in the three games, 6 times in Space
  Invaders, 1.5 in Breakout, 1.3 in Mario Bros. There the gap is small: it is also there for a noise added to dense 128
  itself (5.2 against 4.3 %).
- No threshold at small noises: the changes are proportional to the noise from 0.01 to about 0.1 (Space Invaders,
  shaped: 1.6, 3.2, 8.1, 15.3 % at 0.01, 0.02, 0.05, 0.1). 0.1 was already small; the comparisons hold at 0.01, but
  the two networks are nearly equal there in Mario Bros (0.54 and 0.49 %).
- Number of clusters: the changes grow with K (more boundaries); as a percentage of chance much less (K = 3 to 20,
  shaped, trained: 17 to 22 in Space Invaders, 9 to 16 in Breakout, 6 to 10 in Mario Bros). With the shaped noise,
  the trained networks change more than the untrained ones at every K. K = 2 is apart: nearly every observation is in one cluster of dense 128 in
  Space Invaders' surrogate policies and in Mario Bros' untrained networks.
- Boundaries: the observations that change are the closest to a boundary of dense 128. In the untrained networks nearly
  only the closest quarter (9.9, 22.7, 18.2 %, then 0 to 1.6 %); in the trained ones of Space Invaders and Breakout,
  the farthest quarter too, a little (3.1 and 2.0 %). The distance to a boundary of conv 1 says little (trained: 10 to
  19 %, 8 to 10 %, 6 to 7 % across the quarters).

The clusters followed as the size is (maps noise_clusters_shaped and _white; drawn from the same results): the changes in
a layer, 100 as many as when a shaped noise of 0.1 is added to this layer itself (for both noises: a white one changes
nearly no cluster of the first layers, and cannot be divided by). Noise in conv 1, seen in dense 128:

| Game | Shaped: trained | untrained | White: trained | untrained |
|---|---|---|---|---|
| Space Invaders | 280 (303, 259, 278) | 99 | 95 | 48 |
| Breakout | 130 (127, 136, 126) | 103 | 116 (103, 165, 81) | 43 |
| Mario Bros | 120 (108, 134, 119) | 108 | 48 | 70 |

- Shaped noise: the untrained networks change nothing on the way (92 to 108 in every cell). The trained ones increase its
  effect on the clusters in Space Invaders wherever it is added, in Mario Bros in the dense layers (first reduced, down
  to 76, in the convolutions), in Breakout only when added to conv 1 (from conv 2 on, 86 to 119).
- The clusters follow the size in Space Invaders and Mario Bros (280 against 321, 120 against 119), less in Breakout
  (130 against 181): the noise is larger there, but does not change as many clusters.
- White noise: its effect on the clusters grows on the way in every network, untrained ones included, even where its size
  shrinks. It starts beside the points (1 to 37 where it is added), then the layers leave it more and more along their
  directions. That corrects the reading of version_0: this growth with depth is mostly the architecture's.
- K = 5, 10, 20: the same picture; the trained networks' values fall a little with K in Breakout (161, 131, 122) and Mario
  Bros (130, 122, 112), rise in Space Invaders (269, 271, 294).

Limits: the clustered observations, not unseen ones; 3 networks of each kind; the shaped noise has the covariance of the
points, not their true shape: it may still leave the states the network knows. What a noise changes in the actions is
not measured.

Note in French: documentation/reports/noise_in_the_representations.pdf. Figures
(documentation/figures/three_games/noise_in_the_representations/, by scripts/figures/noise_transmission.py, --tables for
the numbers): noise_transmission_shaped, noise_transmission_white, noise_same_layer, noise_small_amplitudes,
noise_number_of_clusters, noise_boundaries, noise_clusters_shaped and noise_clusters_white (mean over K, and _5_, _10_,
_20_clusters); of these four maps, _difference: the trained networks less the untrained ones.

### 2026-12-30, ultralisk, Space Invaders, Breakout and Mario Bros: noise outside the layer, and the actions (best_checkpoint/cluster_perturbations/version_2, in the clusterings above)

Is the trained network deaf to what is not along its points, and does its behaviour resist (the user's reading of
version_1)? 20 000 observations of games never seen (datasets/steps_unseen), one draw, amplitudes 0.1 to 1. A third
noise, of the same size: white, but null along the main directions of the layer, those that hold 99 % of the variance of
the clustered points (411 to 2 219 of 15 376 in conv 1, 61 to 101 of 128 in dense 128, trained). The unseen observations
have 1 to 4 % of their variance outside them. Actions: the most likely one changes (%). About 4 minutes a game.

Trained networks, noise of 0.1, means over 3. Size: in dense 128, 100 as where it is added.

| Noise added to | Game | Size: shaped | white | outside | Action changes: shaped | white | outside |
|---|---|---|---|---|---|---|---|
| conv 1 | Space Invaders | 316 | 102 | 89 | 21.6 | 7.6 | 6.6 |
| conv 1 | Breakout | 180 | 165 | 150 | 9.2 | 10.1 | 9.2 |
| conv 1 | Mario Bros | 118 | 51 | 48 | 13.0 | 6.2 | 5.5 |
| conv 2 | Space Invaders | 192 | 82 | 68 | 13.2 | 6.0 | 5.1 |
| conv 2 | Breakout | 131 | 60 | 48 | 7.4 | 3.8 | 3.2 |
| conv 2 | Mario Bros | 119 | 60 | 57 | 13.0 | 7.4 | 6.8 |
| conv 3 | Space Invaders | 154 | 92 | 75 | 11.2 | 6.9 | 5.6 |
| conv 3 | Breakout | 136 | 66 | 61 | 8.1 | 4.6 | 4.2 |
| conv 3 | Mario Bros | 126 | 75 | 71 | 14.2 | 9.0 | 8.5 |
| dense 256 | Space Invaders | 105 | 106 | 130 | 9.1 | 10.3 | 13.5 |
| dense 256 | Breakout | 97 | 80 | 106 | 11.2 | 11.4 | 15.6 |
| dense 256 | Mario Bros | 97 | 90 | 112 | 15.7 | 14.8 | 17.0 |
| dense 128 | Space Invaders | 100 | 100 | 100 | 12.4 | 6.7 | 4.7 |
| dense 128 | Breakout | 100 | 100 | 100 | 19.4 | 10.7 | 5.2 |
| dense 128 | Mario Bros | 100 | 100 | 100 | 31.0 | 23.8 | 18.9 |

- The sizes of version_1 hold on unseen games.
- Less sensitive, not insensitive: added to conv 1, 2 or 3, the noise outside the layer still reaches dense 128 (48 to 89,
  but Breakout's conv 1: 150). It changes the action 1.7 to 3.3 times less often than the shaped one, but in Breakout's
  conv 1 (as often).
- In the dense layers the selectivity is gone or reversed: in dense 512 and dense 256 the noise outside changes the
  action more often than the shaped one, in the three games.
- In dense 128 the noise outside changes no cluster (0.0 %) but the action of 5 to 19 % of the observations: directions of
  little variance matter to the actions, and the k-means with the Euclidean distance does not see them. Not learned: see
  the untrained networks below.
- Untrained networks: the noise outside passes nearly as the white one (81 to 100). Their most likely action never
  changes, even exchanged with any other observation (81, 71 and 91 % in the trained ones): no baseline.

Added on 2026-12-31, from the same run: the baseline of the actions. The untrained networks' probabilities do move, if
hardly: the total variation that the noise makes, as a percentage of the one that an exchange with any observation makes
in the same network. Ratio: shaped over outside, mean of the 3 networks' ratios (1: not selective).

| Noise added to | Game | Trained: shaped | outside | ratio | Untrained: shaped | outside | ratio |
|---|---|---|---|---|---|---|---|
| conv 1 | Space Invaders | 23.0 | 6.6 | 3.45 | 8.0 | 5.7 | 1.40 |
| conv 1 | Breakout | 11.6 | 11.0 | 1.22 | 7.8 | 6.8 | 1.15 |
| conv 1 | Mario Bros | 9.6 | 4.1 | 2.46 | 7.3 | 5.7 | 1.28 |
| conv 2 | Space Invaders | 13.3 | 4.9 | 2.69 | 7.5 | 5.9 | 1.27 |
| conv 2 | Breakout | 8.8 | 3.8 | 2.35 | 7.6 | 6.9 | 1.11 |
| conv 2 | Mario Bros | 9.6 | 4.9 | 1.98 | 7.2 | 6.1 | 1.18 |
| conv 3 | Space Invaders | 11.2 | 5.6 | 1.99 | 7.4 | 6.5 | 1.14 |
| conv 3 | Breakout | 9.7 | 5.0 | 1.96 | 7.3 | 7.1 | 1.04 |
| conv 3 | Mario Bros | 10.5 | 6.2 | 1.70 | 7.2 | 6.8 | 1.06 |
| conv 4 | Space Invaders | 10.1 | 7.0 | 1.44 | 7.2 | 7.0 | 1.03 |
| conv 4 | Breakout | 9.1 | 6.9 | 1.31 | 7.4 | 7.9 | 0.95 |
| conv 4 | Mario Bros | 10.3 | 8.6 | 1.19 | 7.2 | 7.0 | 1.02 |
| dense 512 | Space Invaders | 9.2 | 9.7 | 0.95 | 7.2 | 6.9 | 1.04 |
| dense 512 | Breakout | 8.2 | 10.1 | 0.82 | 7.3 | 7.6 | 0.98 |
| dense 512 | Mario Bros | 9.4 | 11.4 | 0.82 | 7.2 | 7.0 | 1.03 |
| dense 256 | Space Invaders | 8.5 | 12.7 | 0.68 | 7.2 | 7.0 | 1.02 |
| dense 256 | Breakout | 10.9 | 15.1 | 0.72 | 7.3 | 7.4 | 1.00 |
| dense 256 | Mario Bros | 9.5 | 9.9 | 0.97 | 7.2 | 7.0 | 1.02 |
| dense 128 | Space Invaders | 11.0 | 3.8 | 2.97 | 7.2 | 7.2 | 0.99 |
| dense 128 | Breakout | 17.4 | 4.1 | 4.30 | 7.3 | 7.8 | 0.95 |
| dense 128 | Mario Bros | 18.2 | 8.3 | 2.21 | 7.2 | 7.1 | 1.01 |

- Convolutions: the selectivity is mostly learned. From conv 1 to conv 3 the ratio is 1.7 to 3.5 trained, 1.0 to 1.4
  untrained (Breakout's conv 1 apart: 1.2 against 1.15); the architecture gives a small part of it, in conv 1 above all.
- Dense 512 and 256: the reversal is learned (0.7 to 1.0 trained, 1.0 untrained), but small, and some networks of the two
  kinds overlap in Breakout (dense 512) and Mario Bros (dense 256).
- Dense 128: the clusters' blindness is NOT learned. In the untrained networks too, the noise outside changes no cluster
  (at most 0.06 %) and moves the output as much as the shaped one (ratio 1.0). It comes from the k-means, which only
  follows the directions of large variance. Training reduces what it misses, against the shaped noise (ratio 2.2 to 4.3).

The same with the Kullback-Leibler divergence (the user's question; 10 000 unseen observations, other draws, a script not
kept): the same conclusion. Shaped over outside, added to conv 2: 7.4, 6.7, 4.2 trained (Space Invaders, Breakout, Mario
Bros), 1.7, 1.3, 1.4 untrained; in dense 128: 9.0, 20.6, 5.6 against 0.9 to 1.1. The divergence grows as the square of a
small change: its root gives nearly the ratios above (conv 2: 2.7, 2.6, 2.1). 1 % of the observations make 19 to 38 % of
its mean in the trained convolutions, but the medians agree. Proposed, not done: its root, relative to an exchange's, as
the main measure.

Limits: at an equal size, the noise outside is large for its directions (0.1 of the spread is 1 % of the variance, about
all that the points have there), hence strong where these directions are few (dense layers); the most likely action, not
the game's return; 3 networks.

Figures (the same folder, by scripts/figures/noise_outside_the_cloud.py, --tables for the numbers): noise_actions,
noise_outputs (trained and untrained), noise_transmission_outside, noise_clusters_outside (and _difference).
