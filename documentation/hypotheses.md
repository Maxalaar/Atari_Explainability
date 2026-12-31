# Hypotheses

The hypotheses discussed with the user while reproducing the thesis (2026-12-23 to 2026-12-27), how each was tested,
what came out, and what is left to test. The runs and their numbers: experiments.md. Set aside on 2026-12-27 (the user
moved to other work); to take up again from here.

Abbreviations of the metrics (mean over K = 2 to 20 unless said otherwise): CU, clustering universality (agreement
of the surrogate policies' clusterings); AS, abstraction score (1 minus the closest baseline: observations, action
distribution inputs, untrained networks); ACU, adjusted clustering universality (CU minus that closest baseline).

## 1. A better initial policy gives more abstract representations

**Supported.** Space Invaders, the same pipeline: the initial policy of 40 M steps (752 points a game) gave AS 0.44
at conv 4 and a best ACU of 0.20; the one of 75 M steps and the best checkpoint (about 1 240 points) gave AS 0.65 and
0.37, the manuscript's values; the thesis's own policy played by this pipeline (1 088 points) gave AS 0.64. Hence the
protocol's 75 M steps and best checkpoint (experiments.md, 2026-12-23).

## 2. Breakout's gap with the manuscript comes from a better agent, better imitated

**Plausible, not tested.** Breakout's abstraction starts at conv 2 (AS 0.92, ACU 0.66) where the manuscript's starts
at conv 4 (best ACU 0.41 at dense 512); CU found again. The user's explanation (2026-12-24): our initial policy plays
better and the surrogate policies imitate it better (behavior reconstruction 1.095 against the thesis's 0.83). Not
a bug as far as checked (the same code found the manuscript's Space Invaders; the three surrogate policies agree; the
conv 2 clusters separate the start of a game from its end). To test: the thesis's Breakout policy through this
pipeline, as was done for Space Invaders.

## 3. Concepts spread over several layers: the deep latent space clusters better than the best layer

**Mostly refuted.** The deep latent space: the layers side by side, each divided by the square root of its total
variance so that each weighs as much in the distances (Maxalaar_Explainability's deep_latent_space option).

| Game | Best layer's ACU | Deep, every layer | Deep, the dense layers only |
|---|---|---|---|
| Space Invaders | 0.37 (dense 512) | 0.30 | 0.32 |
| Breakout | 0.66 (conv 2) | 0.58 | 0.29 |
| Mario Bros | 0.26 (dense 256) | 0.29 | – |

The concatenation of every layer gives something between its layers: the first layers, close to the pixels, draw it
towards the observations and the untrained networks (Space Invaders: AS 0.51, against 0.73 for dense 512). Mario Bros
the one exception, by less than the spread over K (± 0.10).

### 3b. The same, the convolutions left out: they are biased by the architecture

**Refuted on Space Invaders and Breakout.** The user's reasoning (2026-12-25): a convolution's representation keeps
the spatial structure of the input by construction (its maps are images of the screen), so its clusters follow the
observations' whatever the training: a bias of the architecture, not a concept learned. Joining the dense layers only
(dense 512, 256, 128; 896 dimensions, each of the same weight) should keep the abstract part and drop the biased one.
It did raise the abstraction (Space Invaders AS 0.79, against 0.51 with every layer), but not the ACU: 0.32 against
0.37 for dense 512 alone (Breakout: 0.29 against 0.51), the clusters less universal (CU 0.53 against 0.64), the
weakest dense layer (dense 128, ACU 0.14 and 0.17) drawing the whole down. Not run on Mario Bros (latent_space_analysis
/dense_layers/ of each game; a script outside the protocol: representations [5, 6, 7] with deep_latent_space).

Reading of 3 and 3b: the concepts the surrogate policies share are found in one layer rather than spread over several;
a join of layers is no better than its best one, with or without the convolutions.
Left open: other ways to compare or join spaces of different dimensions (the user's question, 2026-12-24), as a
reduction of each layer to a same dimension (PCA) before joining, or weights other than equal.

## 4. The ACU rises with the training of the surrogate policies

**Partly supported** (Mario Bros only; periodic checkpoints every 10 epochs, the initialization built again after the
training's seeds).

- At the initialization the ACU is slightly negative in every layer (-0.04 to -0.11): the shared structure is learned,
  not given by the architecture.
- Most of it comes in the first 10 epochs (conv 3 0.18 of its final 0.26, dense 256 0.18), while the surrogate
  policies explain 77 % of the initial policy's logits' variance: the shared structure comes before the imitation is
  good.
- Then a slow rise, in the dense layers above all: dense 256 from 0.15 (epoch 50) to 0.25 (epoch 450); the
  convolutions settled from epoch 150. In dense 256 the AS is reached in 10 epochs (0.56 to 0.74, then 0.76): the
  late rise is the CU's (0.40 to 0.49).
- The best layer's ACU hardly moves after epoch 30 (conv 3, 0.22 to 0.26): on the best layer alone the hypothesis
  is not convincing.

Figures: documentation/figures/mario_bros/layers_over_training (CU, AS and ACU of every layer),
mario_bros/best_layer_over_training.

### 4b. The ACU follows the imitation quality rather than the time

The reformulation of 4 (2026-12-27): the ACU would rise with how well the surrogate policies imitate the initial
policy, not with the number of epochs; a fast rise then a plateau would then only mirror the imitation's (77 % of the
logits' variance explained at epoch 10, 94 % at 50, 97 % from 200). Tested on Mario Bros: the imitation quality of
every analysed checkpoint (the share of the variance explained on 20 validation episodes, 23 554 steps, mean over the
three surrogate policies) against each layer's ACU (figure documentation/figures/mario_bros/imitation_against_acu;
scripts/figures/imitation_against_acu.py). Pearson correlation of the ACU, epochs 10 to 500 (14 points):

| Layer | With the imitation (-log10 of the unexplained share) | With the epoch |
|---|---|---|
| conv 3 | **0.95** | 0.78 |
| conv 4 | 0.83 | 0.81 |
| dense 512 | 0.91 | 0.89 |
| dense 256 | 0.70 | **0.96** |
| conv 1, conv 2, dense 128 | -0.02, 0.58, 0.10 | -0.11, 0.49, 0.47 |

**Two behaviours.** The convolutions' ACU follows the imitation (conv 3: rises while it improves, then stops with it).
Dense 256's goes on rising once the imitation no longer improves: from epoch 200 to 500 the unexplained share only
goes from 0.030 to 0.027 while its ACU goes from 0.21 to 0.25 (and it falls, 0.18 to 0.15, from epoch 10 to 50 while
the imitation improves most). There the original hypothesis 4 holds better than 4b: something goes on organising in
the dense layers after the imitation is done, and it is the main split of the observations (hypothesis 5: K = 2 and 3).
Limits: one game, three surrogate policies, 14 points of one training (not independent: the p-values are optimistic);
imitation and time rise together, so only their different shapes (the imitation's plateau) tell them apart. A cleaner
test: surrogate policies that imitate to different degrees at the same epoch (less data, smaller networks).

To test (4 and 4b): the other games (Maxalaar_Explainability now saves each surrogate
policy's initialization, epochs/epoch_-1.ckpt, beside the periodic checkpoints); more surrogate policies than three.

## 5. The coarse concepts (small K) settle first, the fine ones (large K) later

**Refuted for Mario Bros' dense 256: the reverse.** From K = 5 to 20 the ACU is about 0.20 from epoch 10 on and
hardly moves. The small K settle late and by jumps: K = 2 from -0.29 at epoch 50 (each surrogate policy splits the
observations in two its own way, CU 0.27) to 0.29 at epoch 100 and 0.44 at 500; K = 3 about 0.12 until epoch 350, then
0.33 and 0.45. The late rise of dense 256's mean ACU comes from these: the fine distinctions are shared early, the
main split of the observations late (figure documentation/figures/mario_bros/number_of_clusters_over_training).
To test: whether the jumps come back in other games and with other seeds (three surrogate policies only: their timing
may be chance); numbers of clusters beyond 20.

## 6. The layers settle from the bottom up: the dense layers wait for the convolutions' features

**Supported** (Mario Bros; by the ACU, then directly by the representations). The user's hypothesis (2026-12-27): the convolutions organise first; once
they extract the visual features well, the dense layers, which build on them, can organise in turn; hence the
convolutions' own early rise and the dense layers' late one (4, 4b). The epoch from which each layer's ACU has made
90 % of its rise (from the initialization to its mean over epochs 400 to 500) and stays above 80 %:

| conv 2 | conv 3 | conv 4 | dense 512 | dense 256 |
|---|---|---|---|---|
| 10 | 50 | 150 | 250 | 300 |

In the network's order, layer after layer (conv 1 and dense 128 left out: they hardly rise, 0.14 and 0.15 in all).
Bottom-up convergence of the layers is known in supervised networks (Raghu et al., 2017, SVCCA). Limits: the 90 %
threshold on a noisy curve (± 0.03 from one checkpoint to the next), one game, and the ACU is a consequence of a
representation, not the representation itself.

The direct test (2026-12-27): how close each layer's representation is to its final one, linear CKA between a
checkpoint's and epoch 500's on 3 000 validation observations, mean over the three surrogate policies (figure
documentation/figures/mario_bros/representation_similarity_over_training;
scripts/figures/representation_similarity_over_training.py). The first epoch from which it stays above a
threshold:

| Threshold | conv 1 | conv 2 | conv 3 | conv 4 | dense 512 | dense 256 | dense 128 |
|---|---|---|---|---|---|---|---|
| 0.95 | 0 | 0 | 10 | 40 | 100 | 100 | 100 |
| 0.99 | 0 | 10 | 40 | 150 | 200 | 250 | 300 |

Strictly in the network's order. At every epoch the CKA falls with the depth, from the initialization on (conv 1
0.995, conv 3 0.91, conv 4 0.74, dense 256 0.49, dense 128 0.18 at epoch 0). Two readings:
- The first convolutions hardly change: their representation's geometry is already, at the initialization, nearly
  their final one; it is the input's, passed through (the bias of hypothesis 3b, measured).
- Dense 256's representation is at 0.985 of its final one at epoch 200, yet its ACU then still rises from 0.21 to
  0.25 and its partition in two settles (hypothesis 5): the late reorganisation is small in the geometry but changes
  the coarse partitions (k-means with few clusters follows the main directions of variance).
To test: the other games.

## 7. The clusters gather what the next layers need not tell apart

**Not supported** (Space Invaders, Breakout, Mario Bros; 2026-12-30). If so, exchanging two representations of a cluster
should disturb the network less than two of different clusters, at an equal distance in the layer. The next layer's
cluster does change less, but nearly as much or more in untrained networks; the next representation moves as much
(-5 to 4 %) and the most likely action changes as often (-2 to 1 %, but 6 % for Space Invaders' dense 128). The
clusters say little more than the distance about what follows (experiments.md, figure exchange_reductions).
This does not touch their universality (the surrogate policies find the same ones) nor what they describe of the game.
To test: other distances and clusterings (direction 4 of research_directions.pdf), such as a distance that weighs each
direction by its effect on the output; partial exchanges.

## 8. Training makes the network more sensitive to the directions the observations spread in than to the others

**Supported in the convolutions, not in the dense layers** (Space Invaders, Breakout, Mario Bros; 2026-12-30).
A noise of the layer's own covariance, added to conv 1, reaches dense 128 amplified in the trained networks (321, 181, 119
% of its relative size) and unchanged in the untrained ones (107 to 109); a white noise of the same size is absorbed in
Mario Bros (52 against 84), unchanged in Space Invaders (103 against 85), amplified in Breakout (164 against 91). Added to
conv 2, the three games agree: white absorbed (59 to 82), shaped amplified (121 to 193) (experiments.md, figures
noise_transmission_shaped and _white). Weakest in Mario Bros.
The stronger form (deaf, robust to what is outside) is refuted, on unseen games: a noise null along the directions that
hold 99 % of the variance still reaches dense 128 (48 to 89 from conv 1, 2 or 3; Breakout's conv 1: 150). Added there it
changes the action 1.7 to 3.3 times less often than the shaped one (Breakout's conv 1: as often), but more often in dense
512 and dense 256; and in dense 128 it changes no cluster, yet 5 to 19 % of the actions (figure noise_actions).
Against the untrained networks (2026-12-31, change of the output's probabilities, figure noise_outputs): the selectivity
of the convolutions is mostly learned (shaped over outside: 1.7 to 3.5 against 1.0 to 1.4, but in Breakout's conv 1), the
slight reversal in dense 512 and 256 too (0.7 to 1.0 against 1.0). The blindness of dense 128's clusters is not: the same
in the untrained networks, it belongs to the k-means, and training rather reduces it (2.2 to 4.3 against 1.0).
The clusters still miss directions of little variance that count for the actions: one more reason to try a distance that
weighs each direction by its effect on the output (hypothesis 7), with the untrained networks as its baseline.
To test: that distance; why Breakout's conv 1 is apart.

## Practical consequences for the protocol

- The surrogate policies of Mario Bros reached the 500 epochs' limit without early stopping (the validation loss
  still falling); stopping them earlier would lower the dense layers' ACU (hypothesis 4) and the small K's (5).
- Measures over the training cost about 25 minutes of analysis per checkpoint: analysing every 50 epochs plus the
  first ones (0 to 40) was enough to see the shape.
