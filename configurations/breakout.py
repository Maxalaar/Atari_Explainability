"""Breakout. The Arcade Learning Environment's documented bug (openai/gym #833): after 65 535 frames the game no longer
accepts FIRE and the ball is no longer served; with a frameskip of 5, near step 13 100, before the environment's own
limit of 108 000 frames. The dataset's and the evaluation's episodes are cut at 13 000 steps."""

from atari_protocol import atari_configuration

MAXIMUM_EPISODE_STEPS = 13_000

breakout = atari_configuration('breakout')
breakout.trajectory_dataset_configuration.maximum_episode_steps = MAXIMUM_EPISODE_STEPS
breakout.rendering_dataset_configuration.maximum_episode_steps = MAXIMUM_EPISODE_STEPS
breakout.surrogate_policy_evaluation_configuration.maximum_episode_steps = MAXIMUM_EPISODE_STEPS

# Cluster transitions: representation 2 (conv 2), 7 clusters, surrogate policy 0 (the protocol's rule). Names given on
# 2026-12-27 from each cluster's images and from measures on 20 000 observations (the last frame, 64 x 64): the
# paddle's median column (on 64: cluster 1 6, 6 16, 3 23, 5 28, 2 36, 0 50), six bands from left to right; cluster 4
# has half the bricks of the others (0.17 of the brick rows lit, against 0.35), the ball below the wall only 39 % of
# its steps and 4 to 8 times their reward per step: the ball works behind a broken wall. It is reached in 778 games
# of 2534 (median return 299, against 75), and 775 of them end there.
transitions = breakout.cluster_transitions_configuration
transitions.cluster_names = {
    0: 'Paddle on the right',
    1: 'Paddle against the left wall',
    2: 'Paddle right of centre',
    3: 'Paddle left of centre',
    4: 'Wall broken, ball behind it',
    5: 'Paddle at the centre',
    6: 'Paddle on the left',
}
# From left to right in the game's space, then the broken wall.
transitions.cluster_order = [1, 6, 3, 5, 2, 0, 4]
