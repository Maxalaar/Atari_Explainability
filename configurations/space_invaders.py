"""Space Invaders. Its initial policy, base/version_1: base/version_0 (40 M steps, the former budget) continued to the
protocol's 75 M steps (the user's choice, 2026-12-23): started from the weights of version_0's last checkpoint (48,
40 M steps), trained for the 35 M steps left; version_0 and everything made from it kept."""

from atari_protocol import TRAINING_STEPS, atari_configuration

CONTINUED_STEPS = 40_000_000

space_invaders = atari_configuration('space_invaders')
space_invaders.training_version = 1
reinforcement_learning = space_invaders.reinforcement_learning_configuration
reinforcement_learning.initialization_checkpoint_path = next(
    space_invaders.training_path(0).glob('PPO_*/checkpoint_000048'), None)
reinforcement_learning.stopping_criterion = {
    'env_runners/num_env_steps_sampled_lifetime': TRAINING_STEPS - CONTINUED_STEPS}

# Cluster transitions: representation 5 (dense 512), 6 clusters, surrogate policy 0 (the protocol's rule). Names given
# on 2026-12-27 from each cluster's images and from measures on the renderings dataset (6 940 steps, its colours): the
# aliens left (share of a full formation), the shields left, the mothership's presence. Medians: cluster 5 1.00 of the
# aliens and of the shields; 1 0.91 and 0.90; 0 0.59 and 0.82, the mothership in 48 % of its steps; 2 0.28, no shield;
# 3 0.17, no shield; 4 0.06, no shield. Every game starts in cluster 5; a wave cleared goes from 4 back to 5 (15 %).
transitions = space_invaders.cluster_transitions_configuration
transitions.cluster_names = {
    0: 'Half the wave left, mothership',
    1: 'Early wave, shields intact',
    2: 'A quarter of the wave left',
    3: 'A sixth of the wave left',
    4: 'Last aliens of the wave',
    5: 'New wave, full formation',
}
# The progress of a wave.
transitions.cluster_order = [5, 1, 0, 2, 3, 4]
