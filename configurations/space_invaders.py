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
