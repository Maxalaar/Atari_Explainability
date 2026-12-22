"""Breakout. The Arcade Learning Environment's documented bug (openai/gym #833): after 65 535 frames the game no longer
accepts FIRE and the ball is no longer served; with a frameskip of 5, near step 13 100, before the environment's own
limit of 108 000 frames. The dataset's and the evaluation's episodes are cut at 13 000 steps."""

from atari_protocol import atari_configuration

MAXIMUM_EPISODE_STEPS = 13_000

breakout = atari_configuration('breakout')
breakout.trajectory_dataset_configuration.maximum_episode_steps = MAXIMUM_EPISODE_STEPS
breakout.rendering_dataset_configuration.maximum_episode_steps = MAXIMUM_EPISODE_STEPS
breakout.surrogate_policy_evaluation_configuration.maximum_episode_steps = MAXIMUM_EPISODE_STEPS
