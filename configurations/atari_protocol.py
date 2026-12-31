"""The protocol shared by the six Atari games of the thesis: the same environment settings, the same PPO and the same
network for the initial and the surrogate policies in every game (manuscript, chapter "Experiments"; changes in
documentation/experiments.md). A game's configuration file, beside this one, only names its game; it imports this
file by its name (get_configuration_class puts the configurations' folder on the path).

Rewards: multiplied for learning by a constant chosen per game (REWARD_SCALE_FACTORS), so that the usual ones are
of the order of 1; a positive constant keeps the optimal policy. The game's own score elsewhere."""

import numpy as np
from maxalaar_explainability.configuration import ExplainabilityExperimentationConfiguration
from maxalaar_reinforcement_learning.architectures.cnn_ppo import CnnPPO
from torch import nn

# Name of the configuration -> name of the game in the Arcade Learning Environment.
GAMES = {
    'breakout': 'Breakout-v5',
    'mario_bros': 'MarioBros-v5',
    'ms_pacman': 'MsPacman-v5',
    'pong': 'Pong-v5',
    'space_invaders': 'SpaceInvaders-v5',
    'surround': 'Surround-v5',
}

# The actions of each game (the Arcade Learning Environment's minimal action set, get_action_meanings), by index.
ACTION_NAMES = {
    'breakout': ['NOOP', 'FIRE', 'RIGHT', 'LEFT'],
    'mario_bros': ['NOOP', 'FIRE', 'UP', 'RIGHT', 'LEFT', 'DOWN', 'UPRIGHT', 'UPLEFT', 'DOWNRIGHT', 'DOWNLEFT',
                   'UPFIRE', 'RIGHTFIRE', 'LEFTFIRE', 'DOWNFIRE', 'UPRIGHTFIRE', 'UPLEFTFIRE', 'DOWNRIGHTFIRE',
                   'DOWNLEFTFIRE'],
    'ms_pacman': ['NOOP', 'UP', 'RIGHT', 'LEFT', 'DOWN', 'UPRIGHT', 'UPLEFT', 'DOWNRIGHT', 'DOWNLEFT'],
    'pong': ['NOOP', 'FIRE', 'RIGHT', 'LEFT', 'RIGHTFIRE', 'LEFTFIRE'],
    'space_invaders': ['NOOP', 'FIRE', 'RIGHT', 'LEFT', 'RIGHTFIRE', 'LEFTFIRE'],
    'surround': ['NOOP', 'UP', 'RIGHT', 'LEFT', 'DOWN'],
}

# Reward scale factor of the learning, per game: the manuscript's (Breakout had none in the thesis's run; 0.05 as
# in its other Breakout configuration). Points per event: Space Invaders 5 to 30 an alien, 50 to 300 the mothership;
# Pong 1; Breakout 1 to 7 a brick; Surround 1; Ms. Pac-Man 10 a pellet, up to 5000 a fruit; Mario Bros 10 to 800.
REWARD_SCALE_FACTORS = {
    'breakout': 0.05,
    'mario_bros': 0.001,
    'ms_pacman': 0.001,
    'pong': 0.05,
    'space_invaders': 0.05,
    'surround': 0.1,
}

# The network of every policy, the initial one (PPO, its actor) and the surrogate ones, in every game: the largest of
# the thesis's surrogate networks (its Breakout, Mario Bros, Ms. Pac-Man and Surround ones; the user's choice,
# 2026-12-22): convolutions (out channels, kernel, stride), no padding, then dense layers of 512, 256 and 128 units,
# LeakyReLU, no normalization. On 64 x 64 frames, the representations analysed: 16 x 31 x 31, 32 x 14 x 14,
# 64 x 6 x 6, 128 x 2 x 2, then 512, 256, 128 (the manuscript's depths 1 to 4 and 6 to 8: it counted Flatten as its
# depth 5).
CNN = [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)]
HIDDEN_LAYERS = [512, 256, 128]
ACTIVATION = nn.LeakyReLU
REPRESENTATION_NAMES = ['conv 1', 'conv 2', 'conv 3', 'conv 4', 'dense 512', 'dense 256', 'dense 128']

# Environment steps of the training of the initial policy (one step: frameskip frames), the same in every game: the
# thesis's Space Invaders budget (75.4 M steps); 40 M gave a policy playing about 1.45 times worse than the thesis's,
# whose representations abstracted less (documentation/experiments.md, 2026-12-23; the user's choice).
TRAINING_STEPS = 75_000_000


def environment_configuration(name: str) -> dict:
    """The manuscript's observations and dynamics: 64 x 64 grayscale frames, 4 stacked, a decision every 5 frames,
    sticky actions of probability 0.05. For learning: one life per episode and the game's reward scale factor."""
    return {
        'game_name': GAMES[name],
        'repeat_action_probability': 0.05,
        'frameskip': 5,
        'resize_observation_shape': (64, 64),
        'convert_to_grayscale': True,
        'frame_stack_len': 4,
        'normalize_observation': True,
        'observation_numpy_type': np.float16,
        'use_life_equal_episode': True,
        'reward_scale_factor': REWARD_SCALE_FACTORS[name],
    }


# The dataset and the evaluation play whole games and count the game's own score.
WHOLE_GAME = {'use_life_equal_episode': False, 'reward_scale_factor': 1.0}


def atari_configuration(name: str) -> ExplainabilityExperimentationConfiguration:
    configuration = ExplainabilityExperimentationConfiguration(
        experimentation_name=name,
        environment_name='AtariRllib',
        environment_configuration=environment_configuration(name),
    )
    if not hasattr(configuration, 'cluster_exchanges_configuration'):
        raise RuntimeError('Maxalaar_Explainability must be on its branch experimental: run '
                           '`git checkout experimental` in ../Maxalaar_Explainability.')

    # Initial policy: PPO with the usual settings for Atari (Huang et al. 2022, "The 37 implementation details of
    # proximal policy optimization", CleanRL's ppo_atari), but 64 environments of 128 steps per update: 16 processes
    # x 4 environments (benchmark of 2026-12-21 on this machine: about 4100 steps per second, 1.66 times 8 x 2; 18 x 4
    # only 4 % faster). Minibatches of 512 and 4 epochs: as many gradient steps per environment step as with 16
    # environments.
    reinforcement_learning = configuration.reinforcement_learning_configuration
    reinforcement_learning.algorithm_name = 'PPO'
    reinforcement_learning.architecture = CnnPPO
    reinforcement_learning.architecture_configuration = {
        # The convolutions are shared by the actor and the critic.
        'configuration_cnn': CNN,
        'configuration_hidden_layers': HIDDEN_LAYERS,
        'activation_function_class': ACTIVATION,
        'use_share_cnn': True,
    }
    reinforcement_learning.number_environment_runners = 16
    reinforcement_learning.number_environment_per_environment_runners = 4
    reinforcement_learning.number_cpus_per_environment_runners = 1
    reinforcement_learning.rollout_fragment_length = 128
    reinforcement_learning.train_batch_size = 16 * 4 * 128
    reinforcement_learning.minibatch_size = 512
    reinforcement_learning.number_epochs = 4
    reinforcement_learning.gamma = 0.99
    reinforcement_learning.lambda_gae = 0.95
    reinforcement_learning.learning_rate = 1e-4  # constant (the user's choice, 2026-12-21)
    reinforcement_learning.clip_policy_parameter = 0.1
    reinforcement_learning.clip_value_function_parameter = 10.0
    reinforcement_learning.value_function_loss_coefficient = 0.5
    reinforcement_learning.entropy_coefficient = 0.01
    reinforcement_learning.use_kullback_leibler_loss = False
    reinforcement_learning.gradient_clip = 0.5
    reinforcement_learning.gradient_clip_by = 'global_norm'
    reinforcement_learning.compress_observations = True
    reinforcement_learning.number_learners = 0
    reinforcement_learning.number_gpus_per_learner = 1
    reinforcement_learning.evaluation_interval = 100
    # 50 episodes on 2 runners (about 13 s every 100 iterations, +6 %): 10 were too few to pick the best checkpoint
    # (Space Invaders, base/version_1: 4 to 33 from one evaluation to the next; the user's choice, 2026-12-23).
    reinforcement_learning.evaluation_num_environment_runners = 2
    reinforcement_learning.evaluation_duration = 50
    reinforcement_learning.checkpoint_frequency = 100
    # The initial policy: the best checkpoint by the evaluation's return (50 episodes every 100 iterations, the
    # training's environment), as in the thesis (the user's choice, 2026-12-23: the last one was a mistake); the 10
    # best kept (since Maxalaar_Reinforcement_Learning's report_checkpoint_score, 2026-12-23: before, Tune did not
    # find the nested score and kept the 10 last). Each checkpoint (every 100 iterations) has the evaluation of its
    # own iteration.
    reinforcement_learning.number_checkpoint_to_keep = 10
    reinforcement_learning.checkpoint_score_attribute = 'evaluation/env_runners/episode_return_mean'
    reinforcement_learning.checkpoint_score_order = 'max'
    reinforcement_learning.stopping_criterion = {'env_runners/num_env_steps_sampled_lifetime': TRAINING_STEPS}

    # Videos of the initial policy (the library's scripts/record_videos.py): whole games, the game's rendering.
    videos = configuration.video_episodes_generation_configuration
    videos.minimal_number_videos = 30
    videos.environment_configuration = WHOLE_GAME
    # The actions sampled, as in the datasets (2026-12-29): with the most likely ones, Breakout's policy may never serve
    # the ball again after losing it (a frozen screen, so the same action for ever): 7 videos of 18 lasted 30 minutes.
    videos.explore = True

    # Trajectory datasets of the initial policy, on whole games.
    dataset = configuration.trajectory_dataset_configuration
    # 3 M steps (1 M until 2026-12-23): Space Invaders' policy of 75 M steps, harder to imitate, was reconstructed at
    # 0.76 only from 1 M (the surrogate policies overfitted); the user's choice.
    dataset.number_steps = 3_000_000
    dataset.number_environments = 16
    dataset.environment_configuration_overrides = WHOLE_GAME
    renderings = configuration.rendering_dataset_configuration
    renderings.number_steps = 5_000
    renderings.number_environments = 4
    renderings.environment_configuration_overrides = WHOLE_GAME

    # Other games, for the cluster exchanges (2026-12-30): about 250.
    unseen = configuration.unseen_dataset_configuration
    unseen.number_steps = 300_000
    unseen.number_environments = 6
    unseen.environment_configuration_overrides = WHOLE_GAME

    # Surrogate policies: the network of the initial policy (the user's choice, 2026-12-21), in every game.
    surrogate = configuration.surrogate_policy_training_configuration
    surrogate.number_surrogate_policies = 3
    surrogate.configuration_cnn = CNN
    surrogate.configuration_hidden_layers = HIDDEN_LAYERS
    surrogate.activation_function_class = ACTIVATION
    surrogate.learning_rate = 1e-4
    surrogate.batch_size = 2048
    # Blocks of half the graphics processor's free memory (0.8, the library's default, until 2026-12-23): with 3 M
    # steps (12.4 GB, read in blocks), a block of 5 GB left too little room for the network on 8 GB (out of memory).
    surrogate.data_device_memory_fraction = 0.5
    # At most 500 epochs, early stopping after 50 (300 and 30 until 2026-12-23: two of three surrogate policies of
    # Space Invaders' 75 M steps policy still improved at 300); 30 had replaced 10, with which the validation loss
    # still fell when the early stopping ended them (2026-12-22: behavior reconstruction 0.87). The user's choices.
    surrogate.maximum_epochs = 500
    surrogate.early_stopping_patience = 50
    # A checkpoint every 10 epochs, all kept (about 0.5 GB a game), for the metrics over the training of the surrogate
    # policies (Maxalaar_Explainability's scripts/analyse_latent_space_over_training.py; the user's choice, 2026-12-24:
    # whether the adjusted clustering universality rises with the training).
    surrogate.checkpoint_every_number_epochs = 10

    # Behavior reconstruction: 100 whole games, scored by the game.
    evaluation = configuration.surrogate_policy_evaluation_configuration
    evaluation.number_episodes = 100
    evaluation.number_environments = 16
    evaluation.environment_configuration_overrides = WHOLE_GAME

    # Clustering of the latent spaces: 20 000 observations, k-means for K from 2 to 20, every representation; made once,
    # read by every analysis below.
    clustering = configuration.clustering_configuration
    clustering.number_observations = 20_000
    clustering.numbers_clusters = list(range(2, 21))
    # The deep latent space too (every layer side by side, each of the same weight; the user's choice, 2026-12-24):
    # whether concepts spread over several layers cluster better than in the best one.
    clustering.deep_latent_space = True

    # Cluster metrics: CU, AS, ACU, and pictures of the clusters.
    metrics = configuration.cluster_metrics_configuration
    metrics.numbers_clusters_with_images = [2, 3, 4, 5, 6, 8, 10]
    metrics.number_images_per_cluster = 10

    # Cluster transitions (the user's choices, 2026-12-27): the clustering of surrogate policy 0, in the representation
    # of highest mean ACU, with its number of clusters of highest ACU from 4 on; a game's file may set them, and the
    # names of its clusters once looked at.
    transitions = configuration.cluster_transitions_configuration
    transitions.surrogate_policy = 0
    transitions.minimum_number_clusters = 4
    transitions.action_names = ACTION_NAMES[name]

    # Cluster links (the user's choice, 2026-12-29): the clusters of each layer against the next one's.
    configuration.cluster_links_configuration.representation_names = REPRESENTATION_NAMES
    perturbations = configuration.cluster_perturbations_configuration
    perturbations.representation_names = REPRESENTATION_NAMES
    # version_0 of the results: 4 000 clustered observations, white noise from 0.1; version_1 (2026-12-30): the 20 000,
    # 3 draws, from 0.01 (no threshold at small noises), the shaped noise; version_2: these settings, on unseen games,
    # the noise outside the layer and the actions.
    perturbations.unseen_observations = True
    perturbations.number_observations = 20_000
    perturbations.noise_amplitudes = [0.1, 0.25, 0.5, 1.0]
    perturbations.noise_amplitude_shown = 0.1
    configuration.cluster_exchanges_configuration.representation_names = REPRESENTATION_NAMES
    return configuration
