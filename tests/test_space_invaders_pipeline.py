"""The whole pipeline on Space Invaders with small settings: a few PPO iterations, small datasets, two surrogate
policies of the real architecture, short evaluation and analysis. Several minutes: pytest -m slow."""

import os
from pathlib import Path

import pytest
import ray
from atari_protocol import atari_configuration
from maxalaar_explainability.clustering_agent_representation.evaluation.evaluate_surrogate_policies import (
    evaluate_surrogate_policies,
)
from maxalaar_explainability.clustering_agent_representation.latent_space_analysis.cluster_metrics.analyse_cluster_metrics import (  # noqa: E501
    analyse_cluster_metrics,
)
from maxalaar_explainability.clustering_agent_representation.surrogate_policy.train_surrogate_policies import (
    train_surrogate_policies,
)
from maxalaar_explainability.dataset.generate_trajectory_dataset import generate_trajectory_dataset
from maxalaar_explainability.dataset.trajectory_files import column_shapes, episode_files
from maxalaar_reinforcement_learning.environments.register_environments import register_environments
from maxalaar_reinforcement_learning.training.run_training import create_training_version, start_training
from maxalaar_reinforcement_learning.utilities.initialize_ray import initialize_ray


@pytest.mark.slow
def test_space_invaders_pipeline(tmp_path: Path):
    previous_directory = os.getcwd()
    os.chdir(tmp_path)
    try:
        configuration = atari_configuration('space_invaders')
        reinforcement_learning = configuration.reinforcement_learning_configuration
        reinforcement_learning.number_environment_runners = 2
        reinforcement_learning.number_environment_per_environment_runners = 1
        reinforcement_learning.train_batch_size = 256
        reinforcement_learning.minibatch_size = 128
        reinforcement_learning.evaluation_interval = 2
        reinforcement_learning.checkpoint_frequency = 2
        reinforcement_learning.stopping_criterion = {'training_iteration': 2}

        configuration.trajectory_dataset_configuration.number_steps = 1_500
        configuration.trajectory_dataset_configuration.number_environments = 4
        configuration.trajectory_dataset_configuration.maximum_episode_steps = 500
        configuration.rendering_dataset_configuration.number_steps = 200
        configuration.rendering_dataset_configuration.number_environments = 2
        configuration.rendering_dataset_configuration.maximum_episode_steps = 200
        surrogate = configuration.surrogate_policy_training_configuration
        surrogate.number_surrogate_policies = 2
        surrogate.maximum_epochs = 1
        surrogate.batch_size = 256
        surrogate.validation_fraction = 0.2
        evaluation = configuration.surrogate_policy_evaluation_configuration
        evaluation.number_episodes = 2
        evaluation.number_environments = 2
        evaluation.maximum_episode_steps = 300
        clustering = configuration.clustering_configuration
        clustering.number_observations = 1_000
        clustering.numbers_clusters = [2, 3]
        clustering.representations = [1, 3, 4]
        clustering.k_means_number_initializations = 2
        clustering.deep_latent_space = False
        metrics = configuration.cluster_metrics_configuration
        metrics.numbers_clusters_with_images = [3]
        metrics.number_rendering_observations = 100

        initialize_ray(configuration)
        try:
            register_environments()
            assert start_training(configuration, create_training_version(configuration)).error is None
        finally:
            ray.shutdown()

        observations = generate_trajectory_dataset(configuration, configuration.trajectory_dataset_configuration)
        assert column_shapes(episode_files(observations)[0])['observations'] == [4, 64, 64]
        generate_trajectory_dataset(configuration, configuration.rendering_dataset_configuration)
        train_surrogate_policies(configuration)
        evaluation_result = evaluate_surrogate_policies(configuration)
        assert len(evaluation_result['surrogate_policy_returns']) == 2
        result = analyse_cluster_metrics(configuration)
        assert set(result['representations']) == {'1', '3', '4'}
        assert result['representations']['1']['dimension'] == 32 * 15 * 15
    finally:
        os.chdir(previous_directory)
