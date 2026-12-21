from pathlib import Path

import pytest
from atari_protocol import GAMES, REWARD_SCALE_FACTORS
from maxalaar_reinforcement_learning.training.build_algorithm_configuration import build_algorithm_configuration
from maxalaar_reinforcement_learning.utilities.save.get_configuration_class import get_configuration_class

CONFIGURATIONS = Path(__file__).resolve().parents[1] / 'configurations'


def load(name: str):
    return get_configuration_class(str(CONFIGURATIONS / f'{name}.py'))


@pytest.mark.parametrize('name', sorted(GAMES))
def test_each_game_configuration_loads_and_names_its_game(name):
    configuration = load(name)
    assert configuration.environment_configuration['game_name'] == GAMES[name]
    assert configuration.experimentation_storage_path.name == name


def test_every_game_has_the_same_protocol_but_its_game_and_reward_scale():
    """The same environment settings, PPO and surrogate architecture in every game (the thesis's were not)."""
    configurations = [load(name) for name in sorted(GAMES)]

    def protocol(configuration):
        environment = {key: value for key, value in configuration.environment_configuration.items()
                       if key not in ('game_name', 'reward_scale_factor')}
        reinforcement_learning = configuration.reinforcement_learning_configuration
        surrogate = configuration.surrogate_policy_training_configuration
        return (
            repr(environment),
            reinforcement_learning.architecture, repr(reinforcement_learning.architecture_configuration),
            reinforcement_learning.learning_rate, reinforcement_learning.train_batch_size,
            surrogate.configuration_cnn, surrogate.configuration_hidden_layers, surrogate.activation_function_class,
        )

    assert len({repr(protocol(configuration)) for configuration in configurations}) == 1


def test_the_ppo_configuration_is_valid_for_rllib():
    """RLlib accepts the settings (the learning rate schedule among them) on the Space Invaders observations."""
    configuration = load('space_invaders')
    _, algorithm_configuration = build_algorithm_configuration(configuration)
    algorithm_configuration.validate()
    assert algorithm_configuration.lr == 1e-4
    assert algorithm_configuration.use_kl_loss is False


@pytest.mark.parametrize('name', sorted(GAMES))
def test_rewards_are_scaled_for_learning_and_whole_scores_elsewhere(name):
    """Learning: the game's constant factor, no clipping to the sign; datasets and evaluation: the game's score."""
    configuration = load(name)
    environment = configuration.environment_configuration
    assert environment['reward_scale_factor'] == REWARD_SCALE_FACTORS[name] > 0
    assert 'clip_reward' not in environment
    for overrides in (configuration.trajectory_dataset_configuration.environment_configuration_overrides,
                      configuration.surrogate_policy_evaluation_configuration.environment_configuration_overrides):
        assert overrides['reward_scale_factor'] == 1.0


def test_space_invaders_rewards_are_the_points_times_the_factor():
    """The environment really multiplies the points (multiples of 5: an alien 5 to 30, the mothership 50 to 300), not
    their sign."""
    from maxalaar_reinforcement_learning.environments.atari.atari import Atari

    environment = Atari(load('space_invaders').environment_configuration)
    environment.reset(seed=0)
    rewards = set()
    for _ in range(3000):
        _, reward, terminated, truncated, _ = environment.step(environment.action_space.sample())
        rewards.add(round(float(reward), 6))
        if terminated or truncated:
            environment.reset()
    environment.close()
    nonzero = rewards - {0.0}
    assert nonzero and all(reward > 0 and abs(reward / 0.25 - round(reward / 0.25)) < 1e-4 for reward in nonzero)
    assert max(nonzero) > 0.25  # not the sign: an alien above the bottom row is worth more than 5 points


def test_the_surrogate_policies_have_the_network_of_the_initial_policy():
    configuration = load('space_invaders')
    initial = configuration.reinforcement_learning_configuration.architecture_configuration
    surrogate = configuration.surrogate_policy_training_configuration
    assert surrogate.configuration_cnn == initial['configuration_cnn']
    assert surrogate.configuration_hidden_layers == initial['configuration_hidden_layers']
    assert surrogate.activation_function_class is initial['activation_function_class']
