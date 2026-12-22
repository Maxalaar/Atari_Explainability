"""Space Invaders, the surrogate policies of the manuscript's architecture (Clustering_Agent_Latent_Space,
configurations/experimentation/po8pynhx3/atari/space_invaders.py), everything else as in space_invaders.py: does the
architecture explain the gap with the manuscript's latent space metrics? In surrogate_policies/manuscript_architecture/.
"""

from atari_protocol import atari_configuration
from torch import nn

space_invaders_manuscript_architecture = atari_configuration('space_invaders')
surrogate = space_invaders_manuscript_architecture.surrogate_policy_training_configuration
surrogate.training_name = 'manuscript_architecture'
surrogate.configuration_cnn = [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)]
surrogate.configuration_hidden_layers = [128]
surrogate.activation_function_class = nn.LeakyReLU
