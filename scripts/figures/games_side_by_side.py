"""What the figures of the three games side by side share (labels in French: the notes for discussion)."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from maxalaar_explainability.clustering_agent_representation.latent_space_analysis.figure_style import TEXT
from maxalaar_explainability.configuration import ExplainabilityExperimentationConfiguration
from maxalaar_reinforcement_learning.utilities.save.get_configuration_class import get_configuration_class

GAMES = {'space_invaders': 'Space Invaders', 'breakout': 'Breakout', 'mario_bros': 'Mario Bros'}
NETWORKS = {'surrogate_policies': 'Réseau entraîné', 'untrained_networks': 'Réseau non entraîné'}
FIGURES = Path('documentation/figures/three_games')


def read_configurations() -> dict[str, ExplainabilityExperimentationConfiguration]:
    return {game: get_configuration_class(f'configurations/{game}.py') for game in GAMES}


def read_summary(analysis_path: Path) -> dict:
    return json.loads((analysis_path / 'summary.json').read_text())


def save_figure(report: str, figure, title: str, name: str, legend_axis=None, legend_columns: int = 3) -> None:
    """The title, the legend below (that of legend_axis), documentation/figures/three_games/<report>/<name>.pdf and .png
    (report: the one of documentation/reports/ that the figure is for)."""
    figure.suptitle(title, x=0.01, ha='left', fontsize=14, color=TEXT)
    figure.tight_layout()
    if legend_axis is not None:
        handles, labels = legend_axis.get_legend_handles_labels()
        figure.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.03, 0.0), ncol=legend_columns, frameon=False,
                      fontsize=11)
    folder = FIGURES / report
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / f'{name}.pdf', metadata={'CreationDate': None}, bbox_inches='tight')
    figure.savefig(folder / f'{name}.png', dpi=130, bbox_inches='tight')
    plt.close(figure)
