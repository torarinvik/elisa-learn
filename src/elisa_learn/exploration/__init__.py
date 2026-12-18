"""Finding out what is worth finding out.

Everything here is built so that noise nobody can learn to predict, such as
a screen of static, does not stay interesting.
"""

from ._adaptive import ExplorationRate
from ._bandits import UCB, Bandit, Decision, LinearBandit, ThompsonSampling, Tuner
from ._curiosity import IntrinsicReward
from ._horizons import HorizonChooser
from ._information import expected_information, gaussian_information, plan_information
from ._progress import LearningProgress

__all__ = [
    "Bandit", "Decision", "ExplorationRate", "HorizonChooser", "IntrinsicReward", "LearningProgress", "LinearBandit",
    "ThompsonSampling", "Tuner", "UCB", "expected_information", "gaussian_information", "plan_information",
]
