"""Networks of experts, of which only a few run at a time, and teams of learners that take turns."""

from ._growth import SpecialisingExperts
from ._network import ExpertNetwork
from ._routes import TrainingRoute
from ._team import ExpertTeam

__all__ = ["ExpertNetwork", "ExpertTeam", "SpecialisingExperts", "TrainingRoute"]
