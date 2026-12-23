"""What a network should learn to say, and what its inner representation should be like.

Every objective turns rates into signals: how much better things would be for
a little more of each rate. SignalTrainer teaches from them, and so does
everything else in this package that takes signals.
"""

from ._collection import Objectives
from ._local import LocalObjective
from ._measures import Representation, measure
from ._outcomes import (ChoiceLikelihood, MixtureLikelihood, NormalLikelihood, QuantileError, SquaredError,
                        YesNoLikelihood, probabilities, variances)
from ._representations import (Consequences, CosineContrast, Decorrelation, DistanceContrast, Invariance,
                               Recognition, Sparsity, TripletContrast, VarianceFloor)
from ._teaching import teach

__all__ = [
    "ChoiceLikelihood", "Consequences", "CosineContrast", "Decorrelation", "DistanceContrast", "Invariance",
    "LocalObjective", "MixtureLikelihood", "NormalLikelihood", "Objectives", "QuantileError", "Recognition",
    "Representation", "Sparsity", "SquaredError", "TripletContrast", "VarianceFloor", "YesNoLikelihood", "measure",
    "probabilities", "teach", "variances",
]
