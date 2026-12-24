"""What is really so, and how sure that is.

Estimators keep a belief about what cannot be seen: predict() moves it on,
correct() takes in an observation, and belief() says what it is. The rest
tells how far an error can be trusted: how noisy each feature is, whether
something has changed for good, and how uncertain the parts of a system are.
least_squares() fits a linear map of least norm, and RidgeLearner one that
keeps learning from new rows.
"""

from ._changes import Change, ChangeDetector
from ._estimators import Belief, CategoricalFilter, Estimator, ExtendedKalmanFilter, KalmanFilter, MixtureEstimator
from ._least_squares import least_squares
from ._noise import NoiseEstimate
from ._particles import ParticleFilter, ParticleWalk
from ._ridge_learner import Cancellation, RidgeCancelled, RidgeError, RidgeLearner, Rounding
from ._uncertainty import Calibration, UncertaintyReport, disagreement

__all__ = [
    "Belief", "Calibration", "Cancellation", "CategoricalFilter", "Change", "ChangeDetector", "Estimator", "ExtendedKalmanFilter",
    "KalmanFilter", "MixtureEstimator", "NoiseEstimate", "ParticleFilter", "ParticleWalk", "RidgeCancelled",
    "RidgeError", "RidgeLearner", "Rounding", "UncertaintyReport", "disagreement", "least_squares",
]
