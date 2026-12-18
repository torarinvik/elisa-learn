"""How freely weights may change: keeping what was learned, and learning on."""

from ._adapters import ContextAdapters
from ._capacity import AdaptiveCapacity, resized
from ._controls import Controls
from ._feature_gates import FeatureGates
from ._importance import Importance, PathImportance, Protection
from ._neurons import NeuronPlasticity, TraceTimescales
from ._regulator import LearnedPlasticity, PlasticityRegulator
from ._rehearsal import Rehearsal

__all__ = [
    "AdaptiveCapacity", "ContextAdapters", "Controls", "FeatureGates", "Importance", "LearnedPlasticity",
    "NeuronPlasticity", "PathImportance", "PlasticityRegulator", "Protection", "Rehearsal", "TraceTimescales",
    "resized",
]
