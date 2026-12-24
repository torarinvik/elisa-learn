"""Dense FP32 latent-equilibrium reference operations."""

# The networks come first, as whatever teaches them loads the library's side of them.
from ._network import MultilayerGLE, _adam_count
from ._credit import LoopTrainer, RowTrainer, SignalTrainer, SlowCopy
from ._gpu_training._examples import DeviceExamples
from ._gpu_training._pause import BlockMemory, BlockPause
from ._build import build_fingerprint
from ._device_chunk import DeviceChunk
from ._devices import available_devices, device_count
from ._data._datasets import (final_rates, folds, mean_rates, present, rescale, sequence_batches, split, standardize,
                              unstandardize)
from ._held_out_score import HeldOutScore
from ._history import FitHistory
from ._layers import (DenseGLE, _ACTIVATIONS, _MODEL_FIELDS, _MODEL_PARTS, _borrowed, _cpu_backend, _frozen_rates,
                      _host_parts, _layer_checkpoint, _record, _sequence_buffer)
from ._metrics import (accuracy, balanced_accuracy, class_scores, confusion_matrix, cross_entropy, one_hot,
                       predicted_labels, roc_auc, top_k_accuracy)
from ._regression_metrics import mean_absolute_error, mean_squared_error, r2_score
from ._data._sample_sets import SampleScale, SampleSet
from ._data._tables import encode_labels, read_csv
from ._data._toy_datasets import spirals, two_moons
from ._schedules import (cosine_decay, cosine_restarts, exponential_decay, linear_decay, reduce_on_plateau,
                         step_decay, warmup)
from ._workflow import NetworkWorkflow
from ._population import GLEPopulation
from ._population_fit import PopulationFitting
from ._two_layer import TwoLayerGLE
from ._planning import (ContingentDecision, ContingentPlan, ContingentSuccessorPlanner, ObservationBranch,
                        ObservationOutcome, PlannedSuccessor, SuccessorPlanner)
from ._prediction import (AdaptiveForecast, ContextBelief, EncodedOutcomes, OutcomeReplay, OutcomeSuccessor, ReplayBatches,
                          SuccessorAdapter, SuccessorContextFilter, SuccessorEvent, SuccessorPredictor, SuccessorReplay,
                          SuccessorSnapshot)
from ._reward import (ActionDecision, ActorCritic, BatchActorCritic, Critic, EnvironmentTurn, NativeEnvironment,
                      PolicyReport, PolicyTrainer, PythonEnvironment, QuantileCritic, RecordedEnvironment)

__all__ = [
    "ActionDecision", "ActorCritic", "AdaptiveForecast", "BatchActorCritic", "BlockMemory", "BlockPause",
    "ContextBelief", "ContingentDecision", "ContingentPlan", "ContingentSuccessorPlanner", "Critic",
    "DenseGLE", "DeviceChunk", "DeviceExamples", "EncodedOutcomes", "EnvironmentTurn", "FitHistory",
    "GLEPopulation", "HeldOutScore", "LoopTrainer", "MultilayerGLE", "NativeEnvironment", "ObservationBranch",
    "ObservationOutcome", "OutcomeReplay", "OutcomeSuccessor", "PlannedSuccessor", "PolicyReport",
    "PolicyTrainer", "PopulationFitting", "PythonEnvironment", "QuantileCritic", "RecordedEnvironment",
    "ReplayBatches", "RowTrainer", "SampleScale", "SampleSet", "SignalTrainer", "SlowCopy", "SuccessorAdapter", "SuccessorContextFilter",
    "SuccessorEvent", "SuccessorPlanner", "SuccessorPredictor", "SuccessorReplay", "SuccessorSnapshot",
    "TwoLayerGLE", "accuracy", "available_devices", "balanced_accuracy", "build_fingerprint", "class_scores",
    "confusion_matrix", "cosine_decay", "cosine_restarts", "cross_entropy", "device_count", "encode_labels",
    "exponential_decay", "final_rates", "folds", "linear_decay", "mean_absolute_error", "mean_rates",
    "mean_squared_error", "one_hot", "predicted_labels", "present", "r2_score", "read_csv",
    "reduce_on_plateau", "rescale", "roc_auc", "sequence_batches", "spirals", "split", "standardize",
    "step_decay", "top_k_accuracy", "two_moons", "unstandardize", "warmup",
]
