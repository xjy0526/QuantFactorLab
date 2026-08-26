"""Linear and nonlinear multi-factor models."""

from quantfactorlab.models.baseline import EqualWeightAlphaModel, calculate_prediction_metrics, prepare_model_data
from quantfactorlab.models.linear import RidgeAlphaModel, train_ridge_model
from quantfactorlab.models.nonlinear import NonlinearAlphaModel, train_multifactor_models, train_nonlinear_model
from quantfactorlab.models.protocol import AlphaModel
from quantfactorlab.models.evaluation import evaluate_models_on_common_universe
from quantfactorlab.models.walk_forward import generate_walk_forward_folds, run_walk_forward_models

__all__ = [
    "AlphaModel",
    "EqualWeightAlphaModel",
    "NonlinearAlphaModel",
    "RidgeAlphaModel",
    "evaluate_models_on_common_universe",
    "generate_walk_forward_folds",
    "run_walk_forward_models",
    "calculate_prediction_metrics",
    "prepare_model_data",
    "train_multifactor_models",
    "train_nonlinear_model",
    "train_ridge_model",
]
