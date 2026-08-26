"""Ridge linear multi-factor model."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from quantfactorlab.config import Config, ModelResult
from quantfactorlab.exceptions import ModelTrainingError
from quantfactorlab.models.base import _pick_best_model_candidate, calculate_prediction_metrics
from quantfactorlab.models.protocol import (
    prediction_frame,
    prediction_scores,
    validate_feature_matrix,
    write_model_metadata,
)


class RidgeAlphaModel:
    """Validation-selected Ridge model implementing the AlphaModel protocol."""

    model_name = "ridge"
    model_version = "1.0.0"

    def __init__(self, config: Config, run_id: str | None = None) -> None:
        self.config = config
        self.run_id = run_id or str(config.run_id or "manual")
        self.feature_names: list[str] = []
        self.estimator: Any = None
        self.selected_params: Mapping[str, Any] = {}
        self.validation_metrics = pd.Series(dtype=object)
        self.fit_seconds = 0.0

    def validate_input(self, X: pd.DataFrame, y: pd.Series | None = None) -> None:
        """Validate finite features and exact fitted feature order."""

        validate_feature_matrix(X, self.feature_names or None, y)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | None = None,
        X_valid: pd.DataFrame | None = None,
        y_valid: pd.Series | None = None,
    ) -> "RidgeAlphaModel":
        """Fit candidates on train only and select alpha on validation only."""

        from sklearn.linear_model import Ridge

        if y is None:
            raise ModelTrainingError("RidgeAlphaModel requires a training target.")
        validate_feature_matrix(X, y=y)
        self.feature_names = list(X.columns)
        if X_valid is None or X_valid.empty or y_valid is None or y_valid.empty:
            raise ModelTrainingError("RidgeAlphaModel requires a non-empty validation set for alpha selection.")
        self.validate_input(X_valid, y_valid)
        eval_X = X_valid
        eval_y = y_valid
        eval_split = "valid"
        started = time.perf_counter()
        candidates: list[tuple[Mapping[str, Any], Any, pd.Series]] = []
        for alpha in self.config.ridge_alpha_grid:
            estimator = Ridge(alpha=alpha, random_state=self.config.random_state)
            estimator.fit(X, y)
            scores = pd.Series(estimator.predict(eval_X), index=eval_X.index, name="linear_score")
            metrics = calculate_prediction_metrics(scores, eval_y, self.config, "linear", eval_split)
            candidates.append(({"alpha": alpha}, estimator, metrics))
        self.selected_params, self.estimator, self.validation_metrics = _pick_best_model_candidate(candidates)
        self.fit_seconds = time.perf_counter() - started
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return canonical long-form Ridge scores."""

        if self.estimator is None:
            raise RuntimeError("RidgeAlphaModel must be fitted before predict.")
        self.validate_input(X)
        return prediction_frame(
            self.estimator.predict(X[self.feature_names]),
            X.index,
            model_name=self.model_name,
            model_version=self.model_version,
            run_id=self.run_id,
        )

    def get_feature_importance(self) -> pd.DataFrame:
        """Return coefficients; inputs are daily cross-sectional standardized factors."""

        if self.estimator is None:
            raise RuntimeError("RidgeAlphaModel must be fitted before feature importance.")
        coefficients = self.estimator.coef_
        return pd.DataFrame(
            {
                "feature": self.feature_names,
                "importance": coefficients,
                "absolute_importance": abs(coefficients),
                "importance_type": "standardized_coefficient",
                "model_name": self.model_name,
            }
        ).sort_values("absolute_importance", ascending=False)

    def get_params(self) -> Mapping[str, Any]:
        """Return selected parameters and fixed seed."""

        return {**self.selected_params, "random_state": self.config.random_state}

    def save_metadata(self, path: Path) -> Path:
        """Save public Ridge metadata without serializing training samples."""

        return write_model_metadata(
            path,
            {
                "model_name": self.model_name,
                "model_version": self.model_version,
                "run_id": self.run_id,
                "features": self.feature_names,
                "params": self.get_params(),
                "fit_seconds": self.fit_seconds,
                "validation_metrics": self.validation_metrics.to_dict(),
            },
        )


def train_ridge_model(
    train: tuple[pd.DataFrame, pd.Series],
    valid: tuple[pd.DataFrame, pd.Series],
    test_X: pd.DataFrame,
    config: Config,
) -> ModelResult:
    """Train and validate a Ridge Regression multi-factor model.

    Inputs:
        train: (X_train, y_train) from 2010-01-01 to 2015-12-31.
        valid: (X_valid, y_valid) from 2016-01-01 to 2016-12-31.
        test_X: Test features from 2017-01-01 to 2018-12-31.
        config: Alpha grid and random seed.

    Outputs:
        ModelResult with selected Ridge estimator, validation metrics, and
        test-set prediction scores.
    """

    X_train, y_train = train
    X_valid, y_valid = valid
    if X_train.empty or y_train.empty:
        raise ModelTrainingError("Ridge 训练集为空，无法训练线性模型。")

    model = RidgeAlphaModel(config).fit(X_train, y_train, X_valid, y_valid)
    train_scores = prediction_scores(model.predict(X_train), "linear_score")
    valid_scores = (
        prediction_scores(model.predict(X_valid), "linear_score")
        if not X_valid.empty
        else pd.Series(dtype=float, name="linear_score")
    )
    test_scores = (
        prediction_scores(model.predict(test_X), "linear_score")
        if not test_X.empty
        else pd.Series(dtype=float, name="linear_score")
    )

    logging.getLogger("alpha_coursework").info("Trained Ridge model with params=%s", model.selected_params)
    return ModelResult(
        name="ridge",
        estimator=model,
        selected_params=model.selected_params,
        valid_metrics=model.validation_metrics,
        train_scores=train_scores,
        valid_scores=valid_scores,
        test_scores=test_scores,
    )
