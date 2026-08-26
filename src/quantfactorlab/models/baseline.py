"""Equal-weight model plus legacy score, target, and metric APIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from quantfactorlab.models.protocol import prediction_frame, validate_feature_matrix, write_model_metadata

from quantfactorlab.models.base import (
    build_equal_weight_score,
    calculate_prediction_metrics,
    prepare_model_data,
)


class EqualWeightAlphaModel:
    """Equal-weight average of already oriented, cross-sectionally scaled factors."""

    model_name = "equal_weight"
    model_version = "1.0.0"

    def __init__(self, run_id: str = "manual") -> None:
        self.run_id = run_id
        self.feature_names: list[str] = []
        self.is_fitted = False

    def validate_input(self, X: pd.DataFrame, y: pd.Series | None = None) -> None:
        """Validate features; no target is required for this deterministic baseline."""

        validate_feature_matrix(X, self.feature_names or None, y)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | None = None,
        X_valid: pd.DataFrame | None = None,
        y_valid: pd.Series | None = None,
    ) -> "EqualWeightAlphaModel":
        """Record the fixed feature set without fitting sample statistics."""

        validate_feature_matrix(X, y=y)
        self.feature_names = list(X.columns)
        self.is_fitted = True
        if X_valid is not None and not X_valid.empty:
            self.validate_input(X_valid, y_valid)
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return canonical long-form equal-weight scores."""

        if not self.is_fitted:
            raise RuntimeError("EqualWeightAlphaModel must be fitted before predict.")
        self.validate_input(X)
        return prediction_frame(
            X[self.feature_names].mean(axis=1).to_numpy(),
            X.index,
            model_name=self.model_name,
            model_version=self.model_version,
            run_id=self.run_id,
        )

    def get_feature_importance(self) -> pd.DataFrame:
        """Return equal contribution weights for all selected factors."""

        weight = 1.0 / len(self.feature_names) if self.feature_names else 0.0
        return pd.DataFrame(
            {
                "feature": self.feature_names,
                "importance": weight,
                "importance_type": "equal_weight",
                "model_name": self.model_name,
            }
        )

    def get_params(self) -> Mapping[str, Any]:
        """Return immutable baseline parameters."""

        return {"feature_count": len(self.feature_names), "aggregation": "row_mean"}

    def save_metadata(self, path: Path) -> Path:
        """Save public model metadata."""

        return write_model_metadata(
            path,
            {
                "model_name": self.model_name,
                "model_version": self.model_version,
                "run_id": self.run_id,
                "features": self.feature_names,
                "params": self.get_params(),
            },
        )


__all__ = [
    "build_equal_weight_score",
    "calculate_prediction_metrics",
    "EqualWeightAlphaModel",
    "prepare_model_data",
]
