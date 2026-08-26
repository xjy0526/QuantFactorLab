"""Unified protocol and shared helpers for cross-sectional alpha models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np
import pandas as pd


PREDICTION_COLUMNS = ["date", "code", "score", "model_name", "model_version", "run_id"]


@runtime_checkable
class AlphaModel(Protocol):
    """Common training, prediction, interpretation, and metadata interface."""

    model_name: str
    model_version: str
    run_id: str

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | None = None,
        X_valid: pd.DataFrame | None = None,
        y_valid: pd.Series | None = None,
    ) -> "AlphaModel": ...

    def predict(self, X: pd.DataFrame) -> pd.DataFrame: ...

    def get_feature_importance(self) -> pd.DataFrame: ...

    def get_params(self) -> Mapping[str, Any]: ...

    def save_metadata(self, path: Path) -> Path: ...

    def validate_input(self, X: pd.DataFrame, y: pd.Series | None = None) -> None: ...


def validate_feature_matrix(
    X: pd.DataFrame,
    feature_names: list[str] | None = None,
    y: pd.Series | None = None,
) -> None:
    """Validate deterministic finite features with a date/code index."""

    if not isinstance(X, pd.DataFrame) or X.empty:
        raise ValueError("AlphaModel requires a non-empty pandas DataFrame.")
    if not isinstance(X.index, pd.MultiIndex) or not {"date", "code"}.issubset(X.index.names):
        raise ValueError("AlphaModel feature index must be a (date, code) MultiIndex.")
    if X.index.has_duplicates:
        raise ValueError("AlphaModel feature index contains duplicate date/code rows.")
    if feature_names is not None:
        missing = sorted(set(feature_names) - set(X.columns))
        unexpected = sorted(set(X.columns) - set(feature_names))
        if missing or unexpected:
            raise ValueError(f"Feature mismatch: missing={missing}, unexpected={unexpected}")
    values = X.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("AlphaModel features must be finite after leakage-safe preprocessing.")
    if y is not None:
        if len(y) != len(X) or not y.index.equals(X.index):
            raise ValueError("Target must have the same ordered date/code index as features.")
        if not np.isfinite(y.to_numpy(dtype=float)).all():
            raise ValueError("AlphaModel target must be finite.")


def prediction_frame(
    scores: np.ndarray | pd.Series,
    index: pd.Index,
    *,
    model_name: str,
    model_version: str,
    run_id: str,
) -> pd.DataFrame:
    """Build the canonical long-form prediction table."""

    if not isinstance(index, pd.MultiIndex):
        raise ValueError("Prediction output requires a (date, code) MultiIndex.")

    result = pd.DataFrame(
        {
            "date": pd.to_datetime(index.get_level_values("date")),
            "code": index.get_level_values("code").astype(str),
            "score": np.asarray(scores, dtype=float),
            "model_name": model_name,
            "model_version": model_version,
            "run_id": run_id,
        }
    )
    return result.loc[:, PREDICTION_COLUMNS]


def write_model_metadata(path: Path, metadata: Mapping[str, Any]) -> Path:
    """Write model metadata without serializing market data or credentials."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(metadata), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def prediction_scores(predictions: pd.DataFrame, name: str) -> pd.Series:
    """Convert canonical predictions back to the legacy indexed score Series."""

    required = set(PREDICTION_COLUMNS)
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Prediction table missing columns: {missing}")
    index = pd.MultiIndex.from_frame(predictions[["date", "code"]])
    return pd.Series(predictions["score"].to_numpy(), index=index, name=name)
