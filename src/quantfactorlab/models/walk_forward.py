"""Optional rolling out-of-sample evaluation kept separate from fixed coursework splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

from quantfactorlab.config import Config, TargetMode
from quantfactorlab.models.base import prepare_model_data
from quantfactorlab.models.baseline import EqualWeightAlphaModel
from quantfactorlab.models.linear import RidgeAlphaModel
from quantfactorlab.models.nonlinear import NonlinearAlphaModel
from quantfactorlab.models.protocol import AlphaModel


@dataclass(frozen=True)
class WalkForwardFold:
    """Strictly ordered train, validation, and out-of-sample date bounds."""

    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def validate(self) -> None:
        """Reject overlapping or reversed temporal boundaries."""

        if not (
            self.train_start <= self.train_end < self.valid_start <= self.valid_end < self.test_start <= self.test_end
        ):
            raise ValueError(f"Invalid walk-forward boundaries: {self}")


def generate_walk_forward_folds(config: Config) -> list[WalkForwardFold]:
    """Generate rolling windows inside the configured final test horizon."""

    if (
        min(
            config.walk_forward_train_years,
            config.walk_forward_valid_years,
            config.walk_forward_test_years,
            config.walk_forward_step_years,
        )
        < 1
    ):
        raise ValueError("Walk-forward year parameters must all be positive integers.")
    final_end = pd.Timestamp(config.test_end)
    test_start = pd.Timestamp(config.test_start)
    folds: list[WalkForwardFold] = []
    fold_number = 1
    while test_start <= final_end:
        test_end = min(
            test_start + pd.DateOffset(years=config.walk_forward_test_years) - pd.Timedelta(days=1), final_end
        )
        valid_start = test_start - pd.DateOffset(years=config.walk_forward_valid_years)
        valid_end = test_start - pd.Timedelta(days=1)
        train_start = valid_start - pd.DateOffset(years=config.walk_forward_train_years)
        train_end = valid_start - pd.Timedelta(days=1)
        fold = WalkForwardFold(
            fold=fold_number,
            train_start=train_start,
            train_end=train_end,
            valid_start=valid_start,
            valid_end=valid_end,
            test_start=test_start,
            test_end=test_end,
        )
        fold.validate()
        folds.append(fold)
        fold_number += 1
        test_start = test_start + pd.DateOffset(years=config.walk_forward_step_years)
    return folds


def _part(
    model_df: pd.DataFrame,
    features: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.Series]:
    """Extract one ordered model partition without random sampling."""

    dates = pd.to_datetime(model_df["date"])
    mask = dates.between(start, end)
    index = pd.MultiIndex.from_frame(model_df.loc[mask, ["date", "code"]])
    X = model_df.loc[mask, features].copy()
    y = model_df.loc[mask, "model_target"].copy()
    X.index = index
    y.index = index
    return X, y.rename("model_target")


def run_walk_forward_models(
    processed_df: pd.DataFrame,
    selected_factors: Sequence[str],
    config: Config,
    *,
    label_col: str = "label_ret_fwd1",
    target_mode: TargetMode | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run rolling models and save only sequential out-of-sample predictions."""

    features = list(dict.fromkeys(selected_factors))
    model_df = prepare_model_data(processed_df, features, config, label_col, target_mode)
    prediction_frames: list[pd.DataFrame] = []
    fold_rows: list[dict[str, object]] = []
    for fold in generate_walk_forward_folds(config):
        X_train, y_train = _part(model_df, features, fold.train_start, fold.train_end)
        X_valid, y_valid = _part(model_df, features, fold.valid_start, fold.valid_end)
        X_test, _ = _part(model_df, features, fold.test_start, fold.test_end)
        if X_train.empty or X_valid.empty or X_test.empty:
            fold_rows.append(
                {
                    "fold": fold.fold,
                    "status": "skipped",
                    "reason": "empty train, validation, or test partition",
                    **fold.__dict__,
                }
            )
            continue
        fold_run_id = f"{config.run_id or 'manual'}-walk-forward-{fold.fold}"
        models: list[AlphaModel] = [
            EqualWeightAlphaModel(fold_run_id).fit(X_train, y_train, X_valid, y_valid),
            RidgeAlphaModel(config, fold_run_id).fit(X_train, y_train, X_valid, y_valid),
            NonlinearAlphaModel(config, fold_run_id).fit(X_train, y_train, X_valid, y_valid),
        ]
        for model in models:
            prediction_frames.append(model.predict(X_test))
        fold_rows.append(
            {
                "fold": fold.fold,
                "status": "completed",
                "train_samples": len(X_train),
                "valid_samples": len(X_valid),
                "test_samples": len(X_test),
                **fold.__dict__,
            }
        )

    predictions = (
        pd.concat(prediction_frames, ignore_index=True)
        if prediction_frames
        else pd.DataFrame(columns=["date", "code", "score", "model_name", "model_version", "run_id"])
    )
    fold_audit = pd.DataFrame(fold_rows)
    config.tables_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(config.tables_dir / "alpha_model_predictions_walk_forward.parquet", index=False)
    fold_audit.to_csv(config.tables_dir / "walk_forward_split_audit.csv", index=False, encoding="utf-8-sig")
    return predictions, fold_audit


def write_walk_forward_methodology(path: Path, folds: Sequence[WalkForwardFold]) -> Path:
    """Write compact fold boundaries for human review."""

    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Walk-Forward Split Audit",
        "",
        "This optional analysis does not replace the fixed coursework split.",
        "",
    ]
    for fold in folds:
        lines.append(
            f"- Fold {fold.fold}: train {fold.train_start.date()} to {fold.train_end.date()}, "
            f"validation {fold.valid_start.date()} to {fold.valid_end.date()}, "
            f"test {fold.test_start.date()} to {fold.test_end.date()}."
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
