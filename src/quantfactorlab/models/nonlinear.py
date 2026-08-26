"""LightGBM model with sklearn fallback and model orchestration."""

from __future__ import annotations

import logging
import time
from itertools import product
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from quantfactorlab.config import Config, ModelResult, TargetMode, ensure_output_dirs
from quantfactorlab.exceptions import ModelTrainingError
from quantfactorlab.models.base import (
    _pick_best_model_candidate,
    _split_model_data,
    calculate_prediction_metrics,
    prepare_model_data,
)
from quantfactorlab.models.linear import train_ridge_model
from quantfactorlab.models.baseline import EqualWeightAlphaModel
from quantfactorlab.models.interpretability import (
    build_model_contribution_comparison,
    calculate_factor_direction_stability,
    calculate_yearly_feature_importance,
    find_high_correlation_groups,
)
from quantfactorlab.models.model_card import build_model_card
from quantfactorlab.models.leakage import build_model_leakage_audit
from quantfactorlab.models.protocol import (
    prediction_frame,
    prediction_scores,
    validate_feature_matrix,
    write_model_metadata,
)


class NonlinearAlphaModel:
    """LightGBM alpha model with deterministic sklearn fallback."""

    model_name = "nonlinear"
    model_version = "1.0.0"

    def __init__(
        self,
        config: Config,
        run_id: str | None = None,
        force_backend: str | None = None,
    ) -> None:
        self.config = config
        self.run_id = run_id or str(config.run_id or "manual")
        self.force_backend = force_backend
        self.feature_names: list[str] = []
        self.estimator: Any = None
        self.selected_params: Mapping[str, Any] = {}
        self.validation_metrics = pd.Series(dtype=object)
        self.backend = "unresolved"
        self.fit_seconds = 0.0
        self._importance = pd.DataFrame()

    def _resolve_backend(self) -> tuple[str, Any]:
        """Resolve LightGBM or the documented HistGradientBoosting fallback."""

        if self.force_backend not in {None, "lightgbm", "hist_gradient_boosting"}:
            raise ModelTrainingError(f"Unsupported nonlinear backend: {self.force_backend}")
        if self.force_backend != "hist_gradient_boosting":
            try:
                from lightgbm import LGBMRegressor

                return "lightgbm", LGBMRegressor
            except (ImportError, OSError):
                if self.force_backend == "lightgbm":
                    raise RuntimeError("LightGBM was explicitly requested but is unavailable.")
        from sklearn.ensemble import HistGradientBoostingRegressor

        return "hist_gradient_boosting", HistGradientBoostingRegressor

    def validate_input(self, X: pd.DataFrame, y: pd.Series | None = None) -> None:
        """Validate finite features and exact fitted feature order."""

        validate_feature_matrix(X, self.feature_names or None, y)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | None = None,
        X_valid: pd.DataFrame | None = None,
        y_valid: pd.Series | None = None,
    ) -> "NonlinearAlphaModel":
        """Fit train-only candidates and use validation only for selection."""

        if y is None:
            raise ModelTrainingError("NonlinearAlphaModel requires a training target.")
        validate_feature_matrix(X, y=y)
        self.feature_names = list(X.columns)
        if X_valid is None or X_valid.empty or y_valid is None or y_valid.empty:
            raise ModelTrainingError(
                "NonlinearAlphaModel requires a non-empty validation set for hyperparameter selection."
            )
        self.validate_input(X_valid, y_valid)
        eval_X = X_valid
        eval_y = y_valid
        eval_split = "valid"
        self.backend, estimator_class = self._resolve_backend()
        grid = self.config.nonlinear_param_grid
        keys = list(grid.keys())
        values = [list(grid[key]) for key in keys]
        param_dicts = [dict(zip(keys, combination)) for combination in product(*values)] if keys else [{}]
        candidates: list[tuple[Mapping[str, Any], Any, pd.Series]] = []
        started = time.perf_counter()
        for raw_params in param_dicts:
            max_iter = int(raw_params.get("max_iter", 200))
            learning_rate = float(raw_params.get("learning_rate", 0.05))
            max_leaf_nodes = int(raw_params.get("max_leaf_nodes", 31))
            if self.backend == "lightgbm":
                estimator = estimator_class(
                    n_estimators=max_iter,
                    learning_rate=learning_rate,
                    num_leaves=max_leaf_nodes,
                    objective="regression",
                    random_state=self.config.random_state,
                    n_jobs=self.config.n_jobs,
                    verbosity=-1,
                )
            else:
                estimator = estimator_class(
                    max_iter=max_iter,
                    learning_rate=learning_rate,
                    max_leaf_nodes=max_leaf_nodes,
                    random_state=self.config.random_state,
                    loss="squared_error",
                )
            estimator.fit(X, y)
            scores = pd.Series(estimator.predict(eval_X), index=eval_X.index, name="nonlinear_score")
            metrics = calculate_prediction_metrics(scores, eval_y, self.config, "nonlinear", eval_split)
            params = {
                "backend": self.backend,
                "max_iter": max_iter,
                "learning_rate": learning_rate,
                "max_leaf_nodes": max_leaf_nodes,
            }
            candidates.append((params, estimator, metrics))
        self.selected_params, self.estimator, self.validation_metrics = _pick_best_model_candidate(candidates)
        self.fit_seconds = time.perf_counter() - started
        self._importance = self._calculate_importance(eval_X, eval_y)
        return self

    def _calculate_importance(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Use built-in gain proxy or validation permutation importance."""

        if hasattr(self.estimator, "feature_importances_"):
            values = np.asarray(self.estimator.feature_importances_, dtype=float)
            importance_type = "split_importance"
        else:
            from sklearn.inspection import permutation_importance

            sample_X = X.head(20_000)
            sample_y = y.reindex(sample_X.index)
            result = permutation_importance(
                self.estimator,
                sample_X,
                sample_y,
                scoring="neg_mean_squared_error",
                n_repeats=3,
                random_state=self.config.random_state,
                n_jobs=1,
            )
            values = np.asarray(result.importances_mean, dtype=float)
            importance_type = "validation_permutation_mse"
        total = np.abs(values).sum()
        normalized = np.abs(values) / total if total > 0 else np.zeros_like(values)
        return pd.DataFrame(
            {
                "feature": self.feature_names,
                "importance": values,
                "absolute_importance": np.abs(values),
                "normalized_importance": normalized,
                "importance_type": importance_type,
                "model_name": self.model_name,
                "backend": self.backend,
            }
        ).sort_values("absolute_importance", ascending=False)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return canonical long-form nonlinear scores."""

        if self.estimator is None:
            raise RuntimeError("NonlinearAlphaModel must be fitted before predict.")
        self.validate_input(X)
        return prediction_frame(
            self.estimator.predict(X[self.feature_names]),
            X.index,
            model_name=self.model_name,
            model_version=self.model_version,
            run_id=self.run_id,
        )

    def get_feature_importance(self) -> pd.DataFrame:
        """Return non-causal model importance measured without test labels."""

        if self._importance.empty:
            raise RuntimeError("NonlinearAlphaModel must be fitted before feature importance.")
        return self._importance.copy()

    def get_params(self) -> Mapping[str, Any]:
        """Return backend, selected parameters, and fixed seed."""

        return {**self.selected_params, "random_state": self.config.random_state}

    def save_metadata(self, path: Path) -> Path:
        """Save public nonlinear-model metadata."""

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
                "importance_is_causal": False,
            },
        )


def train_nonlinear_model(
    train: tuple[pd.DataFrame, pd.Series],
    valid: tuple[pd.DataFrame, pd.Series],
    test_X: pd.DataFrame,
    config: Config,
) -> ModelResult:
    """Train a nonlinear model with LightGBM fallback.

    Inputs:
        train: (X_train, y_train).
        valid: (X_valid, y_valid).
        test_X: Test features.
        config: Nonlinear hyperparameter grid and random seed.

    Outputs:
        ModelResult with:
        - LightGBM regressor if lightgbm is installed
        - otherwise sklearn HistGradientBoostingRegressor
        - validation metrics and test-set scores
    """

    X_train, y_train = train
    X_valid, y_valid = valid
    if X_train.empty or y_train.empty:
        raise ModelTrainingError("非线性模型训练集为空，无法训练。")

    model = NonlinearAlphaModel(config).fit(X_train, y_train, X_valid, y_valid)
    train_scores = prediction_scores(model.predict(X_train), "nonlinear_score")
    valid_scores = (
        prediction_scores(model.predict(X_valid), "nonlinear_score")
        if not X_valid.empty
        else pd.Series(dtype=float, name="nonlinear_score")
    )
    test_scores = (
        prediction_scores(model.predict(test_X), "nonlinear_score")
        if not test_X.empty
        else pd.Series(dtype=float, name="nonlinear_score")
    )

    logging.getLogger("alpha_coursework").info("Trained nonlinear model with params=%s", model.selected_params)
    return ModelResult(
        name="nonlinear",
        estimator=model,
        selected_params=model.selected_params,
        valid_metrics=model.validation_metrics,
        train_scores=train_scores,
        valid_scores=valid_scores,
        test_scores=test_scores,
    )


def train_multifactor_models(
    processed_df: pd.DataFrame,
    selected_factors: Sequence[str],
    config: Config,
    label_col: str = "label_ret_fwd1",
    target_mode: TargetMode | None = None,
    single_factor_summary: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, ModelResult]]:
    """Train equal-weight, Ridge, and nonlinear multi-factor models.

    Inputs:
        processed_df: Processed factor panel.
        selected_factors: Factors chosen using train/validation data.
        config: Train/valid/test dates and model settings.
        label_col: Forward return label.
        target_mode: excess_return or cross_section_zscore.

    Outputs:
        model_scores:
            DataFrame containing train/valid/test samples and score columns.
        metrics_df:
            Prediction metrics by model and split.
        model_results:
            Fitted Ridge and nonlinear model containers.
    """

    logger = logging.getLogger("alpha_coursework")
    ensure_output_dirs(config)
    selected_factors = list(dict.fromkeys(selected_factors))
    model_df = prepare_model_data(
        processed_df=processed_df,
        selected_factors=selected_factors,
        config=config,
        label_col=label_col,
        target_mode=target_mode,
    )
    splits = _split_model_data(model_df, selected_factors, config)
    X_train, y_train = splits["train"]
    X_valid, y_valid = splits["valid"]
    X_test, y_test = splits["test"]

    if X_train.empty:
        raise ModelTrainingError(f"训练集为空：{config.train_start} 至 {config.train_end} 内没有满足过滤条件的样本。")

    logger.info(
        "Model split sizes: train=%s, valid=%s, test=%s",
        len(X_train),
        len(X_valid),
        len(X_test),
    )

    ridge_result = train_ridge_model((X_train, y_train), (X_valid, y_valid), X_test, config)
    nonlinear_result = train_nonlinear_model((X_train, y_train), (X_valid, y_valid), X_test, config)
    model_results = {"ridge": ridge_result, "nonlinear": nonlinear_result}
    equal_model = EqualWeightAlphaModel(str(config.run_id or "manual")).fit(X_train, y_train, X_valid, y_valid)
    ridge_model = ridge_result.estimator
    nonlinear_model = nonlinear_result.estimator

    score_frames: list[pd.DataFrame] = []
    metrics_rows: list[pd.Series] = []
    canonical_predictions: list[pd.DataFrame] = []
    predict_seconds = {"equal_weight": 0.0, "ridge": 0.0, "nonlinear": 0.0}

    for split_name, (X_part, y_part) in splits.items():
        if X_part.empty:
            continue

        split_scores = pd.DataFrame(index=X_part.index)
        prediction_started = time.perf_counter()
        equal_predictions = equal_model.predict(X_part)
        predict_seconds["equal_weight"] += time.perf_counter() - prediction_started
        canonical_predictions.append(equal_predictions)
        split_scores["equal_weight_score"] = prediction_scores(equal_predictions, "equal_weight_score").reindex(
            X_part.index
        )

        if split_name == "train":
            split_scores["linear_score"] = ridge_result.train_scores.reindex(X_part.index)
            split_scores["nonlinear_score"] = nonlinear_result.train_scores.reindex(X_part.index)
        elif split_name == "valid":
            split_scores["linear_score"] = ridge_result.valid_scores.reindex(X_part.index)
            split_scores["nonlinear_score"] = nonlinear_result.valid_scores.reindex(X_part.index)
        else:
            split_scores["linear_score"] = ridge_result.test_scores.reindex(X_part.index)
            split_scores["nonlinear_score"] = nonlinear_result.test_scores.reindex(X_part.index)
        prediction_started = time.perf_counter()
        ridge_predictions = ridge_model.predict(X_part)
        predict_seconds["ridge"] += time.perf_counter() - prediction_started
        prediction_started = time.perf_counter()
        nonlinear_predictions = nonlinear_model.predict(X_part)
        predict_seconds["nonlinear"] += time.perf_counter() - prediction_started
        canonical_predictions.extend([ridge_predictions, nonlinear_predictions])

        split_scores["model_target"] = y_part
        split_scores["split"] = split_name
        score_frames.append(split_scores)

        for model_name, score_col in (
            ("equal_weight", "equal_weight_score"),
            ("linear", "linear_score"),
            ("nonlinear", "nonlinear_score"),
        ):
            metrics_rows.append(
                calculate_prediction_metrics(
                    split_scores[score_col],
                    y_part,
                    config,
                    model_name=model_name,
                    split_name=split_name,
                )
            )

    if score_frames:
        scores_panel = pd.concat(score_frames).sort_index()
    else:
        scores_panel = pd.DataFrame(
            columns=["equal_weight_score", "linear_score", "nonlinear_score", "model_target", "split"]
        )
    scores_panel = scores_panel.reset_index()

    base_cols = ["date", "code", label_col, "is_tradable", *selected_factors]
    model_scores = model_df[base_cols].merge(
        scores_panel,
        on=["date", "code"],
        how="inner",
    )
    model_scores_path = config.tables_dir / "model_scores.parquet"
    model_scores.to_parquet(model_scores_path, index=False)
    prediction_path = config.tables_dir / "alpha_model_predictions.parquet"
    pd.concat(canonical_predictions, ignore_index=True).to_parquet(prediction_path, index=False)

    importance_tables = {
        "equal_weight_feature_importance.csv": equal_model.get_feature_importance(),
        "ridge_standardized_coefficients.csv": ridge_model.get_feature_importance(),
        "nonlinear_feature_importance.csv": nonlinear_model.get_feature_importance(),
    }
    for filename, table in importance_tables.items():
        table.to_csv(config.tables_dir / filename, index=False, encoding="utf-8-sig", float_format="%.10g")
    metadata_dir = config.project_root / "artifacts" / str(config.run_id or "manual") / "models"
    equal_model.save_metadata(metadata_dir / "equal_weight.json")
    ridge_model.save_metadata(metadata_dir / "ridge.json")
    nonlinear_model.save_metadata(metadata_dir / "nonlinear.json")
    pd.DataFrame(
        [
            {
                "model_name": equal_model.model_name,
                "fit_seconds": 0.0,
                "predict_seconds": predict_seconds["equal_weight"],
                "backend": "deterministic",
            },
            {
                "model_name": ridge_model.model_name,
                "fit_seconds": ridge_model.fit_seconds,
                "predict_seconds": predict_seconds["ridge"],
                "backend": "sklearn_ridge",
            },
            {
                "model_name": nonlinear_model.model_name,
                "fit_seconds": nonlinear_model.fit_seconds,
                "predict_seconds": predict_seconds["nonlinear"],
                "backend": nonlinear_model.backend,
            },
        ]
    ).to_csv(config.tables_dir / "model_runtime.csv", index=False, encoding="utf-8-sig")

    split_rows = []
    for split_name, (X_part, _) in splits.items():
        if X_part.empty:
            continue
        split_rows.append(
            {
                "split": split_name,
                "start_date": X_part.index.get_level_values("date").min(),
                "end_date": X_part.index.get_level_values("date").max(),
                "sample_count": len(X_part),
                "used_for_fit": split_name == "train",
                "used_for_hyperparameter_selection": split_name == "valid",
                "used_for_final_evaluation_only": split_name == "test",
            }
        )
    split_audit = pd.DataFrame(split_rows)
    split_audit.to_csv(config.tables_dir / "model_split_audit.csv", index=False, encoding="utf-8-sig")
    build_model_leakage_audit(config, split_audit).write(config.tables_dir)
    pd.DataFrame(
        [
            {"operation": "factor_cross_section_zscore", "scope": "same trading date only", "fitted_on": "none"},
            {"operation": "missing_feature_imputation", "scope": "row", "fitted_on": "constant zero"},
            {"operation": "global_standardization", "scope": "not used", "fitted_on": "not applicable"},
            {"operation": "factor_selection", "scope": "train and validation", "fitted_on": "never test"},
            {"operation": "hyperparameter_selection", "scope": "validation", "fitted_on": "never test"},
        ]
    ).to_csv(config.tables_dir / "model_preprocessing_audit.csv", index=False, encoding="utf-8-sig")

    alpha_models = {
        "equal_weight": equal_model,
        "ridge": ridge_model,
        "nonlinear": nonlinear_model,
    }
    all_X = pd.concat([part[0] for part in splits.values() if not part[0].empty]).sort_index()
    all_y = pd.concat([part[1] for part in splits.values() if not part[1].empty]).sort_index()
    train_corr = X_train.corr()
    train_corr.to_csv(config.tables_dir / "selected_factor_train_corr.csv", encoding="utf-8-sig")
    find_high_correlation_groups(train_corr).to_csv(
        config.tables_dir / "high_correlation_factor_groups.csv", index=False, encoding="utf-8-sig"
    )
    calculate_factor_direction_stability(model_df, selected_factors, config).to_csv(
        config.tables_dir / "factor_direction_stability.csv", index=False, encoding="utf-8-sig"
    )
    calculate_yearly_feature_importance(alpha_models, all_X, all_y, config.random_state).to_csv(
        config.tables_dir / "yearly_feature_importance.csv", index=False, encoding="utf-8-sig"
    )
    build_model_contribution_comparison(alpha_models, single_factor_summary).to_csv(
        config.tables_dir / "model_factor_contribution_comparison.csv", index=False, encoding="utf-8-sig"
    )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df["target_mode"] = target_mode or config.model_target_mode
    metrics_df["selected_factors"] = ",".join(selected_factors)
    metrics_path = config.tables_dir / "model_prediction_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig", float_format="%.10g")
    build_model_card(
        config,
        selected_factors,
        model_results,
        metrics_df,
        uses_real_data=config.data_root.name.lower() != "demo",
    )

    logger.info(
        "Model scores saved to %s; canonical predictions saved to %s; prediction metrics saved to %s.",
        model_scores_path,
        prediction_path,
        metrics_path,
    )
    return model_scores, metrics_df, model_results
