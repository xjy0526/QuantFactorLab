"""Shared model data preparation and prediction metrics."""

from __future__ import annotations

import logging
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from quantfactorlab.backtest.metrics import _as_panel_series
from quantfactorlab.config import Config, TargetMode
from quantfactorlab.data.preprocess import _safe_divide
from quantfactorlab.exceptions import ModelTrainingError


def _make_model_target(
    df: pd.DataFrame,
    label_col: str,
    target_mode: TargetMode,
) -> pd.Series:
    """Create model target by date without using feature information."""

    if target_mode == "excess_return":
        daily_benchmark = df.groupby("date", sort=False)[label_col].transform("mean")
        return (df[label_col] - daily_benchmark).rename("model_target")

    if target_mode == "cross_section_zscore":
        grouped = df.groupby("date", sort=False)[label_col]
        mean = grouped.transform("mean")
        std = grouped.transform(lambda x: x.std(ddof=0))
        return _safe_divide(df[label_col] - mean, std).rename("model_target")

    raise ValueError(f"未知 target_mode: {target_mode}")


def prepare_model_data(
    processed_df: pd.DataFrame,
    selected_factors: Sequence[str],
    config: Config,
    label_col: str = "label_ret_fwd1",
    target_mode: TargetMode | None = None,
) -> pd.DataFrame:
    """Prepare filtered model samples and target without shuffling time.

    Inputs:
        processed_df: Processed factor panel with date/code/label/filter fields.
        selected_factors: Factors selected using train/validation evidence.
        config: Date ranges and feature non-null threshold.
        label_col: Forward return label.
        target_mode: excess_return or cross_section_zscore.

    Outputs:
        Filtered model DataFrame sorted by date/code, with selected factors
        filled by 0 after requiring most factors to be present, plus model_target.
    """

    logger = logging.getLogger("alpha_coursework")
    selected_factors = list(dict.fromkeys(selected_factors))
    if not selected_factors:
        raise ModelTrainingError("selected_factors 为空；请先在训练/验证集完成因子筛选。")

    required = {"date", "code", "is_tradable", label_col, *selected_factors}
    missing = sorted(required - set(processed_df.columns))
    if missing:
        raise ModelTrainingError(f"processed_df 缺少模型训练必要列: {missing[:20]}。请检查因子预处理和标签对齐输出。")

    target_mode = target_mode or config.model_target_mode
    working_columns = [
        "date",
        "code",
        "is_tradable",
        label_col,
        *selected_factors,
        *[column for column in ("is_limit_up", "is_limit_down") if column in processed_df.columns],
    ]
    df = processed_df.loc[:, list(dict.fromkeys(working_columns))].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["code"] = df["code"].astype(str)
    df = df.sort_values(["date", "code"]).reset_index(drop=True)

    feature_non_null = df[selected_factors].notna().mean(axis=1)
    mask = (
        df["is_tradable"].astype(bool)
        & df[label_col].notna()
        & (feature_non_null >= config.min_model_feature_non_null_ratio)
    )
    if "is_limit_up" in df.columns:
        mask &= ~df["is_limit_up"].fillna(False).astype(bool)
    else:
        logger.info("is_limit_up missing; model training cannot explicitly remove limit-up samples.")
    if "is_limit_down" in df.columns:
        mask &= ~df["is_limit_down"].fillna(False).astype(bool)
    else:
        logger.info("is_limit_down missing; model training cannot explicitly remove limit-down samples.")

    model_df = df.loc[mask, ["date", "code", label_col, "is_tradable", *selected_factors]].copy()
    if model_df.empty:
        raise ModelTrainingError("模型样本为空：请检查 selected_factors、is_tradable、label 和涨跌停过滤。")

    model_df[selected_factors] = model_df[selected_factors].fillna(0.0)
    model_df["model_target"] = _make_model_target(model_df, label_col, target_mode)
    model_df = model_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["model_target"])
    if model_df.empty:
        raise ModelTrainingError(f"模型目标 {target_mode} 生成后样本为空；请检查日度截面标签覆盖。")

    logger.info(
        "Prepared model data: shape=%s, factors=%s, target_mode=%s, dates=%s to %s.",
        model_df.shape,
        len(selected_factors),
        target_mode,
        model_df["date"].min().date(),
        model_df["date"].max().date(),
    )
    return model_df.sort_values(["date", "code"]).reset_index(drop=True)


def _split_model_data(
    model_df: pd.DataFrame,
    selected_factors: Sequence[str],
    config: Config,
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Split model data by configured dates without random shuffling."""

    selected_factors = list(selected_factors)
    dates = pd.to_datetime(model_df["date"])
    index = pd.MultiIndex.from_frame(model_df[["date", "code"]])

    def part(start: str, end: str) -> tuple[pd.DataFrame, pd.Series]:
        mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
        X = model_df.loc[mask, selected_factors].copy()
        y = model_df.loc[mask, "model_target"].copy()
        X.index = index[mask]
        y.index = index[mask]
        return X, y.rename("model_target")

    return {
        "train": part(config.train_start, config.train_end),
        "valid": part(config.valid_start, config.valid_end),
        "test": part(config.test_start, config.test_end),
    }


def _daily_ic_series(scores: pd.Series, y: pd.Series, method: Literal["pearson", "spearman"]) -> pd.Series:
    """Daily IC series for prediction scores and target."""

    scores = _as_panel_series(scores, "score")
    y = _as_panel_series(y, "model_target")
    data = pd.concat([scores, y], axis=1, join="inner").dropna()
    if data.empty:
        return pd.Series(dtype=float)

    def corr_one_day(day: pd.DataFrame) -> float:
        if len(day) < 2 or day["score"].nunique() <= 1 or day["model_target"].nunique() <= 1:
            return np.nan
        return float(day["score"].corr(day["model_target"], method=method))

    return data.groupby(level="date", sort=True).apply(corr_one_day).dropna()


def calculate_prediction_metrics(
    scores: pd.Series,
    y: pd.Series,
    config: Config,
    model_name: str,
    split_name: str,
) -> pd.Series:
    """Calculate prediction IC, RankIC, MSE, and MAE."""

    scores = _as_panel_series(scores, "score")
    y = _as_panel_series(y, "model_target")
    aligned = pd.concat([scores, y], axis=1, join="inner").dropna()
    if aligned.empty:
        return pd.Series(
            {
                "model": model_name,
                "split": split_name,
                "sample_count": 0,
                "IC_mean": np.nan,
                "RankIC_mean": np.nan,
                "IC_IR": np.nan,
                "RankIC_IR": np.nan,
                "MSE": np.nan,
                "MAE": np.nan,
            }
        )

    ic = _daily_ic_series(aligned["score"], aligned["model_target"], "pearson")
    rank_ic = _daily_ic_series(aligned["score"], aligned["model_target"], "spearman")

    def ic_ir(series: pd.Series) -> float:
        if len(series) < 2:
            return np.nan
        std = series.std(ddof=1)
        if not np.isfinite(std) or std == 0:
            return np.nan
        return float(series.mean() / std * np.sqrt(config.annualization_days))

    error = aligned["score"] - aligned["model_target"]
    return pd.Series(
        {
            "model": model_name,
            "split": split_name,
            "sample_count": int(len(aligned)),
            "IC_mean": float(ic.mean()) if not ic.empty else np.nan,
            "RankIC_mean": float(rank_ic.mean()) if not rank_ic.empty else np.nan,
            "IC_IR": ic_ir(ic),
            "RankIC_IR": ic_ir(rank_ic),
            "MSE": float(np.mean(np.square(error))),
            "MAE": float(np.mean(np.abs(error))),
        }
    )


def build_equal_weight_score(features: pd.DataFrame) -> pd.Series:
    """Build an equal-weight multi-factor score.

    Inputs:
        features: Cross-sectionally standardized factor matrix.

    Outputs:
        Series indexed by (date, symbol), computed as the row-wise mean of
        available standardized factor values.
    """

    if features.empty:
        return pd.Series(dtype=float, index=features.index, name="equal_weight_score")
    return features.mean(axis=1, skipna=True).rename("equal_weight_score")


def _pick_best_model_candidate(
    candidates: list[tuple[Mapping[str, Any], Any, pd.Series]],
) -> tuple[Mapping[str, Any], Any, pd.Series]:
    """Select model candidate by validation RankIC_IR, then RankIC_mean, then MSE."""

    if not candidates:
        raise ValueError("没有可选择的模型候选。")

    def key(item: tuple[Mapping[str, Any], Any, pd.Series]) -> tuple[float, float, float]:
        metrics = item[2]
        rank_ir = metrics.get("RankIC_IR", np.nan)
        rank_mean = metrics.get("RankIC_mean", np.nan)
        mse = metrics.get("MSE", np.nan)
        return (
            abs(float(rank_ir)) if pd.notna(rank_ir) else -np.inf,
            abs(float(rank_mean)) if pd.notna(rank_mean) else -np.inf,
            -float(mse) if pd.notna(mse) else -np.inf,
        )

    return max(candidates, key=key)
