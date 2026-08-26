"""Feature/label alignment and chronological dataset splits."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from quantfactorlab.config import Config
from quantfactorlab.data.preprocess import _ensure_panel_index


def make_realized_returns(daily: pd.DataFrame, config: Config) -> pd.Series:
    """Build next-period realized stock returns for backtests and labels.

    Inputs:
        daily: Clean daily panel with close prices.
        config: label_horizon_days.

    Outputs:
        Series indexed by (date, symbol), where date is the realization date.
        With factor lagging, feature(date=T+1) predicts return realized on T+1.
    """

    if not {"date", "code"}.issubset(daily.columns):
        raise ValueError("make_realized_returns 需要 date/code 列。")

    if "label_ret_fwd1" in daily.columns:
        label = daily.set_index(["date", "code"])["label_ret_fwd1"].copy()
    else:
        if "adj_close" not in daily.columns:
            raise ValueError("缺少 label_ret_fwd1 和 adj_close，无法计算未来收益标签。")
        sorted_daily = daily.sort_values(["code", "date"]).copy()
        label_values = (
            sorted_daily.groupby("code", sort=False)["adj_close"].shift(-config.label_horizon_days)
            / sorted_daily["adj_close"]
            - 1
        )
        label = pd.Series(
            label_values.to_numpy(),
            index=pd.MultiIndex.from_frame(sorted_daily[["date", "code"]]),
            name="label_ret_fwd1",
        )

    label.index = pd.MultiIndex.from_arrays(
        [
            pd.to_datetime(label.index.get_level_values("date")),
            label.index.get_level_values("code").astype(str),
        ],
        names=["date", "code"],
    )
    label = label.sort_index()
    label.name = "label_ret_fwd1"
    logging.getLogger("alpha_coursework").info(
        "Built forward return labels: count=%s, non_null=%s",
        len(label),
        int(label.notna().sum()),
    )
    return label


def align_features_labels(
    features: pd.DataFrame,
    realized_returns: pd.Series,
    sample_filter: pd.Series,
    config: Config,
) -> tuple[pd.DataFrame, pd.Series]:
    """Align feature matrix and prediction target without future information.

    Inputs:
        features: Lagged, preprocessed factor panel.
        realized_returns: Return Series from `make_realized_returns`.
        sample_filter: Eligibility mask.
        config: Date range and minimum sample settings.

    Outputs:
        X, y with identical (date, symbol) index and no look-ahead leakage.
    """

    logger = logging.getLogger("alpha_coursework")
    X = _ensure_panel_index(features)
    if isinstance(X, pd.Series):
        X = X.to_frame("score")

    y = realized_returns.copy()
    if not isinstance(y.index, pd.MultiIndex):
        raise ValueError("realized_returns 必须使用 (date, code) MultiIndex。")
    y.index = pd.MultiIndex.from_arrays(
        [
            pd.to_datetime(y.index.get_level_values("date")),
            y.index.get_level_values("code").astype(str),
        ],
        names=["date", "code"],
    )
    y = y.sort_index().rename("label_ret_fwd1")

    if isinstance(sample_filter, pd.DataFrame):
        if "is_tradable" in sample_filter.columns:
            mask = _ensure_panel_index(sample_filter)["is_tradable"]
        else:
            raise ValueError("sample_filter DataFrame 需要 is_tradable 列。")
    else:
        mask = sample_filter.copy()
        if not isinstance(mask.index, pd.MultiIndex):
            raise ValueError("sample_filter Series 必须使用 (date, code) MultiIndex。")
        mask.index = pd.MultiIndex.from_arrays(
            [
                pd.to_datetime(mask.index.get_level_values("date")),
                mask.index.get_level_values("code").astype(str),
            ],
            names=["date", "code"],
        )
    mask = mask.sort_index().astype(bool).rename("is_tradable")

    aligned = X.join(y, how="inner").join(mask, how="inner")
    before = len(aligned)
    aligned = aligned.loc[aligned["is_tradable"]].drop(columns=["is_tradable"])
    aligned = aligned.replace([np.inf, -np.inf], np.nan)
    aligned = aligned.dropna(subset=["label_ret_fwd1"])

    feature_columns = [column for column in aligned.columns if column != "label_ret_fwd1"]
    aligned = aligned.dropna(subset=feature_columns, how="all")
    X_aligned = aligned[feature_columns]
    y_aligned = aligned["label_ret_fwd1"]

    logger.info(
        "Aligned effective factors and labels without look-ahead: before=%s, after=%s, features=%s",
        before,
        len(aligned),
        len(feature_columns),
    )
    return X_aligned, y_aligned


def split_by_time(
    X: pd.DataFrame,
    y: pd.Series,
    config: Config,
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Split panel samples into train, validation, and test periods.

    Inputs:
        X: Feature matrix indexed by (date, symbol).
        y: Label Series with the same index.
        config: Train/valid/test date boundaries.

    Outputs:
        Dictionary with keys train, valid, and test. Each value is (X_part, y_part).
    """

    X_panel = _ensure_panel_index(X)
    if isinstance(X_panel, pd.Series):
        X_panel = X_panel.to_frame()

    y_panel = y.copy()
    if not isinstance(y_panel.index, pd.MultiIndex):
        raise ValueError("y 必须使用 (date, code) MultiIndex。")
    y_panel = y_panel.sort_index()

    dates = pd.to_datetime(X_panel.index.get_level_values("date"))

    def select(start: str, end: str) -> tuple[pd.DataFrame, pd.Series]:
        mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
        part_X = X_panel.loc[mask]
        part_y = y_panel.reindex(part_X.index)
        return part_X, part_y

    return {
        "train": select(config.train_start, config.train_end),
        "valid": select(config.valid_start, config.valid_end),
        "test": select(config.test_start, config.test_end),
    }
