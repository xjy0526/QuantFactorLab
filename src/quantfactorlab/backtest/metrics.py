"""Reusable portfolio return and drawdown metrics."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd


def _safe_artifact_name(name: str) -> str:
    """Convert a factor/model name into a safe filename stem."""

    cleaned = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", str(name)).strip("_")
    return cleaned or "factor"


def _as_panel_series(series: pd.Series, name: str) -> pd.Series:
    """Normalize a Series to a sorted (date, code) MultiIndex."""

    out = series.copy()
    out.name = name
    if not isinstance(out.index, pd.MultiIndex):
        raise ValueError(f"{name} 必须使用 (date, code) MultiIndex。")
    if "date" not in out.index.names or "code" not in out.index.names:
        if out.index.nlevels < 2:
            raise ValueError(f"{name} 的 MultiIndex 至少需要 date/code 两层。")
        out.index = out.index.set_names(["date", "code"] + list(out.index.names[2:]))
    out.index = pd.MultiIndex.from_arrays(
        [
            pd.to_datetime(out.index.get_level_values("date")),
            out.index.get_level_values("code").astype(str),
        ],
        names=["date", "code"],
    )
    return out.sort_index()


def _annualized_return_from_daily(daily_returns: pd.Series, annualization_days: int) -> float:
    """Annualized arithmetic return from a daily return series."""

    values = daily_returns.dropna()
    if values.empty:
        return np.nan
    return float(values.mean() * annualization_days)


def _annualized_vol_from_daily(daily_returns: pd.Series, annualization_days: int) -> float:
    """Annualized volatility from daily returns."""

    values = daily_returns.dropna()
    if len(values) < 2:
        return np.nan
    return float(values.std(ddof=1) * np.sqrt(annualization_days))


def _information_ratio(daily_returns: pd.Series, annualization_days: int) -> float:
    """Annualized mean/std ratio for an active-return series."""

    values = daily_returns.dropna()
    if len(values) < 2:
        return np.nan
    std = values.std(ddof=1)
    if not np.isfinite(std) or std == 0:
        return np.nan
    return float(values.mean() / std * np.sqrt(annualization_days))


def calculate_max_drawdown(nav: pd.Series) -> float:
    """Calculate positive maximum drawdown magnitude from a NAV series.

    Inputs:
        nav: Net asset value or relative wealth series. It should usually start
            around 1. Values <= 0 are treated as invalid.

    Outputs:
        Positive maximum drawdown magnitude, e.g. 0.25 means -25%.
    """

    wealth = pd.Series(nav).replace([np.inf, -np.inf], np.nan).dropna()
    wealth = wealth.loc[wealth > 0]
    if wealth.empty:
        return np.nan
    running_peak = wealth.cummax()
    drawdown = wealth / running_peak - 1.0
    return float(max(0.0, -drawdown.min()))
