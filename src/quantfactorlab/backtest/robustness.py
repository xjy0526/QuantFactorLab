"""Transparent robustness slices for final evaluation, never parameter tuning."""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping

import numpy as np
import pandas as pd

from quantfactorlab.backtest.metrics import _annualized_return_from_daily, _information_ratio, calculate_max_drawdown
from quantfactorlab.backtest.realistic import run_realistic_group_backtest
from quantfactorlab.backtest.result import BacktestResult
from quantfactorlab.config import Config


def summarize_return_slices(returns: pd.Series, slices: pd.Series, annualization_days: int = 252) -> pd.DataFrame:
    """Summarize a fixed return series by an externally defined slice."""

    rows = []
    aligned = pd.concat([returns.rename("return"), slices.rename("slice")], axis=1).dropna()
    for name, frame in aligned.groupby("slice", sort=True):
        values = frame["return"]
        rows.append(
            {
                "slice": name,
                "days": len(values),
                "ann_return": _annualized_return_from_daily(values, annualization_days),
                "ir": _information_ratio(values, annualization_days),
                "max_drawdown": calculate_max_drawdown((1.0 + values).cumprod()),
                "win_rate": float(values.gt(0).mean()),
            }
        )
    return pd.DataFrame(rows)


def yearly_performance(result: BacktestResult, annualization_days: int = 252) -> pd.DataFrame:
    """Return fixed-strategy net performance by calendar year."""

    returns = result.top_bottom_returns["net_return"]
    years = pd.DatetimeIndex(returns.index).year
    return summarize_return_slices(returns, pd.Series(years, index=returns.index), annualization_days)


def classify_market_regime(benchmark_returns: pd.Series, window: int = 60, threshold: float = 0.10) -> pd.Series:
    """Classify bull/bear/sideways using trailing benchmark wealth only."""

    trailing = (1.0 + benchmark_returns.fillna(0.0)).rolling(window, min_periods=window).apply(np.prod, raw=True) - 1.0
    regime_values: np.ndarray = np.full(len(trailing), "sideways", dtype=object)
    regime_values[(trailing > threshold).to_numpy()] = "bull"
    regime_values[(trailing < -threshold).to_numpy()] = "bear"
    regime_values[trailing.isna().to_numpy()] = None
    return pd.Series(
        regime_values,
        index=benchmark_returns.index,
        dtype="string",
        name="market_regime",
    )


def market_regime_performance(result: BacktestResult, annualization_days: int = 252) -> pd.DataFrame:
    """Summarize net returns under a transparent trailing benchmark regime."""

    return summarize_return_slices(
        result.top_bottom_returns["net_return"], classify_market_regime(result.benchmark_returns), annualization_days
    )


def run_cost_scenarios(result: BacktestResult, annualization_days: int = 252) -> pd.DataFrame:
    """Compare the fixed holdings under 0, 5, 10, and 20 bps assumptions."""

    rows = []
    for bps in (0, 5, 10, 20):
        returns = result.top_bottom_returns[f"net_{bps}bps"]
        rows.append(
            {
                "cost_bps": bps,
                "ann_return": _annualized_return_from_daily(returns, annualization_days),
                "ir": _information_ratio(returns, annualization_days),
                "max_drawdown": calculate_max_drawdown((1.0 + returns).cumprod()),
            }
        )
    return pd.DataFrame(rows)


def run_rebalance_frequency_scenarios(
    panel: pd.DataFrame, score_col: str, config: Config, frequencies: tuple[str, ...] = ("daily", "weekly", "monthly")
) -> pd.DataFrame:
    """Evaluate fixed scores under multiple predeclared rebalance frequencies."""

    rows = []
    for frequency in frequencies:
        result = run_realistic_group_backtest(panel, score_col, replace(config, rebalance_frequency=frequency))
        rows.append({"rebalance_frequency": frequency, **result.summary_metrics})
    return pd.DataFrame(rows)


def run_universe_scenarios(panel: pd.DataFrame, score_col: str, config: Config) -> pd.DataFrame:
    """Compare fixed-score performance across daily market-cap terciles."""

    if "market_cap" not in panel.columns and "log_market_cap" not in panel.columns:
        return pd.DataFrame([{"universe": "market_cap_unavailable", "status": "skipped"}])
    cap_col = "market_cap" if "market_cap" in panel.columns else "log_market_cap"
    work = panel.copy()
    work["cap_bucket"] = work.groupby("date")[cap_col].transform(
        lambda values: pd.qcut(values.rank(method="first"), 3, labels=("small", "mid", "large"))
    )
    rows = []
    for bucket in ("small", "mid", "large"):
        subset = work.loc[work["cap_bucket"].eq(bucket)].copy()
        try:
            result = run_realistic_group_backtest(subset, score_col, config, universe=f"market_cap_{bucket}")
            rows.append({"universe": bucket, **result.summary_metrics})
        except ValueError as exc:
            rows.append({"universe": bucket, "status": "skipped", "reason": str(exc)})
    return pd.DataFrame(rows)


def run_industry_scenarios(panel: pd.DataFrame, score_col: str, config: Config) -> pd.DataFrame:
    """Evaluate fixed scores within industries with sufficient cross-sections."""

    if "industry" not in panel.columns:
        return pd.DataFrame([{"industry": "unavailable", "status": "skipped"}])
    rows = []
    for industry, subset in panel.groupby("industry", dropna=True):
        try:
            result = run_realistic_group_backtest(subset, score_col, config, universe=f"industry_{industry}")
            rows.append({"industry": industry, **result.summary_metrics})
        except ValueError as exc:
            rows.append({"industry": industry, "status": "skipped", "reason": str(exc)})
    return pd.DataFrame(rows)


def run_stock_pool_filter_scenarios(
    panel: pd.DataFrame,
    score_col: str,
    filters: Mapping[str, pd.Series],
    config: Config,
) -> pd.DataFrame:
    """Evaluate predeclared date-aware stock-pool masks on fixed scores."""

    rows = []
    for name, mask in filters.items():
        aligned_mask = pd.Series(mask, index=panel.index).fillna(False).astype(bool)
        subset = panel.loc[aligned_mask].copy()
        try:
            result = run_realistic_group_backtest(subset, score_col, config, universe=name)
            rows.append({"stock_pool": name, **result.summary_metrics})
        except ValueError as exc:
            rows.append({"stock_pool": name, "status": "skipped", "reason": str(exc)})
    return pd.DataFrame(rows)


def run_factor_parameter_sensitivity(
    panel: pd.DataFrame, score_columns: Mapping[str, str], config: Config
) -> pd.DataFrame:
    """Evaluate predeclared factor variants without selecting on test results."""

    rows = []
    for parameter_label, score_col in score_columns.items():
        result = run_realistic_group_backtest(panel, score_col, config, universe="fixed_parameter_sensitivity")
        rows.append({"parameter": parameter_label, "score_column": score_col, **result.summary_metrics})
    return pd.DataFrame(rows)
