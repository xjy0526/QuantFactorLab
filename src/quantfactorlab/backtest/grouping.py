"""Daily cross-sectional grouping and Top-Bottom backtests."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Literal

import numpy as np
import pandas as pd

from quantfactorlab.backtest.metrics import (
    _annualized_return_from_daily,
    _annualized_vol_from_daily,
    _as_panel_series,
    _information_ratio,
    calculate_max_drawdown,
)
from quantfactorlab.backtest.plots import plot_group_excess_curves, plot_top_bottom_curve, save_backtest_curves
from quantfactorlab.config import BacktestResult, Config
from quantfactorlab.data.preprocess import _ensure_panel_index


def assign_factor_groups(
    scores: pd.Series,
    config: Config,
    descending: bool = True,
) -> pd.Series:
    """Assign daily cross-sectional 20 groups by score.

    Inputs:
        scores: Series indexed by (date, symbol).
        config: n_groups, normally 20.
        descending: If True, group 1 contains the highest score values.

    Outputs:
        Integer Series indexed by (date, symbol). Group labels run from 1 to 20.
    """

    logger = logging.getLogger("alpha_coursework")
    score_series = _as_panel_series(scores.dropna(), "score")
    n_groups = config.n_groups
    group_pieces: list[pd.Series] = []
    skipped: list[dict[str, Any]] = []

    for date, date_scores in score_series.groupby(level="date", sort=True):
        date_scores = date_scores.droplevel("date")
        n = len(date_scores)
        unique_count = int(date_scores.nunique(dropna=True))
        if n < n_groups or unique_count < n_groups:
            skipped.append(
                {
                    "date": pd.Timestamp(date),
                    "sample_count": n,
                    "unique_count": unique_count,
                    "reason": "sample_count_or_unique_count_less_than_group_num",
                }
            )
            continue

        try:
            qcut_key = -date_scores if descending else date_scores
            labels = list(range(1, n_groups + 1))
            groups = pd.qcut(qcut_key, q=n_groups, labels=labels, duplicates="raise")
            groups = pd.Series(groups.astype(int), index=date_scores.index)
        except Exception as exc:
            if unique_count < n_groups:
                skipped.append(
                    {
                        "date": pd.Timestamp(date),
                        "sample_count": n,
                        "unique_count": unique_count,
                        "reason": f"qcut_failed_and_too_few_unique_values: {exc}",
                    }
                )
                continue

            rank = date_scores.rank(method="first", ascending=not descending)
            groups = np.floor((rank - 1) * n_groups / n).astype(int) + 1
            groups = groups.clip(lower=1, upper=n_groups).astype(int)

        if set(groups.dropna().astype(int).unique()) != set(range(1, n_groups + 1)):
            skipped.append(
                {
                    "date": pd.Timestamp(date),
                    "sample_count": n,
                    "unique_count": unique_count,
                    "reason": "not_all_groups_present_after_assignment",
                }
            )
            continue

        groups.index = pd.MultiIndex.from_arrays(
            [[pd.Timestamp(date)] * len(groups), groups.index.astype(str)],
            names=["date", "code"],
        )
        group_pieces.append(groups.rename("group"))

    if skipped:
        logger.warning(
            "Skipped %s trading days during %s-group assignment; first examples: %s",
            len(skipped),
            n_groups,
            skipped[:5],
        )

    if not group_pieces:
        return pd.Series(dtype="Int64", name="group", index=pd.MultiIndex.from_arrays([[], []], names=["date", "code"]))

    return pd.concat(group_pieces).sort_index().astype(int)


def run_group_backtest(
    name: str,
    scores: pd.Series,
    realized_returns: pd.Series,
    sample_filter: pd.Series,
    config: Config,
) -> BacktestResult:
    """Run the 20-group equal-weight backtest for one factor or model score.

    Inputs:
        name: Factor/model score name.
        scores: Prediction scores indexed by (date, symbol).
        realized_returns: Same-date realized returns.
        sample_filter: Eligibility mask.
        config: Group count and annualization settings.

    Outputs:
        BacktestResult containing group returns, market equal-weight benchmark,
        cumulative excess curves, top-bottom return series, and metrics.
    """

    logger = logging.getLogger("alpha_coursework")
    n_groups = config.n_groups

    score_series = _as_panel_series(scores, name).rename("factor")
    return_series = _as_panel_series(realized_returns, "label_ret_fwd1").rename("label_ret_fwd1")

    if isinstance(sample_filter, pd.DataFrame):
        if "is_tradable" not in sample_filter.columns:
            raise ValueError("sample_filter DataFrame 必须包含 is_tradable 列。")
        mask_series = _ensure_panel_index(sample_filter)["is_tradable"]
    else:
        mask_series = sample_filter
    mask_series = _as_panel_series(mask_series.astype(bool), "is_tradable").rename("is_tradable")

    aligned = pd.concat([score_series, return_series, mask_series], axis=1, join="inner")
    aligned = aligned.replace([np.inf, -np.inf], np.nan)
    aligned = aligned.loc[aligned["is_tradable"] & aligned["factor"].notna() & aligned["label_ret_fwd1"].notna()].copy()

    if aligned.empty:
        raise ValueError(f"{name}: 没有满足 is_tradable 且 factor/label 非缺失的样本。")

    groups = assign_factor_groups(aligned["factor"], config=config, descending=True)
    if groups.empty:
        raise ValueError(f"{name}: 所有交易日均无法分成 {n_groups} 组。")

    aligned = aligned.join(groups, how="inner")
    if aligned.empty:
        raise ValueError(f"{name}: 分组后没有剩余样本。")

    grouped_returns = (
        aligned.groupby(["date", "group"], sort=True)["label_ret_fwd1"].mean().unstack("group").sort_index()
    )
    full_group_cols = list(range(1, n_groups + 1))
    grouped_returns = grouped_returns.reindex(columns=full_group_cols)
    grouped_returns = grouped_returns.dropna(how="any")
    if grouped_returns.empty:
        raise ValueError(f"{name}: 没有任何交易日同时拥有完整 {n_groups} 组收益。")

    valid_dates = grouped_returns.index
    benchmark_returns = (
        aligned.loc[aligned.index.get_level_values("date").isin(valid_dates)]
        .groupby(level="date")["label_ret_fwd1"]
        .mean()
        .reindex(valid_dates)
        .rename("benchmark_ret")
    )

    group_returns = grouped_returns.rename(columns={i: f"group_{i}" for i in full_group_cols})
    excess_returns = group_returns.sub(benchmark_returns, axis=0)
    excess_returns = excess_returns.rename(columns={col: f"excess_ret_{col}" for col in group_returns.columns})

    group_nav = (1.0 + group_returns).cumprod()
    benchmark_nav = (1.0 + benchmark_returns).cumprod()
    cumulative_excess = group_nav.div(benchmark_nav, axis=0) - 1.0
    cumulative_excess = cumulative_excess.rename(columns={col: f"excess_nav_{col}" for col in group_returns.columns})

    top_bottom_returns = (group_returns["group_1"] - group_returns[f"group_{n_groups}"]).rename("top_bottom_ret")

    metrics = calculate_backtest_metrics(
        name=name,
        group_returns=group_returns,
        benchmark_returns=benchmark_returns,
        scores=aligned["factor"],
        realized_returns=aligned["label_ret_fwd1"],
        config=config,
    )
    rank_ic_series = (
        aligned.groupby(level="date")
        .apply(
            lambda frame: (
                frame["factor"].corr(frame["label_ret_fwd1"], method="spearman")
                if len(frame) >= 2 and frame["factor"].nunique() > 1 and frame["label_ret_fwd1"].nunique() > 1
                else np.nan
            )
        )
        .dropna()
        .rename("rank_ic")
    )
    daily_valid_counts = aligned.groupby(level="date").size().reindex(valid_dates).rename("valid_stock_count")
    annual_group_returns = group_returns.mean() * config.annualization_days
    expected_order = pd.Series(range(config.n_groups, 0, -1), index=group_returns.columns, dtype=float)
    metrics["top_bottom_win_rate"] = float(top_bottom_returns.gt(0).mean())
    metrics["group_monotonicity"] = float(annual_group_returns.corr(expected_order, method="spearman"))
    metrics["effective_trading_days"] = int(len(group_returns))
    metrics["average_valid_stocks"] = float(daily_valid_counts.mean())
    metrics["minimum_valid_stocks"] = int(daily_valid_counts.min())

    logger.info(
        "%s backtest completed: valid_days=%s, samples=%s, groups=%s",
        name,
        len(group_returns),
        len(aligned),
        n_groups,
    )
    return BacktestResult(
        name=name,
        group_returns=group_returns,
        benchmark_returns=benchmark_returns,
        excess_returns=excess_returns,
        cumulative_excess=cumulative_excess,
        top_bottom_returns=top_bottom_returns,
        metrics=metrics,
        rank_ic_series=rank_ic_series,
        daily_valid_counts=daily_valid_counts,
    )


def get_backtest_group_assignments(
    scores: pd.Series,
    realized_returns: pd.Series,
    sample_filter: pd.Series,
    config: Config,
) -> pd.Series:
    """Rebuild valid group membership for a backtest using the existing grouping rules."""

    score_series = _as_panel_series(scores, "factor").rename("factor")
    return_series = _as_panel_series(realized_returns, "label_ret_fwd1").rename("label_ret_fwd1")

    if isinstance(sample_filter, pd.DataFrame):
        if "is_tradable" not in sample_filter.columns:
            raise ValueError("sample_filter DataFrame 必须包含 is_tradable 列。")
        mask_series = _ensure_panel_index(sample_filter)["is_tradable"]
    else:
        mask_series = sample_filter
    mask_series = _as_panel_series(mask_series.astype(bool), "is_tradable").rename("is_tradable")

    aligned = pd.concat([score_series, return_series, mask_series], axis=1, join="inner")
    aligned = aligned.replace([np.inf, -np.inf], np.nan)
    aligned = aligned.loc[aligned["is_tradable"] & aligned["factor"].notna() & aligned["label_ret_fwd1"].notna()].copy()
    if aligned.empty:
        return pd.Series(dtype="Int64", name="group", index=pd.MultiIndex.from_arrays([[], []], names=["date", "code"]))

    groups = assign_factor_groups(aligned["factor"], config=config, descending=True)
    if groups.empty:
        return groups

    grouped_returns = (
        aligned.join(groups, how="inner")
        .groupby(["date", "group"], sort=True)["label_ret_fwd1"]
        .mean()
        .unstack("group")
        .reindex(columns=list(range(1, config.n_groups + 1)))
        .dropna(how="any")
    )
    if grouped_returns.empty:
        return pd.Series(dtype="Int64", name="group", index=pd.MultiIndex.from_arrays([[], []], names=["date", "code"]))

    valid_dates = grouped_returns.index
    return groups.loc[groups.index.get_level_values("date").isin(valid_dates)].sort_index()


def calculate_backtest_metrics(
    name: str,
    group_returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    scores: pd.Series,
    realized_returns: pd.Series,
    config: Config,
) -> pd.Series:
    """Calculate performance and IC metrics.

    Inputs:
        name: Factor/model name.
        group_returns: Date x group return table.
        benchmark_returns: Equal-weight market benchmark by date.
        scores: Cross-sectional factor/model scores.
        realized_returns: Same-date realized returns.
        config: Annualization settings.

    Outputs:
        Series containing:
        - annualized excess return for each group or key groups
        - information ratio
        - excess maximum drawdown
        - top-bottom annualized return
        - top-bottom IR
        - mean RankIC and RankIC IR
    """

    n_groups = config.n_groups
    ann_days = config.annualization_days
    group_1 = "group_1"
    bottom_group = f"group_{n_groups}"
    if group_1 not in group_returns.columns or bottom_group not in group_returns.columns:
        raise ValueError(f"group_returns 必须包含 {group_1} 和 {bottom_group}。")

    benchmark_returns = benchmark_returns.reindex(group_returns.index)
    excess_returns = group_returns.sub(benchmark_returns, axis=0)
    group_nav = (1.0 + group_returns).cumprod()
    benchmark_nav = (1.0 + benchmark_returns).cumprod()
    relative_nav = group_nav.div(benchmark_nav, axis=0)

    top_excess = excess_returns[group_1]
    top_bottom = (group_returns[group_1] - group_returns[bottom_group]).rename("top_bottom_ret")
    top_bottom_nav = (1.0 + top_bottom.fillna(0.0)).cumprod()

    scores = _as_panel_series(scores, "factor")
    realized_returns = _as_panel_series(realized_returns, "label_ret_fwd1")
    ic_input = pd.concat([scores, realized_returns], axis=1, join="inner").dropna()
    ic_input = ic_input.loc[ic_input.index.get_level_values("date").isin(group_returns.index)]

    rank_ic = ic_input.groupby(level="date").apply(
        lambda x: (
            x["factor"].corr(x["label_ret_fwd1"], method="spearman")
            if len(x) >= 2 and x["factor"].nunique() > 1 and x["label_ret_fwd1"].nunique() > 1
            else np.nan
        )
    )
    rank_ic = rank_ic.dropna()
    rank_ic_mean = float(rank_ic.mean()) if not rank_ic.empty else np.nan
    rank_ic_std = rank_ic.std(ddof=1) if len(rank_ic) >= 2 else np.nan
    rank_ic_ir = (
        float(rank_ic_mean / rank_ic_std * np.sqrt(ann_days))
        if np.isfinite(rank_ic_std) and rank_ic_std != 0
        else np.nan
    )

    metrics: dict[str, Any] = {
        "factor_name": name,
        "start_date": group_returns.index.min(),
        "end_date": group_returns.index.max(),
        "valid_days": int(len(group_returns)),
        "ann_excess_return": _annualized_return_from_daily(top_excess, ann_days),
        "excess_vol": _annualized_vol_from_daily(top_excess, ann_days),
        "information_ratio": _information_ratio(top_excess, ann_days),
        "excess_max_drawdown": calculate_max_drawdown(relative_nav[group_1]),
        "top_bottom_ann_return": _annualized_return_from_daily(top_bottom, ann_days),
        "top_bottom_ir": _information_ratio(top_bottom, ann_days),
        "top_bottom_max_drawdown": calculate_max_drawdown(top_bottom_nav),
        "rank_ic_mean": rank_ic_mean,
        "rank_ic_ir": rank_ic_ir,
        "rank_ic_count": int(len(rank_ic)),
        "benchmark_ann_return": _annualized_return_from_daily(benchmark_returns, ann_days),
        "group_1_ann_return": _annualized_return_from_daily(group_returns[group_1], ann_days),
        f"group_{n_groups}_ann_return": _annualized_return_from_daily(group_returns[bottom_group], ann_days),
    }

    for column in group_returns.columns:
        excess = excess_returns[column]
        metrics[f"{column}_ann_excess_return"] = _annualized_return_from_daily(excess, ann_days)
        metrics[f"{column}_information_ratio"] = _information_ratio(excess, ann_days)
        metrics[f"{column}_excess_max_drawdown"] = calculate_max_drawdown(relative_nav[column])

    return pd.Series(metrics, name=name)


def run_single_factor_group_backtest(
    processed_df: pd.DataFrame,
    factor_col: str,
    config: Config,
    label_col: str = "label_ret_fwd1",
    benchmark: Literal["equal_weight"] = "equal_weight",
    group_num: int = 20,
    save_outputs: bool = True,
) -> BacktestResult:
    """Run and optionally save a 20-group single-factor backtest.

    Example:
        config = Config()
        processed_df = pd.read_parquet("output/tables/factors_processed.parquet")
        result = run_single_factor_group_backtest(processed_df, "mom_5", config)
    """

    if benchmark != "equal_weight":
        raise ValueError("当前实现仅支持 benchmark='equal_weight'。")
    required = {"date", "code", factor_col, label_col, "is_tradable"}
    missing = sorted(required - set(processed_df.columns))
    if missing:
        raise ValueError(f"processed_df 缺少回测必要列: {missing}")

    local_config = replace(config, n_groups=group_num) if group_num != config.n_groups else config
    panel = processed_df.copy()
    panel["date"] = pd.to_datetime(panel["date"], errors="coerce")
    panel["code"] = panel["code"].astype(str)
    panel = panel.sort_values(["date", "code"]).set_index(["date", "code"])

    result = run_group_backtest(
        name=factor_col,
        scores=panel[factor_col],
        realized_returns=panel[label_col],
        sample_filter=panel["is_tradable"],
        config=local_config,
    )

    if save_outputs:
        plot_group_excess_curves(result, local_config)
        plot_top_bottom_curve(result, local_config)
        save_backtest_curves(result, local_config)
    return result
