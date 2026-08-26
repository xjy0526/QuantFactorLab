"""Stateful grouped backtest with costs, rebalancing, and trade constraints."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict
from typing import Any, cast

import numpy as np
import pandas as pd

from quantfactorlab.backtest.audit import build_backtest_audit_report
from quantfactorlab.backtest.grouping import assign_factor_groups
from quantfactorlab.backtest.metrics import _annualized_return_from_daily, _information_ratio, calculate_max_drawdown
from quantfactorlab.backtest.result import BacktestResult
from quantfactorlab.config import Config
from quantfactorlab.exceptions import BacktestConfigurationError


def _stable_hash(value: Any) -> str:
    """Return a short stable SHA-256 identifier for public run metadata."""

    payload = json.dumps(value, sort_keys=True, default=str, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _data_fingerprint(panel: pd.DataFrame, columns: list[str]) -> str:
    """Fingerprint only the columns consumed by the backtest."""

    usable = panel.loc[:, [column for column in columns if column in panel.columns]].copy()
    values = pd.util.hash_pandas_object(usable, index=True).to_numpy().tobytes()
    return hashlib.sha256(values).hexdigest()[:16]


def _git_commit() -> str:
    """Return the current commit, or unknown outside a Git worktree."""

    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _rebalance_dates(dates: pd.DatetimeIndex, frequency: str) -> set[pd.Timestamp]:
    """Select the last observed trading date in each requested period."""

    unique = pd.DatetimeIndex(sorted(pd.unique(dates)))
    if frequency == "daily":
        return set(unique)
    period = "W-FRI" if frequency == "weekly" else "M"
    series = pd.Series(unique, index=unique)
    return set(pd.DatetimeIndex(series.groupby(unique.to_period(period)).max()))


def _equal_weights(codes: list[str], max_weight: float) -> dict[str, float]:
    """Create equal weights, leaving cash when the position cap binds."""

    if not codes:
        return {}
    weight = min(1.0 / len(codes), max_weight)
    return {code: weight for code in codes}


def _apply_trade_constraints(
    previous: dict[str, float],
    target: dict[str, float],
    date_lookup: pd.DataFrame,
    config: Config,
    side: str = "long",
) -> tuple[dict[str, float], float, float, int]:
    """Apply suspension, limit-move, and minimum-order constraints."""

    executed: dict[str, float] = {}
    buy_turnover = 0.0
    sell_turnover = 0.0
    blocked = 0
    for code in sorted(set(previous) | set(target)):
        old = float(previous.get(code, 0.0))
        desired = float(target.get(code, 0.0))
        delta = desired - old
        row = date_lookup.loc[code] if code in date_lookup.index else None
        suspended = bool(row.get("is_suspended", False)) if row is not None else False
        limit_up = bool(row.get("is_limit_up", False)) if row is not None else False
        limit_down = bool(row.get("is_limit_down", False)) if row is not None else False
        market_delta = delta if side == "long" else -delta
        blocked_trade = (
            (config.suspended_policy == "carry" and suspended)
            or (config.limit_move_policy == "carry" and market_delta > 0 and limit_up)
            or (config.limit_move_policy == "carry" and market_delta < 0 and limit_down)
        )
        if abs(delta) * config.portfolio_notional < config.min_trade_amount:
            blocked_trade = True
        if blocked_trade and delta != 0:
            desired = old
            delta = 0.0
            market_delta = 0.0
            blocked += 1
        if desired != 0:
            executed[code] = desired
        buy_turnover += max(market_delta, 0.0)
        sell_turnover += max(-market_delta, 0.0)
    return executed, buy_turnover, sell_turnover, blocked


def _portfolio_return(weights: dict[str, float], date_lookup: pd.DataFrame, label_col: str) -> tuple[float, int]:
    """Calculate close-to-next-close portfolio return and count missing held labels."""

    returns = date_lookup[label_col]
    total = 0.0
    missing = 0
    for code, weight in weights.items():
        value = returns.get(code, np.nan)
        if pd.isna(value):
            missing += 1
            value = 0.0
        total += weight * float(value)
    return total, missing


def _drift_weights(
    weights: dict[str, float], date_lookup: pd.DataFrame, label_col: str, portfolio_return: float
) -> dict[str, float]:
    """Drift long-only weights after one holding-period return."""

    if not weights or 1.0 + portfolio_return <= 0:
        return weights
    returns = date_lookup[label_col]
    drifted: dict[str, float] = {}
    for code, weight in weights.items():
        value = returns.get(code, 0.0)
        value = 0.0 if pd.isna(value) else float(value)
        new_weight = weight * (1.0 + value) / (1.0 + portfolio_return)
        if new_weight != 0:
            drifted[code] = new_weight
    return drifted


def _rank_ic(panel: pd.DataFrame, score_col: str, label_col: str) -> pd.Series:
    """Calculate daily cross-sectional Spearman IC."""

    def one_day(frame: pd.DataFrame) -> float:
        valid = frame[[score_col, label_col]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(valid) < 2 or valid[score_col].nunique() < 2 or valid[label_col].nunique() < 2:
            return np.nan
        return float(valid[score_col].corr(valid[label_col], method="spearman"))

    values = {pd.Timestamp(cast(Any, date)): one_day(frame) for date, frame in panel.groupby("date", sort=True)}
    return pd.Series(values, dtype=float, name="rank_ic").dropna()


def run_realistic_group_backtest(
    panel: pd.DataFrame,
    score_col: str,
    config: Config,
    *,
    label_col: str = "label_ret_fwd1",
    universe: str = "daily_tradable_universe",
    signal_is_effective: bool = True,
    selection_uses_test: bool = False,
) -> BacktestResult:
    """Run a separate realistic mode while preserving the legacy engine."""

    required = {"date", "code", score_col, label_col, "is_tradable"}
    missing = sorted(required - set(panel.columns))
    if missing:
        raise BacktestConfigurationError(
            f"realistic backtest missing columns: {missing}. 请先生成标准 score、label 和交易过滤字段。"
        )
    if config.max_position_weight <= 0 or config.max_position_weight > 1:
        raise BacktestConfigurationError("max_position_weight must be in (0, 1].")
    if config.rebalance_frequency not in {"daily", "weekly", "monthly"}:
        raise BacktestConfigurationError("rebalance_frequency must be daily, weekly, or monthly.")

    work = panel.copy()
    work["date"] = pd.to_datetime(work["date"], errors="raise")
    work["code"] = work["code"].astype(str)
    work = work.sort_values(["date", "code"]).replace([np.inf, -np.inf], np.nan)
    if work.duplicated(["date", "code"]).any():
        raise BacktestConfigurationError("realistic backtest requires unique date/code rows; 请先去重或完成日频聚合。")

    indexed = work.set_index(["date", "code"])
    eligible = (
        indexed["is_tradable"].fillna(False).astype(bool) & indexed[score_col].notna() & indexed[label_col].notna()
    )
    groups = assign_factor_groups(indexed.loc[eligible, score_col], config, descending=True)
    if groups.empty:
        raise BacktestConfigurationError(
            f"{score_col}: no date can form {config.n_groups} complete groups. 请检查截面样本数或减少 n_groups。"
        )

    dates = pd.DatetimeIndex(sorted(work["date"].unique()))
    rebalance_dates = _rebalance_dates(dates, config.rebalance_frequency)
    previous: dict[int, dict[str, float]] = {group: {} for group in range(1, config.n_groups + 1)}
    short_previous: dict[str, float] = {}
    return_rows: list[dict[str, Any]] = []
    turnover_rows: list[dict[str, Any]] = []
    position_rows: list[dict[str, Any]] = []
    valid_count_rows: dict[pd.Timestamp, int] = {}

    for date in dates:
        date_frame = work.loc[work["date"].eq(date)].copy()
        date_lookup = date_frame.set_index("code")
        valid_count_rows[pd.Timestamp(date)] = int(
            (
                date_frame["is_tradable"].fillna(False).astype(bool)
                & date_frame[score_col].notna()
                & date_frame[label_col].notna()
            ).sum()
        )
        group_dates = groups.index.get_level_values("date")
        date_groups = groups.loc[group_dates == date] if date in group_dates else pd.Series(dtype=int)
        do_rebalance = date in rebalance_dates and not date_groups.empty
        daily_returns: dict[str, Any] = {"date": pd.Timestamp(date)}
        daily_turnover: dict[str, Any] = {"date": pd.Timestamp(date), "is_rebalance": do_rebalance}

        for group in range(1, config.n_groups + 1):
            old = previous[group]
            target = old
            buy = sell = 0.0
            blocked = 0
            if do_rebalance:
                members = date_groups.droplevel("date")
                codes = members.loc[members.eq(group)].index.astype(str).tolist()
                desired = _equal_weights(codes, config.max_position_weight)
                target, buy, sell, blocked = _apply_trade_constraints(old, desired, date_lookup, config)
            gross_return, missing_held = _portfolio_return(target, date_lookup, label_col)
            trading_cost = (buy + sell) * (
                config.commission_bps + config.slippage_bps
            ) / 10_000.0 + sell * config.stamp_duty_bps / 10_000.0
            daily_returns[f"group_{group}"] = gross_return
            daily_returns[f"group_{group}_net"] = gross_return - trading_cost
            daily_turnover[f"group_{group}_buy_turnover"] = buy
            daily_turnover[f"group_{group}_sell_turnover"] = sell
            daily_turnover[f"group_{group}_one_way_turnover"] = 0.5 * (buy + sell)
            daily_turnover[f"group_{group}_two_way_turnover"] = buy + sell
            daily_turnover[f"group_{group}_cost"] = trading_cost
            daily_turnover[f"group_{group}_blocked_trades"] = blocked
            daily_turnover[f"group_{group}_missing_held_returns"] = missing_held
            if group in {1, config.n_groups}:
                for code, weight in target.items():
                    position_rows.append({"date": pd.Timestamp(date), "code": code, "group": group, "weight": weight})
            previous[group] = _drift_weights(target, date_lookup, label_col, gross_return)

        short_target = short_previous
        short_buy = short_sell = 0.0
        short_blocked = 0
        if do_rebalance:
            members = date_groups.droplevel("date")
            short_codes = members.loc[members.eq(config.n_groups)].index.astype(str).tolist()
            short_desired = _equal_weights(short_codes, config.max_position_weight)
            short_target, short_buy, short_sell, short_blocked = _apply_trade_constraints(
                short_previous, short_desired, date_lookup, config, side="short"
            )
        short_underlying_return, short_missing = _portfolio_return(short_target, date_lookup, label_col)
        short_portfolio_return = -short_underlying_return
        daily_returns["top_bottom_gross"] = daily_returns["group_1"] + short_portfolio_return
        daily_turnover["top_bottom_short_buy_turnover"] = short_buy
        daily_turnover["top_bottom_short_sell_turnover"] = short_sell
        daily_turnover["top_bottom_short_two_way_turnover"] = short_buy + short_sell
        daily_turnover["top_bottom_short_blocked_trades"] = short_blocked
        daily_turnover["top_bottom_short_missing_held_returns"] = short_missing
        short_previous = _drift_weights(short_target, date_lookup, label_col, short_portfolio_return)

        return_rows.append(daily_returns)
        turnover_rows.append(daily_turnover)

    returns = pd.DataFrame(return_rows).set_index("date").sort_index()
    turnover = pd.DataFrame(turnover_rows).set_index("date").sort_index()
    gross_cols = [f"group_{group}" for group in range(1, config.n_groups + 1)]
    net_cols = [f"group_{group}_net" for group in range(1, config.n_groups + 1)]
    group_returns = returns[gross_cols]
    group_net_returns = returns[net_cols].rename(
        columns={f"group_{g}_net": f"group_{g}" for g in range(1, config.n_groups + 1)}
    )
    benchmark = (
        work.loc[work["is_tradable"].fillna(False).astype(bool) & work[label_col].notna()]
        .groupby("date")[label_col]
        .mean()
        .reindex(dates)
        .fillna(0.0)
    )
    benchmark.name = "benchmark_ret"
    excess = group_returns.sub(benchmark, axis=0)
    cumulative_excess = (1.0 + group_returns).cumprod().div((1.0 + benchmark).cumprod(), axis=0) - 1.0

    top = "group_1"
    top_bottom_gross = returns["top_bottom_gross"].rename("gross_return")
    top_turn = turnover["group_1_two_way_turnover"]
    bottom_turn = turnover["top_bottom_short_two_way_turnover"]
    bottom_sell = turnover["top_bottom_short_sell_turnover"]
    top_sell = turnover["group_1_sell_turnover"]
    base_cost = (top_turn + bottom_turn) * (config.commission_bps + config.slippage_bps) / 10_000.0 + (
        top_sell + bottom_sell
    ) * config.stamp_duty_bps / 10_000.0
    top_bottom_base_net = (top_bottom_gross - base_cost).rename("net_return")
    top_bottom = pd.concat([top_bottom_gross, top_bottom_base_net], axis=1)
    for bps in (0.0, 5.0, 10.0, 20.0):
        scenario_cost = (top_turn + bottom_turn) * bps / 10_000.0 + (
            top_sell + bottom_sell
        ) * config.stamp_duty_bps / 10_000.0
        top_bottom[f"net_{int(bps)}bps"] = top_bottom_gross - scenario_cost

    ic_series = _rank_ic(work.loc[work["is_tradable"].fillna(False).astype(bool)], score_col, label_col)
    nav = (1.0 + top_bottom_base_net).cumprod()
    annual_group_returns = group_returns.mean() * config.annualization_days
    monotonicity = annual_group_returns.corr(
        pd.Series(range(config.n_groups, 0, -1), index=gross_cols), method="spearman"
    )
    total_gross = float(top_bottom_gross.sum())
    total_cost = float((top_bottom_gross - top_bottom_base_net).sum())
    summary = {
        "valid_days": int(len(group_returns)),
        "average_valid_stocks": float(pd.Series(valid_count_rows).mean()),
        "rank_ic_mean": float(ic_series.mean()) if not ic_series.empty else np.nan,
        "rank_ic_ir": _information_ratio(ic_series, config.annualization_days),
        "top_ann_excess_return": _annualized_return_from_daily(excess[top], config.annualization_days),
        "top_information_ratio": _information_ratio(excess[top], config.annualization_days),
        "top_bottom_gross_ann_return": _annualized_return_from_daily(top_bottom_gross, config.annualization_days),
        "top_bottom_net_ann_return": _annualized_return_from_daily(top_bottom_base_net, config.annualization_days),
        "top_bottom_net_ir": _information_ratio(top_bottom_base_net, config.annualization_days),
        "top_bottom_net_max_drawdown": calculate_max_drawdown(nav),
        "top_bottom_win_rate": float(top_bottom_base_net.gt(0).mean()),
        "group_monotonicity": float(monotonicity) if pd.notna(monotonicity) else np.nan,
        "average_one_way_turnover": float((0.5 * (top_turn + bottom_turn)).mean()),
        "average_two_way_turnover": float((top_turn + bottom_turn).mean()),
        "cost_erosion_ratio": total_cost / abs(total_gross) if total_gross != 0 else np.nan,
        "capacity_risk": "high" if float((top_turn + bottom_turn).mean()) > 1.0 else "moderate_or_unassessed",
    }
    audit = build_backtest_audit_report(
        work, config, signal_is_effective=signal_is_effective, selection_uses_test=selection_uses_test
    ).checks
    cost_config = {
        "commission_bps": config.commission_bps,
        "slippage_bps": config.slippage_bps,
        "stamp_duty_bps": config.stamp_duty_bps,
        "rebalance_frequency": config.rebalance_frequency,
        "max_position_weight": config.max_position_weight,
        "min_trade_amount": config.min_trade_amount,
        "portfolio_notional": config.portfolio_notional,
        "limit_move_policy": config.limit_move_policy,
        "suspended_policy": config.suspended_policy,
    }
    alignment = {
        "raw_factor_date": "T-1 or earlier",
        "signal_date": "T",
        "execution": "T close",
        "return_interval": "T close to T+1 close",
        "factor_lag_days": config.factor_lag_days,
    }
    hash_config = {key: value for key, value in asdict(config).items() if key != "tushare_token"}
    return BacktestResult(
        run_id=str(config.run_id or "manual"),
        factor_or_model=score_col,
        universe=universe,
        signal_alignment=alignment,
        cost_config=cost_config,
        group_returns=group_returns,
        ic_series=ic_series,
        turnover_series=turnover,
        summary_metrics=summary,
        audit_flags=audit,
        data_fingerprint=_data_fingerprint(work, ["date", "code", score_col, label_col, "is_tradable"]),
        config_hash=_stable_hash(hash_config),
        git_commit=_git_commit(),
        benchmark_returns=benchmark,
        group_net_returns=group_net_returns,
        group_excess_returns=excess,
        cumulative_group_excess=cumulative_excess,
        top_bottom_returns=top_bottom,
        daily_valid_counts=pd.Series(valid_count_rows, name="valid_stock_count").sort_index(),
        positions=pd.DataFrame(position_rows),
    )
