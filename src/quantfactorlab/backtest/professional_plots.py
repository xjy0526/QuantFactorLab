"""One-chart-per-file visualizations for standard backtest results."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quantfactorlab.backtest.result import BacktestResult


def _save(fig: plt.Figure, path: Path) -> Path:
    """Save one publication-ready figure."""

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_standard_backtest(result: BacktestResult, figure_dir: Path) -> list[Path]:
    """Generate the required standalone realistic-backtest figures."""

    figure_dir.mkdir(parents=True, exist_ok=True)
    dates = result.group_returns.index
    start = dates.min().date() if len(dates) else "NA"
    end = dates.max().date() if len(dates) else "NA"
    cost = result.cost_config
    cost_text = (
        f"commission {cost.get('commission_bps', 0):g} bps + slippage {cost.get('slippage_bps', 0):g} bps "
        f"+ stamp duty {cost.get('stamp_duty_bps', 0):g} bps"
    )
    paths: list[Path] = []

    fig, ax = plt.subplots(figsize=(12, 6))
    result.cumulative_group_excess.plot(ax=ax, linewidth=1.1, legend=False)
    ax.set(
        title=f"20-Group Cumulative Excess Return | {result.factor_or_model} | {start} to {end}",
        xlabel="Date",
        ylabel="Cumulative excess return",
    )
    ax.grid(alpha=0.25)
    paths.append(_save(fig, figure_dir / "group_cumulative_excess.png"))

    fig, ax = plt.subplots(figsize=(12, 6))
    ((1.0 + result.top_bottom_returns["net_return"]).cumprod() - 1.0).plot(ax=ax, linewidth=2.0)
    ax.set(
        title=f"Top-Bottom Cumulative Net Return | {cost_text} | {start} to {end}",
        xlabel="Date",
        ylabel="Cumulative net return",
    )
    ax.grid(alpha=0.25)
    paths.append(_save(fig, figure_dir / "top_bottom_cumulative_return.png"))

    fig, ax = plt.subplots(figsize=(12, 6))
    result.ic_series.plot(ax=ax, linewidth=0.9)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set(title=f"Daily RankIC | {result.factor_or_model} | {start} to {end}", xlabel="Date", ylabel="RankIC")
    ax.grid(alpha=0.25)
    paths.append(_save(fig, figure_dir / "rank_ic_series.png"))

    fig, ax = plt.subplots(figsize=(12, 6))
    result.ic_series.rolling(20, min_periods=10).mean().plot(ax=ax, linewidth=1.7)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set(
        title=f"20-Day Rolling RankIC Mean | {result.factor_or_model} | {start} to {end}",
        xlabel="Date",
        ylabel="Rolling RankIC mean",
    )
    ax.grid(alpha=0.25)
    paths.append(_save(fig, figure_dir / "rank_ic_rolling_mean.png"))

    fig, ax = plt.subplots(figsize=(12, 6))
    top_col = "group_1_two_way_turnover"
    bottom_col = f"group_{result.group_returns.shape[1]}_two_way_turnover"
    result.turnover_series[[top_col, bottom_col]].sum(axis=1).plot(ax=ax, linewidth=1.0)
    ax.set(
        title=f"Top-Bottom Two-Way Turnover | {result.cost_config.get('rebalance_frequency')} rebalance | {start} to {end}",
        xlabel="Date",
        ylabel="Two-way turnover",
    )
    ax.grid(alpha=0.25)
    paths.append(_save(fig, figure_dir / "turnover_series.png"))

    fig, ax = plt.subplots(figsize=(12, 6))
    for column, label in (("gross_return", "Gross"), ("net_return", "Net")):
        ((1.0 + result.top_bottom_returns[column]).cumprod() - 1.0).plot(ax=ax, linewidth=1.8, label=label)
    ax.set(
        title=f"Top-Bottom Gross vs Net Return | {cost_text} | {start} to {end}",
        xlabel="Date",
        ylabel="Cumulative return",
    )
    ax.legend()
    ax.grid(alpha=0.25)
    paths.append(_save(fig, figure_dir / "gross_vs_net_return.png"))

    years = pd.DatetimeIndex(result.top_bottom_returns.index).year
    annual = result.top_bottom_returns["net_return"].groupby(years).mean() * 252
    fig, ax = plt.subplots(figsize=(12, 6))
    annual.plot.bar(ax=ax, color="#2f6f8f")
    ax.set(title=f"Top-Bottom Net Annualized Return by Year | {cost_text}", xlabel="Year", ylabel="Annualized return")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    paths.append(_save(fig, figure_dir / "yearly_performance.png"))

    net_nav = (1.0 + result.top_bottom_returns["net_return"]).cumprod()
    drawdown = net_nav / net_nav.cummax() - 1.0
    fig, ax = plt.subplots(figsize=(12, 6))
    drawdown.plot(ax=ax, linewidth=1.5, color="#b34747")
    ax.fill_between(drawdown.index, drawdown.to_numpy(), 0.0, alpha=0.2, color="#b34747")
    ax.set(title=f"Top-Bottom Net Drawdown | {cost_text} | {start} to {end}", xlabel="Date", ylabel="Drawdown")
    ax.grid(alpha=0.25)
    paths.append(_save(fig, figure_dir / "drawdown_curve.png"))

    monotonicity = result.group_returns.mean() * 252
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(1, len(monotonicity) + 1)
    ax.bar(x, monotonicity.to_numpy(), color="#4b8b6b")
    ax.set(
        title=f"Group Return Monotonicity | Gross annualized | {start} to {end}",
        xlabel="Group (1 = highest score)",
        ylabel="Annualized gross return",
        xticks=x,
    )
    ax.grid(axis="y", alpha=0.25)
    paths.append(_save(fig, figure_dir / "group_monotonicity.png"))
    return paths
