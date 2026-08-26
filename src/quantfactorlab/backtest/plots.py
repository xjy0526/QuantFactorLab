"""Backtest charts and CSV artifact writers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from quantfactorlab.backtest.metrics import _safe_artifact_name
from quantfactorlab.config import BacktestResult, Config


def plot_group_excess_curves(result: BacktestResult, config: Config) -> Path:
    """Plot cumulative excess returns of all 20 groups.

    Inputs:
        result: BacktestResult for one factor/model.
        config: figure output path.

    Outputs:
        Path to saved PNG/PDF figure.
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config.figure_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_artifact_name(result.name)
    path = config.figure_dir / f"{safe_name}_group_nav.png"

    fig, ax = plt.subplots(figsize=(12, 7))
    for column in result.cumulative_excess.columns:
        label = column.replace("excess_nav_", "")
        line_width = 2.2 if label in {"group_1", f"group_{config.n_groups}"} else 0.9
        alpha = 1.0 if label in {"group_1", f"group_{config.n_groups}"} else 0.55
        ax.plot(
            result.cumulative_excess.index,
            result.cumulative_excess[column],
            label=label,
            linewidth=line_width,
            alpha=alpha,
        )

    ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    oriented_note = " (oriented)" if "oriented" in str(result.name).lower() else ""
    ax.set_title(f"{result.name}{oriented_note} - 20 Group Cumulative Excess Return")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Excess Return")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    logging.getLogger("alpha_coursework").info("Group NAV figure saved to %s", path)
    return path


def plot_top_bottom_curve(result: BacktestResult, config: Config) -> Path:
    """Plot cumulative Top-Bottom return curve.

    Inputs:
        result: BacktestResult for one factor/model.
        config: figure output path.

    Outputs:
        Path to saved figure.
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config.figure_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_artifact_name(result.name)
    path = config.figure_dir / f"{safe_name}_top_bottom_nav.png"
    top_bottom_nav = (1.0 + result.top_bottom_returns.fillna(0.0)).cumprod() - 1.0

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(top_bottom_nav.index, top_bottom_nav, color="#1f77b4", linewidth=2.0)
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    oriented_note = " (oriented)" if "oriented" in str(result.name).lower() else ""
    ax.set_title(f"{result.name}{oriented_note} - Top minus Bottom Cumulative Return")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    logging.getLogger("alpha_coursework").info("Top-Bottom NAV figure saved to %s", path)
    return path


def plot_model_comparison(results: Mapping[str, BacktestResult], config: Config) -> Path:
    """Plot test-set comparison across model families.

    Inputs:
        results: Backtest outputs for best single factor, equal-weight, Ridge,
        and nonlinear models.
        config: figure output path.

    Outputs:
        Path to saved model comparison figure.
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config.figure_dir.mkdir(parents=True, exist_ok=True)
    path = config.figure_dir / "model_top_bottom_comparison.png"

    fig, ax = plt.subplots(figsize=(12, 6))
    for name, result in results.items():
        top_bottom_nav = (1.0 + result.top_bottom_returns.fillna(0.0)).cumprod() - 1.0
        ax.plot(top_bottom_nav.index, top_bottom_nav, linewidth=2.0, label=name)

    ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    ax.set_title("Model Top-Bottom Cumulative Return Comparison (oriented factors)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    logging.getLogger("alpha_coursework").info("Model Top-Bottom comparison figure saved to %s", path)
    return path


def plot_model_metric_comparison(comparison_df: pd.DataFrame, config: Config) -> Path:
    """Plot key model/factor test metrics as grouped bar charts."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config.figure_dir.mkdir(parents=True, exist_ok=True)
    path = config.figure_dir / "model_metric_comparison.png"

    metrics = [
        "group1_ann_excess_return",
        "group1_ir",
        "top_bottom_ann_return",
        "top_bottom_ir",
        "top_bottom_max_drawdown",
        "RankIC_mean",
        "RankIC_IR",
    ]
    plot_df = comparison_df.loc[comparison_df["error"].fillna("").astype(str).eq("")].copy()

    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    fig.suptitle("Model Metric Comparison (oriented factors)", fontsize=13)
    axes_flat = axes.ravel()
    if plot_df.empty:
        axes_flat[0].text(0.5, 0.5, "No successful model backtests", ha="center", va="center")
        axes_flat[0].set_axis_off()
        for ax in axes_flat[1:]:
            ax.set_axis_off()
    else:
        x = np.arange(len(plot_df))
        labels = plot_df["model_name"].tolist()
        for ax, metric in zip(axes_flat, metrics):
            values = plot_df[metric].astype(float)
            colors = np.where(values >= 0, "#2f6f9f", "#b24c45")
            ax.bar(x, values, color=colors)
            ax.axhline(0, color="black", linewidth=0.7, alpha=0.55)
            ax.set_title(metric)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
            ax.grid(axis="y", alpha=0.25)
        for ax in axes_flat[len(metrics) :]:
            ax.set_axis_off()
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    logging.getLogger("alpha_coursework").info("Model metric comparison figure saved to %s", path)
    return path


def print_model_comparison_conclusions(comparison_df: pd.DataFrame) -> None:
    """Print concise model comparison conclusions to console and log."""

    logger = logging.getLogger("alpha_coursework")
    valid = comparison_df.loc[comparison_df["error"].fillna("").astype(str).eq("")].copy()
    if valid.empty:
        message = "模型测试集比较无成功结果，无法给出结论。"
        print(message)
        logger.warning(message)
        return

    best_ir_row = valid.loc[valid["top_bottom_ir"].astype(float).idxmax()]
    best_dd_row = valid.loc[valid["top_bottom_max_drawdown"].astype(float).idxmin()]

    def get_metric(model_name: str, metric: str) -> float:
        rows = valid.loc[valid["model_name"].eq(model_name), metric]
        return float(rows.iloc[0]) if not rows.empty and pd.notna(rows.iloc[0]) else np.nan

    nonlinear_ir = get_metric("nonlinear_model", "top_bottom_ir")
    linear_ir = get_metric("linear_model", "top_bottom_ir")
    nonlinear_better = (
        "无法判断"
        if not np.isfinite(nonlinear_ir) or not np.isfinite(linear_ir)
        else ("是" if nonlinear_ir > linear_ir else "否")
    )

    model_rows = valid.loc[valid["model_name"].isin(["equal_weight_model", "linear_model", "nonlinear_model"])]
    single_rows = valid.loc[valid["model_name"].str.startswith("best_single_")]
    if model_rows.empty or single_rows.empty:
        multifactor_better = "无法判断"
    else:
        best_model_ir = float(model_rows["top_bottom_ir"].max())
        best_single_ir = float(single_rows["top_bottom_ir"].max())
        multifactor_better = "是" if best_model_ir > best_single_ir else "否"

    lines = [
        f"测试集Top-Bottom IR最高：{best_ir_row['model_name']} ({best_ir_row['top_bottom_ir']:.4f})",
        f"测试集Top-Bottom最大回撤最低：{best_dd_row['model_name']} ({best_dd_row['top_bottom_max_drawdown']:.4f})",
        f"非线性模型是否优于线性模型（按Top-Bottom IR）：{nonlinear_better}",
        f"多因子模型是否优于最佳单因子（按Top-Bottom IR）：{multifactor_better}",
    ]
    for line in lines:
        print(line)
        logger.info(line)


def save_metrics_csv(metrics: pd.DataFrame, filename: str, config: Config) -> Path:
    """Save a metrics table to output/csv.

    Inputs:
        metrics: DataFrame of factor or model metrics.
        filename: CSV filename.
        config: CSV output path.

    Outputs:
        Path to saved CSV.
    """

    config.tables_dir.mkdir(parents=True, exist_ok=True)
    path = config.tables_dir / filename
    metrics.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.10g")
    logging.getLogger("alpha_coursework").info("Metrics CSV saved to %s", path)
    return path


def save_backtest_curves(result: BacktestResult, config: Config) -> dict[str, Path]:
    """Save raw backtest curves for reproducibility.

    Inputs:
        result: BacktestResult with returns and cumulative excess data.
        config: CSV output path.

    Outputs:
        Dictionary of artifact names to saved CSV paths.
    """

    config.tables_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_artifact_name(result.name)

    returns_table = pd.concat(
        [
            result.group_returns,
            result.benchmark_returns,
            result.excess_returns,
            result.top_bottom_returns,
        ],
        axis=1,
    )
    returns_path = config.tables_dir / f"{safe_name}_group_returns.csv"
    returns_table.to_csv(returns_path, index_label="date", encoding="utf-8-sig", float_format="%.10g")

    metrics_df = result.metrics.to_frame().T
    metrics_path = config.tables_dir / f"{safe_name}_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig", float_format="%.10g")

    nav_table = pd.concat(
        [
            (1.0 + result.group_returns)
            .cumprod()
            .rename(columns={column: f"nav_{column}" for column in result.group_returns.columns}),
            result.cumulative_excess,
            ((1.0 + result.top_bottom_returns.fillna(0.0)).cumprod() - 1.0).rename("top_bottom_nav"),
        ],
        axis=1,
    )
    nav_path = config.tables_dir / f"{safe_name}_nav.csv"
    nav_table.to_csv(nav_path, index_label="date", encoding="utf-8-sig", float_format="%.10g")

    daily_stats_path = config.tables_dir / f"{safe_name}_daily_statistics.csv"
    pd.concat([result.rank_ic_series, result.daily_valid_counts], axis=1).to_csv(
        daily_stats_path, index_label="date", encoding="utf-8-sig", float_format="%.10g"
    )

    logging.getLogger("alpha_coursework").info(
        "Backtest CSVs saved: returns=%s, metrics=%s, nav=%s, daily_stats=%s",
        returns_path,
        metrics_path,
        nav_path,
        daily_stats_path,
    )
    return {
        "group_returns": returns_path,
        "metrics": metrics_path,
        "nav": nav_path,
        "daily_statistics": daily_stats_path,
    }
