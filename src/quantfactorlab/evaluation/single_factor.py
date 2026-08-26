"""Batch single-factor evaluation, selection, and direction handling."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from quantfactorlab.backtest.grouping import run_single_factor_group_backtest
from quantfactorlab.config import BacktestResult, Config, DateLike, ensure_output_dirs


def evaluate_single_factor_batch(
    processed_df: pd.DataFrame,
    factor_cols: Sequence[str],
    config: Config,
    train_start: DateLike | None = None,
    train_end: DateLike | None = None,
    valid_start: DateLike | None = None,
    valid_end: DateLike | None = None,
    label_col: str = "label_ret_fwd1",
    group_num: int = 20,
    save_individual_outputs: bool = False,
) -> tuple[pd.DataFrame, dict[str, BacktestResult], list[str]]:
    """Evaluate all factors with the same single-factor framework.

    Inputs:
        processed_df:
            Factor panel after preprocessing. Must contain date, code,
            is_tradable, label_col, and factor_cols.
        factor_cols:
            Candidate factor names.
        config:
            Backtest/output settings.
        train_start/train_end:
            Training period used only for factor correlation.
        valid_start/valid_end:
            Validation period used for factor performance summary.
        label_col:
            Forward return label column, normally label_ret_fwd1.
        group_num:
            Number of daily factor groups, normally 20.
        save_individual_outputs:
            If True, save each factor's detailed group plots/CSVs.

    Outputs:
        summary_df:
            One row per factor with coverage, RankIC, group1 excess, and
            top-bottom metrics.
        results:
            Mapping from factor name to BacktestResult for successful factors.
        selected_factors:
            Screened factor list, using train/validation information only.
    """

    logger = logging.getLogger("alpha_coursework")
    config.tables_dir.mkdir(parents=True, exist_ok=True)
    config.figure_dir.mkdir(parents=True, exist_ok=True)

    if not factor_cols:
        raise ValueError("factor_cols 为空，无法批量评价。")

    required = {"date", "code", "is_tradable", label_col}
    missing = sorted(required - set(processed_df.columns))
    if missing:
        raise ValueError(f"processed_df 缺少批量评价必要列: {missing}")

    missing_factors = [factor for factor in factor_cols if factor not in processed_df.columns]
    if missing_factors:
        raise ValueError(f"processed_df 缺少以下因子列: {missing_factors[:20]}")

    train_start_ts = pd.Timestamp(train_start or config.train_start)
    train_end_ts = pd.Timestamp(train_end or config.train_end)
    valid_start_ts = pd.Timestamp(valid_start or config.valid_start)
    valid_end_ts = pd.Timestamp(valid_end or config.valid_end)

    df = processed_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["code"] = df["code"].astype(str)
    df = df.sort_values(["date", "code"]).reset_index(drop=True)

    if valid_end_ts >= pd.Timestamp(config.test_start):
        logger.warning(
            "Validation end %s reaches or exceeds configured test_start %s. "
            "Batch factor selection should not include test data; please check date ranges.",
            valid_end_ts.date(),
            config.test_start,
        )

    train_df = df.loc[df["date"].between(train_start_ts, train_end_ts)].copy()
    valid_df = df.loc[df["date"].between(valid_start_ts, valid_end_ts)].copy()
    if valid_df.empty:
        raise ValueError(f"验证集为空: {valid_start_ts.date()} 至 {valid_end_ts.date()}。")

    local_config = replace(config, n_groups=group_num) if group_num != config.n_groups else config
    summary_rows: list[dict[str, Any]] = []
    results: dict[str, BacktestResult] = {}
    valid_universe = valid_df["is_tradable"].astype(bool) & valid_df[label_col].notna()
    valid_universe_count = int(valid_universe.sum())
    if valid_universe_count == 0:
        raise ValueError("验证集没有 is_tradable=True 且 label 非缺失的样本。")

    logger.info(
        "Evaluating %s factors on validation period %s to %s; correlation uses train period %s to %s.",
        len(factor_cols),
        valid_start_ts.date(),
        valid_end_ts.date(),
        train_start_ts.date(),
        train_end_ts.date(),
    )

    for factor in factor_cols:
        coverage = float((valid_universe & valid_df[factor].notna()).sum() / valid_universe_count)
        row: dict[str, Any] = {
            "factor_name": factor,
            "coverage": coverage,
            "RankIC_mean": np.nan,
            "RankIC_IR": np.nan,
            "group1_ann_excess_return": np.nan,
            "group1_information_ratio": np.nan,
            "top_bottom_ann_return": np.nan,
            "top_bottom_ir": np.nan,
            "top_bottom_max_drawdown": np.nan,
            "valid_days": 0,
            "error": "",
        }

        try:
            result = run_single_factor_group_backtest(
                processed_df=valid_df,
                factor_col=factor,
                config=local_config,
                label_col=label_col,
                benchmark="equal_weight",
                group_num=group_num,
                save_outputs=save_individual_outputs,
            )
            results[factor] = result
            metrics = result.metrics
            row.update(
                {
                    "RankIC_mean": metrics.get("rank_ic_mean", np.nan),
                    "RankIC_IR": metrics.get("rank_ic_ir", np.nan),
                    "group1_ann_excess_return": metrics.get("group_1_ann_excess_return", np.nan),
                    "group1_information_ratio": metrics.get("group_1_information_ratio", np.nan),
                    "top_bottom_ann_return": metrics.get("top_bottom_ann_return", np.nan),
                    "top_bottom_ir": metrics.get("top_bottom_ir", np.nan),
                    "top_bottom_max_drawdown": metrics.get("top_bottom_max_drawdown", np.nan),
                    "valid_days": metrics.get("valid_days", 0),
                }
            )
        except Exception as exc:
            row["error"] = str(exc)
            logger.warning("Factor %s batch evaluation skipped/failed: %s", factor, exc)

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df["abs_top_bottom_ir"] = summary_df["top_bottom_ir"].abs()
    summary_df["abs_RankIC_mean"] = summary_df["RankIC_mean"].abs()
    summary_df = summary_df.sort_values(
        ["abs_top_bottom_ir", "coverage", "abs_RankIC_mean"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)
    summary_path = config.tables_dir / "single_factor_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig", float_format="%.10g")
    logger.info("Single-factor summary saved to %s", summary_path)

    _plot_factor_summary_bars(summary_df, config)

    corr = compute_factor_corr_matrix(
        processed_df=train_df,
        factor_cols=factor_cols,
        config=config,
        label_col=label_col,
    )
    plot_factor_corr_heatmap(corr, config)

    selected_factors = select_factors_from_summary(
        summary_df=summary_df,
        factor_corr=corr,
        config=config,
        max_factors=15,
        min_factors=8,
        corr_threshold=0.7,
    )
    selected_path = config.tables_dir / "selected_factors.csv"
    pd.DataFrame({"factor_name": selected_factors}).to_csv(
        selected_path,
        index=False,
        encoding="utf-8-sig",
    )
    logger.info("Selected %s factors saved to %s: %s", len(selected_factors), selected_path, selected_factors)

    return summary_df, results, selected_factors


def _plot_metric_bar(
    summary_df: pd.DataFrame,
    metric: str,
    config: Config,
    filename: str,
    title: str,
    top_n: int | None = None,
) -> Path:
    """Plot a single metric bar chart for factor summary."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config.figure_dir.mkdir(parents=True, exist_ok=True)
    plot_df = summary_df[["factor_name", metric]].dropna().copy()
    if metric in {"top_bottom_ir", "RankIC_IR", "RankIC_mean"}:
        plot_df["_sort"] = plot_df[metric].abs()
        plot_df = plot_df.sort_values("_sort", ascending=False)
    else:
        plot_df = plot_df.sort_values(metric, ascending=False)
    if top_n is not None:
        plot_df = plot_df.head(top_n)

    path = config.figure_dir / filename
    fig_width = max(10.0, min(18.0, 0.42 * max(len(plot_df), 8)))
    fig, ax = plt.subplots(figsize=(fig_width, 6.0))
    if plot_df.empty:
        ax.text(0.5, 0.5, "No valid data", ha="center", va="center")
        ax.set_axis_off()
    else:
        colors = np.where(plot_df[metric].to_numpy(dtype=float) >= 0, "#2f6f9f", "#b24c45")
        ax.bar(plot_df["factor_name"], plot_df[metric], color=colors)
        ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
        ax.set_title(title)
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", labelrotation=75, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    logging.getLogger("alpha_coursework").info("Factor summary bar chart saved to %s", path)
    return path


def _plot_factor_summary_bars(summary_df: pd.DataFrame, config: Config) -> dict[str, Path]:
    """Save required single-factor summary bar charts."""

    return {
        "top_bottom_ann_return": _plot_metric_bar(
            summary_df,
            "top_bottom_ann_return",
            config,
            "single_factor_top_bottom_ann_return.png",
            "Single Factor Top-Bottom Annualized Return",
        ),
        "top_bottom_ir": _plot_metric_bar(
            summary_df,
            "top_bottom_ir",
            config,
            "single_factor_top_bottom_ir.png",
            "Single Factor Top-Bottom IR",
        ),
        "RankIC_mean": _plot_metric_bar(
            summary_df,
            "RankIC_mean",
            config,
            "single_factor_rankic_mean.png",
            "Single Factor RankIC Mean",
        ),
        "RankIC_IR": _plot_metric_bar(
            summary_df,
            "RankIC_IR",
            config,
            "single_factor_rankic_ir.png",
            "Single Factor RankIC IR",
        ),
    }


def compute_factor_corr_matrix(
    processed_df: pd.DataFrame,
    factor_cols: Sequence[str],
    config: Config,
    label_col: str = "label_ret_fwd1",
    method: Literal["stacked", "daily_average"] = "stacked",
) -> pd.DataFrame:
    """Compute factor correlation matrix using training-period data only."""

    logger = logging.getLogger("alpha_coursework")
    factor_cols = list(dict.fromkeys(factor_cols))
    if processed_df.empty:
        logger.warning("Training data is empty; factor correlation matrix will be all NaN.")
        corr = pd.DataFrame(np.nan, index=factor_cols, columns=factor_cols)
        corr.to_csv(config.tables_dir / "factor_corr.csv", encoding="utf-8-sig", float_format="%.10g")
        return corr

    df = processed_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    universe = df["is_tradable"].astype(bool)
    if label_col in df.columns:
        universe &= df[label_col].notna()
    usable = df.loc[universe, ["date", *factor_cols]].replace([np.inf, -np.inf], np.nan)

    if usable.empty:
        logger.warning("Training universe has no usable factor rows; factor correlation matrix will be all NaN.")
        corr = pd.DataFrame(np.nan, index=factor_cols, columns=factor_cols)
    elif method == "daily_average":
        daily_corrs = []
        for _, date_slice in usable.groupby("date", sort=True):
            if len(date_slice) < config.min_factor_cross_section_count:
                continue
            daily_corrs.append(date_slice[factor_cols].corr(min_periods=config.min_factor_cross_section_count))
        if daily_corrs:
            corr = sum(daily_corrs) / len(daily_corrs)
        else:
            corr = pd.DataFrame(np.nan, index=factor_cols, columns=factor_cols)
    else:
        corr = usable[factor_cols].corr(min_periods=config.min_factor_cross_section_count)

    corr = corr.reindex(index=factor_cols, columns=factor_cols)
    corr_path = config.tables_dir / "factor_corr.csv"
    corr.to_csv(corr_path, encoding="utf-8-sig", float_format="%.10g")
    logger.info("Factor correlation matrix saved to %s using method=%s", corr_path, method)
    return corr


def plot_factor_corr_heatmap(factor_corr: pd.DataFrame, config: Config) -> Path:
    """Plot and save factor correlation heatmap."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config.figure_dir.mkdir(parents=True, exist_ok=True)
    path = config.figure_dir / "factor_corr_heatmap.png"
    fig_size = max(8.0, min(18.0, 0.38 * max(len(factor_corr), 10)))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    if factor_corr.empty or factor_corr.notna().sum().sum() == 0:
        ax.text(0.5, 0.5, "No training correlation data", ha="center", va="center")
        ax.set_axis_off()
    else:
        matrix = factor_corr.astype(float).to_numpy()
        image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(factor_corr.columns)))
        ax.set_yticks(range(len(factor_corr.index)))
        ax.set_xticklabels(factor_corr.columns, rotation=75, ha="right", fontsize=7)
        ax.set_yticklabels(factor_corr.index, fontsize=7)
        ax.set_title("Factor Correlation Heatmap")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    logging.getLogger("alpha_coursework").info("Factor correlation heatmap saved to %s", path)
    return path


def select_factors_from_summary(
    summary_df: pd.DataFrame,
    factor_corr: pd.DataFrame,
    config: Config,
    max_factors: int = 15,
    min_factors: int = 8,
    corr_threshold: float = 0.7,
    coverage_threshold: float = 0.7,
    rankic_threshold: float = 0.01,
    top_bottom_ir_threshold: float = 0.3,
) -> list[str]:
    """Select factors using validation metrics and training correlations only."""

    logger = logging.getLogger("alpha_coursework")
    if summary_df.empty:
        return []

    df = summary_df.copy()
    df["abs_rank_ic"] = df["RankIC_mean"].abs()
    df["abs_top_bottom_ir"] = df["top_bottom_ir"].abs()
    error_series = df["error"] if "error" in df.columns else pd.Series("", index=df.index)
    df["_has_error"] = error_series.fillna("").astype(str).ne("")

    def is_low_corr(candidate: str, selected: Sequence[str]) -> bool:
        for existing in selected:
            if candidate in factor_corr.index and existing in factor_corr.columns:
                corr_value = factor_corr.loc[candidate, existing]
                if pd.notna(corr_value) and abs(float(corr_value)) > corr_threshold:
                    return False
        return True

    selected: list[str] = []
    strict = df.loc[
        ~df["_has_error"]
        & (df["coverage"] >= coverage_threshold)
        & ((df["abs_rank_ic"] >= rankic_threshold) | (df["abs_top_bottom_ir"] >= top_bottom_ir_threshold))
    ].copy()
    strict = strict.sort_values(
        ["abs_top_bottom_ir", "coverage", "abs_rank_ic"],
        ascending=[False, False, False],
        na_position="last",
    )

    for factor in strict["factor_name"]:
        if len(selected) >= max_factors:
            break
        if is_low_corr(factor, selected):
            selected.append(factor)

    if len(selected) < min_factors:
        relaxed = df.loc[~df["_has_error"]].copy()
        relaxed = relaxed.sort_values(
            ["top_bottom_ir", "coverage", "abs_rank_ic"],
            ascending=[False, False, False],
            na_position="last",
        )
        for factor in relaxed["factor_name"]:
            if len(selected) >= min_factors or len(selected) >= max_factors:
                break
            if factor in selected:
                continue
            if is_low_corr(factor, selected):
                selected.append(factor)

    if len(selected) < min_factors:
        logger.warning(
            "Selected factors fewer than %s after relaxed thresholds with correlation filter. "
            "Filling by top_bottom_ir without correlation filter to satisfy minimum when possible.",
            min_factors,
        )
        relaxed = df.loc[~df["_has_error"]].copy()
        relaxed = relaxed.sort_values(
            ["top_bottom_ir", "coverage", "abs_rank_ic"],
            ascending=[False, False, False],
            na_position="last",
        )
        for factor in relaxed["factor_name"]:
            if len(selected) >= min_factors or len(selected) >= max_factors:
                break
            if factor not in selected:
                selected.append(factor)

    if len(selected) > max_factors:
        selected = selected[:max_factors]

    logger.info("Factor selection completed with %s factors.", len(selected))
    return selected


def select_best_single_factor(
    metrics_df: pd.DataFrame,
    criterion: str = "rank_ic_ir",
) -> str:
    """Select the best single factor on validation or training evidence.

    Inputs:
        metrics_df: Factor evaluation table.
        criterion: Metric column used for selection.

    Outputs:
        Name of the selected factor.
    """

    if metrics_df.empty:
        raise ValueError("metrics_df 为空，无法选择最佳单因子。")

    df = metrics_df.copy()
    criterion_map = {
        "rank_ic_ir": "RankIC_IR",
        "RankIC_IR": "RankIC_IR",
        "rank_ic_mean": "RankIC_mean",
        "RankIC_mean": "RankIC_mean",
        "top_bottom_ir": "top_bottom_ir",
        "abs_top_bottom_ir": "abs_top_bottom_ir",
    }
    column = criterion_map.get(criterion, criterion)
    if column not in df.columns:
        raise ValueError(f"metrics_df 不包含筛选指标列: {column}")
    sort_values = df[column].abs() if column in {"RankIC_IR", "RankIC_mean", "top_bottom_ir"} else df[column]
    df = df.assign(_criterion=sort_values)
    df = df.sort_values(["_criterion", "coverage"], ascending=[False, False], na_position="last")
    best = df.iloc[0]["factor_name"]
    if pd.isna(best):
        raise ValueError("无法从 metrics_df 中选择有效因子。")
    return str(best)


def determine_factor_directions(
    summary_df: pd.DataFrame,
    method: str = "top_bottom_ir",
    config: Config | None = None,
) -> pd.DataFrame:
    """Determine train/validation factor directions so larger values mean better returns.

    Inputs:
        summary_df: Single-factor summary produced before any test-set use.
        method: Primary metric. Default uses validation top_bottom_ir.
        config: Optional config; when provided, saves factor_direction.csv.

    Outputs:
        DataFrame with factor_name, direction, direction_metric, direction_value.
    """

    if summary_df is None or summary_df.empty:
        raise ValueError("summary_df 为空，无法判断因子方向。")
    if "factor_name" not in summary_df.columns:
        raise ValueError("summary_df 缺少 factor_name 列，无法判断因子方向。")

    primary = method if method in summary_df.columns else "top_bottom_ir"
    fallback = "RankIC_mean"
    rows: list[dict[str, Any]] = []
    for _, row in summary_df.iterrows():
        factor_name = str(row["factor_name"])
        metric_name = primary
        metric_value = pd.to_numeric(pd.Series([row.get(primary, np.nan)]), errors="coerce").iloc[0]
        if pd.isna(metric_value):
            metric_name = fallback
            metric_value = pd.to_numeric(pd.Series([row.get(fallback, np.nan)]), errors="coerce").iloc[0]

        if pd.isna(metric_value):
            direction = 1
            metric_name = ""
            direction_value = np.nan
        else:
            direction = 1 if float(metric_value) >= 0 else -1
            direction_value = float(metric_value)

        rows.append(
            {
                "factor_name": factor_name,
                "direction": int(direction),
                "direction_metric": metric_name,
                "direction_value": direction_value,
            }
        )

    direction_df = pd.DataFrame(rows)
    if config is not None:
        ensure_output_dirs(config)
        output_path = config.tables_dir / "factor_direction.csv"
        direction_df.to_csv(output_path, index=False, encoding="utf-8-sig", float_format="%.10g")
        logging.getLogger("alpha_coursework").info(
            "Factor directions saved to %s. Negative directions are flipped before model training and test backtests.",
            output_path,
        )
    return direction_df


def apply_factor_directions(
    processed_df: pd.DataFrame,
    factor_cols: Sequence[str],
    factor_direction: pd.DataFrame | Mapping[str, Any],
) -> tuple[pd.DataFrame, list[str]]:
    """Create oriented factor columns using train/validation direction evidence only.

    Outputs:
        oriented_df:
            Copy of processed_df with oriented_ prefixed factor columns.
        oriented_factor_cols:
            Oriented factor column names in the same order as factor_cols.
    """

    if not factor_cols:
        raise ValueError("factor_cols 为空，无法应用因子方向。")

    if isinstance(factor_direction, pd.DataFrame):
        if not {"factor_name", "direction"}.issubset(factor_direction.columns):
            raise ValueError("factor_direction 必须包含 factor_name 和 direction 列。")
        direction_map = {
            str(row["factor_name"]): int(-1 if float(row["direction"]) < 0 else 1)
            for _, row in factor_direction.iterrows()
            if pd.notna(row.get("factor_name"))
        }
    else:
        direction_map = {str(key): int(-1 if float(value) < 0 else 1) for key, value in factor_direction.items()}

    oriented = processed_df.copy()
    oriented_cols: list[str] = []
    for factor in dict.fromkeys(factor_cols):
        if factor not in oriented.columns:
            raise ValueError(f"processed_df 缺少因子列，无法应用方向: {factor}")
        oriented_col = f"oriented_{factor}" if not str(factor).startswith("oriented_") else str(factor)
        direction = direction_map.get(str(factor), 1)
        oriented[oriented_col] = direction * pd.to_numeric(oriented[factor], errors="coerce")
        oriented_cols.append(oriented_col)

    logging.getLogger("alpha_coursework").info(
        "Applied factor directions to %s factors; oriented columns use prefix oriented_.",
        len(oriented_cols),
    )
    return oriented, oriented_cols


def save_selected_factors(
    selected_original_factors: Sequence[str],
    oriented_mapping: Mapping[str, str],
    factor_direction: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    """Save selected factor mapping from original names to oriented names."""

    direction_lookup = factor_direction.set_index("factor_name") if not factor_direction.empty else pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for factor in selected_original_factors:
        direction_row = direction_lookup.loc[factor] if factor in direction_lookup.index else pd.Series(dtype=object)
        oriented_name = oriented_mapping.get(str(factor), f"oriented_{factor}")
        rows.append(
            {
                "factor_name": oriented_name,
                "original_factor_name": factor,
                "oriented_factor_name": oriented_name,
                "direction": int(direction_row.get("direction", 1)) if not direction_row.empty else 1,
                "direction_metric": direction_row.get("direction_metric", "") if not direction_row.empty else "",
                "direction_value": direction_row.get("direction_value", np.nan) if not direction_row.empty else np.nan,
            }
        )

    columns = [
        "factor_name",
        "original_factor_name",
        "oriented_factor_name",
        "direction",
        "direction_metric",
        "direction_value",
    ]
    selected_df = pd.DataFrame(rows, columns=columns)
    output_path = config.tables_dir / "selected_factors.csv"
    selected_df.to_csv(output_path, index=False, encoding="utf-8-sig", float_format="%.10g")
    logging.getLogger("alpha_coursework").info(
        "Selected oriented factors saved to %s: %s",
        output_path,
        selected_df["oriented_factor_name"].tolist() if not selected_df.empty else [],
    )
    return selected_df
