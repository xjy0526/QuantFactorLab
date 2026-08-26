"""Test-set model comparison and robustness analysis."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from quantfactorlab.backtest.grouping import get_backtest_group_assignments, run_single_factor_group_backtest
from quantfactorlab.backtest.metrics import (
    _annualized_return_from_daily,
    _as_panel_series,
    _information_ratio,
    calculate_max_drawdown,
)
from quantfactorlab.backtest.plots import (
    plot_model_comparison,
    plot_model_metric_comparison,
    print_model_comparison_conclusions,
)
from quantfactorlab.config import BacktestResult, Config, DateLike, ensure_output_dirs


def compare_models_on_test(
    model_scores: pd.DataFrame,
    score_cols: Sequence[str],
    config: Config,
    factors_processed: pd.DataFrame | None = None,
    best_factor_col: str | None = None,
    label_col: str = "label_ret_fwd1",
    test_start: DateLike | None = None,
    test_end: DateLike | None = None,
) -> tuple[pd.DataFrame, dict[str, BacktestResult]]:
    """Run final test-set 20-group backtests for model scores and best factor.

    Inputs:
        model_scores:
            DataFrame containing date, code, label_col, is_tradable, and score_cols.
        score_cols:
            Model score columns, e.g. equal_weight_score, linear_score, nonlinear_score.
        config:
            Runtime/output settings.
        factors_processed:
            Optional processed factor panel for best single-factor test comparison.
        best_factor_col:
            Optional best single factor selected from train/validation evidence.
        label_col:
            Forward return column used for backtest realized returns.
        test_start/test_end:
            Test date range. Defaults to config.test_start/config.test_end.

    Outputs:
        comparison_df:
            One row per model/factor with test-set backtest metrics.
        results:
            BacktestResult dictionary keyed by model/factor display name.
    """

    logger = logging.getLogger("alpha_coursework")
    ensure_output_dirs(config)
    score_cols = list(dict.fromkeys(score_cols))
    if not score_cols:
        raise ValueError("score_cols 为空，无法进行模型测试集回测。")

    required = {"date", "code", "is_tradable", label_col, *score_cols}
    missing = sorted(required - set(model_scores.columns))
    if missing:
        raise ValueError(f"model_scores 缺少测试回测必要列: {missing}")

    start = pd.Timestamp(test_start or config.test_start)
    end = pd.Timestamp(test_end or config.test_end)
    scores_df = model_scores.copy()
    scores_df["date"] = pd.to_datetime(scores_df["date"], errors="coerce")
    scores_df["code"] = scores_df["code"].astype(str)
    test_scores = scores_df.loc[scores_df["date"].between(start, end)].copy()
    if "split" in test_scores.columns:
        split_test = test_scores.loc[test_scores["split"].astype(str).eq("test")]
        if not split_test.empty:
            test_scores = split_test.copy()

    if test_scores.empty:
        raise ValueError(f"模型分数测试集为空: {start.date()} 至 {end.date()}。")

    results: dict[str, BacktestResult] = {}
    rows: list[dict[str, Any]] = []

    display_names = {
        "equal_weight_score": "equal_weight_model",
        "linear_score": "linear_model",
        "nonlinear_score": "nonlinear_model",
    }

    for score_col in score_cols:
        model_name = display_names.get(score_col, score_col)
        try:
            result = run_single_factor_group_backtest(
                processed_df=test_scores.rename(columns={score_col: model_name}),
                factor_col=model_name,
                config=config,
                label_col=label_col,
                benchmark="equal_weight",
                group_num=config.n_groups,
                save_outputs=True,
            )
            results[model_name] = result
            rows.append(_model_comparison_row(model_name, score_col, result))
        except Exception as exc:
            logger.warning("Model score %s test backtest failed/skipped: %s", score_col, exc)
            rows.append(_failed_model_comparison_row(model_name, score_col, str(exc)))

    if factors_processed is not None and best_factor_col:
        required_best = {"date", "code", "is_tradable", label_col, best_factor_col}
        missing_best = sorted(required_best - set(factors_processed.columns))
        if missing_best:
            logger.warning("Best single-factor comparison skipped; missing columns: %s", missing_best)
        else:
            factor_df = factors_processed.copy()
            factor_df["date"] = pd.to_datetime(factor_df["date"], errors="coerce")
            factor_df["code"] = factor_df["code"].astype(str)
            factor_test = factor_df.loc[factor_df["date"].between(start, end)].copy()
            if factor_test.empty:
                logger.warning(
                    "Best single-factor comparison skipped because test period is empty: %s to %s",
                    start.date(),
                    end.date(),
                )
            else:
                display_name = f"best_single_{best_factor_col}"
                try:
                    result = run_single_factor_group_backtest(
                        processed_df=factor_test.rename(columns={best_factor_col: display_name}),
                        factor_col=display_name,
                        config=config,
                        label_col=label_col,
                        benchmark="equal_weight",
                        group_num=config.n_groups,
                        save_outputs=True,
                    )
                    results[display_name] = result
                    rows.append(_model_comparison_row(display_name, best_factor_col, result))
                except Exception as exc:
                    logger.warning("Best single factor %s test backtest failed/skipped: %s", best_factor_col, exc)
                    rows.append(_failed_model_comparison_row(display_name, best_factor_col, str(exc)))

    comparison_df = pd.DataFrame(rows)
    comparison_path = config.tables_dir / "model_backtest_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False, encoding="utf-8-sig", float_format="%.10g")
    logger.info("Model backtest comparison saved to %s", comparison_path)

    if results:
        plot_model_comparison(results, config)
        plot_model_metric_comparison(comparison_df, config)
        print_model_comparison_conclusions(comparison_df)
    else:
        logger.warning("No successful model/factor test backtests to plot or conclude.")

    try:
        run_model_robustness_tests(
            model_scores=model_scores,
            score_cols=score_cols,
            config=config,
            factors_processed=factors_processed,
            best_factor_col=best_factor_col,
            ideal_comparison=comparison_df,
            label_col=label_col,
            test_start=start,
            test_end=end,
            cost_bps=config.transaction_cost_bps,
            market_cap_quantile=config.market_cap_filter_quantile,
        )
    except Exception as exc:
        logger.warning("Robustness tests skipped after model comparison: %s", exc)

    return comparison_df, results


def apply_market_cap_filter(df: pd.DataFrame, quantile: float = 0.3) -> pd.DataFrame:
    """Exclude the smallest market-cap quantile within each trading date."""

    logger = logging.getLogger("alpha_coursework")
    out = df.copy()
    cap_col = (
        "market_cap" if "market_cap" in out.columns else ("log_market_cap" if "log_market_cap" in out.columns else None)
    )
    if cap_col is None:
        logger.warning("稳健性检验：缺少 market_cap/log_market_cap，跳过小市值剔除。")
        out.attrs["market_cap_filter_applied"] = False
        out.attrs["market_cap_filter_reason"] = "missing market_cap/log_market_cap"
        return out

    if "is_tradable" not in out.columns:
        out["is_tradable"] = True

    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    cap = pd.to_numeric(out[cap_col], errors="coerce")
    original_tradable = out["is_tradable"].fillna(False).astype(bool)
    keep = pd.Series(False, index=out.index)

    for date, positions in out.groupby("date", sort=True).indices.items():
        idx = out.index.take(positions)
        eligible = original_tradable.loc[idx] & cap.loc[idx].notna() & np.isfinite(cap.loc[idx])
        if int(eligible.sum()) == 0:
            continue
        threshold = cap.loc[idx[eligible.to_numpy()]].quantile(quantile)
        keep.loc[idx] = eligible & (cap.loc[idx] > threshold)

    out["is_tradable"] = original_tradable & keep
    before = int(original_tradable.sum())
    after = int(out["is_tradable"].sum())
    logger.info(
        "Applied market-cap robustness filter using %s: quantile=%.2f, tradable before=%s, after=%s.",
        cap_col,
        quantile,
        before,
        after,
    )
    out.attrs["market_cap_filter_applied"] = True
    out.attrs["market_cap_filter_reason"] = f"exclude bottom {quantile:.0%} by {cap_col}"
    return out


def _turnover_from_weight_dict(previous: dict[str, float] | None, current: dict[str, float]) -> float:
    """One-sided equal-weight turnover between two daily portfolios."""

    if not current:
        return 0.0
    if previous is None:
        return 1.0
    codes = set(previous) | set(current)
    return float(0.5 * sum(abs(current.get(code, 0.0) - previous.get(code, 0.0)) for code in codes))


def calculate_group_turnover(groups: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Calculate equal-weight daily turnover for each factor group."""

    if isinstance(groups, pd.Series):
        group_series = _as_panel_series(groups.rename("group"), "group").dropna().astype(int)
        if group_series.empty:
            return pd.DataFrame()
        rows: list[dict[str, Any]] = []
        previous_frame_weights: dict[int, dict[str, float]] = {}
        all_groups = sorted(group_series.unique().tolist())
        for date, date_groups in group_series.groupby(level="date", sort=True):
            row: dict[str, Any] = {"date": pd.Timestamp(date)}
            current_weights: dict[int, dict[str, float]] = {}
            date_values = date_groups.droplevel("date")
            for group in all_groups:
                codes = date_values.loc[date_values.eq(group)].index.astype(str).tolist()
                weight = 1.0 / len(codes) if codes else 0.0
                current = {code: weight for code in codes}
                current_weights[group] = current
                row[f"group_{group}_turnover"] = _turnover_from_weight_dict(previous_frame_weights.get(group), current)
            previous_frame_weights = current_weights
            rows.append(row)

        turnover = pd.DataFrame(rows).set_index("date").sort_index()
    else:
        required = {"date", "group", "code"}
        missing = required - set(groups.columns)
        if missing:
            raise ValueError(f"groups DataFrame 缺少必要列: {sorted(missing)}")
        temp = groups.copy()
        if "weight" not in temp.columns:
            temp["weight"] = temp.groupby(["date", "group"])["code"].transform(lambda x: 1.0 / len(x))
        rows = []
        previous_weights: dict[int, dict[str, float]] = {}
        all_groups = sorted(pd.to_numeric(temp["group"], errors="coerce").dropna().astype(int).unique().tolist())
        for date, date_slice in temp.groupby("date", sort=True):
            row = {"date": pd.Timestamp(date)}
            current_weights = {}
            for group in all_groups:
                part = date_slice.loc[date_slice["group"].astype(int).eq(group)]
                current = dict(
                    zip(part["code"].astype(str), pd.to_numeric(part["weight"], errors="coerce").fillna(0.0))
                )
                current_weights[group] = current
                row[f"group_{group}_turnover"] = _turnover_from_weight_dict(previous_weights.get(group), current)
            previous_weights = current_weights
            rows.append(row)
        turnover = pd.DataFrame(rows).set_index("date").sort_index()

    group_numbers = sorted(
        int(match.group(1))
        for column in turnover.columns
        for match in [re.match(r"group_(\d+)_turnover", str(column))]
        if match
    )
    if group_numbers:
        top_group = min(group_numbers)
        bottom_group = max(group_numbers)
        turnover["top_turnover"] = turnover.get(f"group_{top_group}_turnover", np.nan)
        turnover["bottom_turnover"] = turnover.get(f"group_{bottom_group}_turnover", np.nan)
        turnover["top_bottom_turnover"] = turnover["top_turnover"].fillna(0.0) + turnover["bottom_turnover"].fillna(0.0)
    return turnover


def run_cost_adjusted_top_bottom_backtest(
    backtest_result: BacktestResult,
    groups: pd.Series | pd.DataFrame | None = None,
    cost_bps: Sequence[int | float] = (5, 10, 20),
) -> pd.DataFrame:
    """Apply transaction costs to a Top-Bottom return series using group turnover."""

    if groups is None:
        raise ValueError("计算扣费 Top-Bottom 回测需要每日 group 成分或权重。")

    turnover = calculate_group_turnover(groups)
    if turnover.empty:
        raise ValueError("无法根据 group 成分计算换手率。")

    result = pd.DataFrame(index=backtest_result.top_bottom_returns.index)
    result["top_bottom_ret_gross"] = backtest_result.top_bottom_returns.reindex(result.index)
    turnover = turnover.reindex(result.index).fillna(0.0)
    for column in ("top_turnover", "bottom_turnover", "top_bottom_turnover"):
        result[column] = turnover[column] if column in turnover.columns else np.nan

    for bps in cost_bps:
        bps_int = int(bps)
        cost = result["top_bottom_turnover"].fillna(0.0) * float(bps) / 10_000.0
        result[f"top_bottom_ret_cost_{bps_int}bps"] = result["top_bottom_ret_gross"] - cost
    return result


def _top_bottom_metrics_from_returns(returns: pd.Series, config: Config) -> dict[str, float]:
    """Top-Bottom annualized return, IR, and max drawdown for one return series."""

    values = pd.Series(returns).replace([np.inf, -np.inf], np.nan).dropna()
    nav = (1.0 + values.fillna(0.0)).cumprod()
    return {
        "ann_return": _annualized_return_from_daily(values, config.annualization_days),
        "ir": _information_ratio(values, config.annualization_days),
        "max_drawdown": calculate_max_drawdown(nav),
    }


def _merge_robustness_cap_columns(base: pd.DataFrame, factors_processed: pd.DataFrame | None) -> pd.DataFrame:
    """Attach market-cap columns from the processed factor panel when needed."""

    out = base.copy()
    if factors_processed is None or factors_processed.empty:
        return out
    cap_cols = [column for column in ("market_cap", "log_market_cap") if column in factors_processed.columns]
    if not cap_cols:
        return out
    existing_missing = [column for column in cap_cols if column not in out.columns]
    if not existing_missing:
        return out
    cap_panel = factors_processed[["date", "code", *existing_missing]].copy()
    cap_panel["date"] = pd.to_datetime(cap_panel["date"], errors="coerce")
    cap_panel["code"] = cap_panel["code"].astype(str)
    cap_panel = cap_panel.drop_duplicates(["date", "code"], keep="last")
    return out.merge(cap_panel, on=["date", "code"], how="left")


def _run_one_robust_backtest(
    model_name: str,
    source_column: str,
    base_df: pd.DataFrame,
    score_col: str,
    config: Config,
    label_col: str,
    ideal_row: pd.Series | None,
    market_cap_quantile: float,
    cost_bps: Sequence[int | float],
) -> tuple[dict[str, Any], pd.DataFrame | None]:
    """Run one robust model/factor backtest and return summary row plus cost curves."""

    robust_df = base_df.copy()
    robust_df = apply_market_cap_filter(robust_df, quantile=market_cap_quantile)
    market_cap_applied = bool(robust_df.attrs.get("market_cap_filter_applied", False))
    market_cap_reason = str(robust_df.attrs.get("market_cap_filter_reason", ""))

    result = run_single_factor_group_backtest(
        processed_df=robust_df.rename(columns={score_col: model_name}),
        factor_col=model_name,
        config=config,
        label_col=label_col,
        benchmark="equal_weight",
        group_num=config.n_groups,
        save_outputs=False,
    )

    panel = robust_df.set_index(["date", "code"]).sort_index()
    groups = get_backtest_group_assignments(
        scores=panel[score_col],
        realized_returns=panel[label_col],
        sample_filter=panel["is_tradable"],
        config=config,
    )
    cost_curves = run_cost_adjusted_top_bottom_backtest(result, groups=groups, cost_bps=cost_bps)

    gross_metrics = _top_bottom_metrics_from_returns(cost_curves["top_bottom_ret_gross"], config)
    row: dict[str, Any] = {
        "model_name": model_name,
        "source_column": source_column,
        "valid_days": result.metrics.get("valid_days", np.nan),
        "market_cap_filter_applied": market_cap_applied,
        "market_cap_filter_quantile": market_cap_quantile if market_cap_applied else np.nan,
        "market_cap_filter_note": market_cap_reason,
        "avg_top_turnover": float(cost_curves["top_turnover"].mean()) if "top_turnover" in cost_curves else np.nan,
        "avg_bottom_turnover": float(cost_curves["bottom_turnover"].mean())
        if "bottom_turnover" in cost_curves
        else np.nan,
        "avg_top_bottom_turnover": float(cost_curves["top_bottom_turnover"].mean())
        if "top_bottom_turnover" in cost_curves
        else np.nan,
        "ideal_top_bottom_ann_return": ideal_row.get("top_bottom_ann_return", np.nan)
        if ideal_row is not None
        else np.nan,
        "ideal_top_bottom_ir": ideal_row.get("top_bottom_ir", np.nan) if ideal_row is not None else np.nan,
        "ideal_top_bottom_max_drawdown": ideal_row.get("top_bottom_max_drawdown", np.nan)
        if ideal_row is not None
        else np.nan,
        "robust_top_bottom_ann_return_gross": gross_metrics["ann_return"],
        "robust_top_bottom_ir_gross": gross_metrics["ir"],
        "robust_top_bottom_max_drawdown_gross": gross_metrics["max_drawdown"],
        "error": "",
    }

    for bps in cost_bps:
        bps_int = int(bps)
        metrics = _top_bottom_metrics_from_returns(cost_curves[f"top_bottom_ret_cost_{bps_int}bps"], config)
        row[f"top_bottom_ann_return_cost_{bps_int}bps"] = metrics["ann_return"]
        row[f"top_bottom_ir_cost_{bps_int}bps"] = metrics["ir"]
        row[f"top_bottom_max_drawdown_cost_{bps_int}bps"] = metrics["max_drawdown"]

    cost_curves = cost_curves.copy()
    cost_curves["model_name"] = model_name
    return row, cost_curves


def run_model_robustness_tests(
    model_scores: pd.DataFrame,
    score_cols: Sequence[str],
    config: Config,
    factors_processed: pd.DataFrame | None,
    best_factor_col: str | None,
    ideal_comparison: pd.DataFrame | None,
    label_col: str = "label_ret_fwd1",
    test_start: DateLike | None = None,
    test_end: DateLike | None = None,
    cost_bps: Sequence[int | float] = (5, 10, 20),
    market_cap_quantile: float = 0.3,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run final robustness checks without changing training or parameter selection."""

    logger = logging.getLogger("alpha_coursework")
    ensure_output_dirs(config)
    start = pd.Timestamp(test_start or config.test_start)
    end = pd.Timestamp(test_end or config.test_end)

    ideal_lookup: dict[str, pd.Series] = {}
    if ideal_comparison is not None and not ideal_comparison.empty and "model_name" in ideal_comparison.columns:
        for _, row in ideal_comparison.iterrows():
            ideal_lookup[str(row["model_name"])] = row

    rows: list[dict[str, Any]] = []
    cost_curve_map: dict[str, pd.DataFrame] = {}
    display_names = {
        "equal_weight_score": "equal_weight_model",
        "linear_score": "linear_model",
        "nonlinear_score": "nonlinear_model",
    }

    scores_df = model_scores.copy()
    scores_df["date"] = pd.to_datetime(scores_df["date"], errors="coerce")
    scores_df["code"] = scores_df["code"].astype(str)
    test_scores = scores_df.loc[scores_df["date"].between(start, end)].copy()
    if "split" in test_scores.columns:
        split_test = test_scores.loc[test_scores["split"].astype(str).eq("test")]
        if not split_test.empty:
            test_scores = split_test.copy()
    test_scores = _merge_robustness_cap_columns(test_scores, factors_processed)

    for score_col in dict.fromkeys(score_cols):
        model_name = display_names.get(score_col, score_col)
        try:
            required = {"date", "code", "is_tradable", label_col, score_col}
            missing = sorted(required - set(test_scores.columns))
            if missing:
                raise ValueError(f"缺少稳健性回测必要列: {missing}")
            row, curves = _run_one_robust_backtest(
                model_name=model_name,
                source_column=score_col,
                base_df=test_scores[
                    [
                        "date",
                        "code",
                        "is_tradable",
                        label_col,
                        score_col,
                        *[c for c in ("market_cap", "log_market_cap") if c in test_scores.columns],
                    ]
                ].copy(),
                score_col=score_col,
                config=config,
                label_col=label_col,
                ideal_row=ideal_lookup.get(model_name),
                market_cap_quantile=market_cap_quantile,
                cost_bps=cost_bps,
            )
            rows.append(row)
            cost_curve_map[model_name] = curves
        except Exception as exc:
            logger.warning("Robustness test failed/skipped for %s: %s", model_name, exc)
            rows.append(
                {
                    "model_name": model_name,
                    "source_column": score_col,
                    "market_cap_filter_applied": False,
                    "market_cap_filter_note": "",
                    "error": str(exc),
                }
            )

    if factors_processed is not None and best_factor_col:
        try:
            factor_columns = [
                "date",
                "code",
                "is_tradable",
                label_col,
                best_factor_col,
                *[column for column in ("market_cap", "log_market_cap") if column in factors_processed.columns],
            ]
            factor_df = factors_processed.loc[:, list(dict.fromkeys(factor_columns))].copy()
            factor_df["date"] = pd.to_datetime(factor_df["date"], errors="coerce")
            factor_df["code"] = factor_df["code"].astype(str)
            factor_test = factor_df.loc[factor_df["date"].between(start, end)].copy()
            display_name = f"best_single_{best_factor_col}"
            required = {"date", "code", "is_tradable", label_col, best_factor_col}
            missing = sorted(required - set(factor_test.columns))
            if missing:
                raise ValueError(f"最佳单因子稳健性回测缺少列: {missing}")
            row, curves = _run_one_robust_backtest(
                model_name=display_name,
                source_column=best_factor_col,
                base_df=factor_test[
                    [
                        "date",
                        "code",
                        "is_tradable",
                        label_col,
                        best_factor_col,
                        *[c for c in ("market_cap", "log_market_cap") if c in factor_test.columns],
                    ]
                ].copy(),
                score_col=best_factor_col,
                config=config,
                label_col=label_col,
                ideal_row=ideal_lookup.get(display_name),
                market_cap_quantile=market_cap_quantile,
                cost_bps=cost_bps,
            )
            rows.append(row)
            cost_curve_map[display_name] = curves
        except Exception as exc:
            logger.warning("Best single-factor robustness test failed/skipped: %s", exc)
            rows.append(
                {
                    "model_name": f"best_single_{best_factor_col}",
                    "source_column": best_factor_col,
                    "market_cap_filter_applied": False,
                    "market_cap_filter_note": "",
                    "error": str(exc),
                }
            )

    robust_df = pd.DataFrame(rows)
    robust_path = config.tables_dir / "model_backtest_comparison_robust.csv"
    robust_df.to_csv(robust_path, index=False, encoding="utf-8-sig", float_format="%.10g")
    logger.info("Robustness comparison saved to %s", robust_path)

    plot_cost_adjusted_top_bottom_comparison(cost_curve_map, config, cost_bps=10)
    plot_robustness_metric_comparison(robust_df, config, cost_bps=10)
    return robust_df, cost_curve_map


def plot_cost_adjusted_top_bottom_comparison(
    cost_curves: Mapping[str, pd.DataFrame],
    config: Config,
    cost_bps: int = 10,
) -> Path:
    """Plot cost-adjusted Top-Bottom NAV comparison for robustness tests."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = config.figure_dir / "model_top_bottom_comparison_cost_adjusted.png"
    fig, ax = plt.subplots(figsize=(12, 6))
    plotted = False
    ret_col = f"top_bottom_ret_cost_{int(cost_bps)}bps"
    for name, curves in cost_curves.items():
        if curves is None or curves.empty or ret_col not in curves.columns:
            continue
        returns = curves[ret_col].dropna()
        if returns.empty:
            continue
        nav = (1.0 + returns).cumprod() - 1.0
        ax.plot(nav.index, nav, linewidth=2.0, label=name)
        plotted = True
    if not plotted:
        ax.text(0.5, 0.5, "No successful cost-adjusted robustness backtests", ha="center", va="center")
        ax.set_axis_off()
    else:
        ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
        ax.set_title(f"Cost-Adjusted Top-Bottom Comparison ({cost_bps} bps, robustness)")
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative Return")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    logging.getLogger("alpha_coursework").info("Cost-adjusted robustness figure saved to %s", path)
    return path


def plot_robustness_metric_comparison(
    robust_df: pd.DataFrame,
    config: Config,
    cost_bps: int = 10,
) -> Path:
    """Plot ideal vs robust Top-Bottom metrics."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = config.figure_dir / "model_robustness_metric_comparison.png"
    plot_df = robust_df.copy()
    if "error" in plot_df.columns:
        plot_df = plot_df.loc[plot_df["error"].fillna("").astype(str).eq("")]

    metrics = [
        (
            "Top-Bottom Annualized Return",
            "ideal_top_bottom_ann_return",
            "robust_top_bottom_ann_return_gross",
            f"top_bottom_ann_return_cost_{cost_bps}bps",
        ),
        ("Top-Bottom IR", "ideal_top_bottom_ir", "robust_top_bottom_ir_gross", f"top_bottom_ir_cost_{cost_bps}bps"),
        (
            "Top-Bottom Max Drawdown",
            "ideal_top_bottom_max_drawdown",
            "robust_top_bottom_max_drawdown_gross",
            f"top_bottom_max_drawdown_cost_{cost_bps}bps",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    if plot_df.empty:
        axes[0].text(0.5, 0.5, "No robustness metrics", ha="center", va="center")
        axes[0].set_axis_off()
        for ax in axes[1:]:
            ax.set_axis_off()
    else:
        x = np.arange(len(plot_df))
        width = 0.25
        labels = plot_df["model_name"].astype(str).tolist()
        for ax, (title, ideal_col, robust_col, cost_col) in zip(axes, metrics):
            for offset, column, label in [
                (-width, ideal_col, "ideal"),
                (0.0, robust_col, "robust gross"),
                (width, cost_col, f"cost {cost_bps}bps"),
            ]:
                values = (
                    pd.to_numeric(plot_df[column], errors="coerce")
                    if column in plot_df.columns
                    else pd.Series(np.nan, index=plot_df.index)
                )
                ax.bar(x + offset, values, width=width, label=label)
            ax.axhline(0, color="black", linewidth=0.7, alpha=0.55)
            ax.set_title(title)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    logging.getLogger("alpha_coursework").info("Robustness metric comparison figure saved to %s", path)
    return path


def _model_comparison_row(model_name: str, source_col: str, result: BacktestResult) -> dict[str, Any]:
    """Extract required model comparison metrics from BacktestResult."""

    metrics = result.metrics
    return {
        "model_name": model_name,
        "source_column": source_col,
        "valid_days": metrics.get("valid_days", np.nan),
        "group1_ann_excess_return": metrics.get("group_1_ann_excess_return", np.nan),
        "group1_ir": metrics.get("group_1_information_ratio", np.nan),
        "top_bottom_ann_return": metrics.get("top_bottom_ann_return", np.nan),
        "top_bottom_ir": metrics.get("top_bottom_ir", np.nan),
        "top_bottom_max_drawdown": metrics.get("top_bottom_max_drawdown", np.nan),
        "RankIC_mean": metrics.get("rank_ic_mean", np.nan),
        "RankIC_IR": metrics.get("rank_ic_ir", np.nan),
        "error": "",
    }


def _failed_model_comparison_row(model_name: str, source_col: str, error: str) -> dict[str, Any]:
    """Build a failed comparison row with NaN metrics."""

    return {
        "model_name": model_name,
        "source_column": source_col,
        "valid_days": 0,
        "group1_ann_excess_return": np.nan,
        "group1_ir": np.nan,
        "top_bottom_ann_return": np.nan,
        "top_bottom_ir": np.nan,
        "top_bottom_max_drawdown": np.nan,
        "RankIC_mean": np.nan,
        "RankIC_IR": np.nan,
        "error": error,
    }
