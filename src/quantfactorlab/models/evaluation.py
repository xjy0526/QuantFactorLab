"""Common-universe, common-cost out-of-sample alpha-model comparison."""

from __future__ import annotations

import logging
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from quantfactorlab.backtest.artifacts import write_backtest_artifacts
from quantfactorlab.backtest.metrics import _safe_artifact_name
from quantfactorlab.backtest.realistic import run_realistic_group_backtest
from quantfactorlab.backtest.robustness import market_regime_performance, run_cost_scenarios, yearly_performance
from quantfactorlab.config import Config


def evaluate_models_on_common_universe(
    model_scores: pd.DataFrame,
    factors_oriented: pd.DataFrame,
    best_factor: str,
    config: Config,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Compare fixed test scores under identical universe, costs, and trading rules."""

    logger = logger or logging.getLogger("alpha_coursework")
    model_score_cols = [
        column for column in ("equal_weight_score", "linear_score", "nonlinear_score") if column in model_scores.columns
    ]
    if not model_score_cols or best_factor not in factors_oriented.columns:
        logger.warning("Unified realistic model comparison skipped: missing model scores or best factor.")
        return pd.DataFrame()
    base_cols = [
        column
        for column in (
            "date",
            "code",
            "label_ret_fwd1",
            "is_tradable",
            best_factor,
            "is_suspended",
            "is_limit_up",
            "is_limit_down",
            "is_new_stock",
            "market_cap",
            "log_market_cap",
            "industry",
            "adj_close",
        )
        if column in factors_oriented.columns
    ]
    common = (
        factors_oriented[base_cols]
        .drop_duplicates(["date", "code"])
        .merge(
            model_scores[["date", "code", *model_score_cols]].drop_duplicates(["date", "code"]),
            on=["date", "code"],
            how="left",
        )
    )
    common["date"] = pd.to_datetime(common["date"], errors="coerce")
    common = common.loc[common["date"].between(pd.Timestamp(config.test_start), pd.Timestamp(config.test_end))].copy()
    base_eligible = common["is_tradable"].fillna(False).astype(bool) & common["label_ret_fwd1"].notna()
    score_cols = [*model_score_cols, best_factor]
    common_eligible = base_eligible & common[score_cols].notna().all(axis=1)
    coverage_by_score = {
        score: float((base_eligible & common[score].notna()).sum() / max(int(base_eligible.sum()), 1))
        for score in score_cols
    }
    common["is_tradable"] = common_eligible
    runtime_path = config.tables_dir / "model_runtime.csv"
    runtime = pd.read_csv(runtime_path).set_index("model_name") if runtime_path.exists() else pd.DataFrame()
    runtime_names = {
        "equal_weight_score": "equal_weight",
        "linear_score": "ridge",
        "nonlinear_score": "nonlinear",
        best_factor: "best_single_factor",
    }
    comparison_rows: list[dict[str, object]] = []
    yearly_rows: list[pd.DataFrame] = []
    for score_col in score_cols:
        run_config = replace(config, run_id=f"{config.run_id}-{_safe_artifact_name(score_col)}")
        try:
            started = time.perf_counter()
            result = run_realistic_group_backtest(
                common,
                score_col,
                run_config,
                signal_is_effective=True,
                selection_uses_test=False,
            )
            write_backtest_artifacts(result, config.project_root / "artifacts")
            table_dir = config.project_root / "artifacts" / result.run_id / "tables"
            yearly = yearly_performance(result, config.annualization_days)
            yearly.insert(0, "model_name", runtime_names[score_col])
            yearly_rows.append(yearly)
            yearly.to_csv(table_dir / "robustness_by_year.csv", index=False, encoding="utf-8-sig")
            market_regime_performance(result, config.annualization_days).to_csv(
                table_dir / "robustness_by_market_regime.csv", index=False, encoding="utf-8-sig"
            )
            run_cost_scenarios(result, config.annualization_days).to_csv(
                table_dir / "robustness_by_cost.csv", index=False, encoding="utf-8-sig"
            )
            annual_returns = yearly["ann_return"] if "ann_return" in yearly else pd.Series(dtype=float)
            runtime_name = runtime_names[score_col]
            fit_seconds = (
                float(runtime.at[runtime_name, "fit_seconds"])
                if not runtime.empty and runtime_name in runtime.index
                else 0.0
                if runtime_name == "best_single_factor"
                else np.nan
            )
            comparison_rows.append(
                {
                    "model_name": runtime_name,
                    "score_column": score_col,
                    "common_universe_samples": int(common_eligible.sum()),
                    "prediction_coverage": coverage_by_score[score_col],
                    "RankIC_mean": result.summary_metrics.get("rank_ic_mean"),
                    "RankIC_IR": result.summary_metrics.get("rank_ic_ir"),
                    "top_group_ann_excess": result.summary_metrics.get("top_ann_excess_return"),
                    "top_group_information_ratio": result.summary_metrics.get("top_information_ratio"),
                    "top_bottom_gross_ann_return": result.summary_metrics.get("top_bottom_gross_ann_return"),
                    "top_bottom_net_ann_return": result.summary_metrics.get("top_bottom_net_ann_return"),
                    "top_bottom_net_ir": result.summary_metrics.get("top_bottom_net_ir"),
                    "top_bottom_net_max_drawdown": result.summary_metrics.get("top_bottom_net_max_drawdown"),
                    "average_two_way_turnover": result.summary_metrics.get("average_two_way_turnover"),
                    "cost_erosion_ratio": result.summary_metrics.get("cost_erosion_ratio"),
                    "yearly_ann_return_std": float(annual_returns.std(ddof=1)) if len(annual_returns) > 1 else np.nan,
                    "fit_seconds": fit_seconds,
                    "backtest_seconds": time.perf_counter() - started,
                    "cost_config": str(result.cost_config),
                }
            )
            logger.info("Realistic test backtest saved for %s under artifacts/%s", score_col, result.run_id)
        except ValueError as exc:
            logger.warning("Realistic test backtest skipped for %s: %s", score_col, exc)
            comparison_rows.append(
                {"model_name": runtime_names[score_col], "score_column": score_col, "error": str(exc)}
            )
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(
        config.tables_dir / "model_backtest_comparison_leakage_safe.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.10g",
    )
    run_table_dir = config.project_root / "artifacts" / str(config.run_id or "manual") / "tables"
    run_table_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(run_table_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")
    if yearly_rows:
        pd.concat(yearly_rows, ignore_index=True).to_csv(
            run_table_dir / "model_comparison_by_year.csv", index=False, encoding="utf-8-sig"
        )
    return comparison
