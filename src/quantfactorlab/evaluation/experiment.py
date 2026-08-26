"""Run-level provenance, anomaly checks, and curated experiment artifacts."""

from __future__ import annotations

import json
import logging
import platform
import shutil
import subprocess
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantfactorlab.config import Config
from quantfactorlab.evaluation.research_reporting import (
    generate_research_evidence,
    generate_research_report,
)


def data_mode_from_config(config: Config) -> str:
    """Classify the configured input as real local data or synthetic Demo."""

    demo_root = (config.project_root / "data" / "demo").resolve()
    if config.data_root.resolve() == demo_root:
        return "synthetic_demo"

    metadata_path = config.data_root / "metadata.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return "real_local_data"
    if metadata.get("data_mode") == "synthetic_demo" and metadata.get("demo_only") is True:
        return "synthetic_demo"
    return "real_local_data"


def public_reproduction_command(config: Config) -> str:
    """Return a command that is complete but does not expose a private path."""

    return (
        'python code.py --data-dir "<LOCAL_DATA_ROOT>" --strict-data-range '
        f"--backtest-mode {config.backtest_mode} --commission-bps {config.commission_bps:g} "
        f"--slippage-bps {config.slippage_bps:g} --stamp-duty-bps {config.stamp_duty_bps:g} "
        f"--rebalance-frequency {config.rebalance_frequency} --run-id {config.run_id}"
    )


def _json_safe(value: Any) -> Any:
    """Convert dataclass values to JSON-safe public representations."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _public_config(config: Config) -> dict[str, Any]:
    """Serialize all settings while replacing local paths and credentials."""

    payload = _json_safe(asdict(config))
    replacements = {
        "project_root": "<PROJECT_ROOT>",
        "data_root": "<LOCAL_DATA_ROOT>" if data_mode_from_config(config) == "real_local_data" else "data/demo",
        "output_dir": "<OUTPUT_DIR>",
        "cache_dir": "<OUTPUT_DIR>/cache",
        "figure_dir": "<OUTPUT_DIR>/figures",
        "tables_dir": "<OUTPUT_DIR>/tables",
        "csv_dir": "<OUTPUT_DIR>/tables",
        "log_dir": "<OUTPUT_DIR>/logs",
        "config_path": config.config_path.name if config.config_path else None,
        "tushare_token": None,
    }
    payload.update(replacements)
    return payload


def _git_state(project_root: Path) -> dict[str, Any]:
    """Read the current Git revision and dirty flag without changing the tree."""

    def run(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=project_root,
                check=False,
                capture_output=True,
                text=True,
            )
        except OSError:
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    branch = run("branch", "--show-current")
    status = run("status", "--porcelain")

    return {
        "commit": commit or "unavailable",
        "branch": branch or "unavailable",
        "dirty": bool(status) if status is not None else None,
        "available": commit is not None,
    }


def _dependency_versions() -> dict[str, str]:
    """Record versions of the runtime dependencies used by this project."""

    versions: dict[str, str] = {}
    for package in ("pandas", "numpy", "matplotlib", "scikit-learn", "pyarrow", "openpyxl", "lightgbm"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def initialize_experiment_artifacts(config: Config) -> Path:
    """Create the run directory, resolved config, and an initial manifest."""

    run_dir = config.project_root / "artifacts" / str(config.run_id)
    for child in (run_dir, run_dir / "figures", run_dir / "logs", run_dir / "tables"):
        child.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config_resolved.yaml"
    config_path.write_text(json.dumps(_public_config(config), ensure_ascii=False, indent=2), encoding="utf-8")
    mode = data_mode_from_config(config)
    manifest = {
        "schema_version": "1.0",
        "run_id": str(config.run_id),
        "status": "initialized",
        "created_at": pd.Timestamp.now().isoformat(),
        "git": _git_state(config.project_root),
        "python_version": platform.python_version(),
        "dependency_versions": _dependency_versions(),
        "parameters": _public_config(config),
        "random_seed": config.random_state,
        "models": ["equal_weight", "ridge", "nonlinear"],
        "is_real_data": mode == "real_local_data",
        "demo_only": mode == "synthetic_demo",
        "all_audit_checks_passed": False,
        "data_fingerprint": None,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_dir


def _read_csv(path: Path) -> pd.DataFrame:
    """Read an optional artifact table."""

    try:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return pd.DataFrame()


def _numeric_column(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return one numeric result column or an empty Series."""

    if column not in frame.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def _copy_table(source: Path, destination: Path) -> bool:
    """Copy one result table when available."""

    if not source.exists():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)
    return True


def _write_unavailable_table(path: Path, reason: str) -> None:
    """Keep the run schema complete without inventing missing values."""

    pd.DataFrame([{"status": "not_generated", "reason": reason}]).to_csv(path, index=False, encoding="utf-8-sig")


def _combine_subrun_tables(config: Config, filename: str, entity_column: str) -> pd.DataFrame:
    """Combine same-schema tables from the run's realistic backtest children."""

    artifact_root = config.project_root / "artifacts"
    frames: list[pd.DataFrame] = []
    prefix = f"{config.run_id}-"
    for child in sorted(artifact_root.glob(f"{config.run_id}-*")):
        source = child / "tables" / filename
        frame = _read_csv(source)
        if frame.empty:
            continue
        if entity_column not in frame.columns:
            entity = pd.Series(child.name.removeprefix(prefix), index=frame.index, name=entity_column)
            frame = pd.concat([entity, frame], axis=1)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()


def _collect_summary_metrics(config: Config) -> pd.DataFrame:
    """Collect realistic summary metrics used by anomaly checks."""

    rows: list[dict[str, Any]] = []
    prefix = f"{config.run_id}-"
    for child in sorted((config.project_root / "artifacts").glob(f"{config.run_id}-*")):
        summary = _read_csv(child / "tables" / "summary_metrics.csv")
        if summary.empty or summary.shape[1] < 2:
            continue
        key_col, value_col = summary.columns[:2]
        values = dict(zip(summary[key_col].astype(str), summary[value_col]))
        rows.append({"object": child.name.removeprefix(prefix), **values})
    return pd.DataFrame(rows)


def _copy_workbench_tables(config: Config, run_dir: Path) -> list[str]:
    """Collect compact UI tables without copying raw factor or market panels."""

    table_dir = run_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    names = {
        "actual_data_range.csv",
        "equal_weight_feature_importance.csv",
        "factor_corr.csv",
        "factor_direction.csv",
        "factor_preprocess_stage_stats.csv",
        "factor_preprocess_warnings.csv",
        "field_mapping.csv",
        "high_correlation_factor_groups.csv",
        "model_leakage_audit.csv",
        "model_prediction_metrics.csv",
        "nonlinear_feature_importance.csv",
        "ridge_standardized_coefficients.csv",
        "selected_factor_train_corr.csv",
        "supplemental_merge_audit.csv",
        "yearly_feature_importance.csv",
    }
    sources = [config.tables_dir / name for name in sorted(names)]
    sources.extend(sorted(config.tables_dir.glob("*_group_returns.csv")))
    sources.extend(sorted(config.tables_dir.glob("*_daily_statistics.csv")))
    copied: list[str] = []
    for source in sources:
        destination = table_dir / source.name
        if _copy_table(source, destination):
            copied.append(f"tables/{destination.name}")

    combined_specs = {
        "realistic_group_cumulative_excess.csv": ("group_cumulative_excess.csv", "model_name"),
        "realistic_group_returns.csv": ("group_returns.csv", "model_name"),
        "realistic_top_bottom_returns.csv": ("top_bottom_returns.csv", "model_name"),
        "rank_ic_series.csv": ("rank_ic.csv", "model_name"),
        "turnover_series.csv": ("turnover.csv", "model_name"),
        "market_regime_stability.csv": ("robustness_by_market_regime.csv", "model_name"),
    }
    for output_name, (source_name, entity_column) in combined_specs.items():
        frame = _combine_subrun_tables(config, source_name, entity_column)
        if frame.empty:
            continue
        frame.to_csv(table_dir / output_name, index=False, encoding="utf-8-sig")
        copied.append(f"tables/{output_name}")

    summaries = _collect_summary_metrics(config)
    if not summaries.empty:
        summaries.to_csv(table_dir / "realistic_summary_metrics.csv", index=False, encoding="utf-8-sig")
        copied.append("tables/realistic_summary_metrics.csv")
    return sorted(set(copied))


def build_return_adjustment_audit(config: Config, run_dir: Path) -> pd.DataFrame:
    """Compare the active raw-price label with a source reference return.

    Only aggregate diagnostics are persisted. No security-level observations or
    private source paths are copied into the public run directory.
    """

    output_path = run_dir / "return_adjustment_audit.csv"
    parquet_path = config.tables_dir / "preprocessed_sample.parquet"
    if not parquet_path.exists():
        result = pd.DataFrame(
            [
                {
                    "status": "warning",
                    "reference_return_source": "unavailable",
                    "reason": "preprocessed_sample.parquet was not generated",
                }
            ]
        )
    else:
        try:
            import pyarrow.parquet as pq

            available = set(pq.read_schema(parquet_path).names)
            required = {"date", "code", "ret_1d", "label_ret_fwd1"}
            reference_columns = [column for column in ("ret", "close", "pre_close") if column in available]
            if not required.issubset(available) or not ({"ret"} <= available or {"close", "pre_close"} <= available):
                result = pd.DataFrame(
                    [
                        {
                            "status": "warning",
                            "reference_return_source": "unavailable",
                            "reason": "source return or close/pre_close reference is unavailable",
                        }
                    ]
                )
            else:
                columns = ["date", "code", "ret_1d", "label_ret_fwd1", *reference_columns]
                panel = pd.read_parquet(parquet_path, columns=list(dict.fromkeys(columns)))
                panel["date"] = pd.to_datetime(panel["date"], errors="coerce")
                panel["code"] = panel["code"].astype(str)
                panel = panel.sort_values(["code", "date"])
                if "ret" in panel.columns:
                    reference = pd.to_numeric(panel["ret"], errors="coerce")
                    reference_source = "source_ret"
                else:
                    close = pd.to_numeric(panel["close"], errors="coerce")
                    pre_close = pd.to_numeric(panel["pre_close"], errors="coerce")
                    reference = close.div(pre_close.where(pre_close.ne(0))).sub(1.0)
                    reference_source = "close_over_pre_close_minus_one"

                current = pd.to_numeric(panel["ret_1d"], errors="coerce")
                label = pd.to_numeric(panel["label_ret_fwd1"], errors="coerce")
                reference_forward = reference.groupby(panel["code"], sort=False).shift(-1)
                daily_valid = current.notna() & reference.notna()
                label_valid = label.notna() & reference_forward.notna()
                daily_diff = current.loc[daily_valid].sub(reference.loc[daily_valid]).abs()
                label_diff = label.loc[label_valid].sub(reference_forward.loc[label_valid]).abs()
                label_count = int(label_valid.sum())
                material_count = int(label_diff.gt(0.05).sum())
                material_ratio = material_count / label_count if label_count else np.nan
                failed = bool(label_count and (material_ratio > 0.0001 or float(label_diff.max()) > 0.20))
                result = pd.DataFrame(
                    [
                        {
                            "status": "fail" if failed else "pass",
                            "reference_return_source": reference_source,
                            "compared_daily_returns": int(daily_valid.sum()),
                            "compared_forward_labels": label_count,
                            "current_return_abs_gt_20pct": int(current.abs().gt(0.20).sum()),
                            "reference_return_abs_gt_20pct": int(reference.abs().gt(0.20).sum()),
                            "current_return_max_abs": float(current.abs().max()),
                            "reference_return_max_abs": float(reference.abs().max()),
                            "daily_return_mae": float(daily_diff.mean()),
                            "forward_label_reference_corr": float(
                                label.loc[label_valid].corr(reference_forward.loc[label_valid])
                            ),
                            "forward_label_mae": float(label_diff.mean()),
                            "forward_label_diff_gt_5pct_count": material_count,
                            "forward_label_diff_gt_5pct_ratio": material_ratio,
                            "reason": (
                                "raw close-to-close labels materially differ from the source daily-return reference"
                                if failed
                                else "no material label/reference mismatch detected"
                            ),
                        }
                    ]
                )
        except (ImportError, OSError, ValueError, KeyError) as exc:
            result = pd.DataFrame(
                [
                    {
                        "status": "warning",
                        "reference_return_source": "unavailable",
                        "reason": f"return audit could not be computed: {type(exc).__name__}: {exc}",
                    }
                ]
            )

    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    (run_dir / "return_adjustment_audit.json").write_text(
        json.dumps(result.to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def build_result_anomaly_audit(config: Config, run_dir: Path, *, demo_only: bool) -> pd.DataFrame:
    """Flag suspicious outcomes and verify the requested leakage evidence."""

    rows: list[dict[str, str]] = []

    def add(check: str, status: str, evidence: str, action: str) -> None:
        rows.append({"check": check, "status": status, "evidence": evidence, "required_action": action})

    add(
        "real_vs_demo_isolation",
        "warning" if demo_only else "pass",
        f"demo_only={demo_only}",
        "Never use Demo performance externally." if demo_only else "None.",
    )
    git = _git_state(config.project_root)
    git_warning = not git["available"] or bool(git["dirty"])
    add(
        "git_reproducibility",
        "warning" if git_warning else "pass",
        f"available={git['available']}; commit={git['commit']}; dirty={git['dirty']}",
        (
            "Run inside a Git checkout and commit the implementation before freezing public metrics."
            if git_warning
            else "None."
        ),
    )

    quality_path = run_dir / "data_quality.json"
    quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.exists() else {}
    duplicates = int(quality.get("duplicate_key_count", 0))
    add(
        "duplicate_daily_keys",
        "fail" if duplicates else "pass",
        f"duplicate_date_code={duplicates}",
        "Resolve duplicate observations before research." if duplicates else "None.",
    )

    mapping = _read_csv(config.tables_dir / "field_mapping.csv")
    mapped = (
        set(
            mapping.loc[mapping.get("source_column", pd.Series(index=mapping.index)).notna(), "standard_field"].astype(
                str
            )
        )
        if not mapping.empty
        else set()
    )
    add(
        "adjustment_source",
        "pass" if "adj_factor" in mapped else "warning",
        f"adj_factor_mapped={'adj_factor' in mapped}",
        "Verify corporate-action treatment; raw close-to-close returns can be distorted."
        if "adj_factor" not in mapped
        else "None.",
    )
    return_adjustment = _read_csv(run_dir / "return_adjustment_audit.csv")
    if return_adjustment.empty:
        return_status = "warning"
        return_evidence = "return adjustment audit missing"
    else:
        return_status = str(return_adjustment.iloc[0].get("status", "warning"))
        mismatch_count = return_adjustment.iloc[0].get("forward_label_diff_gt_5pct_count", "unknown")
        mismatch_ratio = return_adjustment.iloc[0].get("forward_label_diff_gt_5pct_ratio", "unknown")
        return_evidence = (
            f"reference={return_adjustment.iloc[0].get('reference_return_source', 'unknown')}; "
            f"forward_label_diff_gt_5pct_count={mismatch_count}; ratio={mismatch_ratio}"
        )
    add(
        "return_label_adjustment_consistency",
        return_status if return_status in {"pass", "warning", "fail"} else "warning",
        return_evidence,
        (
            "Do not publish performance metrics until adjusted prices or a validated source-return label is used."
            if return_status != "pass"
            else "None."
        ),
    )
    missing_filters = sorted({"is_st", "is_suspended", "list_date", "limit_up", "limit_down"} - mapped)
    add(
        "tradability_field_coverage",
        "warning" if missing_filters else "pass",
        f"missing={missing_filters}",
        "Disclose every approximated or unavailable filter." if missing_filters else "None.",
    )

    supplemental = _read_csv(config.tables_dir / "supplemental_merge_audit.csv")
    if supplemental.empty:
        add(
            "point_in_time_supplemental_merge",
            "warning",
            "audit table missing",
            "Do not claim neutralization coverage.",
        )
    else:
        found_flag = (
            supplemental["found"].fillna(False).astype(bool)
            if "found" in supplemental.columns
            else pd.Series(False, index=supplemental.index)
        )
        found = supplemental.loc[found_flag]
        aligned_col = "time_aligned" if "time_aligned" in found.columns else "point_in_time_aligned"
        aligned = not found.empty and found[aligned_col].fillna(False).astype(bool).all()
        add(
            "point_in_time_supplemental_merge",
            "pass" if aligned else "warning",
            f"found_rows={len(found)}; all_time_aligned={aligned}",
            "Review industry and market-cap availability dates." if not aligned else "None.",
        )

    alignment = _read_csv(config.tables_dir / "alignment_audit.csv")
    alignment_passed = (
        not alignment.empty
        and "value_match" in alignment.columns
        and alignment["value_match"].fillna(False).astype(bool).all()
        and config.factor_lag_days == 1
        and config.label_horizon_days == 1
    )
    add(
        "signal_label_alignment",
        "pass" if alignment_passed else "fail",
        f"audit_rows={len(alignment)}; lag={config.factor_lag_days}; horizon={config.label_horizon_days}",
        "Inspect duplicate shift or label-date alignment before using results." if not alignment_passed else "None.",
    )

    model_audit = _read_csv(config.tables_dir / "model_leakage_audit.csv")
    if model_audit.empty:
        model_status = "fail"
    elif model_audit["status"].eq("fail").any():
        model_status = "fail"
    elif model_audit["status"].ne("pass").any():
        model_status = "warning"
    else:
        model_status = "pass"
    add(
        "model_test_leakage",
        model_status,
        f"model_audit_rows={len(model_audit)}",
        "Do not use test metrics until model leakage audit passes." if model_status != "pass" else "None.",
    )

    comparison = _read_csv(run_dir / "model_backtest_comparison.csv")

    legacy_comparison = _read_csv(config.tables_dir / "model_backtest_comparison.csv")
    sign_reversals: list[str] = []
    if (
        not comparison.empty
        and not legacy_comparison.empty
        and {"score_column", "top_bottom_gross_ann_return"}.issubset(comparison.columns)
        and {"source_column", "top_bottom_ann_return"}.issubset(legacy_comparison.columns)
    ):
        paired = comparison[["score_column", "top_bottom_gross_ann_return"]].merge(
            legacy_comparison[["source_column", "top_bottom_ann_return"]],
            left_on="score_column",
            right_on="source_column",
            how="inner",
        )
        realistic_return = pd.to_numeric(paired["top_bottom_gross_ann_return"], errors="coerce")
        legacy_return = pd.to_numeric(paired["top_bottom_ann_return"], errors="coerce")
        reversal_mask = (
            realistic_return.mul(legacy_return).lt(0) & realistic_return.abs().gt(0.05) & legacy_return.abs().gt(0.05)
        )
        sign_reversals = paired.loc[reversal_mask, "score_column"].astype(str).tolist()
    add(
        "legacy_realistic_direction_consistency",
        "warning" if sign_reversals else "pass",
        f"material_sign_reversals={sign_reversals}",
        (
            "Explain whether tradability constraints, position carry, or return alignment causes the reversal."
            if sign_reversals
            else "None."
        ),
    )

    rank_ic = _numeric_column(comparison, "RankIC_mean").abs().dropna()
    max_rank_ic = float(rank_ic.max()) if not rank_ic.empty else np.nan
    add(
        "rank_ic_magnitude",
        "warning" if pd.notna(max_rank_ic) and max_rank_ic > 0.10 else "pass",
        f"max_abs_test_rank_ic={max_rank_ic}",
        "Recheck label leakage and date alignment." if pd.notna(max_rank_ic) and max_rank_ic > 0.10 else "None.",
    )

    ann_columns = [column for column in comparison.columns if "ann_return" in column]
    ann_values = (
        comparison[ann_columns].apply(pd.to_numeric, errors="coerce").abs().stack().dropna()
        if ann_columns
        else pd.Series(dtype=float)
    )
    max_ann = float(ann_values.max()) if not ann_values.empty else np.nan
    add(
        "annualized_return_magnitude",
        "warning" if pd.notna(max_ann) and max_ann > 1.0 else "pass",
        f"max_abs_annualized_return={max_ann}",
        "Audit adjustment, weights, label dates and compounding before interpretation."
        if pd.notna(max_ann) and max_ann > 1.0
        else "None.",
    )

    drawdown_columns = [column for column in comparison.columns if "max_drawdown" in column]
    drawdowns = (
        comparison[drawdown_columns].apply(pd.to_numeric, errors="coerce").abs().stack().dropna()
        if drawdown_columns
        else pd.Series(dtype=float)
    )
    min_drawdown = float(drawdowns.min()) if not drawdowns.empty else np.nan
    suspicious_drawdown = pd.notna(max_ann) and max_ann > 0.5 and pd.notna(min_drawdown) and min_drawdown < 0.02
    add(
        "drawdown_plausibility",
        "warning" if suspicious_drawdown else "pass",
        f"max_abs_ann_return={max_ann}; min_abs_max_drawdown={min_drawdown}",
        "Inspect return aggregation and missing-loss days." if suspicious_drawdown else "None.",
    )

    turnover = _numeric_column(comparison, "average_two_way_turnover").dropna()
    min_turnover = float(turnover.min()) if not turnover.empty else np.nan
    add(
        "turnover_plausibility",
        "warning" if pd.notna(min_turnover) and min_turnover < 0.02 else "pass",
        f"min_average_two_way_turnover={min_turnover}",
        "Inspect position carry and rebalance logic." if pd.notna(min_turnover) and min_turnover < 0.02 else "None.",
    )

    annual = _read_csv(run_dir / "annual_stability.csv")
    all_positive = False
    if not annual.empty and {"model_name", "ann_return"}.issubset(annual.columns):
        valid = annual.dropna(subset=["ann_return"])
        grouped = valid.groupby("model_name")["ann_return"]
        all_positive = bool(len(valid) and grouped.apply(lambda values: len(values) >= 2 and (values > 0).all()).all())
    add(
        "yearly_uniformity",
        "warning" if all_positive else "pass",
        f"all_models_positive_each_observed_year={all_positive}",
        "Check regime dependence and avoid claiming universal stability." if all_positive else "None.",
    )

    model_names = comparison.get("model_name", pd.Series(dtype=str)).astype(str)
    ir_values = _numeric_column(comparison, "top_bottom_net_ir")
    nonlinear_ir = ir_values.loc[model_names.eq("nonlinear")]
    baselines = ir_values.loc[model_names.isin(["equal_weight", "ridge", "best_single_factor"])]
    nonlinear_dominates = (
        not nonlinear_ir.empty
        and not baselines.dropna().empty
        and float(nonlinear_ir.iloc[0]) > 2 * max(float(baselines.max()), 0.0)
    )
    add(
        "nonlinear_model_dominance",
        "warning" if nonlinear_dominates else "pass",
        f"nonlinear_more_than_2x_best_baseline_ir={nonlinear_dominates}",
        "Review validation selection and test leakage." if nonlinear_dominates else "None.",
    )

    summaries = _collect_summary_metrics(config)
    monotonicity = _numeric_column(summaries, "group_monotonicity").abs().dropna()
    max_monotonicity = float(monotonicity.max()) if not monotonicity.empty else np.nan
    add(
        "group_monotonicity_plausibility",
        "warning" if pd.notna(max_monotonicity) and max_monotonicity > 0.98 else "pass",
        f"max_abs_group_monotonicity={max_monotonicity}",
        "Inspect group assignment and label overlap."
        if pd.notna(max_monotonicity) and max_monotonicity > 0.98
        else "None.",
    )

    cost = _read_csv(run_dir / "cost_sensitivity.csv")
    insensitive = False
    if not cost.empty and {"model_name", "cost_bps", "ann_return"}.issubset(cost.columns):
        pivot = cost.pivot_table(index="model_name", columns="cost_bps", values="ann_return", aggfunc="first")
        if {0, 20}.issubset(pivot.columns):
            insensitive = bool((pivot[0].sub(pivot[20]).abs() < 0.05).all())
    add(
        "high_cost_sensitivity",
        "warning" if insensitive else "pass",
        f"all_0_to_20bps_ann_return_changes_below_5pct={insensitive}",
        "Inspect turnover-to-cost application." if insensitive else "None.",
    )

    audit = pd.DataFrame(rows)
    audit.to_csv(run_dir / "result_anomaly_audit.csv", index=False, encoding="utf-8-sig")
    (run_dir / "result_anomaly_audit.json").write_text(
        json.dumps(audit.to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return audit


def _copy_figures_and_logs(config: Config, run_dir: Path) -> None:
    """Copy curated figures and sanitized logs into the run directory."""

    figure_dir = run_dir / "figures"
    for source in sorted(config.figure_dir.glob("*.png")):
        shutil.copy2(source, figure_dir / source.name)
    prefix = f"{config.run_id}-"
    for child in sorted((config.project_root / "artifacts").glob(f"{config.run_id}-*")):
        child_name = child.name.removeprefix(prefix)
        for source in sorted((child / "figures").glob("*.png")):
            shutil.copy2(source, figure_dir / f"{child_name}_{source.name}")

    substitutions = {
        str(config.data_root): "<LOCAL_DATA_ROOT>",
        str(config.output_dir): "<OUTPUT_DIR>",
        str(config.project_root): "<PROJECT_ROOT>",
    }
    for source in sorted(config.log_dir.glob("*.log")):
        text = source.read_text(encoding="utf-8", errors="replace")
        for private, public in substitutions.items():
            text = text.replace(private, public)
        (run_dir / "logs" / source.name).write_text(text, encoding="utf-8")


def _audit_statuses(config: Config, run_dir: Path) -> list[str]:
    """Collect statuses from run, model, and realistic backtest audits."""

    statuses: list[str] = []
    for path in (run_dir / "result_anomaly_audit.csv", config.tables_dir / "model_leakage_audit.csv"):
        frame = _read_csv(path)
        if "status" in frame.columns:
            statuses.extend(frame["status"].dropna().astype(str).tolist())
    for child in (config.project_root / "artifacts").glob(f"{config.run_id}-*"):
        frame = _read_csv(child / "tables" / "audit.csv")
        if "status" in frame.columns:
            statuses.extend(frame["status"].dropna().astype(str).tolist())
    return statuses


def finalize_experiment_artifacts(
    config: Config,
    *,
    data_fingerprint: dict[str, Any] | None,
    source_description: str,
    completed: bool,
) -> dict[str, Path]:
    """Curate one complete, traceable run without copying raw observations."""

    logger = logging.getLogger("quantfactorlab")
    run_dir = config.project_root / "artifacts" / str(config.run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    table_sources = {
        "factor_definition.csv": config.tables_dir / "factor_definition.csv",
        "single_factor_summary.csv": config.tables_dir / "single_factor_summary.csv",
        "selected_factors.csv": config.tables_dir / "selected_factors.csv",
    }
    for filename, source in table_sources.items():
        destination = run_dir / filename
        if not _copy_table(source, destination) and not destination.exists():
            _write_unavailable_table(destination, f"{source.name} was not generated by this run")

    preferred_comparison = config.tables_dir / "model_backtest_comparison_leakage_safe.csv"
    legacy_comparison = config.tables_dir / "model_backtest_comparison.csv"
    comparison_destination = run_dir / "model_backtest_comparison.csv"
    if not _copy_table(preferred_comparison, comparison_destination):
        if not _copy_table(legacy_comparison, comparison_destination):
            _write_unavailable_table(comparison_destination, "model comparison was not generated")

    annual = _read_csv(run_dir / "tables" / "model_comparison_by_year.csv")
    if annual.empty:
        annual = _combine_subrun_tables(config, "robustness_by_year.csv", "model_name")
    if annual.empty:
        _write_unavailable_table(run_dir / "annual_stability.csv", "yearly backtest slices were not generated")
    else:
        annual.to_csv(run_dir / "annual_stability.csv", index=False, encoding="utf-8-sig")

    cost = _combine_subrun_tables(config, "robustness_by_cost.csv", "model_name")
    if cost.empty:
        _write_unavailable_table(run_dir / "cost_sensitivity.csv", "cost scenarios were not generated")
    else:
        cost.to_csv(run_dir / "cost_sensitivity.csv", index=False, encoding="utf-8-sig")

    comparison = _read_csv(comparison_destination)
    turnover_columns = [
        column
        for column in (
            "model_name",
            "score_column",
            "average_one_way_turnover",
            "average_two_way_turnover",
            "cost_erosion_ratio",
            "prediction_coverage",
            "common_universe_samples",
        )
        if column in comparison.columns
    ]
    if turnover_columns:
        comparison[turnover_columns].to_csv(run_dir / "turnover_summary.csv", index=False, encoding="utf-8-sig")
    else:
        _write_unavailable_table(run_dir / "turnover_summary.csv", "realistic turnover metrics were not generated")

    robust_source = config.tables_dir / "model_backtest_comparison_robust.csv"
    _copy_table(robust_source, run_dir / "market_cap_filter_robustness.csv")
    workbench_tables = _copy_workbench_tables(config, run_dir)
    if data_fingerprint is not None:
        (run_dir / "data_fingerprint.json").write_text(
            json.dumps(data_fingerprint, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    elif not (run_dir / "data_fingerprint.json").exists():
        (run_dir / "data_fingerprint.json").write_text(
            json.dumps(
                {"status": "not_generated", "demo_only": data_mode_from_config(config) == "synthetic_demo"}, indent=2
            ),
            encoding="utf-8",
        )

    demo_only = data_mode_from_config(config) == "synthetic_demo"
    build_return_adjustment_audit(config, run_dir)
    audit = build_result_anomaly_audit(config, run_dir, demo_only=demo_only)
    command = public_reproduction_command(config)
    report_paths = generate_research_report(
        config,
        run_dir,
        demo_only=demo_only,
        source_description=source_description,
        reproduction_command=command,
    )
    evidence_path = generate_research_evidence(
        config,
        run_dir,
        demo_only=demo_only,
        reproduction_command=command,
    )
    _copy_figures_and_logs(config, run_dir)

    statuses = _audit_statuses(config, run_dir)
    git = _git_state(config.project_root)
    fingerprint_summary = None
    if data_fingerprint is not None:
        fingerprint_summary = {
            "aggregate_sha256": data_fingerprint.get("aggregate_sha256"),
            "record_count": data_fingerprint.get("record_count"),
            "stock_count": data_fingerprint.get("stock_count"),
            "trading_day_count": data_fingerprint.get("trading_day_count"),
            "date_min": data_fingerprint.get("date_min"),
            "date_max": data_fingerprint.get("date_max"),
        }
    expected = [
        "config_resolved.yaml",
        "manifest.json",
        "data_quality.json",
        "data_fingerprint.json",
        "factor_definition.csv",
        "single_factor_summary.csv",
        "selected_factors.csv",
        "model_backtest_comparison.csv",
        "annual_stability.csv",
        "cost_sensitivity.csv",
        "turnover_summary.csv",
        "return_adjustment_audit.csv",
        "performance_profile.csv",
        "figures",
        "logs",
        "report.md",
    ]
    completed_full_run = completed and all((run_dir / name).exists() for name in expected)
    manifest = {
        "schema_version": "1.0",
        "run_id": str(config.run_id),
        "status": "completed" if completed_full_run else "incomplete",
        "completed_at": pd.Timestamp.now().isoformat(),
        "git": git,
        "python_version": platform.python_version(),
        "dependency_versions": _dependency_versions(),
        "parameters": _public_config(config),
        "data_source_description": source_description,
        "data_fingerprint": fingerprint_summary,
        "random_seed": config.random_state,
        "models": ["equal_weight", "ridge", "nonlinear"],
        "nonlinear_fallback": "HistGradientBoostingRegressor when LightGBM is unavailable",
        "is_real_data": not demo_only,
        "demo_only": demo_only,
        "completed_full_run": completed_full_run,
        "all_audit_checks_passed": bool(statuses) and all(status == "pass" for status in statuses),
        "audit_status_counts": pd.Series(statuses).value_counts().to_dict() if statuses else {},
        "result_anomaly_checks": audit.to_dict(orient="records"),
        "reproduction_command": command,
        "outputs": expected,
        "workbench_tables": workbench_tables,
        "privacy": "No raw observations, private source path, or token are stored in this run directory.",
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Experiment artifacts finalized under %s", run_dir)
    return {
        "run_dir": run_dir,
        "manifest": manifest_path,
        "report": report_paths[0],
        "repository_report": report_paths[1],
        "research_evidence": evidence_path,
    }


__all__ = [
    "build_return_adjustment_audit",
    "build_result_anomaly_audit",
    "data_mode_from_config",
    "finalize_experiment_artifacts",
    "initialize_experiment_artifacts",
    "public_reproduction_command",
]
