"""Artifact writer for auditable backtest runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from quantfactorlab.backtest.professional_plots import plot_standard_backtest
from quantfactorlab.backtest.result import BacktestResult
from quantfactorlab.exceptions import ArtifactWriteError


def _json_value(value: Any) -> Any:
    """Convert scalar metadata to JSON-friendly values."""

    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if not isinstance(value, (pd.DataFrame, pd.Series)) and pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def write_backtest_artifacts(result: BacktestResult, artifact_root: Path) -> dict[str, Path]:
    """Write standard tables, figures, audit evidence, and manifest."""

    run_dir = artifact_root / result.run_id
    table_dir = run_dir / "tables"
    figure_dir = run_dir / "figures"
    try:
        table_dir.mkdir(parents=True, exist_ok=True)
        figure_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ArtifactWriteError(run_dir, exc) from exc
    tables = {
        "group_returns": result.group_returns,
        "group_cumulative_returns": (1.0 + result.group_returns).cumprod() - 1.0,
        "group_net_returns": result.group_net_returns,
        "group_excess_returns": result.group_excess_returns,
        "group_cumulative_excess": result.cumulative_group_excess,
        "top_bottom_returns": result.top_bottom_returns,
        "turnover": result.turnover_series,
        "rank_ic": result.ic_series.to_frame(),
        "daily_valid_counts": result.daily_valid_counts.to_frame(),
        "benchmark_returns": result.benchmark_returns.to_frame(),
        "audit": result.audit_flags,
        "positions": result.positions,
    }
    paths: dict[str, Path] = {}
    for name, frame in tables.items():
        path = table_dir / f"{name}.csv"
        try:
            frame.to_csv(path, encoding="utf-8-sig")
        except OSError as exc:
            raise ArtifactWriteError(path, exc) from exc
        paths[name] = path
    summary_path = table_dir / "summary_metrics.csv"
    try:
        pd.Series(result.summary_metrics, name="value").to_csv(summary_path, encoding="utf-8-sig")
    except OSError as exc:
        raise ArtifactWriteError(summary_path, exc) from exc
    paths["summary_metrics"] = summary_path
    try:
        figure_paths = plot_standard_backtest(result, figure_dir)
    except OSError as exc:
        raise ArtifactWriteError(figure_dir, exc) from exc
    manifest = {
        "run_id": result.run_id,
        "factor_or_model": result.factor_or_model,
        "universe": result.universe,
        "signal_alignment": result.signal_alignment,
        "cost_config": result.cost_config,
        "summary_metrics": result.summary_metrics,
        "audit_passed": not result.audit_flags["status"].eq("fail").any(),
        "data_fingerprint": result.data_fingerprint,
        "config_hash": result.config_hash,
        "git_commit": result.git_commit,
        "tables": [path.name for path in paths.values()],
        "figures": [path.name for path in figure_paths],
        "data_disclaimer": "Synthetic demo results, when used, are functional demonstrations and not evidence about real A-share performance.",
    }
    manifest_path = run_dir / "manifest.json"
    try:
        manifest_path.write_text(
            json.dumps(_json_value(manifest), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        raise ArtifactWriteError(manifest_path, exc) from exc
    paths["manifest"] = manifest_path
    return paths
