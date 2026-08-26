"""Read-only artifact catalog used by the Streamlit research workbench."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd


_PRIVATE_KEY_PARTS = ("token", "secret", "password", "credential", "api_key")
_PRIVATE_PATH_PATTERN = re.compile(r"(?:/Users/|/home/)[^\s`\"']+")


@dataclass(frozen=True)
class RunRecord:
    """Public metadata and filesystem location for one parent experiment run."""

    run_id: str
    path: Path
    status: str
    mode: str
    is_real_data: bool
    demo_only: bool
    completed_full_run: bool
    all_audit_checks_passed: bool
    completed_at: str
    git_commit: str
    data_fingerprint: str
    manifest: Mapping[str, Any]


def sanitize_public_metadata(value: Any, project_root: Path | None = None) -> Any:
    """Redact secrets and private absolute paths before rendering metadata."""

    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if any(part in key_text.lower() for part in _PRIVATE_KEY_PARTS):
                cleaned[key_text] = None
            else:
                cleaned[key_text] = sanitize_public_metadata(item, project_root)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [sanitize_public_metadata(item, project_root) for item in value]
    if isinstance(value, str):
        cleaned_text = value
        if project_root is not None:
            cleaned_text = cleaned_text.replace(str(project_root.resolve()), "<PROJECT_ROOT>")
        return _PRIVATE_PATH_PATTERN.sub("<PRIVATE_PATH>", cleaned_text)
    return value


def _read_json(path: Path) -> dict[str, Any]:
    """Read one JSON object, returning an empty object for invalid files."""

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def discover_runs(artifacts_root: Path, project_root: Path | None = None) -> list[RunRecord]:
    """Discover parent experiment runs while excluding realistic child runs."""

    if not artifacts_root.exists():
        return []
    records: list[RunRecord] = []
    for manifest_path in sorted(artifacts_root.glob("*/manifest.json")):
        raw = _read_json(manifest_path)
        if "demo_only" not in raw and "is_real_data" not in raw:
            continue
        public = sanitize_public_metadata(raw, project_root)
        fingerprint = public.get("data_fingerprint") or {}
        git = public.get("git") or {}
        demo_only = bool(public.get("demo_only", False))
        is_real_data = bool(public.get("is_real_data", not demo_only))
        records.append(
            RunRecord(
                run_id=str(public.get("run_id") or manifest_path.parent.name),
                path=manifest_path.parent,
                status=str(public.get("status", "unknown")),
                mode="Demo" if demo_only else "Real",
                is_real_data=is_real_data,
                demo_only=demo_only,
                completed_full_run=bool(public.get("completed_full_run", False)),
                all_audit_checks_passed=bool(public.get("all_audit_checks_passed", False)),
                completed_at=str(public.get("completed_at") or public.get("created_at") or ""),
                git_commit=str(git.get("commit", "unknown")),
                data_fingerprint=str(fingerprint.get("aggregate_sha256", "")),
                manifest=public,
            )
        )
    return sorted(records, key=lambda item: (item.completed_at, item.run_id), reverse=True)


def choose_default_run(records: Sequence[RunRecord]) -> RunRecord | None:
    """Choose the newest completed Demo run, falling back to any completed run."""

    for record in records:
        if record.demo_only and record.completed_full_run:
            return record
    for record in records:
        if record.completed_full_run:
            return record
    return records[0] if records else None


def get_run(records: Sequence[RunRecord], run_id: str) -> RunRecord | None:
    """Return one discovered run without accepting arbitrary filesystem paths."""

    return next((record for record in records if record.run_id == run_id), None)


def read_run_table(record: RunRecord, filename: str) -> pd.DataFrame:
    """Read a CSV table from a run root or its tables directory."""

    safe_name = Path(filename).name
    for path in (record.path / safe_name, record.path / "tables" / safe_name):
        if not path.exists():
            continue
        try:
            return pd.read_csv(path)
        except (OSError, UnicodeDecodeError, pd.errors.ParserError):
            return pd.DataFrame()
    return pd.DataFrame()


def read_run_json(record: RunRecord, filename: str, project_root: Path | None = None) -> dict[str, Any]:
    """Read and sanitize a JSON file located directly under a run directory."""

    value = _read_json(record.path / Path(filename).name)
    return sanitize_public_metadata(value, project_root)


def read_run_markdown(record: RunRecord, filename: str, project_root: Path | None = None) -> str:
    """Read report text and redact any accidentally persisted private paths."""

    path = record.path / Path(filename).name
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""
    if project_root is not None:
        text = text.replace(str(project_root.resolve()), "<PROJECT_ROOT>")
    return _PRIVATE_PATH_PATTERN.sub("<PRIVATE_PATH>", text)


def list_run_figures(record: RunRecord) -> dict[str, Path]:
    """List artifact PNG files by basename."""

    figure_dir = record.path / "figures"
    return {path.name: path for path in sorted(figure_dir.glob("*.png"))} if figure_dir.exists() else {}


def compare_run_compatibility(records: Sequence[RunRecord]) -> list[str]:
    """Explain why selected runs should not be compared without qualification."""

    if len(records) < 2:
        return []
    warnings: list[str] = []
    modes = {record.mode for record in records}
    if len(modes) > 1:
        warnings.append("选择中同时包含 Demo 与 Real，表现数字不可横向比较。")
    fingerprints = {record.data_fingerprint for record in records if record.data_fingerprint}
    if len(fingerprints) > 1:
        warnings.append("数据指纹不同，运行可能使用了不同数据版本或股票池。")

    comparable_keys = {
        "start_date": "研究起始日",
        "end_date": "研究结束日",
        "train_start": "训练起始日",
        "train_end": "训练结束日",
        "valid_start": "验证起始日",
        "valid_end": "验证结束日",
        "test_start": "测试起始日",
        "test_end": "测试结束日",
        "factor_lag_days": "因子滞后",
        "label_horizon_days": "标签周期",
        "model_target_mode": "标签模式",
        "n_groups": "分组数",
        "backtest_mode": "回测模式",
        "rebalance_frequency": "调仓频率",
        "commission_bps": "佣金",
        "slippage_bps": "滑点",
        "stamp_duty_bps": "印花税",
        "max_position_weight": "单票权重上限",
        "limit_move_policy": "涨跌停策略",
        "suspended_policy": "停牌策略",
    }
    for key, label in comparable_keys.items():
        values = {
            json.dumps(record.manifest.get("parameters", {}).get(key), sort_keys=True, default=str)
            for record in records
        }
        if len(values) > 1:
            warnings.append(f"{label}不同，需先统一口径再比较表现。")
    return warnings


__all__ = [
    "RunRecord",
    "choose_default_run",
    "compare_run_compatibility",
    "discover_runs",
    "get_run",
    "list_run_figures",
    "read_run_json",
    "read_run_markdown",
    "read_run_table",
    "sanitize_public_metadata",
]
