"""Tests for the read-only Streamlit artifact catalog."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from quantfactorlab.app.artifacts import (
    choose_default_run,
    compare_run_compatibility,
    discover_runs,
    read_run_table,
    sanitize_public_metadata,
)


def _write_manifest(root: Path, run_id: str, *, demo: bool, fingerprint: str) -> Path:
    run_dir = root / run_id
    run_dir.mkdir(parents=True)
    manifest = {
        "run_id": run_id,
        "status": "completed",
        "completed_at": "2026-08-26T12:00:00",
        "is_real_data": not demo,
        "demo_only": demo,
        "completed_full_run": True,
        "all_audit_checks_passed": False,
        "git": {"commit": "abc123"},
        "data_fingerprint": {"aggregate_sha256": fingerprint},
        "parameters": {"n_groups": 20, "factor_lag_days": 1},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return run_dir


def test_catalog_defaults_to_demo_and_excludes_child_manifests(tmp_path: Path) -> None:
    """The product opens a parent Demo run even when realistic children exist."""

    artifacts = tmp_path / "artifacts"
    demo = _write_manifest(artifacts, "demo-run", demo=True, fingerprint="demo-fp")
    _write_manifest(artifacts, "real-run", demo=False, fingerprint="real-fp")
    child = artifacts / "demo-run-linear-score"
    child.mkdir()
    (child / "manifest.json").write_text(json.dumps({"run_id": child.name}), encoding="utf-8")
    pd.DataFrame([{"factor": "mom_5"}]).to_csv(demo / "factor_definition.csv", index=False)

    records = discover_runs(artifacts, tmp_path)

    assert {record.run_id for record in records} == {"demo-run", "real-run"}
    default = choose_default_run(records)
    assert default is not None
    assert default.run_id == "demo-run"
    assert read_run_table(default, "factor_definition.csv").iloc[0, 0] == "mom_5"


def test_metadata_redaction_and_cross_mode_warning(tmp_path: Path) -> None:
    """Token values and local paths never reach the UI, and mixed modes are marked."""

    artifacts = tmp_path / "artifacts"
    _write_manifest(artifacts, "demo-run", demo=True, fingerprint="demo-fp")
    _write_manifest(artifacts, "real-run", demo=False, fingerprint="real-fp")
    records = discover_runs(artifacts, tmp_path)
    cleaned = sanitize_public_metadata(
        {"tushare_token": "secret", "data_root": "/Users/private/market/daily.csv"},
        tmp_path,
    )

    assert cleaned["tushare_token"] is None
    assert cleaned["data_root"] == "<PRIVATE_PATH>"
    warnings = compare_run_compatibility(records)
    assert any("Demo" in warning and "Real" in warning for warning in warnings)
    assert any("数据指纹" in warning for warning in warnings)
