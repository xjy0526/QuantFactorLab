"""Tests for privacy-safe experiment provenance and Demo isolation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from quantfactorlab.config import Config, make_config, parse_args
from quantfactorlab.data.fingerprint import build_data_fingerprint
from quantfactorlab.evaluation.experiment import (
    _git_state,
    build_return_adjustment_audit,
    data_mode_from_config,
    finalize_experiment_artifacts,
    initialize_experiment_artifacts,
)
from quantfactorlab.evaluation.research_reporting import generate_research_evidence, generate_research_report
from quantfactorlab.models.model_card import build_model_card


def _config(tmp_path: Path, *, demo: bool) -> Config:
    data_root = tmp_path / "data" / "demo" if demo else tmp_path / "private" / "market"
    output = tmp_path / "output"
    data_root.mkdir(parents=True)
    return Config(
        project_root=tmp_path,
        data_root=data_root,
        output_dir=output,
        cache_dir=output / "cache",
        figure_dir=output / "figures",
        tables_dir=output / "tables",
        csv_dir=output / "tables",
        log_dir=output / "logs",
        run_id="20260826T120000-demo-realistic-fixed" if demo else "20260826T120000-local-realistic-fixed",
        backtest_mode="realistic",
        tushare_token="must-not-leak",  # public-release-check: allow
    )


def test_data_fingerprint_is_stable_and_omits_private_directory(tmp_path: Path) -> None:
    """The fingerprint identifies content without serializing its source path."""

    private_dir = tmp_path / "very-private-folder"
    private_dir.mkdir()
    source = private_dir / "daily.csv"
    source.write_text("date,code,close\n2020-01-02,000001,10\n", encoding="utf-8")
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02"]),
            "code": ["000001"],
            "close": [10.0],
        }
    )
    files = pd.DataFrame(
        {
            "path": [source],
            "file_role": ["market_daily"],
            "excluded_reason": [""],
        }
    )
    first = build_data_fingerprint(panel, files, data_mode="real_local_data")
    second = build_data_fingerprint(panel, files, data_mode="real_local_data")
    serialized = json.dumps(first)
    assert first["aggregate_sha256"] == second["aggregate_sha256"]
    assert str(private_dir) not in serialized
    assert first["files"][0]["file_name"] == "daily.csv"

    source.write_text("date,code,close\n2020-01-02,000001,11\n", encoding="utf-8")
    changed = build_data_fingerprint(panel, files, data_mode="real_local_data")
    assert changed["aggregate_sha256"] != first["aggregate_sha256"]


def test_git_metadata_degrades_explicitly_when_git_is_unavailable(monkeypatch, tmp_path: Path) -> None:
    """A slim runtime without Git keeps running and records unavailable provenance."""

    def missing_git(*args, **kwargs):
        raise FileNotFoundError("git executable is absent")

    monkeypatch.setattr("quantfactorlab.evaluation.experiment.subprocess.run", missing_git)
    state = _git_state(tmp_path)
    assert state == {
        "commit": "unavailable",
        "branch": "unavailable",
        "dirty": None,
        "available": False,
    }


def test_resolved_config_redacts_paths_and_token(tmp_path: Path) -> None:
    """Run metadata keeps all parameters but redacts private path and token values."""

    config = _config(tmp_path, demo=False)
    run_dir = initialize_experiment_artifacts(config)
    text = (run_dir / "config_resolved.yaml").read_text(encoding="utf-8")
    assert "must-not-leak" not in text
    assert str(config.data_root) not in text
    assert "<LOCAL_DATA_ROOT>" in text


def test_demo_evidence_never_contains_simulated_performance(tmp_path: Path) -> None:
    """A Demo run emits placeholders even if simulated comparison files exist."""

    config = _config(tmp_path, demo=True)
    initialize_experiment_artifacts(config)
    config.tables_dir.mkdir(parents=True)
    config.figure_dir.mkdir(parents=True)
    config.log_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "model_name": "nonlinear",
                "RankIC_mean": 0.999,
                "top_bottom_net_ann_return": 9.999,
            }
        ]
    ).to_csv(config.tables_dir / "model_backtest_comparison_leakage_safe.csv", index=False)
    finalize_experiment_artifacts(
        config,
        data_fingerprint=None,
        source_description="Synthetic test data.",
        completed=False,
    )
    evidence = (tmp_path / "docs" / "RESEARCH_EVIDENCE.md").read_text(encoding="utf-8")
    manifest = json.loads((tmp_path / "artifacts" / str(config.run_id) / "manifest.json").read_text())
    assert "0.999" not in evidence
    assert "9.999" not in evidence
    assert "[待真实运行后填写]" in evidence
    assert manifest["demo_only"] is True
    assert manifest["completed_full_run"] is False


def test_synthetic_marker_preserves_demo_mode_outside_default_directory(tmp_path: Path) -> None:
    """A generated Demo remains Demo when CI writes it to a custom directory."""

    config = _config(tmp_path, demo=False)
    config.data_root.mkdir(parents=True, exist_ok=True)
    (config.data_root / "metadata.json").write_text(
        json.dumps({"data_mode": "synthetic_demo", "demo_only": True}),
        encoding="utf-8",
    )
    assert data_mode_from_config(config) == "synthetic_demo"


def test_run_documents_do_not_overwrite_curated_repository_material(tmp_path: Path) -> None:
    """A normal run keeps reviewed repository docs while writing run-local cards."""

    config = _config(tmp_path, demo=True)
    run_dir = initialize_experiment_artifacts(config)
    docs = tmp_path / "docs"
    reports = tmp_path / "reports"
    docs.mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)
    (docs / "RESEARCH_EVIDENCE.md").write_text("curated evidence\n", encoding="utf-8")
    (docs / "MODEL_CARD.md").write_text("curated model\n", encoding="utf-8")
    (reports / "quantfactorlab_research_report.md").write_text("curated report\n", encoding="utf-8")

    generate_research_report(
        config,
        run_dir,
        demo_only=True,
        source_description="Synthetic test data.",
        reproduction_command="python -m quantfactorlab --config configs/demo.yaml",
    )
    generate_research_evidence(
        config,
        run_dir,
        demo_only=True,
        reproduction_command="python -m quantfactorlab --config configs/demo.yaml",
    )
    build_model_card(config, [], {}, pd.DataFrame(), uses_real_data=False)

    assert (docs / "RESEARCH_EVIDENCE.md").read_text(encoding="utf-8") == "curated evidence\n"
    assert (docs / "MODEL_CARD.md").read_text(encoding="utf-8") == "curated model\n"
    assert (reports / "quantfactorlab_research_report.md").read_text(encoding="utf-8") == "curated report\n"
    assert (run_dir / "research_evidence.md").exists()
    assert (run_dir / "model_card.md").exists()
    assert (run_dir / "report.md").exists()


def test_automatic_run_id_contains_time_and_configuration_tags() -> None:
    """CLI-generated run IDs carry timestamp, data mode, backtest, and split tags."""

    config = make_config(parse_args(["--backtest-mode", "realistic"]))
    assert config.run_id is not None
    assert config.run_id.endswith("-local-realistic-fixed")


def test_return_adjustment_audit_flags_raw_price_label_mismatch(tmp_path: Path) -> None:
    """Material disagreement with the source daily return blocks performance promotion."""

    config = _config(tmp_path, demo=False)
    config.tables_dir.mkdir(parents=True)
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(["2017-01-03", "2017-01-04", "2017-01-05"]),
            "code": ["000001", "000001", "000001"],
            "ret": [0.00, 0.01, -0.01],
            "ret_1d": [0.00, 1.00, -0.01],
            "label_ret_fwd1": [1.00, -0.01, float("nan")],
        }
    )
    panel.to_parquet(config.tables_dir / "preprocessed_sample.parquet", index=False)
    run_dir = initialize_experiment_artifacts(config)

    audit = build_return_adjustment_audit(config, run_dir)

    assert audit.loc[0, "status"] == "fail"
    assert audit.loc[0, "forward_label_diff_gt_5pct_count"] == 1
    assert (run_dir / "return_adjustment_audit.json").exists()
