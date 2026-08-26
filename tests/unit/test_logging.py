"""Structured logging, redaction, and profiling tests."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pytest

from quantfactorlab.config import Config
from quantfactorlab.utils.logging import setup_logging
from quantfactorlab.utils.profiling import PipelineProfiler


def _config(tmp_path: Path, token: str | None = None) -> Config:
    output = tmp_path / "output"
    return Config(
        project_root=tmp_path,
        output_dir=output,
        cache_dir=output / "cache",
        figure_dir=output / "figures",
        tables_dir=output / "tables",
        csv_dir=output / "tables",
        log_dir=output / "logs",
        tushare_token=token,
        run_id="logging-test",
    )


def test_logging_redacts_configured_and_assignment_secrets(tmp_path: Path) -> None:
    """Configured credentials and common token assignments never reach the log file."""

    secret = "private-token-value"  # public-release-check: allow
    logger = setup_logging(_config(tmp_path, token=secret))
    logger.info("provider token=%s explicit=%s", secret, secret)
    for handler in logger.handlers:
        handler.flush()

    log_text = (tmp_path / "output" / "logs" / "data_io.log").read_text(encoding="utf-8")
    assert secret not in log_text
    assert "<REDACTED>" in log_text


def test_pipeline_profiler_records_scale_fallback_and_failure(tmp_path: Path) -> None:
    """Every measured stage records scale and leaves a failure row before re-raising."""

    logger = logging.getLogger("pipeline-profiler-test")
    logger.handlers = [logging.NullHandler()]
    logger.propagate = False
    path = tmp_path / "performance_profile.csv"
    profiler = PipelineProfiler(logger, "run-1", path)

    with profiler.stage("factor_calculation") as observation:
        observation.rows = 240
        observation.columns = 32
        observation.fallback_status = "hist_gradient_boosting"

    with pytest.raises(ValueError, match="bad configuration"):
        with profiler.stage("model_training"):
            raise ValueError("bad configuration")

    result = pd.read_csv(path)
    assert result["pipeline_stage"].tolist() == ["factor_calculation", "model_training"]
    assert result["status"].tolist() == ["completed", "failed"]
    assert result.loc[0, "rows"] == 240
    assert result.loc[0, "columns"] == 32
    assert result.loc[0, "fallback_status"] == "hist_gradient_boosting"
    assert result.loc[1, "error_type"] == "ValueError"
    assert result["elapsed_seconds"].ge(0).all()
