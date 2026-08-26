"""Regression tests for memory-bounded robustness inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from quantfactorlab.config import Config
from quantfactorlab.evaluation import model_comparison


def _config(tmp_path: Path) -> Config:
    return Config(
        output_dir=tmp_path,
        figure_dir=tmp_path / "figures",
        tables_dir=tmp_path / "tables",
        csv_dir=tmp_path / "tables",
        log_dir=tmp_path / "logs",
        test_start="2017-01-01",
        test_end="2018-12-31",
    )


def test_best_factor_robustness_uses_only_required_columns(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """The best-factor branch must not copy the complete wide factor panel."""

    dates = pd.to_datetime(["2017-01-03", "2017-01-04"])
    model_scores = pd.DataFrame(
        {
            "date": dates,
            "code": ["000001", "000001"],
            "is_tradable": [True, True],
            "label_ret_fwd1": [0.01, -0.01],
            "equal_weight_score": [0.1, 0.2],
            "linear_score": [0.2, 0.1],
            "nonlinear_score": [0.3, 0.4],
            "split": ["test", "test"],
        }
    )
    factors = pd.DataFrame(
        {
            "date": dates,
            "code": ["000001", "000001"],
            "is_tradable": [True, True],
            "label_ret_fwd1": [0.01, -0.01],
            "oriented_factor": [1.0, -1.0],
            "market_cap": [10.0, 11.0],
            "unrelated_wide_factor": [99.0, 99.0],
        }
    )
    seen_columns: dict[str, list[str]] = {}

    def fake_run(**kwargs: Any) -> tuple[dict[str, Any], pd.DataFrame]:
        seen_columns[str(kwargs["model_name"])] = list(kwargs["base_df"].columns)
        return {"model_name": kwargs["model_name"], "error": ""}, pd.DataFrame()

    monkeypatch.setattr(model_comparison, "_run_one_robust_backtest", fake_run)
    monkeypatch.setattr(model_comparison, "plot_cost_adjusted_top_bottom_comparison", lambda *args, **kwargs: None)
    monkeypatch.setattr(model_comparison, "plot_robustness_metric_comparison", lambda *args, **kwargs: None)

    model_comparison.run_model_robustness_tests(
        model_scores=model_scores,
        score_cols=["equal_weight_score", "linear_score", "nonlinear_score"],
        config=_config(tmp_path),
        factors_processed=factors,
        best_factor_col="oriented_factor",
        ideal_comparison=None,
    )

    best_columns = seen_columns["best_single_oriented_factor"]
    assert "oriented_factor" in best_columns
    assert "market_cap" in best_columns
    assert "unrelated_wide_factor" not in best_columns
