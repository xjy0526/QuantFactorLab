"""Common-universe model comparison integration test."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from quantfactorlab.config import Config
from quantfactorlab.models.evaluation import evaluate_models_on_common_universe
from tests.fixtures.synthetic_data import make_group_panel


def test_models_use_identical_realistic_test_universe_and_costs(tmp_path: Path) -> None:
    """Best factor and all model scores share one test universe and cost configuration."""

    scores, returns, tradable = make_group_panel(n_dates=6, n_codes=100)
    panel = (
        pd.concat([scores, returns, tradable], axis=1)
        .reset_index()
        .rename(columns={"factor": "oriented_best", "ret": "label_ret_fwd1"})
    )
    panel["is_suspended"] = False
    panel["is_limit_up"] = False
    panel["is_limit_down"] = False
    model_scores = panel[["date", "code"]].copy()
    model_scores["equal_weight_score"] = panel["oriented_best"] * 0.8
    model_scores["linear_score"] = panel["oriented_best"] * 1.1 + panel["code"].astype(int) * 1e-9
    model_scores["nonlinear_score"] = panel["oriented_best"] ** 3
    start = panel["date"].min().date().isoformat()
    end = panel["date"].max().date().isoformat()
    config = Config(
        project_root=tmp_path,
        output_dir=tmp_path / "output",
        cache_dir=tmp_path / "output" / "cache",
        figure_dir=tmp_path / "output" / "figures",
        tables_dir=tmp_path / "output" / "tables",
        csv_dir=tmp_path / "output" / "tables",
        log_dir=tmp_path / "output" / "logs",
        test_start=start,
        test_end=end,
        run_id="common-model-test",
        commission_bps=5.0,
        slippage_bps=5.0,
        stamp_duty_bps=10.0,
    )
    config.tables_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {"model_name": "equal_weight", "fit_seconds": 0.0},
            {"model_name": "ridge", "fit_seconds": 0.1},
            {"model_name": "nonlinear", "fit_seconds": 0.2},
        ]
    ).to_csv(config.tables_dir / "model_runtime.csv", index=False)

    comparison = evaluate_models_on_common_universe(model_scores, panel, "oriented_best", config)
    assert set(comparison["model_name"]) == {"best_single_factor", "equal_weight", "ridge", "nonlinear"}
    assert comparison["common_universe_samples"].nunique() == 1
    assert comparison["cost_config"].nunique() == 1
    assert comparison["prediction_coverage"].eq(1.0).all()
    assert {
        "RankIC_mean",
        "RankIC_IR",
        "top_group_ann_excess",
        "top_bottom_net_ann_return",
        "top_bottom_net_ir",
        "top_bottom_net_max_drawdown",
        "average_two_way_turnover",
        "yearly_ann_return_std",
        "fit_seconds",
        "backtest_seconds",
    }.issubset(comparison.columns)
    assert (config.tables_dir / "model_backtest_comparison_leakage_safe.csv").exists()
    assert (tmp_path / "artifacts" / "common-model-test" / "tables" / "model_comparison.csv").exists()
