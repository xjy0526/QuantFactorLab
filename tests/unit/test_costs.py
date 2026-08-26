"""Tests for realistic portfolio accounting and trade constraints."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from quantfactorlab.backtest.artifacts import write_backtest_artifacts
from quantfactorlab.backtest.realistic import run_realistic_group_backtest
from quantfactorlab.backtest.robustness import classify_market_regime, run_cost_scenarios
from quantfactorlab.config import Config


def _panel(n_dates: int = 8, n_codes: int = 100) -> pd.DataFrame:
    dates = pd.bdate_range("2018-01-02", periods=n_dates)
    rows = []
    for day, date in enumerate(dates):
        for number in range(n_codes):
            rows.append(
                {
                    "date": date,
                    "code": f"{number:06d}",
                    "score": float(number),
                    "label_ret_fwd1": -0.01 + number * 0.0002 + day * 0.00001,
                    "is_tradable": True,
                    "is_suspended": day == 1 and number == 99,
                    "is_limit_up": day == 2 and number == 98,
                    "is_limit_down": day == 3 and number == 0,
                    "is_new_stock": False,
                    "adj_close": 10.0 + number / 10,
                }
            )
    return pd.DataFrame(rows)


def _config(tmp_path: Path, **overrides: object) -> Config:
    base = Config(
        output_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        figure_dir=tmp_path / "figures",
        tables_dir=tmp_path / "tables",
        csv_dir=tmp_path / "tables",
        log_dir=tmp_path / "logs",
        run_id="realistic-test",
        min_cross_section_count=20,
        commission_bps=10.0,
        slippage_bps=0.0,
        stamp_duty_bps=10.0,
        max_position_weight=0.5,
    )
    return replace(base, **overrides)


def test_cost_turnover_and_constraints_are_accounted(tmp_path: Path) -> None:
    """Initial trades incur cost and blocked orders retain prior holdings."""

    result = run_realistic_group_backtest(_panel(), "score", _config(tmp_path))
    first = result.top_bottom_returns.iloc[0]
    assert np.isclose(first["net_return"], first["gross_return"] - 0.003)
    assert result.turnover_series.iloc[0]["group_1_two_way_turnover"] == 1.0
    assert result.turnover_series.iloc[0]["group_20_two_way_turnover"] == 1.0
    assert result.turnover_series.filter(like="blocked_trades").to_numpy().sum() > 0
    limit_down_date = pd.Timestamp("2018-01-05")
    assert result.turnover_series.loc[limit_down_date, "top_bottom_short_blocked_trades"] > 0
    assert result.summary_metrics["average_two_way_turnover"] > 0
    assert not result.audit_flags["status"].eq("fail").any()


def test_rebalance_frequency_and_cost_scenarios(tmp_path: Path) -> None:
    """Weekly mode trades less often and exposes fixed cost scenarios."""

    panel = _panel(n_dates=15)
    daily = run_realistic_group_backtest(panel, "score", _config(tmp_path, rebalance_frequency="daily"))
    weekly = run_realistic_group_backtest(panel, "score", _config(tmp_path, rebalance_frequency="weekly"))
    assert weekly.turnover_series["is_rebalance"].sum() < daily.turnover_series["is_rebalance"].sum()
    scenarios = run_cost_scenarios(weekly)
    assert scenarios["cost_bps"].tolist() == [0, 5, 10, 20]
    assert (
        scenarios.loc[scenarios["cost_bps"].eq(20), "ann_return"].iloc[0]
        <= scenarios.loc[scenarios["cost_bps"].eq(0), "ann_return"].iloc[0]
    )


def test_artifact_contract_and_market_regime(tmp_path: Path) -> None:
    """Standard artifacts are complete and regime classification is trailing-only."""

    result = run_realistic_group_backtest(_panel(), "score", _config(tmp_path))
    paths = write_backtest_artifacts(result, tmp_path / "artifacts")
    assert paths["manifest"].exists()
    assert (tmp_path / "artifacts" / "realistic-test" / "figures" / "drawdown_curve.png").exists()
    benchmark = pd.Series(0.003, index=pd.bdate_range("2018-01-01", periods=70))
    regime = classify_market_regime(benchmark)
    assert regime.iloc[:59].isna().all()
    assert regime.iloc[-1] == "bull"
