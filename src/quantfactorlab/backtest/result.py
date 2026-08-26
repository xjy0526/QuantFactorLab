"""Serializable result contract for auditable realistic backtests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class BacktestResult:
    """Standard result produced by the realistic portfolio simulator."""

    run_id: str
    factor_or_model: str
    universe: str
    signal_alignment: dict[str, Any]
    cost_config: dict[str, Any]
    group_returns: pd.DataFrame
    ic_series: pd.Series
    turnover_series: pd.DataFrame
    summary_metrics: dict[str, Any]
    audit_flags: pd.DataFrame
    data_fingerprint: str
    config_hash: str
    git_commit: str
    benchmark_returns: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    group_net_returns: pd.DataFrame = field(default_factory=pd.DataFrame)
    group_excess_returns: pd.DataFrame = field(default_factory=pd.DataFrame)
    cumulative_group_excess: pd.DataFrame = field(default_factory=pd.DataFrame)
    top_bottom_returns: pd.DataFrame = field(default_factory=pd.DataFrame)
    daily_valid_counts: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    positions: pd.DataFrame = field(default_factory=pd.DataFrame)
