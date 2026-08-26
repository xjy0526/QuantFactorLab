"""Cross-sectional grouping backtests, metrics, and plots."""

from quantfactorlab.backtest.grouped import (
    assign_factor_groups,
    calculate_backtest_metrics,
    run_group_backtest,
    run_single_factor_group_backtest,
)
from quantfactorlab.backtest.metrics import calculate_max_drawdown
from quantfactorlab.backtest.artifacts import write_backtest_artifacts
from quantfactorlab.backtest.audit import BacktestAuditReport, build_backtest_audit_report
from quantfactorlab.backtest.realistic import run_realistic_group_backtest
from quantfactorlab.backtest.result import BacktestResult as RealisticBacktestResult

__all__ = [
    "assign_factor_groups",
    "calculate_backtest_metrics",
    "calculate_max_drawdown",
    "BacktestAuditReport",
    "RealisticBacktestResult",
    "build_backtest_audit_report",
    "run_group_backtest",
    "run_realistic_group_backtest",
    "run_single_factor_group_backtest",
    "write_backtest_artifacts",
]
