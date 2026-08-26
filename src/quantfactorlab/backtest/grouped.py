"""Canonical grouped-backtest API backed by the frozen implementation."""

from quantfactorlab.backtest.grouping import (
    assign_factor_groups,
    calculate_backtest_metrics,
    get_backtest_group_assignments,
    run_group_backtest,
    run_single_factor_group_backtest,
)

__all__ = [
    "assign_factor_groups",
    "calculate_backtest_metrics",
    "get_backtest_group_assignments",
    "run_group_backtest",
    "run_single_factor_group_backtest",
]
