"""Evidence-based checks for common backtest biases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from quantfactorlab.config import Config


@dataclass(frozen=True)
class BacktestAuditReport:
    """Tabular pass/warning/fail report for one backtest run."""

    checks: pd.DataFrame

    @property
    def passed(self) -> bool:
        """Return True when no check is marked as failed."""

        return not self.checks.get("status", pd.Series(dtype=str)).eq("fail").any()


def build_backtest_audit_report(
    panel: pd.DataFrame,
    config: Config,
    *,
    signal_is_effective: bool = True,
    selection_uses_test: bool = False,
) -> BacktestAuditReport:
    """Check supported data and configuration evidence for common biases."""

    rows: list[dict[str, Any]] = []

    def add(check: str, status: str, evidence: str) -> None:
        rows.append({"check": check, "status": status, "evidence": evidence})

    add(
        "future_function",
        "pass" if signal_is_effective and config.factor_lag_days >= 1 else "fail",
        f"effective score asserted={signal_is_effective}; factor_lag_days={config.factor_lag_days}",
    )
    add(
        "survivorship_bias",
        "warning",
        "The engine does not require survival at sample end, but source coverage of delisted stocks must be verified externally.",
    )
    add(
        "post_hoc_universe_selection",
        "pass",
        "Eligibility is evaluated by date; no end-of-sample survival filter is applied by this engine.",
    )
    supplemental_fields = {"industry", "market_cap", "log_market_cap"}.intersection(panel.columns)
    add(
        "point_in_time_supplemental_data",
        "warning" if supplemental_fields else "pass",
        (
            f"Fields {sorted(supplemental_fields)} require evidence from supplemental_merge_audit.csv; "
            "the backtest engine does not re-merge them."
            if supplemental_fields
            else "No industry or market-cap field is consumed by this backtest panel."
        ),
    )
    adjusted = "adj_close" in panel.columns
    add(
        "adjustment_consistency",
        "pass" if adjusted else "warning",
        "adj_close is available."
        if adjusted
        else "Return labels are supplied, but adjusted-price consistency cannot be verified here.",
    )
    add(
        "execution_price_assumption",
        "warning",
        "Orders are assumed at signal-date close and returns use close-to-next-close labels; closing-auction impact is not modeled.",
    )
    add(
        "limit_move_tradability",
        "pass" if {"is_limit_up", "is_limit_down"}.issubset(panel.columns) else "warning",
        f"limit_move_policy={config.limit_move_policy}; limit flags present={ {'is_limit_up', 'is_limit_down'}.issubset(panel.columns) }",
    )
    add(
        "suspension_handling",
        "pass" if "is_suspended" in panel.columns else "warning",
        f"suspended_policy={config.suspended_policy}; is_suspended present={'is_suspended' in panel.columns}",
    )
    add(
        "new_stock_filter",
        "pass" if "is_new_stock" in panel.columns else "warning",
        "is_new_stock is evaluated by date."
        if "is_new_stock" in panel.columns
        else "No is_new_stock evidence in backtest panel.",
    )
    add(
        "label_alignment",
        "pass" if config.label_horizon_days == 1 else "warning",
        f"label_horizon_days={config.label_horizon_days}; expected interval is T close to T+1 close.",
    )
    add(
        "factor_selection_test_leakage",
        "fail" if selection_uses_test else "pass",
        "Caller declares factor/model selection did not use the test set."
        if not selection_uses_test
        else "Caller marked test-set use during selection.",
    )
    cost_enabled = any(value > 0 for value in (config.commission_bps, config.slippage_bps, config.stamp_duty_bps))
    add(
        "transaction_costs",
        "pass" if cost_enabled else "warning",
        (
            f"commission={config.commission_bps}bps, slippage={config.slippage_bps}bps, "
            f"stamp_duty={config.stamp_duty_bps}bps"
        ),
    )
    return BacktestAuditReport(pd.DataFrame(rows))
