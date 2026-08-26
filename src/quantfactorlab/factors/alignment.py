"""Explicit signal-date policy and one-time factor lag enforcement."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd

from quantfactorlab.config import Config
from quantfactorlab.exceptions import SignalAlignmentError


ALIGNMENT_ATTR = "quantfactorlab_signal_alignment"


@dataclass(frozen=True)
class SignalAlignmentPolicy:
    """Define the supported relation between raw factors, signals, and labels."""

    mode: Literal["legacy"] = "legacy"
    raw_market_date: str = "T-1 close"
    raw_factor_calculation_date: str = "T-1 after close"
    information_available_date: str = "T-1 after close"
    signal_date: str = "T"
    order_date: str = "T"
    return_label_interval: str = "T close to T+1 close"
    factor_lag_days: int = 1
    label_horizon_days: int = 1

    @classmethod
    def from_config(cls, config: Config) -> "SignalAlignmentPolicy":
        """Build the legacy-compatible policy from runtime configuration."""

        return cls(
            factor_lag_days=config.factor_lag_days,
            label_horizon_days=config.label_horizon_days,
        )


def apply_factor_lag_once(
    factors: pd.DataFrame,
    factor_cols: Sequence[str],
    policy: SignalAlignmentPolicy,
) -> pd.DataFrame:
    """Lag factors once within each stock and reject repeated application."""

    if policy.factor_lag_days < 1:
        raise SignalAlignmentError("factor_lag_days 必须 >= 1；请至少滞后 1 个交易日。")
    already = factors.attrs.get(ALIGNMENT_ATTR)
    if already:
        raise SignalAlignmentError(
            f"检测到重复因子滞后；当前数据已应用对齐策略: {already}。"
            "请传入 raw factor，不要对 processed factor 再次 shift。"
        )

    output = factors.copy()
    if isinstance(output.index, pd.MultiIndex) and {"date", "code"}.issubset(output.index.names):
        output[list(factor_cols)] = output.groupby(level="code", sort=False)[list(factor_cols)].shift(
            policy.factor_lag_days
        )
    elif {"date", "code"}.issubset(output.columns):
        output[list(factor_cols)] = output.groupby("code", sort=False)[list(factor_cols)].shift(policy.factor_lag_days)
    else:
        raise SignalAlignmentError("因子滞后需要 date/code 列或同名 MultiIndex；请先标准化主键。")
    output.attrs[ALIGNMENT_ATTR] = asdict(policy)
    return output


def build_alignment_audit(
    raw_factors: pd.DataFrame,
    effective_factors: pd.DataFrame,
    factor_cols: Sequence[str],
    policy: SignalAlignmentPolicy,
    sample_codes: int = 3,
    rows_per_code: int = 5,
) -> pd.DataFrame:
    """Build a compact human-checkable sample of raw, signal, and label dates."""

    if not factor_cols:
        return pd.DataFrame()
    factor = factor_cols[0]
    raw = raw_factors[["date", "code", factor]].copy().sort_values(["code", "date"])
    effective = effective_factors[["date", "code", factor]].copy().sort_values(["code", "date"])
    raw["raw_factor_date"] = raw.groupby("code", sort=False)["date"].shift(policy.factor_lag_days)
    raw["raw_factor_value"] = raw.groupby("code", sort=False)[factor].shift(policy.factor_lag_days)
    raw["label_end_date"] = raw.groupby("code", sort=False)["date"].shift(-policy.label_horizon_days)
    audit = raw[["date", "code", "raw_factor_date", "raw_factor_value", "label_end_date"]].merge(
        effective[["date", "code", factor]].rename(columns={factor: "effective_factor_value"}),
        on=["date", "code"],
        how="left",
    )
    audit = audit.rename(columns={"date": "signal_date"})
    audit["information_available_date"] = audit["raw_factor_date"]
    audit["order_date"] = audit["signal_date"]
    audit["label_start_date"] = audit["signal_date"]
    audit["sample_factor"] = factor
    audit["value_match"] = np.isclose(audit["raw_factor_value"], audit["effective_factor_value"], equal_nan=True)
    selected_codes = audit["code"].drop_duplicates().head(sample_codes)
    audit = audit.loc[
        audit["code"].isin(selected_codes)
        & audit["raw_factor_date"].notna()
        & audit["label_end_date"].notna()
        & audit["raw_factor_value"].notna()
        & audit["effective_factor_value"].notna()
    ]
    audit = audit.groupby("code", sort=False).head(rows_per_code).reset_index(drop=True)
    columns = [
        "code",
        "raw_factor_date",
        "information_available_date",
        "signal_date",
        "order_date",
        "label_start_date",
        "label_end_date",
        "sample_factor",
        "raw_factor_value",
        "effective_factor_value",
        "value_match",
    ]
    return audit.loc[:, columns]


def write_alignment_audit(
    audit: pd.DataFrame,
    config: Config,
) -> Path:
    """Write the alignment sample to the normal table output location."""

    path = config.tables_dir / "alignment_audit.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(path, index=False, encoding="utf-8-sig")
    return path


__all__ = [
    "ALIGNMENT_ATTR",
    "SignalAlignmentPolicy",
    "apply_factor_lag_once",
    "build_alignment_audit",
    "write_alignment_audit",
]
