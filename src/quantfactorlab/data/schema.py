"""Canonical market-data contract used by all data providers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from quantfactorlab.config import (
    FIELD_CANDIDATES,
    OPTIONAL_FIELDS,
    REQUIRED_FIELDS,
    STANDARD_RENAME_FIELDS,
    FieldMap,
    FileRole,
    Frequency,
)
from quantfactorlab.exceptions import DataSchemaError


@dataclass(frozen=True)
class FieldContract:
    """Definition of one canonical field and its admissible values."""

    name: str
    dtype: str
    unit: str
    required: bool
    nullable: bool
    description: str


FIELD_CONTRACTS: tuple[FieldContract, ...] = (
    FieldContract(
        "date", "datetime64[ns]", "Asia/Shanghai trading date", True, False, "Timezone-naive local trading date."
    ),
    FieldContract(
        "code",
        "string",
        "security identifier",
        True,
        False,
        "Trimmed uppercase code; purely numeric codes are left-padded to six digits.",
    ),
    FieldContract("open", "float64", "CNY/share", True, False, "Raw, unadjusted opening price."),
    FieldContract("high", "float64", "CNY/share", True, False, "Raw, unadjusted daily high."),
    FieldContract("low", "float64", "CNY/share", True, False, "Raw, unadjusted daily low."),
    FieldContract("close", "float64", "CNY/share", True, False, "Raw, unadjusted closing price."),
    FieldContract(
        "volume", "float64", "shares", True, False, "Daily traded shares; zero is allowed for suspended observations."
    ),
    FieldContract(
        "amount",
        "float64",
        "CNY",
        True,
        False,
        "Daily traded value in yuan; zero is allowed for suspended observations.",
    ),
    FieldContract(
        "adj_factor",
        "float64",
        "dimensionless",
        False,
        True,
        "Positive adjustment factor; adjusted price equals raw price times this factor.",
    ),
    FieldContract("market_cap", "float64", "CNY", False, True, "Point-in-time total or float market capitalization."),
    FieldContract("industry", "string", "classification", False, True, "Point-in-time industry classification."),
    FieldContract("is_st", "boolean", "flag", False, True, "ST status known on the trading date."),
    FieldContract("is_suspended", "boolean", "flag", False, True, "Suspension status on the trading date."),
    FieldContract(
        "list_date",
        "datetime64[ns]",
        "Asia/Shanghai date",
        False,
        True,
        "Public listing date known at the observation date.",
    ),
    FieldContract("limit_up", "float64", "CNY/share", False, True, "Daily upper price limit."),
    FieldContract("limit_down", "float64", "CNY/share", False, True, "Daily lower price limit."),
    FieldContract(
        "announcement_date",
        "datetime64[ns]",
        "Asia/Shanghai date",
        False,
        True,
        "Date on which supplemental information became public.",
    ),
    FieldContract(
        "effective_date",
        "datetime64[ns]",
        "Asia/Shanghai date",
        False,
        True,
        "Date on which a classification became effective.",
    ),
)

FIELD_CONTRACT_BY_NAME = {field.name: field for field in FIELD_CONTRACTS}


def standardize_security_code(series: pd.Series) -> pd.Series:
    """Normalize security codes without dropping exchange suffixes."""

    code = series.astype("string").str.strip().str.upper().str.replace(r"\.0$", "", regex=True)
    numeric = code.str.fullmatch(r"\d{1,6}", na=False)
    code.loc[numeric] = code.loc[numeric].str.zfill(6)
    return code


def validate_market_contract(df: pd.DataFrame, require_unique_keys: bool = True) -> None:
    """Validate required fields, key uniqueness, types, and daily OHLC logic."""

    missing = [field for field in REQUIRED_FIELDS if field not in df.columns]
    if missing:
        raise DataSchemaError(f"主行情缺少数据契约必需字段: {missing}")
    always_required = ("date", "code")
    null_keys = [field for field in always_required if df[field].isna().any()]
    if null_keys:
        raise DataSchemaError(f"主行情键字段包含缺失值: {null_keys}")
    suspended = (
        df["is_suspended"].fillna(False).astype(bool)
        if "is_suspended" in df.columns
        else pd.Series(False, index=df.index)
    )
    market_fields = [field for field in REQUIRED_FIELDS if field not in always_required]
    invalid_null = df[market_fields].isna().any(axis=1) & ~suspended
    if invalid_null.any():
        null_required = [field for field in market_fields if df.loc[invalid_null, field].isna().any()]
        raise DataSchemaError(f"非停牌主行情的必需字段包含缺失值: {null_required}; rows={int(invalid_null.sum())}")

    dates = pd.to_datetime(df["date"], errors="coerce")
    if dates.isna().any():
        raise DataSchemaError("date 字段包含无法解析的日期。")
    if dates.dt.tz is not None:
        raise DataSchemaError("date 必须为不带时区的 Asia/Shanghai 交易日期。")

    if require_unique_keys:
        keys = pd.DataFrame({"date": dates.dt.normalize(), "code": df["code"]})
        duplicate_count = int(keys.duplicated().sum())
        if duplicate_count:
            raise DataSchemaError(
                f"日频主行情存在 {duplicate_count} 条重复 date/code 记录；数据契约禁止静默保留任一重复行。"
            )

    prices = df[["open", "high", "low", "close"]].apply(pd.to_numeric, errors="coerce")
    invalid_numeric = prices.isna().any(axis=1) & ~suspended
    if invalid_numeric.any():
        raise DataSchemaError(f"非停牌 OHLC 字段包含非数值内容: rows={int(invalid_numeric.sum())}")


def field_contract_frame() -> pd.DataFrame:
    """Return the canonical contract as a documentation-friendly table."""

    return pd.DataFrame([asdict(field) for field in FIELD_CONTRACTS])


def optional_field_fallbacks() -> dict[str, str]:
    """Document deterministic degradation rules for missing optional fields."""

    return {
        "adj_factor": "Use raw prices as adjusted prices.",
        "market_cap": "Skip market-cap filtering and market-cap neutralization.",
        "industry": "Skip industry neutralization.",
        "is_st": "Do not exclude ST observations and emit a warning.",
        "is_suspended": "Do not exclude suspended observations and emit a warning.",
        "list_date": "Do not apply the new-stock filter and emit a warning.",
        "limit_up/limit_down": "Approximate price limits from daily returns and emit a warning.",
        "announcement_date/effective_date": "Static industry merge is allowed only with an explicit audit warning.",
    }


def contract_metadata() -> dict[str, Any]:
    """Return serializable contract metadata for manifests and reports."""

    return {
        "required_fields": list(REQUIRED_FIELDS),
        "optional_fields": list(OPTIONAL_FIELDS),
        "duplicate_policy": "error on duplicate daily date/code keys",
        "date_rule": "timezone-naive Asia/Shanghai trading date",
        "price_rule": "input OHLC is raw; adjusted OHLC is raw price times adj_factor",
        "volume_unit": "shares",
        "amount_unit": "CNY",
        "optional_fallbacks": optional_field_fallbacks(),
    }


__all__ = [
    "FIELD_CANDIDATES",
    "FIELD_CONTRACTS",
    "FIELD_CONTRACT_BY_NAME",
    "OPTIONAL_FIELDS",
    "REQUIRED_FIELDS",
    "STANDARD_RENAME_FIELDS",
    "FieldContract",
    "FieldMap",
    "FileRole",
    "Frequency",
    "contract_metadata",
    "field_contract_frame",
    "optional_field_fallbacks",
    "standardize_security_code",
    "validate_market_contract",
]
