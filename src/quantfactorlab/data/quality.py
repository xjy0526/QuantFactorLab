"""Data-quality diagnostics for canonical daily market panels."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class DataQualityReport:
    """Serializable data-quality summary for one pipeline run."""

    run_id: str
    source: str
    file_count: int
    record_count: int
    stock_count: int
    actual_min_date: str | None
    actual_max_date: str | None
    duplicate_key_count: int
    missing_rate: dict[str, float]
    invalid_price_count: int
    ohlc_logic_error_count: int
    invalid_volume_count: int
    invalid_amount_count: int
    invalid_adj_factor_count: int
    industry_coverage: float
    market_cap_coverage: float
    st_count: int
    suspended_count: int
    new_stock_count: int
    limit_up_count: int
    limit_down_count: int
    filter_steps: list[dict[str, Any]] = field(default_factory=list)


def _bool_count(df: pd.DataFrame, column: str) -> int:
    """Count truthy observations when a flag exists."""

    if column not in df.columns:
        return 0
    return int(df[column].fillna(False).astype(bool).sum())


def _filter_step_counts(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Describe cumulative sample attrition in the production filter order."""

    mask: pd.Series = pd.Series(True, index=df.index, dtype=bool)
    steps: list[dict[str, Any]] = []
    rules = (
        ("valid_price", "is_valid_price", True),
        ("valid_volume", "is_valid_volume", True),
        ("valid_amount", "is_valid_amount", True),
        ("exclude_suspended", "is_suspended", False),
        ("exclude_st", "is_st", False),
        ("exclude_new_stock", "is_new_stock", False),
    )
    for name, column, keep_value in rules:
        if column not in df.columns:
            continue
        before = int(mask.sum())
        values: pd.Series = df[column].fillna(False).astype(bool)
        mask = mask & (values if keep_value else ~values)
        after = int(mask.sum())
        steps.append({"step": name, "before": before, "after": after, "removed": before - after})
    return steps


def build_data_quality_report(
    df: pd.DataFrame,
    file_count: int,
    source: str,
    run_id: str | None = None,
) -> DataQualityReport:
    """Compute requested quality statistics without altering observations."""

    actual_run_id = run_id or datetime.now().strftime("%Y%m%dT%H%M%S")
    dates = pd.to_datetime(df.get("date", pd.Series(dtype="datetime64[ns]")), errors="coerce")
    prices = [column for column in ("open", "high", "low", "close") if column in df.columns]
    numeric_prices = df[prices].apply(pd.to_numeric, errors="coerce") if prices else pd.DataFrame(index=df.index)
    invalid_price = numeric_prices.le(0).any(axis=1) if prices else pd.Series(False, index=df.index)
    ohlc_error: pd.Series
    if set(("open", "high", "low", "close")).issubset(df.columns):
        ohlc_error = (
            (df["high"] < df[["open", "close"]].max(axis=1))
            | (df["low"] > df[["open", "close"]].min(axis=1))
            | (df["high"] < df["low"])
        )
    else:
        ohlc_error = pd.Series(False, index=df.index)

    duplicate_count = 0
    if {"date", "code"}.issubset(df.columns):
        duplicate_count = int(pd.DataFrame({"date": dates.dt.normalize(), "code": df["code"]}).duplicated().sum())

    return DataQualityReport(
        run_id=actual_run_id,
        source=source,
        file_count=int(file_count),
        record_count=int(len(df)),
        stock_count=int(df["code"].nunique()) if "code" in df.columns else 0,
        actual_min_date=dates.min().date().isoformat() if dates.notna().any() else None,
        actual_max_date=dates.max().date().isoformat() if dates.notna().any() else None,
        duplicate_key_count=duplicate_count,
        missing_rate={str(column): float(value) for column, value in df.isna().mean().round(8).items()},
        invalid_price_count=int(invalid_price.sum()),
        ohlc_logic_error_count=int(ohlc_error.fillna(False).sum()),
        invalid_volume_count=int(pd.to_numeric(df["volume"], errors="coerce").le(0).sum())
        if "volume" in df.columns
        else 0,
        invalid_amount_count=int(pd.to_numeric(df["amount"], errors="coerce").le(0).sum())
        if "amount" in df.columns
        else 0,
        invalid_adj_factor_count=int(pd.to_numeric(df["adj_factor"], errors="coerce").le(0).sum())
        if "adj_factor" in df.columns
        else 0,
        industry_coverage=float(df["industry"].notna().mean()) if "industry" in df.columns and len(df) else 0.0,
        market_cap_coverage=float(df["market_cap"].notna().mean()) if "market_cap" in df.columns and len(df) else 0.0,
        st_count=_bool_count(df, "is_st"),
        suspended_count=_bool_count(df, "is_suspended"),
        new_stock_count=_bool_count(df, "is_new_stock"),
        limit_up_count=_bool_count(df, "is_limit_up"),
        limit_down_count=_bool_count(df, "is_limit_down"),
        filter_steps=_filter_step_counts(df),
    )


def write_data_quality_report(report: DataQualityReport, artifact_root: Path) -> dict[str, Path]:
    """Write JSON, metric CSV, and readable Markdown quality reports."""

    output_dir = Path(artifact_root) / report.run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = asdict(report)
    json_path = output_dir / "data_quality.json"
    csv_path = output_dir / "data_quality.csv"
    md_path = output_dir / "data_quality.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    scalar_rows: list[dict[str, Any]] = []
    for key, value in payload.items():
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        scalar_rows.append({"metric": key, "value": value})
    pd.DataFrame(scalar_rows).to_csv(csv_path, index=False, encoding="utf-8-sig")

    lines = [
        "# Data Quality Report",
        "",
        f"- Run ID: `{report.run_id}`",
        f"- Source: `{report.source}`",
        f"- Files: {report.file_count}",
        f"- Records: {report.record_count:,}",
        f"- Stocks: {report.stock_count:,}",
        f"- Date range: {report.actual_min_date} to {report.actual_max_date}",
        f"- Duplicate date/code keys: {report.duplicate_key_count}",
        f"- Invalid prices: {report.invalid_price_count}",
        f"- OHLC logic errors: {report.ohlc_logic_error_count}",
        f"- Invalid volume / amount: {report.invalid_volume_count} / {report.invalid_amount_count}",
        f"- Industry / market-cap coverage: {report.industry_coverage:.2%} / {report.market_cap_coverage:.2%}",
        "",
        "## Filter Attrition",
        "",
        "| Step | Before | After | Removed |",
        "|---|---:|---:|---:|",
    ]
    lines.extend(
        f"| {row['step']} | {row['before']} | {row['after']} | {row['removed']} |" for row in report.filter_steps
    )
    lines.extend(["", "Missing rates are available in the JSON and CSV outputs."])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": json_path, "csv": csv_path, "markdown": md_path}


__all__ = ["DataQualityReport", "build_data_quality_report", "write_data_quality_report"]
