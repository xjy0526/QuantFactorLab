"""Tests for strict mapping, schema validation, and quality outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from quantfactorlab.data.mapping import infer_column_mapping, validate_field_map
from quantfactorlab.data.quality import build_data_quality_report, write_data_quality_report
from quantfactorlab.data.schema import validate_market_contract
from quantfactorlab.exceptions import AmbiguousFieldError, DataSchemaError


def test_ambiguous_alias_requires_explicit_override() -> None:
    """Two date aliases cannot be resolved by column order."""

    frame = pd.DataFrame(columns=["date", "trade_date", "code"])
    with pytest.raises(AmbiguousFieldError, match="candidates"):
        infer_column_mapping(frame)
    mapping = infer_column_mapping(frame, overrides={"date": "trade_date"})
    assert mapping["date"] == "trade_date"


def test_amount_is_a_mandatory_contract_field() -> None:
    """The daily contract terminates when amount is absent."""

    columns = ["date", "code", "open", "high", "low", "close", "volume"]
    mapping = infer_column_mapping(pd.DataFrame(columns=columns))
    from quantfactorlab.config import _field_map_from_mapping

    with pytest.raises(DataSchemaError, match="amount"):
        validate_field_map(_field_map_from_mapping(mapping))


def test_ptflag_maps_to_suspension_not_st() -> None:
    """The local daily-data dictionary defines PTFlag as a suspension flag."""

    mapping = infer_column_mapping(pd.DataFrame(columns=["date", "code", "PTFlag"]))
    assert mapping["is_suspended"] == "PTFlag"
    assert "is_st" not in mapping


def test_contract_rejects_duplicate_daily_keys() -> None:
    """Duplicate date/code observations are never silently retained."""

    frame = pd.DataFrame(
        {
            "date": ["2020-01-02", "2020-01-02"],
            "code": ["000001", "000001"],
            "open": [10.0, 10.0],
            "high": [11.0, 11.0],
            "low": [9.0, 9.0],
            "close": [10.5, 10.5],
            "volume": [100.0, 100.0],
            "amount": [1000.0, 1000.0],
        }
    )
    with pytest.raises(DataSchemaError, match="重复"):
        validate_market_contract(frame)


def test_contract_allows_missing_quotes_only_for_suspended_rows() -> None:
    """Suspended observations may carry empty OHLCV until preprocessing removes them."""

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
            "code": ["000001", "000001"],
            "open": [10.0, 0.0],
            "high": [11.0, 0.0],
            "low": [9.0, 0.0],
            "close": [10.5, float("nan")],
            "volume": [100.0, 0.0],
            "amount": [1000.0, 0.0],
            "is_suspended": [False, True],
        }
    )
    validate_market_contract(frame)
    frame.loc[1, "is_suspended"] = False
    with pytest.raises(DataSchemaError, match="非停牌"):
        validate_market_contract(frame)


def test_quality_report_writes_all_formats(tmp_path: Path) -> None:
    """One quality calculation produces JSON, CSV, and Markdown artifacts."""

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
            "code": ["000001", "000001"],
            "open": [10.0, 10.0],
            "high": [11.0, 11.0],
            "low": [9.0, 9.0],
            "close": [10.5, 10.5],
            "volume": [100.0, 0.0],
            "amount": [1000.0, 0.0],
            "industry": ["A", "A"],
            "market_cap": [1e9, 1e9],
            "is_valid_price": [True, True],
            "is_valid_volume": [True, False],
            "is_valid_amount": [True, False],
            "is_suspended": [False, True],
            "is_st": [False, False],
            "is_new_stock": [False, False],
        }
    )
    report = build_data_quality_report(frame, file_count=1, source="unit", run_id="quality-test")
    paths = write_data_quality_report(report, tmp_path)
    assert report.invalid_volume_count == 1
    assert report.filter_steps[1]["after"] == 1
    assert all(path.exists() for path in paths.values())
