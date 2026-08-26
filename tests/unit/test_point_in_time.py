"""Hand-built proofs that supplemental and factor data never look forward."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from quantfactorlab.config import Config
from quantfactorlab.data.loader import merge_supplemental_data
from quantfactorlab.data.preprocess import preprocess_daily_data
from quantfactorlab.factors.preprocess import lag_factors_for_prediction


def _config(tmp_path: Path) -> Config:
    return Config(
        output_dir=tmp_path,
        tables_dir=tmp_path / "tables",
        csv_dir=tmp_path / "tables",
        figure_dir=tmp_path / "figures",
        cache_dir=tmp_path / "cache",
        log_dir=tmp_path / "logs",
        start_date="2020-01-01",
        end_date="2020-01-31",
        min_listing_days=60,
    )


def _market(dates: list[str], codes: list[str] | None = None) -> pd.DataFrame:
    actual_codes = codes or ["000001"] * len(dates)
    return pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "code": actual_codes,
            "open": 10.0,
            "high": 10.5,
            "low": 9.5,
            "close": 10.0,
            "volume": 1000.0,
            "amount": 10000.0,
        }
    )


def test_industry_uses_later_of_announcement_and_effective_date(tmp_path: Path) -> None:
    """A reclassification is unavailable until both effective and announced."""

    market = _market(["2020-01-02", "2020-01-06", "2020-01-10", "2020-01-13"])
    market["date"] = market["date"].astype("datetime64[us]")
    industry = pd.DataFrame(
        {
            "code": ["000001", "000001"],
            "industry": ["OLD", "NEW"],
            "effective_date": pd.to_datetime(["2019-12-01", "2020-01-08"]),
            "announcement_date": pd.to_datetime(["2019-12-01", "2020-01-12"]),
        }
    )
    merged = merge_supplemental_data(market, {"industry": industry}, _config(tmp_path))
    assert merged["industry"].tolist() == ["OLD", "OLD", "OLD", "NEW"]


def test_market_cap_uses_strictly_prior_record(tmp_path: Path) -> None:
    """Same-day and future market-cap records are not visible."""

    market = _market(["2020-01-02", "2020-01-03", "2020-01-06"])
    market["date"] = market["date"].astype("datetime64[us]")
    cap = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-07"]),
            "code": ["000001"] * 3,
            "market_cap": [100.0, 200.0, 999.0],
        }
    )
    merged = merge_supplemental_data(market, {"market_cap": cap}, _config(tmp_path))
    assert np.isnan(merged.loc[0, "market_cap"])
    assert merged.loc[1, "market_cap"] == 100.0
    assert merged.loc[2, "market_cap"] == 200.0


def test_terminal_history_is_not_removed_and_new_stock_uses_listing_date(tmp_path: Path) -> None:
    """A stock ending early remains, while listing age is evaluated on each date."""

    market = _market(
        ["2020-01-02", "2020-01-03", "2020-01-02", "2020-01-03", "2020-01-06"],
        ["DELIST", "DELIST", "NEW", "NEW", "NEW"],
    )
    market["list_date"] = pd.to_datetime(["2010-01-01", "2010-01-01", "2019-12-20", "2019-12-20", "2019-12-20"])
    from quantfactorlab.config import FieldMap

    daily = preprocess_daily_data(market, FieldMap(), _config(tmp_path))
    assert len(daily.loc[daily["code"].eq("DELIST")]) == 2
    assert daily.loc[daily["code"].eq("NEW"), "is_new_stock"].all()


def test_factor_signal_is_shifted_once_to_next_trading_day(tmp_path: Path) -> None:
    """Effective date T contains raw factor from T-1 and never T+1."""

    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]), ["000001"]],
        names=["date", "code"],
    )
    raw = pd.DataFrame({"probe": [1.0, 2.0, 3.0]}, index=index)
    lagged = lag_factors_for_prediction(raw, _config(tmp_path))
    assert np.isnan(lagged.iloc[0, 0])
    assert lagged.iloc[1:, 0].tolist() == [1.0, 2.0]
