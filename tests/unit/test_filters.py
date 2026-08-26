"""Tradable-universe filter tests."""

from __future__ import annotations

import pandas as pd

from quantfactorlab.config import Config
from quantfactorlab.data.filters import build_sample_filter


def test_filter_removes_each_supported_untradable_condition() -> None:
    """Price, volume, amount, suspension, ST, and listing-age flags are enforced."""

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2018-01-02"] * 7),
            "code": [f"{number:06d}" for number in range(7)],
            "open": [10.0, 0.0, 10.0, 10.0, 10.0, 10.0, 10.0],
            "high": [10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5],
            "low": [9.5, 9.5, 9.5, 9.5, 9.5, 9.5, 9.5],
            "close": [10.1] * 7,
            "volume": [100.0, 100.0, 0.0, 100.0, 100.0, 100.0, 100.0],
            "amount": [1_000.0, 1_000.0, 1_000.0, 0.0, 1_000.0, 1_000.0, 1_000.0],
            "is_suspended": [False, False, False, False, True, False, False],
            "is_st": [False, False, False, False, False, True, False],
            "is_new_stock": [False, False, False, False, False, False, True],
        }
    )

    result = build_sample_filter(frame, Config())

    assert result.dtype == bool
    assert result.index.names == ["date", "code"]
    assert result.tolist() == [True, False, False, False, False, False, False]


def test_existing_tradable_flag_is_preserved() -> None:
    """A preprocessed panel remains the authoritative source of tradability."""

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2018-01-02", "2018-01-02"]),
            "code": ["000001", "000002"],
            "is_tradable": [False, True],
        }
    )

    assert build_sample_filter(frame, Config()).tolist() == [False, True]
