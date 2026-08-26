"""Deterministic synthetic market and model panels used by tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_raw_market(n_codes: int = 100, n_dates: int = 30) -> pd.DataFrame:
    """Create an alias-named OHLCV panel with deterministic filter edge cases."""

    dates = pd.bdate_range("2015-11-02", periods=n_dates)
    rows: list[dict[str, object]] = []
    for code_index in range(n_codes):
        code = f"{code_index:06d}.SZ"
        previous_close = 8.0 + code_index * 0.03
        for day_index, trade_date in enumerate(dates):
            seasonal = 0.002 * np.sin((day_index + code_index) / 4.0)
            open_price = previous_close * (1.0 + 0.0005 * np.cos(code_index + day_index))
            close_price = previous_close * (1.0 + 0.001 + seasonal)
            high_price = max(open_price, close_price) * 1.01
            low_price = min(open_price, close_price) * 0.99
            volume = float(100_000 + code_index * 1_000 + day_index * 250)
            amount = volume * (open_price + close_price) / 2.0
            list_date = pd.Timestamp("2010-01-01")
            is_st = False
            is_suspended = False

            if code_index == 0 and day_index == 0:
                volume = 0.0
                amount = 0.0
            if code_index == 1 and day_index == 1:
                is_st = True
            if code_index == 2 and day_index == 2:
                is_suspended = True
            if code_index == 3:
                list_date = dates[0] - pd.Timedelta(days=10)

            limit_up = previous_close * 1.10
            limit_down = previous_close * 0.90
            if code_index == 4 and day_index == 3:
                close_price = limit_up
                high_price = max(high_price, close_price)

            rows.append(
                {
                    "trade_date": trade_date.strftime("%Y-%m-%d"),
                    "stock_code": code,
                    "open_price": open_price,
                    "high_price": high_price,
                    "low_price": low_price,
                    "close_price": close_price,
                    "prev_close": previous_close,
                    "vol": volume,
                    "turnover_value": amount,
                    "turnover_rate": 0.2 + code_index * 0.001 + day_index * 0.0005,
                    "list_date": list_date.strftime("%Y-%m-%d"),
                    "is_st": is_st,
                    "is_suspended": is_suspended,
                    "limit_up": limit_up,
                    "limit_down": limit_down,
                }
            )
            previous_close = close_price
    return pd.DataFrame(rows)


def make_group_panel(n_dates: int = 4, n_codes: int = 100) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Create monotonic scores and returns for deterministic 20-group tests."""

    dates = pd.bdate_range("2018-01-02", periods=n_dates)
    index = pd.MultiIndex.from_product(
        [dates, [f"{code:06d}" for code in range(n_codes)]],
        names=["date", "code"],
    )
    code_rank = np.tile(np.arange(n_codes, dtype=float), n_dates)
    day_offset = np.repeat(np.arange(n_dates, dtype=float) * 0.01, n_codes)
    scores = pd.Series(code_rank + day_offset, index=index, name="factor")
    day_number = np.repeat(np.arange(n_dates, dtype=float), n_codes)
    returns = pd.Series(
        -0.01
        + code_rank * (0.00018 + day_number * 0.00001)
        + day_offset * 0.0001
        + 0.00035 * np.sin(code_rank * 0.7 + day_number),
        index=index,
        name="ret",
    )
    sample_filter = pd.Series(True, index=index, name="is_tradable")
    return scores, returns, sample_filter


def make_model_panel(n_codes: int = 40) -> pd.DataFrame:
    """Create deterministic train, validation, and test model samples."""

    dates = [
        *pd.bdate_range("2015-12-28", periods=3),
        *pd.bdate_range("2016-01-04", periods=2),
        *pd.bdate_range("2017-01-03", periods=2),
    ]
    rows: list[dict[str, object]] = []
    for day_index, trade_date in enumerate(dates):
        for code_index in range(n_codes):
            f1 = (code_index - (n_codes - 1) / 2.0) / n_codes + day_index * 0.001
            f2 = float(np.sin(code_index / 5.0) + day_index * 0.002)
            f3 = float(np.cos(code_index / 7.0) - day_index * 0.001)
            label = 0.004 * f1 - 0.0015 * f2 + 0.0007 * f3 + day_index * 0.00001
            rows.append(
                {
                    "date": trade_date,
                    "code": f"{code_index:06d}",
                    "factor_1": f1,
                    "factor_2": f2,
                    "factor_3": f3,
                    "label_ret_fwd1": label,
                    "is_tradable": True,
                    "is_limit_up": False,
                    "is_limit_down": False,
                }
            )
    return pd.DataFrame(rows)
