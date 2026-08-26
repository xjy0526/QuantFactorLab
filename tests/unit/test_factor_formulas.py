"""Hand-computed checks for representative causal price-volume factors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from quantfactorlab.config import Config
from quantfactorlab.factors.registry import get_factor_registry


FACTOR_NAMES = [
    "mom_5",
    "rev_5",
    "neg_vol_20",
    "turnover_change_5_20",
    "neg_amihud_20",
    "ret_vol_corr_20",
]


def _manual_panel() -> pd.DataFrame:
    dates = pd.bdate_range("2020-01-02", periods=30)
    rows: list[dict[str, object]] = []
    for code_index, code in enumerate(("000001", "000002")):
        returns = 0.001 * (code_index + 1) + 0.002 * np.sin(np.arange(30) / 3 + code_index)
        close = (10.0 + code_index) * np.cumprod(1 + returns)
        volume = 1000.0 + code_index * 500 + np.arange(30) ** 2
        turnover = 0.01 + code_index * 0.002 + np.arange(30) * 0.0001
        for index, date in enumerate(dates):
            rows.append(
                {
                    "date": date,
                    "code": code,
                    "open": close[index] * 0.999,
                    "high": close[index] * 1.01,
                    "low": close[index] * 0.99,
                    "close": close[index],
                    "adj_open": close[index] * 0.999,
                    "adj_high": close[index] * 1.01,
                    "adj_low": close[index] * 0.99,
                    "adj_close": close[index],
                    "ret_1d": np.nan if index == 0 else close[index] / close[index - 1] - 1,
                    "volume": volume[index],
                    "amount": volume[index] * close[index],
                    "turnover": turnover[index],
                    "pre_close": np.nan if index == 0 else close[index - 1],
                }
            )
    return pd.DataFrame(rows).sort_values(["code", "date"]).reset_index(drop=True)


def _config(tmp_path: Path) -> Config:
    (tmp_path / "tables").mkdir(parents=True, exist_ok=True)
    return Config(
        output_dir=tmp_path,
        tables_dir=tmp_path / "tables",
        csv_dir=tmp_path / "tables",
        figure_dir=tmp_path / "figures",
        cache_dir=tmp_path / "cache",
        log_dir=tmp_path / "logs",
    )


def test_representative_formulas_windows_and_stock_boundaries(tmp_path: Path) -> None:
    """Six representative formulas match direct pandas calculations."""

    raw = _manual_panel()
    result, columns = get_factor_registry().compute(raw, _config(tmp_path), FACTOR_NAMES, strict_dependencies=True)
    assert columns == FACTOR_NAMES
    stock = result.loc[result["code"].eq("000001")].reset_index(drop=True)

    expected_mom5 = stock.loc[5, "adj_close"] / stock.loc[0, "adj_close"] - 1
    assert stock.loc[:4, "mom_5"].isna().all()
    assert np.isclose(stock.loc[5, "mom_5"], expected_mom5)
    assert np.isclose(stock.loc[5, "rev_5"], -expected_mom5)

    expected_vol = -stock["ret_1d"].iloc[1:21].std(ddof=1)
    assert stock.loc[:19, "neg_vol_20"].isna().all()
    assert np.isclose(stock.loc[20, "neg_vol_20"], expected_vol)

    expected_turn = stock["turnover"].iloc[15:20].mean() / stock["turnover"].iloc[:20].mean() - 1
    assert stock.loc[:18, "turnover_change_5_20"].isna().all()
    assert np.isclose(stock.loc[19, "turnover_change_5_20"], expected_turn)

    amihud = stock["ret_1d"].abs() / stock["amount"]
    assert stock.loc[:19, "neg_amihud_20"].isna().all()
    assert np.isclose(stock.loc[20, "neg_amihud_20"], -amihud.iloc[1:21].mean())

    expected_corr = stock["ret_1d"].iloc[1:21].corr(stock["volume"].iloc[1:21])
    assert stock.loc[:19, "ret_vol_corr_20"].isna().all()
    assert np.isclose(stock.loc[20, "ret_vol_corr_20"], expected_corr)

    second = result.loc[result["code"].eq("000002")].reset_index(drop=True)
    assert second.loc[:4, "mom_5"].isna().all()
    assert np.isclose(second.loc[5, "mom_5"], second.loc[5, "adj_close"] / second.loc[0, "adj_close"] - 1)


def test_future_input_changes_do_not_rewrite_past_factor_values(tmp_path: Path) -> None:
    """Changing the final observation cannot affect earlier raw factor dates."""

    raw = _manual_panel()
    first, _ = get_factor_registry().compute(raw, _config(tmp_path / "a"), FACTOR_NAMES, strict_dependencies=True)
    changed = raw.copy()
    last_rows = changed.groupby("code", sort=False).tail(1).index
    changed.loc[last_rows, "adj_close"] *= 1.5
    changed.loc[last_rows, "close"] *= 1.5
    changed.loc[last_rows, "volume"] *= 3
    changed.loc[last_rows, "amount"] *= 4
    second, _ = get_factor_registry().compute(changed, _config(tmp_path / "b"), FACTOR_NAMES, strict_dependencies=True)
    non_final = ~first.index.isin(last_rows)
    pd.testing.assert_frame_equal(
        first.loc[non_final, FACTOR_NAMES].reset_index(drop=True),
        second.loc[non_final, FACTOR_NAMES].reset_index(drop=True),
    )
