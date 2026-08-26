"""Portfolio metric definition tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantfactorlab.backtest.metrics import (
    _annualized_return_from_daily,
    _annualized_vol_from_daily,
    _information_ratio,
    calculate_max_drawdown,
)


def test_annualized_metrics_follow_documented_arithmetic_definition() -> None:
    """Annualized return, volatility, and IR use mean/std with the configured year."""

    returns = pd.Series([0.01, -0.01, 0.02, 0.0])
    annualization_days = 252
    expected_vol = returns.std(ddof=1) * np.sqrt(annualization_days)

    assert np.isclose(_annualized_return_from_daily(returns, annualization_days), returns.mean() * 252)
    assert np.isclose(_annualized_vol_from_daily(returns, annualization_days), expected_vol)
    assert np.isclose(
        _information_ratio(returns, annualization_days),
        returns.mean() / returns.std(ddof=1) * np.sqrt(252),
    )


def test_metric_edge_cases_return_nan_instead_of_false_precision() -> None:
    """Empty, single-observation, and zero-volatility inputs have no valid risk metric."""

    assert np.isnan(_annualized_return_from_daily(pd.Series(dtype=float), 252))
    assert np.isnan(_annualized_vol_from_daily(pd.Series([0.01]), 252))
    assert np.isnan(_information_ratio(pd.Series([0.01, 0.01]), 252))
    assert np.isnan(calculate_max_drawdown(pd.Series([np.nan, np.inf, -1.0])))


def test_max_drawdown_is_reported_as_positive_magnitude() -> None:
    """A 1.10 to 0.88 fall is reported as a positive 20 percent drawdown."""

    nav = pd.Series([1.0, 1.1, 0.88, 1.2])
    assert np.isclose(calculate_max_drawdown(nav), 0.2)
