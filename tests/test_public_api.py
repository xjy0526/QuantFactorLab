from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quantfactorlab.backtest.grouping import assign_factor_groups  # noqa: E402
from quantfactorlab.backtest.metrics import calculate_max_drawdown  # noqa: E402
from quantfactorlab.config import Config  # noqa: E402
from quantfactorlab.factors.core import get_factor_specs  # noqa: E402
from quantfactorlab.factors.liquidity import get_specs as get_liquidity_specs  # noqa: E402
from quantfactorlab.factors.preprocess import lag_factors_for_prediction  # noqa: E402
from quantfactorlab.factors.volume_price import get_specs as get_volume_price_specs  # noqa: E402


class PublicApiTest(unittest.TestCase):
    def test_project_root_and_default_data_policy(self) -> None:
        config = Config()
        self.assertEqual(config.project_root, PROJECT_ROOT)
        self.assertFalse(config.auto_download_tushare)
        self.assertFalse(config.include_intraday)

    def test_factor_registry_is_complete(self) -> None:
        specs = get_factor_specs()
        self.assertGreaterEqual(len(specs), 30)
        self.assertIn("overnight_gap", {spec.name for spec in specs})
        self.assertEqual(len(get_liquidity_specs()), 7)
        self.assertEqual(len(get_volume_price_specs()), 6)

    def test_max_drawdown(self) -> None:
        nav = pd.Series([1.0, 1.1, 0.88, 1.2])
        self.assertAlmostEqual(calculate_max_drawdown(nav), 0.2)

    def test_twenty_group_direction(self) -> None:
        index = pd.MultiIndex.from_product(
            [[pd.Timestamp("2018-01-02")], [f"{code:06d}" for code in range(100)]],
            names=["date", "code"],
        )
        scores = pd.Series(np.arange(100, dtype=float), index=index)
        groups = assign_factor_groups(scores, Config(n_groups=20))
        self.assertEqual(int(groups.min()), 1)
        self.assertEqual(int(groups.max()), 20)
        self.assertEqual(set(groups[scores == scores.max()].astype(int)), {1})

    def test_factor_lag_never_crosses_codes(self) -> None:
        index = pd.MultiIndex.from_tuples(
            [
                (pd.Timestamp("2018-01-02"), "000001"),
                (pd.Timestamp("2018-01-03"), "000001"),
                (pd.Timestamp("2018-01-02"), "000002"),
                (pd.Timestamp("2018-01-03"), "000002"),
            ],
            names=["date", "code"],
        )
        raw = pd.DataFrame({"factor": [1.0, 2.0, 10.0, 20.0]}, index=index).sort_index()
        lagged = lag_factors_for_prediction(raw, Config(factor_lag_days=1))
        self.assertTrue(pd.isna(lagged.loc[(pd.Timestamp("2018-01-02"), "000001"), "factor"]))
        self.assertEqual(lagged.loc[(pd.Timestamp("2018-01-03"), "000001"), "factor"], 1.0)
        self.assertEqual(lagged.loc[(pd.Timestamp("2018-01-03"), "000002"), "factor"], 10.0)


if __name__ == "__main__":
    unittest.main()
