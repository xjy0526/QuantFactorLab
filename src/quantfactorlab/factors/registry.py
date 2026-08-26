"""Queryable registry for the frozen price-volume factor engine."""

from __future__ import annotations

import logging
import builtins
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from quantfactorlab.config import Config, FactorSpec
from quantfactorlab.exceptions import DataSchemaError, FactorCalculationError
from quantfactorlab.factors.core import FACTOR_DEFINITIONS


CATEGORY_BY_FACTOR: dict[str, str] = {
    **{name: "momentum" for name in ("mom_5", "mom_10", "mom_20", "ma5_ma20", "close_ma20", "high_120_ratio")},
    **{name: "reversal" for name in ("rev_5", "rev_20")},
    **{
        name: "volatility"
        for name in (
            "neg_vol_10",
            "neg_vol_20",
            "neg_vol_60",
            "neg_range_20",
            "neg_atr_14",
            "neg_maxret_20",
            "minret_20",
            "ret_skew_20",
            "neg_ret_kurt_20",
        )
    },
    **{
        name: "liquidity"
        for name in (
            "vol_ratio_5_20",
            "amount_ratio_5_20",
            "neg_turnover_20",
            "turnover_change_5_20",
            "neg_turnover_std_20",
            "neg_amihud_20",
            "volume_zscore_20",
        )
    },
    **{
        name: "volume_price"
        for name in (
            "ret_vol_corr_20",
            "ret_turn_corr_20",
            "price_vol_corr_20",
            "vwap_deviation",
            "obv_slope_20",
            "volume_weighted_ret_20",
        )
    },
    **{
        name: "intraday_structure"
        for name in ("intraday_ret", "overnight_gap", "close_position", "upper_shadow", "lower_shadow", "body_strength")
    },
}

LOOKBACK_BY_FACTOR: dict[str, int] = {
    "mom_5": 5,
    "mom_10": 10,
    "mom_20": 20,
    "rev_5": 5,
    "rev_20": 20,
    "ma5_ma20": 20,
    "close_ma20": 20,
    "high_120_ratio": 120,
    "neg_vol_10": 10,
    "neg_vol_20": 20,
    "neg_vol_60": 60,
    "neg_range_20": 20,
    "neg_atr_14": 14,
    "neg_maxret_20": 20,
    "minret_20": 20,
    "ret_skew_20": 20,
    "neg_ret_kurt_20": 20,
    "vol_ratio_5_20": 20,
    "amount_ratio_5_20": 20,
    "neg_turnover_20": 20,
    "turnover_change_5_20": 20,
    "neg_turnover_std_20": 20,
    "neg_amihud_20": 20,
    "volume_zscore_20": 20,
    "ret_vol_corr_20": 20,
    "ret_turn_corr_20": 20,
    "price_vol_corr_20": 20,
    "vwap_deviation": 1,
    "obv_slope_20": 20,
    "volume_weighted_ret_20": 20,
    "intraday_ret": 1,
    "overnight_gap": 1,
    "close_position": 1,
    "upper_shadow": 1,
    "lower_shadow": 1,
    "body_strength": 1,
}

REQUIRED_BY_FACTOR: dict[str, tuple[str, ...]] = {
    **{
        name: ("adj_close",)
        for name in ("mom_5", "mom_10", "mom_20", "rev_5", "rev_20", "ma5_ma20", "close_ma20", "high_120_ratio")
    },
    **{
        name: ("ret_1d",)
        for name in (
            "neg_vol_10",
            "neg_vol_20",
            "neg_vol_60",
            "neg_maxret_20",
            "minret_20",
            "ret_skew_20",
            "neg_ret_kurt_20",
        )
    },
    "neg_range_20": ("adj_high", "adj_low", "adj_close"),
    "neg_atr_14": ("adj_high", "adj_low", "adj_close"),
    "vol_ratio_5_20": ("volume",),
    "amount_ratio_5_20": ("amount",),
    "neg_turnover_20": ("turnover",),
    "turnover_change_5_20": ("turnover",),
    "neg_turnover_std_20": ("turnover",),
    "neg_amihud_20": ("ret_1d", "amount"),
    "volume_zscore_20": ("volume",),
    "ret_vol_corr_20": ("ret_1d", "volume"),
    "ret_turn_corr_20": ("ret_1d", "turnover"),
    "price_vol_corr_20": ("adj_close", "volume"),
    "vwap_deviation": ("adj_close", "amount", "volume"),
    "obv_slope_20": ("ret_1d", "volume"),
    "volume_weighted_ret_20": ("ret_1d", "volume"),
    "intraday_ret": ("adj_open", "adj_close"),
    "overnight_gap": ("adj_open", "pre_close"),
    "close_position": ("adj_high", "adj_low", "adj_close"),
    "upper_shadow": ("adj_open", "adj_high", "adj_close"),
    "lower_shadow": ("adj_open", "adj_low", "adj_close"),
    "body_strength": ("adj_open", "adj_high", "adj_low", "adj_close"),
}

DIRECTION_BY_FACTOR: dict[str, str] = {
    "ret_skew_20": "unknown",
    "vol_ratio_5_20": "unknown",
    "amount_ratio_5_20": "unknown",
    "turnover_change_5_20": "unknown",
    "volume_zscore_20": "unknown",
    "ret_vol_corr_20": "unknown",
    "ret_turn_corr_20": "unknown",
    "price_vol_corr_20": "unknown",
    "overnight_gap": "unknown",
    "upper_shadow": "lower_better",
}

DISPLAY_NAMES: dict[str, str] = {
    "mom_5": "5日动量",
    "mom_10": "10日动量",
    "mom_20": "20日动量",
    "rev_5": "5日反转",
    "rev_20": "20日反转",
    "ma5_ma20": "短长均线强弱",
    "close_ma20": "价格偏离20日均线",
    "high_120_ratio": "距120日高点",
    "neg_vol_10": "负10日波动率",
    "neg_vol_20": "负20日波动率",
    "neg_vol_60": "负60日波动率",
    "neg_range_20": "负20日振幅",
    "neg_atr_14": "负ATR14",
    "neg_maxret_20": "负20日最大收益",
    "minret_20": "20日最小收益",
    "ret_skew_20": "20日收益偏度",
    "neg_ret_kurt_20": "负20日收益峰度",
    "vol_ratio_5_20": "5/20日成交量比",
    "amount_ratio_5_20": "5/20日成交额比",
    "neg_turnover_20": "负20日换手率",
    "turnover_change_5_20": "5/20日换手率变化",
    "neg_turnover_std_20": "负20日换手率波动",
    "neg_amihud_20": "负Amihud非流动性",
    "volume_zscore_20": "20日成交量Z分数",
    "ret_vol_corr_20": "收益成交量相关性",
    "ret_turn_corr_20": "收益换手率相关性",
    "price_vol_corr_20": "价格成交量相关性",
    "vwap_deviation": "收盘价偏离VWAP",
    "obv_slope_20": "20日OBV斜率",
    "volume_weighted_ret_20": "20日成交量加权收益",
    "intraday_ret": "日内收益",
    "overnight_gap": "隔夜跳空",
    "close_position": "收盘位置",
    "upper_shadow": "上影线",
    "lower_shadow": "下影线",
    "body_strength": "K线实体强度",
}


def _build_specs() -> list[FactorSpec]:
    """Convert frozen legacy definitions into complete registry metadata."""

    specs: list[FactorSpec] = []
    for definition in FACTOR_DEFINITIONS:
        name = definition["factor_name"]
        required = REQUIRED_BY_FACTOR[name]
        missing_risk = "、".join(required)
        specs.append(
            FactorSpec(
                name=name,
                display_name=DISPLAY_NAMES[name],
                category=CATEGORY_BY_FACTOR[name],
                description=definition["economic_logic"],
                formula=definition["formula"],
                required_columns=required,
                lookback_window=LOOKBACK_BY_FACTOR[name],
                direction=DIRECTION_BY_FACTOR.get(name, "higher_better"),  # type: ignore[arg-type]
                min_valid_samples=LOOKBACK_BY_FACTOR[name],
                failure_scenarios=f"{missing_risk} 缺失、分母为零或历史窗口不足时输出 NaN。",
                demo_validatable="turnover" not in required,
            )
        )
    return specs


class FactorRegistry:
    """Ordered registry with dependency, calculation, and output validation APIs."""

    def __init__(self, specs: Iterable[FactorSpec] | None = None) -> None:
        self._specs: OrderedDict[str, FactorSpec] = OrderedDict()
        for spec in specs or ():
            self.register(spec)

    def register(self, spec: FactorSpec) -> None:
        """Register one uniquely named factor."""

        if spec.name in self._specs:
            raise FactorCalculationError(f"因子重名，禁止覆盖已有定义: {spec.name}")
        self._specs[spec.name] = spec

    def get(self, name: str) -> FactorSpec:
        """Return one factor specification by name."""

        if name not in self._specs:
            raise KeyError(f"未注册因子: {name}")
        return self._specs[name]

    def list(self, category: str | None = None) -> builtins.list[FactorSpec]:
        """List all factors, optionally filtered by category."""

        specs = list(self._specs.values())
        return specs if category is None else [spec for spec in specs if spec.category == category]

    def dependencies(self, names: Sequence[str] | None = None) -> tuple[str, ...]:
        """Return the ordered union of required input columns."""

        selected = self.list() if names is None else [self.get(name) for name in names]
        return tuple(dict.fromkeys(column for spec in selected for column in spec.required_columns))

    @staticmethod
    def _column_available(data: pd.DataFrame, column: str) -> bool:
        """Recognize canonical derived-price fallbacks used by the legacy engine."""

        if column in data.columns:
            return True
        fallback = {
            "adj_close": "close",
            "adj_open": "open",
            "adj_high": "high",
            "adj_low": "low",
            "ret_1d": "close",
            "pre_close": "close",
        }
        return fallback.get(column) in data.columns

    def missing_dependencies(
        self,
        data: pd.DataFrame,
        names: Sequence[str] | None = None,
    ) -> dict[str, tuple[str, ...]]:
        """List missing dependencies by factor without computing anything."""

        selected = self.list() if names is None else [self.get(name) for name in names]
        return {
            spec.name: tuple(column for column in spec.required_columns if not self._column_available(data, column))
            for spec in selected
            if any(not self._column_available(data, column) for column in spec.required_columns)
        }

    def compute(
        self,
        daily: pd.DataFrame,
        config: Config,
        names: Sequence[str] | None = None,
        strict_dependencies: bool = False,
    ) -> tuple[pd.DataFrame, builtins.list[str]]:
        """Batch-compute selected factors through the frozen legacy formulas."""

        selected = self.list() if names is None else [self.get(name) for name in names]
        missing = self.missing_dependencies(daily, [spec.name for spec in selected])
        if missing and strict_dependencies:
            raise DataSchemaError(f"因子依赖字段缺失: {missing}")
        if missing:
            logging.getLogger("alpha_coursework").warning("Skipping factors with unavailable dependencies: %s", missing)
            selected = [spec for spec in selected if spec.name not in missing]
        if not selected:
            raise DataSchemaError("没有满足依赖条件的可计算因子。")

        from quantfactorlab.factors.core import compute_price_volume_factors as _legacy_compute

        result, factor_cols = _legacy_compute(daily, selected, config)
        issues = self.inspect_values(result, factor_cols)
        infinite = issues.loc[issues["infinite_count"].gt(0)] if not issues.empty else issues
        if not infinite.empty:
            raise FactorCalculationError(f"因子计算产生无限值: {infinite.to_dict(orient='records')}")
        return result, factor_cols

    @staticmethod
    def inspect_values(
        factors: pd.DataFrame,
        names: Sequence[str],
        extreme_abs_threshold: float = 1e12,
    ) -> pd.DataFrame:
        """Report NaN, infinite, and explicit absolute-threshold anomalies."""

        rows: builtins.list[dict[str, object]] = []
        for name in names:
            values = pd.to_numeric(factors[name], errors="coerce")
            array = values.to_numpy(dtype=float)
            rows.append(
                {
                    "factor_name": name,
                    "non_null_count": int(values.notna().sum()),
                    "nan_count": int(values.isna().sum()),
                    "infinite_count": int(np.isinf(array).sum()),
                    "extreme_count": int((np.abs(array[np.isfinite(array)]) > extreme_abs_threshold).sum()),
                    "max_abs": float(np.nanmax(np.abs(array))) if np.isfinite(array).any() else np.nan,
                }
            )
        return pd.DataFrame(rows)

    def definition_frame(self, names: Sequence[str] | None = None) -> pd.DataFrame:
        """Return full metadata while preserving legacy report column names."""

        selected = self.list() if names is None else [self.get(name) for name in names]
        rows = []
        for spec in selected:
            row = asdict(spec)
            row["factor_name"] = spec.name
            row["economic_logic"] = spec.description
            row["required_columns"] = ",".join(spec.required_columns)
            rows.append(row)
        leading = ["factor_name", "category", "formula", "economic_logic"]
        frame = pd.DataFrame(rows)
        return frame.loc[:, leading + [column for column in frame.columns if column not in leading]]

    def write_definition_csv(self, path: Path, names: Sequence[str] | None = None) -> Path:
        """Write the complete factor definition table."""

        path.parent.mkdir(parents=True, exist_ok=True)
        self.definition_frame(names).to_csv(path, index=False, encoding="utf-8-sig")
        return path

    def write_catalog(self, path: Path) -> Path:
        """Generate a recruiter-readable Markdown factor catalog."""

        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# QuantFactorLab Factor Catalog",
            "",
            "本目录记录全部已注册价量因子。所有公式沿用基线实现；raw factor 在股票内滞后一个交易日后，才进入每日截面预处理、回测和模型。",
            "",
            "## 统一处理步骤",
            "",
            "`raw calculation -> one-day lag -> daily MAD clipping -> daily median fill -> daily z-score -> optional industry/market-cap neutralization -> residual z-score`",
            "",
        ]
        for category in ("momentum", "reversal", "volatility", "liquidity", "volume_price", "intraday_structure"):
            specs = self.list(category)
            lines.extend(
                [
                    f"## {category}",
                    "",
                    "| 因子 | 公式 | 经济含义 | 依赖字段 | 回看/最低样本 | 高值预期 | 可能失效场景 | Demo |",
                    "|---|---|---|---|---:|---|---|---|",
                ]
            )
            for spec in specs:
                lines.append(
                    f"| `{spec.name}` {spec.display_name} | `{spec.formula}` | {spec.description} | "
                    f"`{', '.join(spec.required_columns)}` | {spec.lookback_window} | {spec.direction} | "
                    f"{spec.failure_scenarios} | {'是' if spec.demo_validatable else '否'} |"
                )
            lines.append("")
        lines.extend(
            [
                "## 中性化依赖",
                "",
                "因子原始计算均不依赖行业或市值。`industry` 与 `market_cap` 仅用于可选的每日截面中性化；字段缺失时不改变 raw factor 公式。",
            ]
        )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


DEFAULT_FACTOR_REGISTRY = FactorRegistry(_build_specs())


def get_factor_registry() -> FactorRegistry:
    """Return the process-wide immutable-definition registry."""

    return DEFAULT_FACTOR_REGISTRY


def get_factor_specs() -> list[FactorSpec]:
    """Return all registered specifications in frozen calculation order."""

    return DEFAULT_FACTOR_REGISTRY.list()


__all__ = [
    "CATEGORY_BY_FACTOR",
    "DEFAULT_FACTOR_REGISTRY",
    "FACTOR_DEFINITIONS",
    "FactorRegistry",
    "get_factor_registry",
    "get_factor_specs",
]
