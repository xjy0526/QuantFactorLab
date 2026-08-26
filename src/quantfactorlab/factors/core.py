"""Price-volume factor registry and raw factor calculation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd

from quantfactorlab.config import Config, FactorSpec
from quantfactorlab.data.preprocess import _coerce_standard_columns, _log_warning, _safe_divide
from quantfactorlab.exceptions import FactorCalculationError


FACTOR_DEFINITIONS: tuple[dict[str, str], ...] = (
    {
        "factor_name": "mom_5",
        "category": "动量与反转类",
        "formula": "adj_close / adj_close.shift(5) - 1",
        "economic_logic": "短期价格延续性，捕捉过去5日上涨趋势。",
    },
    {
        "factor_name": "mom_10",
        "category": "动量与反转类",
        "formula": "adj_close / adj_close.shift(10) - 1",
        "economic_logic": "中短期动量，衡量过去10日价格趋势。",
    },
    {
        "factor_name": "mom_20",
        "category": "动量与反转类",
        "formula": "adj_close / adj_close.shift(20) - 1",
        "economic_logic": "月度动量，反映过去约1个月价格趋势。",
    },
    {
        "factor_name": "rev_5",
        "category": "动量与反转类",
        "formula": "-mom_5",
        "economic_logic": "短期反转，近期涨幅过高后可能均值回归。",
    },
    {
        "factor_name": "rev_20",
        "category": "动量与反转类",
        "formula": "-mom_20",
        "economic_logic": "月度反转，捕捉阶段性过度涨跌后的修复。",
    },
    {
        "factor_name": "ma5_ma20",
        "category": "动量与反转类",
        "formula": "rolling_mean(adj_close,5) / rolling_mean(adj_close,20) - 1",
        "economic_logic": "短均线相对长均线强弱，刻画趋势状态。",
    },
    {
        "factor_name": "close_ma20",
        "category": "动量与反转类",
        "formula": "adj_close / rolling_mean(adj_close,20) - 1",
        "economic_logic": "收盘价相对20日均线偏离，衡量趋势或过热程度。",
    },
    {
        "factor_name": "high_120_ratio",
        "category": "动量与反转类",
        "formula": "adj_close / rolling_max(adj_close,120) - 1",
        "economic_logic": "价格距离120日高点的位置，衡量长期强势或回撤幅度。",
    },
    {
        "factor_name": "neg_vol_10",
        "category": "波动率与风险类",
        "formula": "-rolling_std(ret_1d,10)",
        "economic_logic": "低波动偏好，惩罚短期收益波动较高的股票。",
    },
    {
        "factor_name": "neg_vol_20",
        "category": "波动率与风险类",
        "formula": "-rolling_std(ret_1d,20)",
        "economic_logic": "月度低波动特征，波动越低因子值越高。",
    },
    {
        "factor_name": "neg_vol_60",
        "category": "波动率与风险类",
        "formula": "-rolling_std(ret_1d,60)",
        "economic_logic": "季度低波动特征，规避高风险股票。",
    },
    {
        "factor_name": "neg_range_20",
        "category": "波动率与风险类",
        "formula": "-rolling_mean((adj_high-adj_low)/adj_close,20)",
        "economic_logic": "低振幅偏好，日内波动越小因子值越高。",
    },
    {
        "factor_name": "neg_atr_14",
        "category": "波动率与风险类",
        "formula": "-ATR14 / adj_close",
        "economic_logic": "低真实波幅偏好，结合跳空风险衡量波动。",
    },
    {
        "factor_name": "neg_maxret_20",
        "category": "波动率与风险类",
        "formula": "-rolling_max(ret_1d,20)",
        "economic_logic": "惩罚极端单日上涨，刻画 lottery-like 风险暴露。",
    },
    {
        "factor_name": "minret_20",
        "category": "波动率与风险类",
        "formula": "rolling_min(ret_1d,20)",
        "economic_logic": "过去20日最差收益，反映下行尾部风险。",
    },
    {
        "factor_name": "ret_skew_20",
        "category": "波动率与风险类",
        "formula": "rolling_skew(ret_1d,20)",
        "economic_logic": "收益分布偏度，衡量不对称收益形态。",
    },
    {
        "factor_name": "neg_ret_kurt_20",
        "category": "波动率与风险类",
        "formula": "-rolling_kurt(ret_1d,20)",
        "economic_logic": "惩罚尖峰厚尾收益分布，偏好尾部风险较低股票。",
    },
    {
        "factor_name": "vol_ratio_5_20",
        "category": "成交量与流动性类",
        "formula": "rolling_mean(volume,5) / rolling_mean(volume,20) - 1",
        "economic_logic": "近期成交量相对月均量放大程度，反映资金关注度变化。",
    },
    {
        "factor_name": "amount_ratio_5_20",
        "category": "成交量与流动性类",
        "formula": "rolling_mean(amount,5) / rolling_mean(amount,20) - 1",
        "economic_logic": "近期成交额相对月均成交额变化，衡量交易活跃度。",
    },
    {
        "factor_name": "neg_turnover_20",
        "category": "成交量与流动性类",
        "formula": "-rolling_mean(turnover,20)",
        "economic_logic": "低换手偏好，规避交易过热或短炒股票。",
    },
    {
        "factor_name": "turnover_change_5_20",
        "category": "成交量与流动性类",
        "formula": "rolling_mean(turnover,5) / rolling_mean(turnover,20) - 1",
        "economic_logic": "短期换手率相对月均换手率变化，衡量活跃度冲击。",
    },
    {
        "factor_name": "neg_turnover_std_20",
        "category": "成交量与流动性类",
        "formula": "-rolling_std(turnover,20)",
        "economic_logic": "换手率稳定性，偏好交易活跃度波动较小股票。",
    },
    {
        "factor_name": "neg_amihud_20",
        "category": "成交量与流动性类",
        "formula": "-rolling_mean(abs(ret_1d) / amount,20)",
        "economic_logic": "低非流动性偏好，单位成交额带来的价格冲击越小越好。",
    },
    {
        "factor_name": "volume_zscore_20",
        "category": "成交量与流动性类",
        "formula": "(volume - rolling_mean(volume,20)) / rolling_std(volume,20)",
        "economic_logic": "成交量异常度，识别相对自身历史的放量或缩量。",
    },
    {
        "factor_name": "ret_vol_corr_20",
        "category": "量价关系类",
        "formula": "rolling_corr(ret_1d, volume,20)",
        "economic_logic": "收益与成交量联动，衡量上涨或下跌是否由成交确认。",
    },
    {
        "factor_name": "ret_turn_corr_20",
        "category": "量价关系类",
        "formula": "rolling_corr(ret_1d, turnover,20)",
        "economic_logic": "收益与换手率联动，反映交易活跃变化下的价格响应。",
    },
    {
        "factor_name": "price_vol_corr_20",
        "category": "量价关系类",
        "formula": "rolling_corr(adj_close, volume,20)",
        "economic_logic": "价格水平与成交量关系，刻画量价配合或背离。",
    },
    {
        "factor_name": "vwap_deviation",
        "category": "量价关系类",
        "formula": "adj_close / vwap - 1, vwap=amount/volume",
        "economic_logic": "收盘价相对日内成交均价偏离，衡量尾盘强弱。",
    },
    {
        "factor_name": "obv_slope_20",
        "category": "量价关系类",
        "formula": "slope(OBV over last 20 trading days)",
        "economic_logic": "OBV趋势斜率，捕捉成交量确认的累积买卖压力。",
    },
    {
        "factor_name": "volume_weighted_ret_20",
        "category": "量价关系类",
        "formula": "rolling_sum(ret_1d * volume,20) / rolling_sum(volume,20)",
        "economic_logic": "成交量加权收益，重视放量交易日的价格表现。",
    },
    {
        "factor_name": "intraday_ret",
        "category": "日内结构类",
        "formula": "adj_close / adj_open - 1",
        "economic_logic": "日内收益，刻画开盘后到收盘的买卖力量。",
    },
    {
        "factor_name": "overnight_gap",
        "category": "日内结构类",
        "formula": "adj_open / pre_close_adj - 1",
        "economic_logic": "隔夜跳空，反映非交易时段信息冲击。",
    },
    {
        "factor_name": "close_position",
        "category": "日内结构类",
        "formula": "(adj_close - adj_low) / (adj_high - adj_low)",
        "economic_logic": "收盘价在日内区间的位置，衡量尾盘强弱。",
    },
    {
        "factor_name": "upper_shadow",
        "category": "日内结构类",
        "formula": "(adj_high - max(adj_open, adj_close)) / adj_close",
        "economic_logic": "上影线比例，反映上方抛压。",
    },
    {
        "factor_name": "lower_shadow",
        "category": "日内结构类",
        "formula": "(min(adj_open, adj_close) - adj_low) / adj_close",
        "economic_logic": "下影线比例，反映下方承接。",
    },
    {
        "factor_name": "body_strength",
        "category": "日内结构类",
        "formula": "(adj_close - adj_open) / (adj_high - adj_low)",
        "economic_logic": "K线实体强度，衡量日内方向性。",
    },
)


def _factor_definition_lookup() -> dict[str, dict[str, str]]:
    """Return factor metadata keyed by factor name."""

    return {definition["factor_name"]: definition for definition in FACTOR_DEFINITIONS}


def _rolling_by_code(
    df: pd.DataFrame,
    column: str,
    window: int,
    method: Literal["mean", "sum", "std", "max", "min", "skew", "kurt"],
    min_periods: int | None = None,
) -> pd.Series:
    """Apply a grouped rolling aggregation without crossing stock boundaries."""

    if min_periods is None:
        min_periods = window

    rolling = df.groupby("code", sort=False)[column].rolling(window, min_periods=min_periods)
    result = getattr(rolling, method)()
    return result.reset_index(level=0, drop=True).reindex(df.index)


def _rolling_corr_by_code(
    df: pd.DataFrame,
    left: str,
    right: str,
    window: int,
    min_periods: int | None = None,
) -> pd.Series:
    """Apply rolling correlation by stock code."""

    if min_periods is None:
        min_periods = window

    parts: list[pd.Series] = []
    for _, group in df.groupby("code", sort=False):
        parts.append(group[left].rolling(window, min_periods=min_periods).corr(group[right]))
    if not parts:
        return pd.Series(np.nan, index=df.index)
    return pd.concat(parts).reindex(df.index)


def _linear_slope(values: np.ndarray) -> float:
    """Slope of y against 0..n-1 for one rolling window."""

    y = np.asarray(values, dtype=float)
    mask = np.isfinite(y)
    if mask.sum() < 2:
        return np.nan

    y = y[mask]
    x = np.arange(len(values), dtype=float)[mask]
    x_centered = x - x.mean()
    denominator: float = float(np.sum(x_centered * x_centered))
    if denominator == 0:
        return np.nan
    return float(np.sum(x_centered * (y - y.mean())) / denominator)


def _rolling_slope_by_code(
    df: pd.DataFrame,
    column: str,
    window: int,
    min_periods: int | None = None,
) -> pd.Series:
    """Apply rolling linear-regression slope by stock code."""

    if min_periods is None:
        min_periods = window

    result = (
        df.groupby("code", sort=False)[column].rolling(window, min_periods=min_periods).apply(_linear_slope, raw=True)
    )
    return result.reset_index(level=0, drop=True).reindex(df.index)


def _save_factor_definitions(factor_cols: Sequence[str], config: Config) -> Path:
    """Save factor definitions for computed factor columns."""

    from quantfactorlab.factors.registry import get_factor_registry

    registry = get_factor_registry()
    path = config.tables_dir / "factor_definition.csv"
    registry.write_definition_csv(path, factor_cols)
    if config.run_id:
        registry.write_definition_csv(
            config.project_root / "artifacts" / config.run_id / "factor_definition.csv",
            None,
        )
    logging.getLogger("alpha_coursework").info("Factor definition saved to %s", path)
    return path


def get_factor_specs() -> list[FactorSpec]:
    """Return the planned price-volume factor registry.

    Inputs:
        None.

    Outputs:
        List of FactorSpec objects. The concrete calculator should use this
        registry to decide factor names, required fields, and lookback windows.
    """

    from quantfactorlab.factors.registry import get_factor_specs as _registered_specs

    return _registered_specs()


def compute_price_volume_factors(
    daily: pd.DataFrame,
    specs: Sequence[FactorSpec] | None,
    config: Config,
) -> tuple[pd.DataFrame, list[str]]:
    """Compute raw T-day price-volume factors.

    Inputs:
        daily: Clean daily panel with canonical OHLCV fields.
        specs: Optional factor registry from `get_factor_specs`.
        config: Date range and rolling-window settings.

    Outputs:
        df_with_factors:
            Daily DataFrame with raw factor columns appended.
        factor_cols:
            Names of computed raw factor columns.

    Important:
        These are raw factors computed with data up to and including date T.
        They must not be used directly for T+1 prediction until lagged by
        `lag_factors_for_prediction`.
    """

    logger = logging.getLogger("alpha_coursework")
    df = daily.copy()
    df = _coerce_standard_columns(df)
    df = df.sort_values(["code", "date"]).reset_index(drop=True)

    if df.duplicated(["date", "code"]).any():
        duplicate_count = int(df.duplicated(["date", "code"]).sum())
        raise FactorCalculationError(
            f"因子计算要求日频唯一 (date, code)，但发现重复行: {duplicate_count}。"
            "请先按数据契约去重或明确分钟数据聚合方式。"
        )

    for raw_col, adj_col in (
        ("close", "adj_close"),
        ("open", "adj_open"),
        ("high", "adj_high"),
        ("low", "adj_low"),
    ):
        if adj_col not in df.columns:
            _log_warning(f"缺少 {adj_col}，因子计算中使用 {raw_col} 作为替代。")
            df[adj_col] = df[raw_col]

    if "ret_1d" not in df.columns:
        logger.info("ret_1d not found; calculating from adj_close by code.")
        df["ret_1d"] = df.groupby("code", sort=False)["adj_close"].pct_change()

    factor_cols: list[str] = []
    missing_optional_factor_fields: set[str] = set()

    def add_factor(name: str, values: pd.Series | np.ndarray) -> None:
        series = pd.Series(values, index=df.index, name=name)
        series = series.replace([np.inf, -np.inf], np.nan)
        df[name] = series
        factor_cols.append(name)

    def has_column(column: str) -> bool:
        if column in df.columns:
            return True
        if column not in missing_optional_factor_fields:
            _log_warning(f"缺少 {column}，跳过依赖该字段的可选因子。")
            missing_optional_factor_fields.add(column)
        return False

    grouped = df.groupby("code", sort=False)

    # Momentum and reversal.
    add_factor("mom_5", df["adj_close"] / grouped["adj_close"].shift(5) - 1)
    add_factor("mom_10", df["adj_close"] / grouped["adj_close"].shift(10) - 1)
    add_factor("mom_20", df["adj_close"] / grouped["adj_close"].shift(20) - 1)
    add_factor("rev_5", -df["mom_5"])
    add_factor("rev_20", -df["mom_20"])

    ma5 = _rolling_by_code(df, "adj_close", 5, "mean")
    ma20 = _rolling_by_code(df, "adj_close", 20, "mean")
    add_factor("ma5_ma20", _safe_divide(ma5, ma20) - 1)
    add_factor("close_ma20", _safe_divide(df["adj_close"], ma20) - 1)

    high_120 = _rolling_by_code(df, "adj_close", 120, "max")
    add_factor("high_120_ratio", _safe_divide(df["adj_close"], high_120) - 1)

    # Volatility and risk.
    add_factor("neg_vol_10", -_rolling_by_code(df, "ret_1d", 10, "std"))
    add_factor("neg_vol_20", -_rolling_by_code(df, "ret_1d", 20, "std"))
    add_factor("neg_vol_60", -_rolling_by_code(df, "ret_1d", 60, "std"))

    intraday_range = _safe_divide(df["adj_high"] - df["adj_low"], df["adj_close"])
    df["_tmp_intraday_range"] = intraday_range
    add_factor("neg_range_20", -_rolling_by_code(df, "_tmp_intraday_range", 20, "mean"))

    prev_adj_close = grouped["adj_close"].shift(1)
    true_range = pd.concat(
        [
            df["adj_high"] - df["adj_low"],
            (df["adj_high"] - prev_adj_close).abs(),
            (df["adj_low"] - prev_adj_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["_tmp_true_range"] = true_range
    atr14 = _rolling_by_code(df, "_tmp_true_range", 14, "mean")
    add_factor("neg_atr_14", -_safe_divide(atr14, df["adj_close"]))

    add_factor("neg_maxret_20", -_rolling_by_code(df, "ret_1d", 20, "max"))
    add_factor("minret_20", _rolling_by_code(df, "ret_1d", 20, "min"))
    add_factor("ret_skew_20", _rolling_by_code(df, "ret_1d", 20, "skew"))
    add_factor("neg_ret_kurt_20", -_rolling_by_code(df, "ret_1d", 20, "kurt"))

    # Volume and liquidity.
    volume_ma5 = _rolling_by_code(df, "volume", 5, "mean")
    volume_ma20 = _rolling_by_code(df, "volume", 20, "mean")
    volume_std20 = _rolling_by_code(df, "volume", 20, "std")
    add_factor("vol_ratio_5_20", _safe_divide(volume_ma5, volume_ma20) - 1)

    if has_column("amount"):
        amount_ma5 = _rolling_by_code(df, "amount", 5, "mean")
        amount_ma20 = _rolling_by_code(df, "amount", 20, "mean")
        add_factor("amount_ratio_5_20", _safe_divide(amount_ma5, amount_ma20) - 1)

    if has_column("turnover"):
        turnover_ma5 = _rolling_by_code(df, "turnover", 5, "mean")
        turnover_ma20 = _rolling_by_code(df, "turnover", 20, "mean")
        add_factor("neg_turnover_20", -turnover_ma20)
        add_factor("turnover_change_5_20", _safe_divide(turnover_ma5, turnover_ma20) - 1)
        add_factor("neg_turnover_std_20", -_rolling_by_code(df, "turnover", 20, "std"))

    if has_column("amount"):
        df["_tmp_amihud"] = _safe_divide(df["ret_1d"].abs(), df["amount"])
        add_factor("neg_amihud_20", -_rolling_by_code(df, "_tmp_amihud", 20, "mean"))

    add_factor("volume_zscore_20", _safe_divide(df["volume"] - volume_ma20, volume_std20))

    # Price-volume relationship.
    add_factor("ret_vol_corr_20", _rolling_corr_by_code(df, "ret_1d", "volume", 20))

    if has_column("turnover"):
        add_factor("ret_turn_corr_20", _rolling_corr_by_code(df, "ret_1d", "turnover", 20))

    add_factor("price_vol_corr_20", _rolling_corr_by_code(df, "adj_close", "volume", 20))

    if has_column("amount"):
        df["vwap"] = _safe_divide(df["amount"], df["volume"])
        add_factor("vwap_deviation", _safe_divide(df["adj_close"], df["vwap"]) - 1)

    obv_step = np.sign(df["ret_1d"].fillna(0.0)) * df["volume"].fillna(0.0)
    df["_tmp_obv"] = obv_step.groupby(df["code"], sort=False).cumsum()
    add_factor("obv_slope_20", _rolling_slope_by_code(df, "_tmp_obv", 20))

    df["_tmp_ret_volume"] = df["ret_1d"] * df["volume"]
    ret_volume_sum20 = _rolling_by_code(df, "_tmp_ret_volume", 20, "sum")
    volume_sum20 = _rolling_by_code(df, "volume", 20, "sum")
    add_factor("volume_weighted_ret_20", _safe_divide(ret_volume_sum20, volume_sum20))

    # Intraday structure.
    add_factor("intraday_ret", _safe_divide(df["adj_close"], df["adj_open"]) - 1)

    if "pre_close" in df.columns:
        if "adj_factor" in df.columns:
            pre_close_adj = df["pre_close"] * df["adj_factor"]
        else:
            pre_close_adj = df["pre_close"]
    else:
        _log_warning("缺少 pre_close，overnight_gap 使用前一日 adj_close 近似。")
        pre_close_adj = grouped["adj_close"].shift(1)
    add_factor("overnight_gap", _safe_divide(df["adj_open"], pre_close_adj) - 1)

    high_low_range = df["adj_high"] - df["adj_low"]
    add_factor("close_position", _safe_divide(df["adj_close"] - df["adj_low"], high_low_range))
    add_factor(
        "upper_shadow",
        _safe_divide(df["adj_high"] - np.maximum(df["adj_open"], df["adj_close"]), df["adj_close"]),
    )
    add_factor(
        "lower_shadow",
        _safe_divide(np.minimum(df["adj_open"], df["adj_close"]) - df["adj_low"], df["adj_close"]),
    )
    add_factor("body_strength", _safe_divide(df["adj_close"] - df["adj_open"], high_low_range))

    factor_cols = list(dict.fromkeys(factor_cols))
    if specs is not None:
        requested = {spec.name for spec in specs}
        factor_cols = [name for name in factor_cols if name in requested]
    df[factor_cols] = df[factor_cols].replace([np.inf, -np.inf], np.nan)
    tmp_cols = [column for column in df.columns if column.startswith("_tmp_")]
    df = df.drop(columns=tmp_cols)

    factor_path = config.tables_dir / "factors_raw.parquet"
    df.to_parquet(factor_path, index=False)
    _save_factor_definitions(factor_cols, config)

    logger.info(
        "Computed %s raw price-volume factors. Raw factors saved to %s. These factors are not lagged yet.",
        len(factor_cols),
        factor_path,
    )
    return df, factor_cols
