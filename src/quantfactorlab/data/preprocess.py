"""Daily-bar normalization, return labels, and tradable-universe filters."""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from quantfactorlab.config import Config, FieldMap, Frequency, REQUIRED_FIELDS
from quantfactorlab.data.loader import normalize_raw_columns


def _log_warning(message: str) -> None:
    """Log and emit a runtime warning for data-quality fallbacks."""

    logging.getLogger("alpha_coursework").warning(message)
    warnings.warn(message, RuntimeWarning, stacklevel=2)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Vectorized division that returns NaN for zero or missing denominators."""

    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


def _coerce_standard_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce standard market-data columns to stable dtypes."""

    out = df.copy()
    if "date" not in out.columns:
        raise ValueError("行情表缺少 date 列。")
    if "code" not in out.columns:
        raise ValueError("行情表缺少 code 列。")

    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    if out["date"].isna().any():
        bad_count = int(out["date"].isna().sum())
        raise ValueError(f"date 列存在 {bad_count} 个无法转换为 datetime 的值。")

    code = out["code"].astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    numeric_code = code.str.fullmatch(r"\d{1,6}", na=False)
    code.loc[numeric_code] = code.loc[numeric_code].str.zfill(6)
    out["code"] = code.astype(str)

    numeric_columns = [
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "volume",
        "amount",
        "turnover",
        "adj_factor",
        "market_cap",
        "limit_up",
        "limit_down",
        "vwap",
        "trade_num",
    ]
    for column in numeric_columns:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")

    if "list_date" in out.columns:
        out["list_date"] = pd.to_datetime(out["list_date"], errors="coerce")

    return out


def _coerce_bool_flag(series: pd.Series, field_name: str) -> pd.Series:
    """Convert common numeric/string flags such as ST/suspend into booleans."""

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).ne(0)

    text = series.astype("string").str.strip().str.lower()
    true_tokens = {
        "1",
        "true",
        "t",
        "yes",
        "y",
        "是",
        "停牌",
        "suspend",
        "suspended",
        "st",
        "*st",
        "sst",
    }
    false_tokens = {
        "0",
        "false",
        "f",
        "no",
        "n",
        "否",
        "正常",
        "nan",
        "none",
        "",
        "<na>",
    }
    result = text.isin(true_tokens)

    if field_name == "is_st":
        result = result | text.str.contains("st", na=False)

    unknown = ~(text.isin(true_tokens) | text.isin(false_tokens) | text.isna())
    if unknown.any():
        logging.getLogger("alpha_coursework").info(
            "%s 字段存在无法识别的标记值，将按 False 处理，示例: %s",
            field_name,
            text.loc[unknown].dropna().unique()[:5].tolist(),
        )
    return result.fillna(False).astype(bool)


def _ensure_panel_index(obj: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Return an object indexed by (date, code), preserving columns/values."""

    if isinstance(obj.index, pd.MultiIndex) and {"date", "code"}.issubset(set(obj.index.names)):
        out = obj.copy()
        if out.index.names[:2] != ["date", "code"]:
            out = out.reorder_levels(["date", "code"] + [n for n in out.index.names if n not in {"date", "code"}])
        return out.sort_index()

    if isinstance(obj, pd.DataFrame) and {"date", "code"}.issubset(obj.columns):
        out = obj.copy()
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
        out["code"] = out["code"].astype(str)
        return out.set_index(["date", "code"]).sort_index()

    raise ValueError("对象必须包含 date/code 列，或使用名为 date/code 的 MultiIndex。")


def infer_input_frequency(raw: pd.DataFrame, config: Config) -> Frequency:
    """Infer whether input data is daily or intraday.

    Inputs:
        raw: Normalized raw DataFrame.
        config: User preference, if not "auto".

    Outputs:
        "daily" or "intraday".
    """

    if config.input_frequency in {"daily", "intraday"}:
        return config.input_frequency

    if "time" in raw.columns:
        return "intraday"

    if {"date", "code"}.issubset(raw.columns):
        duplicated_rows = raw.duplicated(["date", "code"]).mean()
        if duplicated_rows > 0:
            return "intraday"

    return "daily"


def aggregate_intraday_to_daily(raw: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Aggregate intraday bars to daily OHLCV when daily data is unavailable.

    Inputs:
        raw: Normalized intraday panel with date/time/symbol and OHLCV fields.
        config: Date range and cache settings.

    Outputs:
        Daily panel indexed or columned by date/symbol with open, high, low,
        close, pre_close, volume, amount, vwap, and trade_num when possible.
    """

    logger = logging.getLogger("alpha_coursework")
    required = {"date", "code", "open", "high", "low", "close", "volume"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"分钟聚合为日频前缺少必要列: {missing}")

    df = _coerce_standard_columns(raw)
    df["_trade_date"] = df["date"].dt.normalize()
    if "time" in df.columns:
        df["_bar_order"] = df["time"]
    else:
        df["_bar_order"] = df["date"]

    df = df.sort_values(["code", "_trade_date", "_bar_order"]).copy()
    group_keys = ["_trade_date", "code"]
    grouped = df.groupby(group_keys, sort=True, dropna=False)

    daily = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    ).reset_index()
    daily = daily.rename(columns={"_trade_date": "date"})

    if "pre_close" in df.columns:
        daily["pre_close"] = grouped["pre_close"].first().to_numpy()
    if "amount" in df.columns:
        daily["amount"] = grouped["amount"].sum().to_numpy()
    if "turnover" in df.columns:
        daily["turnover"] = grouped["turnover"].last().to_numpy()
    if "adj_factor" in df.columns:
        daily["adj_factor"] = grouped["adj_factor"].last().to_numpy()
    if "market_cap" in df.columns:
        daily["market_cap"] = grouped["market_cap"].last().to_numpy()
    if "industry" in df.columns:
        daily["industry"] = grouped["industry"].last().to_numpy()
    if "is_st" in df.columns:
        daily["is_st"] = grouped["is_st"].last().to_numpy()
    if "is_suspended" in df.columns:
        daily["is_suspended"] = grouped["is_suspended"].max().to_numpy()
    if "list_date" in df.columns:
        daily["list_date"] = grouped["list_date"].first().to_numpy()
    if "limit_up" in df.columns:
        daily["limit_up"] = grouped["limit_up"].last().to_numpy()
    if "limit_down" in df.columns:
        daily["limit_down"] = grouped["limit_down"].last().to_numpy()
    if "trade_num" in df.columns:
        daily["trade_num"] = grouped["trade_num"].sum().to_numpy()

    if "amount" in daily.columns:
        daily["vwap"] = _safe_divide(daily["amount"], daily["volume"])
    elif "vwap" in df.columns:
        daily["vwap"] = grouped["vwap"].last().to_numpy()

    logger.info(
        "Aggregated intraday data to daily panel: raw_shape=%s, daily_shape=%s",
        raw.shape,
        daily.shape,
    )
    return daily.sort_values(["code", "date"]).reset_index(drop=True)


def preprocess_daily_data(raw: pd.DataFrame, field_map: FieldMap, config: Config) -> pd.DataFrame:
    """Create a clean daily price-volume panel.

    Inputs:
        raw: Raw or normalized data loaded from local files.
        field_map: Field mapping from local schema.
        config: Research date limits and frequency settings.

    Outputs:
        Daily DataFrame with a unique (date, symbol) key and canonical columns.
    """

    logger = logging.getLogger("alpha_coursework")
    standard_required = set(REQUIRED_FIELDS).issubset(raw.columns)
    daily = _coerce_standard_columns(raw) if standard_required else normalize_raw_columns(raw, field_map)

    start = pd.Timestamp(config.start_date)
    end = pd.Timestamp(config.end_date)
    daily = daily.loc[daily["date"].between(start, end)].copy()

    frequency = infer_input_frequency(daily, config)
    logger.info("Inferred input frequency: %s", frequency)
    if frequency == "intraday":
        daily = aggregate_intraday_to_daily(daily, config)
        daily = daily.loc[daily["date"].between(start, end)].copy()
    else:
        daily["date"] = daily["date"].dt.normalize()
        daily = daily.sort_values(["code", "date"]).drop_duplicates(["date", "code"], keep="last")

    missing_required = [
        column for column in ("date", "code", "open", "high", "low", "close", "volume") if column not in daily.columns
    ]
    if missing_required:
        raise ValueError(f"预处理需要至少包含 date/code/open/high/low/close/volume，缺少: {missing_required}")

    daily = _coerce_standard_columns(daily)
    daily = daily.sort_values(["code", "date"]).reset_index(drop=True)

    if "adj_factor" in daily.columns:
        logger.info("Using adj_factor to calculate adjusted prices.")
        factor = daily["adj_factor"]
    else:
        logger.info("No adj_factor found; adjusted prices equal raw prices.")
        factor = pd.Series(1.0, index=daily.index)

    daily["adj_close"] = daily["close"] * factor
    daily["adj_open"] = daily["open"] * factor
    daily["adj_high"] = daily["high"] * factor
    daily["adj_low"] = daily["low"] * factor

    grouped = daily.groupby("code", sort=False)
    daily["ret_1d"] = grouped["adj_close"].pct_change()
    daily["label_ret_fwd1"] = grouped["adj_close"].shift(-1) / daily["adj_close"] - 1

    if "pre_close" in daily.columns:
        pre_close_for_calc = daily["pre_close"]
    else:
        _log_warning("缺少 pre_close，使用同一股票前一日 close 近似昨收价。")
        pre_close_for_calc = grouped["close"].shift(1)
        daily["pre_close"] = pre_close_for_calc

    daily["overnight_ret"] = _safe_divide(daily["open"], pre_close_for_calc) - 1
    daily["intraday_ret"] = _safe_divide(daily["close"], daily["open"]) - 1

    price_columns = ["open", "high", "low", "close", "adj_open", "adj_high", "adj_low", "adj_close"]
    daily["is_valid_price"] = daily[price_columns].gt(0).all(axis=1)
    daily["is_valid_volume"] = daily["volume"].gt(0)

    if "amount" in daily.columns:
        daily["is_valid_amount"] = daily["amount"].gt(0)
    else:
        _log_warning("缺少 amount，is_valid_amount 默认设为 True。")
        daily["is_valid_amount"] = True

    if "list_date" in daily.columns:
        daily["is_new_stock"] = (daily["date"] - daily["list_date"]).dt.days < config.min_listing_days
        daily["is_new_stock"] = daily["is_new_stock"].fillna(False)
    else:
        _log_warning("缺少 list_date，无法识别上市未满 60 日样本，is_new_stock 默认设为 False。")
        daily["is_new_stock"] = False

    if {"limit_up", "limit_down"}.issubset(daily.columns):
        daily["is_limit_up"] = daily["close"] >= daily["limit_up"] * 0.999
        daily["is_limit_down"] = daily["close"] <= daily["limit_down"] * 1.001
    else:
        _log_warning("缺少 limit_up/limit_down，使用 ret_1d >= 0.095 或 <= -0.095 近似涨跌停。")
        daily["is_limit_up"] = daily["ret_1d"] >= 0.095
        daily["is_limit_down"] = daily["ret_1d"] <= -0.095

    if "is_suspended" in daily.columns:
        daily["is_suspended"] = _coerce_bool_flag(daily["is_suspended"], "is_suspended")
    else:
        _log_warning("缺少 is_suspended，默认不剔除停牌样本。")
        daily["is_suspended"] = False

    if "is_st" in daily.columns:
        daily["is_st"] = _coerce_bool_flag(daily["is_st"], "is_st")
    else:
        _log_warning("缺少 is_st，默认不剔除 ST 样本。")
        daily["is_st"] = False

    daily["is_tradable"] = (
        daily["is_valid_price"]
        & daily["is_valid_volume"]
        & daily["is_valid_amount"]
        & ~daily["is_suspended"]
        & ~daily["is_st"]
        & ~daily["is_new_stock"]
    )

    logger.info(
        "Preprocessed daily panel: rows=%s, codes=%s, dates=%s, tradable_ratio=%.4f",
        len(daily),
        daily["code"].nunique(),
        daily["date"].nunique(),
        float(daily["is_tradable"].mean()) if len(daily) else np.nan,
    )
    return daily.sort_values(["code", "date"]).reset_index(drop=True)


def build_trading_calendar(daily: pd.DataFrame) -> pd.DatetimeIndex:
    """Build the trading calendar observed in local data.

    Inputs:
        daily: Clean daily panel with date column/index.

    Outputs:
        Sorted DatetimeIndex of trading dates in the research universe.
    """

    if "date" not in daily.columns:
        if isinstance(daily.index, pd.MultiIndex) and "date" in daily.index.names:
            dates = daily.index.get_level_values("date")
        else:
            raise ValueError("构建交易日历需要 date 列或 date 索引层。")
    else:
        dates = daily["date"]
    return pd.DatetimeIndex(pd.to_datetime(pd.Series(dates).dropna().unique())).sort_values()


def build_sample_filter(daily: pd.DataFrame, config: Config) -> pd.Series:
    """Create the investable-universe mask.

    Inputs:
        daily: Clean daily panel with canonical fields.
        config: Minimum listing age and filter thresholds.

    Outputs:
        Boolean Series aligned to daily rows or (date, symbol) index. True means
        the sample is eligible for factor evaluation, training, and backtesting.

    Filters expected later:
        - not suspended or zero-volume/zero-amount
        - not ST when ST flag is available
        - listed for at least 60 trading days
        - not limit-up/limit-down when limit data or pre_close rules permit
    """

    logger = logging.getLogger("alpha_coursework")
    if "is_tradable" not in daily.columns:
        logger.info("is_tradable not found; running preprocess_daily_data-derived filter logic on input.")
        temp = daily.copy()
        if "is_valid_price" not in temp.columns:
            temp["is_valid_price"] = temp[["open", "high", "low", "close"]].gt(0).all(axis=1)
        if "is_valid_volume" not in temp.columns:
            temp["is_valid_volume"] = temp["volume"].gt(0)
        if "is_valid_amount" not in temp.columns:
            temp["is_valid_amount"] = temp["amount"].gt(0) if "amount" in temp.columns else True
        if "is_suspended" not in temp.columns:
            _log_warning("缺少 is_suspended，build_sample_filter 默认不剔除停牌样本。")
            temp["is_suspended"] = False
        if "is_st" not in temp.columns:
            _log_warning("缺少 is_st，build_sample_filter 默认不剔除 ST 样本。")
            temp["is_st"] = False
        if "is_new_stock" not in temp.columns:
            temp["is_new_stock"] = False
        tradable = (
            temp["is_valid_price"]
            & temp["is_valid_volume"]
            & temp["is_valid_amount"]
            & ~_coerce_bool_flag(temp["is_suspended"], "is_suspended")
            & ~_coerce_bool_flag(temp["is_st"], "is_st")
            & ~temp["is_new_stock"].astype(bool)
        )
    else:
        tradable = daily["is_tradable"].astype(bool)

    index = pd.MultiIndex.from_frame(daily[["date", "code"]])
    return pd.Series(tradable.to_numpy(), index=index, name="is_tradable")
