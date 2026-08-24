"""
A-share price-volume multi-factor Alpha model skeleton.

Coursework scope:
- Use local A-share price/volume data between 2010-01-01 and 2018-12-31.
- Inspect local data schema first; do not assume fixed column names.
- Build 20+ price-volume factors, single-factor 20-group backtests, and
  multi-factor models with strict one-trading-day factor lag.

The script is self-contained: it can inspect local schemas, use local daily
market data as the primary research source, optionally fill coverage with
Tushare Pro only when explicitly enabled, compute lagged factors, run 20-group
backtests, train multi-factor models, and generate report materials.
"""

from __future__ import annotations

import argparse
import html
import importlib.util
import json
import logging
import os
import re
import shutil
import time
import warnings
import zipfile
from collections.abc import Mapping as MappingABC
from dataclasses import asdict, replace
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence, Union

import numpy as np
import pandas as pd


# =============================================================================
# Configuration
# =============================================================================


DateLike = Union[str, pd.Timestamp]
PanelIndex = pd.MultiIndex
Frequency = Literal["auto", "daily", "intraday"]
FileRole = Literal["market_daily", "market_intraday", "market_cap", "industry", "stock_info", "unknown"]
ModelName = Literal["best_single_factor", "equal_weight", "ridge", "nonlinear"]
TargetMode = Literal["excess_return", "cross_section_zscore"]


PROJECT_ROOT = Path(__file__).resolve().parent

# 修改这里即可切换本地数据目录，例如：
# DATA_DIR = "./data/raw"
DATA_DIR = "./量化课程数据/data"
OUTPUT_DIR = "./output"

SUPPORTED_FILE_SUFFIXES = (".csv", ".xlsx", ".xls", ".parquet", ".pkl", ".pickle", ".feather")


def _resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a user-configured path relative to this script."""

    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _is_relative_to(path: Path, parent: Path) -> bool:
    """Backport-friendly Path.is_relative_to helper."""

    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


@dataclass(frozen=True)
class Config:
    """Global runtime configuration.

    Inputs:
        Values are usually created by `make_config` and optionally overridden
        by command-line arguments.

    Outputs:
        An immutable configuration object passed through the whole pipeline.
    """

    project_root: Path = PROJECT_ROOT
    data_root: Path = _resolve_project_path(DATA_DIR)
    output_dir: Path = _resolve_project_path(OUTPUT_DIR)
    cache_dir: Path = output_dir / "cache"
    figure_dir: Path = output_dir / "figures"
    tables_dir: Path = output_dir / "tables"
    csv_dir: Path = output_dir / "tables"
    log_dir: Path = output_dir / "logs"

    start_date: str = "2010-01-01"
    end_date: str = "2018-12-31"
    train_start: str = "2010-01-01"
    train_end: str = "2015-12-31"
    valid_start: str = "2016-01-01"
    valid_end: str = "2016-12-31"
    test_start: str = "2017-01-01"
    test_end: str = "2018-12-31"

    input_frequency: Frequency = "auto"
    include_intraday: bool = False
    preferred_data_subdir: str | None = None
    exclude_dir_keywords: tuple[str, ...] = ("bar1m", "1m", "minute", "分钟")
    file_globs: tuple[str, ...] = (
        "**/*.csv",
        "**/*.xlsx",
        "**/*.xls",
        "**/*.parquet",
        "**/*.pkl",
        "**/*.pickle",
        "**/*.feather",
    )
    file_date_format: str = "%Y-%m-%d"

    n_groups: int = 20
    factor_lag_days: int = 1
    label_horizon_days: int = 1
    min_listing_days: int = 60
    annualization_days: int = 252

    winsor_lower: float = 0.01
    winsor_upper: float = 0.99
    min_cross_section_count: int = 100
    min_factor_cross_section_count: int = 50
    random_state: int = 42
    n_jobs: int = -1

    model_target_mode: TargetMode = "excess_return"
    min_model_feature_non_null_ratio: float = 0.8
    ridge_alpha_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
    nonlinear_param_grid: Mapping[str, Sequence[Any]] = field(
        default_factory=lambda: {
            "max_iter": (200,),
            "learning_rate": (0.03, 0.05),
            "max_leaf_nodes": (31, 63),
        }
    )
    auto_download_tushare: bool = False
    strict_data_range: bool = False
    tushare_token: str | None = field(
        default_factory=lambda: os.environ.get("TUSHARE_TOKEN") or os.environ.get("TUSHARE_PRO_TOKEN")
    )
    tushare_sleep_seconds: float = 0.25
    tushare_retry_count: int = 3
    run_example_backtest: bool = False


@dataclass(frozen=True)
class FieldMap:
    """Canonical mapping from raw data columns to standard names.

    Inputs:
        Produced by `infer_field_map` after inspecting real local data columns.

    Outputs:
        Used by normalization, filtering, factor calculation, and labeling.
        A field may be None when unavailable and not strictly required.
    """

    date: str | None = None
    time: str | None = None
    code: str | None = None
    symbol: str | None = None
    open: str | None = None
    high: str | None = None
    low: str | None = None
    close: str | None = None
    pre_close: str | None = None
    volume: str | None = None
    amount: str | None = None
    turnover: str | None = None
    vwap: str | None = None
    trade_num: str | None = None
    adj_factor: str | None = None
    market_cap: str | None = None
    industry: str | None = None
    is_st: str | None = None
    is_suspended: str | None = None
    is_paused: str | None = None
    list_date: str | None = None
    limit_up: str | None = None
    limit_down: str | None = None
    upper_limit: str | None = None
    lower_limit: str | None = None


@dataclass(frozen=True)
class FactorSpec:
    """Metadata for one price-volume factor.

    Inputs:
        `required_fields` names canonical daily columns needed by the factor.

    Outputs:
        A registry entry consumed by `compute_price_volume_factors`.
    """

    name: str
    family: str
    lookback: int
    required_fields: tuple[str, ...]
    direction: Literal["higher_better", "lower_better", "unknown"] = "unknown"
    description: str = ""


@dataclass(frozen=True)
class BacktestResult:
    """Container for one single-factor or model-score backtest.

    Inputs:
        Returned by `run_group_backtest`.

    Outputs:
        Passed to metrics, plotting, and CSV export modules.
    """

    name: str
    group_returns: pd.DataFrame
    benchmark_returns: pd.Series
    excess_returns: pd.DataFrame
    cumulative_excess: pd.DataFrame
    top_bottom_returns: pd.Series
    metrics: pd.Series


@dataclass(frozen=True)
class ModelResult:
    """Container for a trained multi-factor model and its predictions.

    Inputs:
        Returned by model training functions.

    Outputs:
        Used to create test-set score panels and model comparison backtests.
    """

    name: ModelName
    estimator: Any
    selected_params: Mapping[str, Any]
    valid_metrics: pd.Series
    train_scores: pd.Series
    valid_scores: pd.Series
    test_scores: pd.Series


FIELD_CANDIDATES: Mapping[str, tuple[str, ...]] = {
    "date": ("date", "trade_date", "trading_date", "tradingday", "datetime", "交易日期"),
    "time": ("time", "bar_time", "minute", "timestamp", "交易时间"),
    "code": ("code", "ticker", "symbol", "stock_code", "sec_id", "ts_code", "secucode", "证券代码"),
    "open": ("open", "open_price", "openprice", "开盘价"),
    "high": ("high", "high_price", "highprice", "最高价"),
    "low": ("low", "low_price", "lowprice", "最低价"),
    "close": ("close", "close_price", "closeprice", "收盘价"),
    "pre_close": ("pre_close", "prev_close", "prevcloseprice", "precloseprice", "昨收价"),
    "volume": ("volume", "vol", "tradingvolumes", "tradingvolume", "成交量"),
    "amount": ("amount", "turnover_value", "turnovervalue", "成交额"),
    "turnover": ("turnover", "turnover_rate", "换手率"),
    "adj_factor": ("adj_factor", "复权因子"),
    "market_cap": ("market_cap", "mkt_cap", "total_mv", "circ_mv", "tot_cap", "total_cap", "freefloata", "总市值", "流通市值"),
    "industry": ("industry", "申万行业", "industry_name", "tag"),
    "is_st": ("is_st", "st", "ptflag", "PTFlag", "是否ST"),
    "is_suspended": ("is_suspended", "suspend", "停牌"),
    "list_date": ("list_date", "ipo_date", "上市日期"),
    "limit_up": ("limit_up", "up_limit", "涨停价"),
    "limit_down": ("limit_down", "down_limit", "跌停价"),
    "vwap": ("vwap", "avg_price", "均价"),
    "trade_num": ("trade_num", "num_trades", "trades", "transactions", "成交笔数"),
    "effective_date": ("effective_date", "eff_date", "生效日期"),
    "ann_date": ("ann_date", "announce_date", "announcement_date", "infopubldate", "公告日"),
    "name": ("name", "stock_name", "sec_name", "证券简称", "股票简称", "名称"),
}

REQUIRED_FIELDS = ("date", "code", "close", "volume")
OPTIONAL_FIELDS = (
    "open",
    "high",
    "low",
    "pre_close",
    "amount",
    "turnover",
    "adj_factor",
    "market_cap",
    "industry",
    "is_st",
    "is_suspended",
    "list_date",
    "limit_up",
    "limit_down",
)

STANDARD_RENAME_FIELDS = (
    "date",
    "time",
    "code",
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
    "industry",
    "is_st",
    "is_suspended",
    "list_date",
    "limit_up",
    "limit_down",
    "vwap",
    "trade_num",
    "effective_date",
    "ann_date",
    "name",
)


def _normalise_column_name(name: object) -> str:
    """Normalize column names for alias matching while preserving Chinese text."""

    text = str(name).strip().lower()
    return re.sub(r"[\s_\-./\\()（）\[\]【】]+", "", text)


def _json_dumps(value: Any) -> str:
    """Dump values into UTF-8 JSON that is stable inside CSV cells."""

    return json.dumps(value, ensure_ascii=False, default=str)


def _extract_file_date(path: Path) -> pd.Timestamp | pd.NaT:
    """Infer a trading date from a filename such as 2018-01-02.parquet."""

    stem = path.stem
    match = re.search(r"(20\d{2})[-_]?([01]\d)[-_]?([0-3]\d)", stem)
    if not match:
        return pd.NaT
    year, month, day = match.groups()
    return pd.to_datetime(f"{year}-{month}-{day}", errors="coerce")


def _extract_file_date_range(path: Path) -> tuple[pd.Timestamp | pd.NaT, pd.Timestamp | pd.NaT]:
    """Infer start/end dates from filenames that may contain one or two dates."""

    matches = re.findall(r"(20\d{2})[-_]?([01]\d)[-_]?([0-3]\d)", path.stem)
    if matches:
        dates = [
            pd.to_datetime(f"{year}-{month}-{day}", errors="coerce")
            for year, month, day in matches
        ]
        dates = [date for date in dates if pd.notna(date)]
        if dates:
            return min(dates), max(dates)

    year_matches = re.findall(r"(?<!\d)(20\d{2})(?!\d)", path.stem)
    years = [int(year) for year in year_matches]
    if years:
        start_year = min(years)
        end_year = max(years)
        return pd.Timestamp(f"{start_year}-01-01"), pd.Timestamp(f"{end_year}-12-31")
    return pd.NaT, pd.NaT


def _candidate_by_alias(columns: Sequence[object], standard_field: str) -> list[str]:
    """Return columns whose names match aliases for a standard field."""

    aliases = FIELD_CANDIDATES.get(standard_field, ())
    alias_exact = {str(alias).strip().lower() for alias in aliases}
    alias_normalised = {_normalise_column_name(alias) for alias in aliases}
    matches: list[str] = []

    for column in columns:
        column_text = str(column).strip()
        lower = column_text.lower()
        normalised = _normalise_column_name(column_text)
        if lower in alias_exact or normalised in alias_normalised:
            matches.append(column_text)
    return matches


def _looks_like_date_series(series: pd.Series) -> bool:
    """Heuristically identify date columns when aliases are not informative."""

    if pd.api.types.is_timedelta64_dtype(series):
        return False
    if pd.api.types.is_datetime64_any_dtype(series):
        return True

    sample = series.dropna().head(200)
    if sample.empty:
        return False

    text = sample.astype(str).str.strip()
    compact = text.str.replace(r"[-/.\s]", "", regex=True)

    if compact.str.fullmatch(r"\d+", na=False).mean() >= 0.8:
        numeric = pd.to_numeric(compact, errors="coerce")
        yyyymmdd = compact.str.fullmatch(r"(19|20)\d{6}", na=False)
        excel_serial = numeric.between(20_000, 80_000)
        if (yyyymmdd | excel_serial).mean() < 0.8:
            return False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(text, errors="coerce")
    valid = parsed.notna()
    if valid.mean() < 0.8:
        return False
    years = parsed.loc[valid].dt.year
    return bool(years.between(1990, 2100).mean() >= 0.8)


def _parse_date_series_for_coverage(series: pd.Series) -> pd.Series:
    """Parse a date-like series for content-based coverage checks."""

    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = pd.to_datetime(series, errors="coerce")
    else:
        text = series.astype("string").str.strip()
        compact = text.str.replace(r"[-/.\s]", "", regex=True)
        yyyymmdd = compact.str.fullmatch(r"(19|20)\d{6}", na=False)
        parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
        if yyyymmdd.any():
            parsed.loc[yyyymmdd] = pd.to_datetime(compact.loc[yyyymmdd], format="%Y%m%d", errors="coerce")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fallback = pd.to_datetime(text, errors="coerce")
        parsed = parsed.fillna(fallback)

    parsed = pd.to_datetime(parsed, errors="coerce")
    valid_year = parsed.dt.year.between(1990, 2100)
    return parsed.where(valid_year)


def _looks_like_code_series(series: pd.Series) -> bool:
    """Heuristically identify A-share security code columns."""

    sample = series.dropna().head(500)
    if sample.empty:
        return False

    text = sample.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    pattern = r"^(\d{6}|\d{6}\.(SH|SZ|BJ|SS)|[A-Z]{0,4}\d{6})$"
    return bool(text.str.upper().str.match(pattern).mean() >= 0.8)


def find_candidate_columns(df: pd.DataFrame, standard_field: Literal["date", "code"]) -> list[str]:
    """Find likely date or stock-code columns for data-dictionary output."""

    candidates = _candidate_by_alias(df.columns, standard_field)
    for column in df.columns:
        column_text = str(column).strip()
        if column_text in candidates:
            continue
        if standard_field == "date" and _looks_like_date_series(df[column]):
            candidates.append(column_text)
        elif standard_field == "code" and _looks_like_code_series(df[column]):
            candidates.append(column_text)
    return candidates


def _field_map_from_mapping(mapping: Mapping[str, str]) -> FieldMap:
    """Convert a standard-field dictionary to FieldMap with compatibility fields."""

    return FieldMap(
        date=mapping.get("date"),
        time=mapping.get("time"),
        code=mapping.get("code"),
        symbol=mapping.get("code"),
        open=mapping.get("open"),
        high=mapping.get("high"),
        low=mapping.get("low"),
        close=mapping.get("close"),
        pre_close=mapping.get("pre_close"),
        volume=mapping.get("volume"),
        amount=mapping.get("amount"),
        turnover=mapping.get("turnover"),
        vwap=mapping.get("vwap"),
        trade_num=mapping.get("trade_num"),
        adj_factor=mapping.get("adj_factor"),
        market_cap=mapping.get("market_cap"),
        industry=mapping.get("industry"),
        is_st=mapping.get("is_st"),
        is_suspended=mapping.get("is_suspended"),
        is_paused=mapping.get("is_suspended"),
        list_date=mapping.get("list_date"),
        limit_up=mapping.get("limit_up"),
        limit_down=mapping.get("limit_down"),
        upper_limit=mapping.get("limit_up"),
        lower_limit=mapping.get("limit_down"),
    )


# =============================================================================
# Logging
# =============================================================================


def setup_logging(config: Config) -> logging.Logger:
    """Create console/file loggers.

    Inputs:
        config: Runtime paths and log directory.

    Outputs:
        A configured logger named "alpha_coursework".
    """

    ensure_output_dirs(config)
    logger = logging.getLogger("alpha_coursework")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(config.log_dir / "data_io.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


# =============================================================================
# Data Reading
# =============================================================================


def make_config(args: argparse.Namespace | None = None) -> Config:
    """Build the project configuration.

    Inputs:
        args: Optional parsed CLI arguments such as data_root or output_dir.

    Outputs:
        Config with normalized Path fields and assignment date ranges.
    """

    if args is None:
        return Config()

    data_root = _resolve_project_path(getattr(args, "data_dir", DATA_DIR))
    output_dir = _resolve_project_path(getattr(args, "output_dir", OUTPUT_DIR))
    return Config(
        data_root=data_root,
        output_dir=output_dir,
        cache_dir=output_dir / "cache",
        figure_dir=output_dir / "figures",
        tables_dir=output_dir / "tables",
        csv_dir=output_dir / "tables",
        log_dir=output_dir / "logs",
        start_date=getattr(args, "start_date", "2010-01-01"),
        end_date=getattr(args, "end_date", "2018-12-31"),
        include_intraday=bool(getattr(args, "include_intraday", False)),
        preferred_data_subdir=getattr(args, "preferred_data_subdir", None),
        auto_download_tushare=(
            bool(getattr(args, "auto_download_tushare", False))
            and not bool(getattr(args, "no_auto_download_tushare", False))
        ),
        strict_data_range=getattr(args, "strict_data_range", False),
        run_example_backtest=bool(getattr(args, "run_example_backtest", False)),
        tushare_token=(
            getattr(args, "tushare_token", None)
            or os.environ.get("TUSHARE_TOKEN")
            or os.environ.get("TUSHARE_PRO_TOKEN")
        ),
        tushare_sleep_seconds=getattr(args, "tushare_sleep_seconds", 0.25),
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line options.

    Inputs:
        None; reads from sys.argv.

    Outputs:
        Namespace containing optional data/output/date overrides.
    """

    parser = argparse.ArgumentParser(description="Inspect local A-share market data schema.")
    parser.add_argument("--data-dir", default=DATA_DIR, help="本地数据目录，例如 ./data/raw")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="输出目录，默认 ./output")
    parser.add_argument("--start-date", default="2010-01-01", help="研究起始日期")
    parser.add_argument("--end-date", default="2018-12-31", help="研究结束日期")
    parser.add_argument(
        "--include-intraday",
        action="store_true",
        help="允许扫描分钟级或 intraday 目录；默认排除 bar1m/1m/minute/分钟 等路径。",
    )
    parser.add_argument(
        "--preferred-data-subdir",
        default=None,
        help='优先扫描 DATA_DIR 下的指定子目录，例如 "日行情"；传入后只扫描该子目录。',
    )
    parser.add_argument(
        "--max-inspect-files",
        type=int,
        default=None,
        help="最多扫描多少个文件生成数据字典；默认扫描全部文件。",
    )
    parser.add_argument(
        "--max-load-files",
        type=int,
        default=-1,
        help=(
            "main 中最多读取多少个文件；0 表示只生成数据字典/报告素材，-1 表示读取全部。"
            "调试时可设为较小数值。"
        ),
    )
    parser.add_argument(
        "--tushare-token",
        default=None,
        help="Tushare Pro token；也可通过环境变量 TUSHARE_TOKEN 或 TUSHARE_PRO_TOKEN 提供。",
    )
    parser.add_argument(
        "--auto-download-tushare",
        action="store_true",
        help="显式允许在本地真实日期覆盖不足时使用 Tushare Pro 补齐数据；默认不启用。",
    )
    parser.add_argument(
        "--no-auto-download-tushare",
        action="store_true",
        help="禁用 Tushare 补数；这是默认行为，保留该参数便于正式运行命令中明确声明。",
    )
    parser.add_argument(
        "--strict-data-range",
        action="store_true",
        help="如果最终数据文件日期不能覆盖 start-date 到 end-date，则直接报错。",
    )
    parser.add_argument(
        "--tushare-sleep-seconds",
        type=float,
        default=0.25,
        help="Tushare 请求之间的等待秒数，用于降低限频风险。",
    )
    parser.add_argument(
        "--run-example-backtest",
        action="store_true",
        help="显式运行验证集诊断用 example_factor 回测；默认不运行，且该结果不用于训练、筛选或测试比较。",
    )
    return parser.parse_args()


def ensure_output_dirs(config: Config) -> None:
    """Create all required output subdirectories.

    Inputs:
        config: Directory configuration.

    Outputs:
        None. Creates output, cache, figure, csv, and log directories.
    """

    for directory in (
        config.output_dir,
        config.cache_dir,
        config.figure_dir,
        config.tables_dir,
        config.csv_dir,
        config.log_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def discover_data_files(config: Config) -> pd.DataFrame:
    """Discover local market-data files.

    Inputs:
        config: data_root, file_globs, and date parsing rules.

    Outputs:
        DataFrame with at least:
        - path: absolute file path
        - suffix: file extension
        - file_date: date inferred from filename when possible
        - size_bytes: file size
        - inferred_frequency: daily/intraday/unknown
    """

    empty_columns = [
        "path",
        "relative_path",
        "file_name",
        "suffix",
        "file_date",
        "file_start_date",
        "file_end_date",
        "size_bytes",
        "inferred_frequency",
        "excluded_reason",
    ]

    if not config.data_root.exists():
        if config.auto_download_tushare:
            config.data_root.mkdir(parents=True, exist_ok=True)
            return pd.DataFrame(columns=empty_columns)
        raise FileNotFoundError(
            f"DATA_DIR 不存在: {config.data_root}. 请在配置区修改 DATA_DIR 或使用 --data-dir。"
        )

    scan_root = config.data_root
    if config.preferred_data_subdir:
        preferred = Path(config.preferred_data_subdir).expanduser()
        scan_root = preferred if preferred.is_absolute() else (config.data_root / preferred)
        scan_root = scan_root.resolve()
        if not scan_root.exists():
            raise FileNotFoundError(
                f"preferred_data_subdir 不存在: {scan_root}. "
                "请检查 --preferred-data-subdir 或 --data-dir。"
            )
        if not scan_root.is_dir():
            raise NotADirectoryError(f"preferred_data_subdir 不是目录: {scan_root}")

    rows: list[dict[str, Any]] = []
    seen: set[Path] = set()
    excluded_count = 0
    exclude_keywords = tuple(str(keyword).lower() for keyword in config.exclude_dir_keywords)
    for path in scan_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_FILE_SUFFIXES:
            continue
        path = path.resolve()
        if path in seen:
            continue
        seen.add(path)
        relative_for_filter = str(path.relative_to(config.data_root) if _is_relative_to(path, config.data_root) else path).lower()
        file_start_date, file_end_date = _extract_file_date_range(path)
        file_date = file_start_date if pd.notna(file_start_date) else _extract_file_date(path)
        matched_exclude_keyword = next(
            (keyword for keyword in exclude_keywords if keyword and keyword in relative_for_filter),
            None,
        )
        excluded_reason = ""
        inferred_frequency = "unknown"
        if not config.include_intraday and matched_exclude_keyword:
            excluded_count += 1
            excluded_reason = f"path_contains_excluded_keyword:{matched_exclude_keyword}"
            inferred_frequency = "intraday_excluded"
        rows.append(
            {
                "path": path,
                "relative_path": str(path.relative_to(config.data_root) if _is_relative_to(path, config.data_root) else path),
                "file_name": path.name,
                "suffix": path.suffix.lower(),
                "file_date": file_date,
                "file_start_date": file_start_date,
                "file_end_date": file_end_date,
                "size_bytes": path.stat().st_size,
                "inferred_frequency": inferred_frequency,
                "excluded_reason": excluded_reason,
            }
        )

    files = pd.DataFrame(rows)
    logging.getLogger("alpha_coursework").info(
        "Data discovery scan_root=%s, include_intraday=%s, preferred_data_subdir=%s, excluded_intraday_like_files=%s",
        scan_root,
        config.include_intraday,
        config.preferred_data_subdir,
        excluded_count,
    )
    if files.empty:
        return pd.DataFrame(columns=empty_columns)

    files = files.sort_values(["file_start_date", "file_date", "relative_path"], na_position="last").reset_index(drop=True)
    return files


def get_included_data_files(files: pd.DataFrame) -> pd.DataFrame:
    """Return discovered files that are not excluded by frequency/path policy."""

    if files.empty or "excluded_reason" not in files.columns:
        return files.copy()
    reason = files["excluded_reason"].fillna("").astype(str)
    return files.loc[reason.eq("")].copy().reset_index(drop=True)


def get_file_date_coverage(files: pd.DataFrame) -> tuple[pd.Timestamp | pd.NaT, pd.Timestamp | pd.NaT]:
    """Estimate available date coverage from discovered file names."""

    if files.empty:
        return pd.NaT, pd.NaT
    files = get_included_data_files(files)
    if files.empty:
        return pd.NaT, pd.NaT

    start_source = files["file_start_date"] if "file_start_date" in files.columns else files.get("file_date")
    end_source = files["file_end_date"] if "file_end_date" in files.columns else files.get("file_date")
    starts = pd.to_datetime(start_source, errors="coerce") if start_source is not None else pd.Series(dtype="datetime64[ns]")
    ends = pd.to_datetime(end_source, errors="coerce") if end_source is not None else pd.Series(dtype="datetime64[ns]")
    if starts.notna().sum() == 0 and "file_date" in files.columns:
        starts = pd.to_datetime(files["file_date"], errors="coerce")
    if ends.notna().sum() == 0 and "file_date" in files.columns:
        ends = pd.to_datetime(files["file_date"], errors="coerce")

    start = starts.min() if starts.notna().any() else pd.NaT
    end = ends.max() if ends.notna().any() else pd.NaT
    return start, end


def get_content_date_coverage(
    data_dictionary: pd.DataFrame | None,
    role_filter: Sequence[str] | None = ("market_daily", "market_intraday"),
) -> tuple[pd.Timestamp | pd.NaT, pd.Timestamp | pd.NaT]:
    """Estimate true data coverage from actual date values recorded in the data dictionary."""

    if data_dictionary is None or data_dictionary.empty:
        return pd.NaT, pd.NaT
    if not {"actual_min_date", "actual_max_date"}.issubset(data_dictionary.columns):
        return pd.NaT, pd.NaT

    read_error = (
        data_dictionary["read_error"]
        if "read_error" in data_dictionary.columns
        else pd.Series("", index=data_dictionary.index)
    )
    usable = data_dictionary.loc[read_error.fillna("").astype(str).eq("")]
    if role_filter is not None and "file_role" in usable.columns:
        role_usable = usable.loc[usable["file_role"].astype(str).isin(set(role_filter))].copy()
        if not role_usable.empty:
            usable = role_usable

    mins = pd.to_datetime(usable["actual_min_date"], errors="coerce")
    maxs = pd.to_datetime(usable["actual_max_date"], errors="coerce")
    if {"file_start_date", "file_end_date"}.issubset(usable.columns):
        file_starts = pd.to_datetime(usable["file_start_date"], errors="coerce")
        file_ends = pd.to_datetime(usable["file_end_date"], errors="coerce")
        mins = pd.concat([mins, file_starts], ignore_index=True)
        maxs = pd.concat([maxs, file_ends], ignore_index=True)

    start = mins.min() if mins.notna().any() else pd.NaT
    end = maxs.max() if maxs.notna().any() else pd.NaT
    return start, end


def is_file_coverage_sufficient(files: pd.DataFrame, config: Config) -> bool:
    """Whether discovered files appear to cover the configured research range."""

    start, end = get_file_date_coverage(files)
    if pd.isna(start) or pd.isna(end):
        return False
    required_start, required_end, _ = get_required_coverage_bounds(config)
    return bool(start <= required_start and end >= required_end)


def is_content_coverage_sufficient(data_dictionary: pd.DataFrame | None, config: Config) -> bool:
    """Whether actual date values cover the configured research range."""

    start, end = get_content_date_coverage(data_dictionary)
    if pd.isna(start) or pd.isna(end):
        return False
    required_start, required_end, _ = get_required_coverage_bounds(config)
    return bool(start <= required_start and end >= required_end)


def load_trading_calendar_dates(config: Config) -> pd.Series:
    """Load local trading dates if a calendar file is available."""

    if not config.data_root.exists():
        return pd.Series(dtype="datetime64[ns]")

    keywords = ("tradingday", "tradingdays", "trade_calendar", "tradecal", "交易日期", "交易日")
    search_roots = [config.data_root]
    parent = config.data_root.parent
    if parent != config.data_root and parent.exists():
        search_roots.append(parent)

    candidates: list[Path] = []
    seen_candidates: set[Path] = set()
    for root in search_roots:
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_FILE_SUFFIXES:
                continue
            resolved = path.resolve()
            if resolved in seen_candidates:
                continue
            path_text = f"{path.stem.lower()} {path.parent.name.lower()}"
            if any(keyword.lower() in path_text for keyword in keywords):
                seen_candidates.add(resolved)
                candidates.append(resolved)

    for path in sorted(candidates, key=lambda item: (item.suffix.lower() != ".csv", str(item))):
        try:
            df = read_market_file(path)
            if df.empty:
                continue
            df.columns = [str(column).strip() for column in df.columns]
            mapping = infer_column_mapping(df)
            date_col = mapping.get("date")
            if date_col not in df.columns:
                date_like = [column for column in df.columns if _looks_like_date_series(df[column])]
                date_col = date_like[0] if date_like else None
            if date_col not in df.columns:
                continue
            dates = _parse_date_series_for_coverage(df[date_col]).dropna().dt.normalize().drop_duplicates()
            dates = dates.sort_values().reset_index(drop=True)
            if not dates.empty:
                return dates
        except Exception as exc:
            logging.getLogger("alpha_coursework").warning("读取交易日历失败，跳过: %s | %s", path, exc)

    return pd.Series(dtype="datetime64[ns]")


def get_required_coverage_bounds(config: Config) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    """Return the required first/last trading date for the configured range."""

    natural_start = pd.Timestamp(config.start_date)
    natural_end = pd.Timestamp(config.end_date)
    calendar = load_trading_calendar_dates(config)
    if not calendar.empty:
        in_range = calendar.loc[(calendar >= natural_start) & (calendar <= natural_end)]
        if not in_range.empty:
            return pd.Timestamp(in_range.min()), pd.Timestamp(in_range.max()), "local_trading_calendar"
    return natural_start, natural_end, "natural_date_range"


def ensure_research_data_coverage(
    files: pd.DataFrame,
    config: Config,
    data_dictionary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Check local coverage from real date values, optionally via Tushare.

    Inputs:
        files: Current discovered files.
        data_dictionary: Data dictionary containing actual_min_date/actual_max_date when available.
        config: Date range plus Tushare settings.

    Outputs:
        A refreshed discovered-file table if Tushare downloaded new data.
    """

    logger = logging.getLogger("alpha_coursework")
    file_start, file_end = get_file_date_coverage(files)
    actual_start, actual_end = get_content_date_coverage(data_dictionary)
    required_start, required_end, required_source = get_required_coverage_bounds(config)

    logger.info("本文主研究使用本地日频行情数据；Tushare 仅作为可选补数工具，默认未启用。")
    if pd.notna(file_start) and pd.notna(file_end):
        logger.info("Local filename-implied data coverage: %s to %s.", file_start.date(), file_end.date())
    else:
        logger.info("Unable to infer local data coverage from filenames; will rely on actual date values when available.")

    if pd.notna(actual_start) and pd.notna(actual_end):
        logger.info("Content-based actual data coverage: actual_min_date=%s, actual_max_date=%s.", actual_start.date(), actual_end.date())
    else:
        logger.warning("Unable to infer content-based coverage from actual date values in data dictionary.")

    logger.info(
        "Coverage target uses %s: required_first_date=%s, required_last_date=%s.",
        required_source,
        required_start.date(),
        required_end.date(),
    )

    if is_content_coverage_sufficient(data_dictionary, config):
        return files

    if pd.isna(actual_start) or pd.isna(actual_end):
        message = (
            "无法从数据字典中的真实 date 列推断本地数据覆盖区间；"
            f"研究区间内目标交易日期为 {required_start.date()} 至 {required_end.date()}。"
        )
    else:
        message = (
            f"本地数据真实日期范围 {actual_start.date()} 至 {actual_end.date()} "
            f"未覆盖目标交易日期 {required_start.date()} 至 {required_end.date()}。"
        )
    logger.warning(message)

    if not config.auto_download_tushare:
        if config.strict_data_range:
            logger.warning("严格模式下不基于文件名或数据字典提前中断；将等待加载主行情表后用真实 date 列复核。")
        logger.warning("Tushare 默认未启用；继续使用现有本地数据。")
        return files

    try:
        output_path = download_tushare_daily_data(config)
        logger.info("Tushare data saved to %s; refreshing discovered file list.", output_path)
        refreshed = discover_data_files(config)
        return refreshed
    except Exception as exc:
        help_message = (
            "Tushare 补数失败。请确认已安装 `tushare`，并通过 "
            "`export TUSHARE_TOKEN=你的token` 或命令行 `--tushare-token` 提供 Tushare Pro token。"
        )
        if config.strict_data_range:
            raise RuntimeError(help_message) from exc
        logger.warning("%s 原因: %s。继续使用现有本地数据。", help_message, exc)
        return files


def validate_loaded_market_coverage(market_df: pd.DataFrame, config: Config, source: str = "loaded_market") -> tuple[pd.Timestamp | pd.NaT, pd.Timestamp | pd.NaT]:
    """Validate actual date coverage from the loaded market table."""

    logger = logging.getLogger("alpha_coursework")
    if "date" not in market_df.columns:
        raise ValueError("主行情表缺少 date 列，无法执行真实日期覆盖检查。")

    dates = _parse_date_series_for_coverage(market_df["date"])
    actual_min = dates.min() if dates.notna().any() else pd.NaT
    actual_max = dates.max() if dates.notna().any() else pd.NaT
    required_start, required_end, required_source = get_required_coverage_bounds(config)
    passed = pd.notna(actual_min) and pd.notna(actual_max) and actual_min <= required_start and actual_max >= required_end

    logger.info(
        "Loaded market actual coverage: source=%s, actual_min_date=%s, actual_max_date=%s, required_start=%s, required_end=%s, required_source=%s, passed=%s.",
        source,
        actual_min.date() if pd.notna(actual_min) else None,
        actual_max.date() if pd.notna(actual_max) else None,
        required_start.date(),
        required_end.date(),
        required_source,
        passed,
    )

    coverage_path = config.tables_dir / "data_coverage.csv"
    pd.DataFrame(
        [
            {
                "source": source,
                "actual_min_date": actual_min,
                "actual_max_date": actual_max,
                "required_start": required_start,
                "required_end": required_end,
                "required_source": required_source,
                "coverage_passed": passed,
                "data_policy": "本文主研究使用本地日频行情数据；Tushare 仅作为可选补数工具，默认未启用。",
            }
        ]
    ).to_csv(coverage_path, index=False, encoding="utf-8-sig")

    if not passed and config.strict_data_range:
        raise ValueError(
            f"主行情表真实日期范围 {actual_min} 至 {actual_max} 未覆盖研究区间 "
            f"内目标交易日期 {required_start.date()} 至 {required_end.date()}。"
        )
    return actual_min, actual_max


def validate_actual_data_range(df: pd.DataFrame, config: Config) -> tuple[pd.Timestamp | pd.NaT, pd.Timestamp | pd.NaT]:
    """Validate the final loaded/preprocessed market panel using real date values.

    This is the strict range gate for local research data. Earlier filename or
    data-dictionary coverage checks are advisory only because local files may
    not encode dates in their names, or schema inspection may read only samples.
    """

    logger = logging.getLogger("alpha_coursework")
    if "date" not in df.columns:
        raise ValueError("主行情表缺少 date 列，无法执行真实日期区间检查。")

    dates = _parse_date_series_for_coverage(df["date"])
    actual_min = dates.min() if dates.notna().any() else pd.NaT
    actual_max = dates.max() if dates.notna().any() else pd.NaT
    required_start, required_end, required_source = get_required_coverage_bounds(config)
    passed = pd.notna(actual_min) and pd.notna(actual_max) and actual_min <= required_start and actual_max >= required_end

    output_path = config.tables_dir / "actual_data_range.csv"
    pd.DataFrame(
        [
            {
                "actual_min_date": actual_min,
                "actual_max_date": actual_max,
                "configured_start_date": pd.Timestamp(config.start_date),
                "configured_end_date": pd.Timestamp(config.end_date),
                "required_start": required_start,
                "required_end": required_end,
                "required_source": required_source,
                "coverage_passed": passed,
                "data_policy": "本文主研究使用本地日频行情数据；Tushare 仅作为可选补数工具，默认未启用。",
            }
        ]
    ).to_csv(output_path, index=False, encoding="utf-8-sig")

    logger.info(
        "Actual data range saved to %s: actual_min_date=%s, actual_max_date=%s, required_start=%s, required_end=%s, required_source=%s, passed=%s.",
        output_path,
        actual_min.date() if pd.notna(actual_min) else None,
        actual_max.date() if pd.notna(actual_max) else None,
        required_start.date(),
        required_end.date(),
        required_source,
        passed,
    )

    coverage_path = config.tables_dir / "data_coverage.csv"
    pd.DataFrame(
        [
            {
                "source": "actual_preprocessed_market",
                "actual_min_date": actual_min,
                "actual_max_date": actual_max,
                "required_start": required_start,
                "required_end": required_end,
                "required_source": required_source,
                "coverage_passed": passed,
                "data_policy": "本文主研究使用本地日频行情数据；Tushare 仅作为可选补数工具，默认未启用。",
            }
        ]
    ).to_csv(coverage_path, index=False, encoding="utf-8-sig")

    if not passed and config.strict_data_range:
        raise ValueError(
            f"主行情表真实日期范围 {actual_min} 至 {actual_max} 未覆盖研究区间内目标交易日期 "
            f"{required_start.date()} 至 {required_end.date()}。"
        )
    return actual_min, actual_max


def _require_tushare_client(config: Config) -> Any:
    """Create a Tushare Pro client or raise a clear setup error."""

    if not config.tushare_token:
        raise ValueError("未提供 Tushare token。")
    try:
        import tushare as ts
    except ImportError as exc:
        raise ImportError("未安装 tushare 包，请先运行 `python -m pip install -r requirements-optional.txt`。") from exc

    ts.set_token(config.tushare_token)
    return ts.pro_api(config.tushare_token)


def _call_tushare_with_retry(
    pro: Any,
    api_name: str,
    config: Config,
    optional: bool = False,
    **kwargs: Any,
) -> pd.DataFrame:
    """Call one Tushare endpoint with retry and rate-limit sleep."""

    logger = logging.getLogger("alpha_coursework")
    last_error: Exception | None = None
    for attempt in range(1, config.tushare_retry_count + 1):
        try:
            result = getattr(pro, api_name)(**kwargs)
            time.sleep(max(float(config.tushare_sleep_seconds), 0.0))
            if result is None:
                return pd.DataFrame()
            return result.copy()
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Tushare API %s failed on attempt %s/%s with kwargs=%s: %s",
                api_name,
                attempt,
                config.tushare_retry_count,
                kwargs,
                exc,
            )
            time.sleep(max(float(config.tushare_sleep_seconds), 0.0) * attempt)

    if optional:
        logger.warning("Optional Tushare API %s failed after retries; skip this field set.", api_name)
        return pd.DataFrame()
    raise RuntimeError(f"Tushare API {api_name} failed after retries: {last_error}") from last_error


def _download_tushare_stock_basic(pro: Any, config: Config) -> pd.DataFrame:
    """Download stock static information, including delisted names when available."""

    frames: list[pd.DataFrame] = []
    for status in ("L", "D", "P"):
        frame = _call_tushare_with_retry(
            pro,
            "stock_basic",
            config,
            optional=True,
            exchange="",
            list_status=status,
            fields="ts_code,symbol,name,area,industry,list_date",
        )
        if not frame.empty:
            frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=["ts_code", "industry", "list_date", "is_st"])

    basic = pd.concat(frames, ignore_index=True, sort=False).drop_duplicates("ts_code", keep="first")
    basic["is_st"] = basic.get("name", pd.Series("", index=basic.index)).astype(str).str.upper().str.contains("ST", na=False)
    keep_cols = [column for column in ["ts_code", "industry", "list_date", "is_st"] if column in basic.columns]
    return basic[keep_cols].copy()


def _standardize_tushare_daily(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert Tushare daily output to the project's canonical daily schema."""

    if raw.empty:
        return pd.DataFrame()

    df = raw.copy()
    df["date"] = pd.to_datetime(df["trade_date"].astype(str), format="%Y%m%d", errors="coerce")
    df["code"] = df["ts_code"].astype(str)

    if "vol" in df.columns:
        df["volume"] = pd.to_numeric(df["vol"], errors="coerce") * 100.0
    if "amount" in df.columns:
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce") * 1000.0
    if "turnover_rate" in df.columns:
        df["turnover"] = pd.to_numeric(df["turnover_rate"], errors="coerce")
    if "total_mv" in df.columns:
        df["market_cap"] = pd.to_numeric(df["total_mv"], errors="coerce")
    elif "circ_mv" in df.columns:
        df["market_cap"] = pd.to_numeric(df["circ_mv"], errors="coerce")
    if "up_limit" in df.columns:
        df["limit_up"] = pd.to_numeric(df["up_limit"], errors="coerce")
    if "down_limit" in df.columns:
        df["limit_down"] = pd.to_numeric(df["down_limit"], errors="coerce")
    if "list_date" in df.columns:
        df["list_date"] = pd.to_datetime(df["list_date"].astype(str), format="%Y%m%d", errors="coerce")
    if "is_st" not in df.columns:
        df["is_st"] = False
    df["is_suspended"] = False

    canonical_cols = [
        "date",
        "code",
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
        "industry",
        "is_st",
        "is_suspended",
        "list_date",
        "limit_up",
        "limit_down",
    ]
    for column in canonical_cols:
        if column not in df.columns:
            df[column] = np.nan
    return df[canonical_cols].sort_values(["code", "date"]).reset_index(drop=True)


def download_tushare_daily_data(config: Config) -> Path:
    """Download daily A-share OHLCV data from Tushare Pro and cache as parquet."""

    logger = logging.getLogger("alpha_coursework")
    ensure_output_dirs(config)
    config.data_root.mkdir(parents=True, exist_ok=True)

    pro = _require_tushare_client(config)
    start = pd.Timestamp(config.start_date).strftime("%Y%m%d")
    end = pd.Timestamp(config.end_date).strftime("%Y%m%d")
    output_path = config.data_root / f"tushare_daily_{start}_{end}.parquet"
    if output_path.exists():
        logger.info("Tushare cached daily file already exists: %s", output_path)
        return output_path

    logger.info("Downloading Tushare daily data from %s to %s.", start, end)
    cal = _call_tushare_with_retry(
        pro,
        "trade_cal",
        config,
        exchange="SSE",
        start_date=start,
        end_date=end,
        is_open="1",
        fields="cal_date,is_open",
    )
    if cal.empty or "cal_date" not in cal.columns:
        raise RuntimeError("Tushare trade_cal 未返回交易日历。")

    trade_dates = cal["cal_date"].astype(str).sort_values().tolist()
    stock_basic = _download_tushare_stock_basic(pro, config)
    daily_frames: list[pd.DataFrame] = []
    download_log: list[dict[str, Any]] = []

    for i, trade_date in enumerate(trade_dates, start=1):
        logger.info("Downloading Tushare daily bars %s/%s: %s", i, len(trade_dates), trade_date)
        daily = _call_tushare_with_retry(pro, "daily", config, trade_date=trade_date)
        if daily.empty:
            download_log.append({"trade_date": trade_date, "rows": 0, "status": "empty_daily"})
            continue

        adj = _call_tushare_with_retry(
            pro,
            "adj_factor",
            config,
            optional=True,
            trade_date=trade_date,
            fields="ts_code,trade_date,adj_factor",
        )
        basic = _call_tushare_with_retry(
            pro,
            "daily_basic",
            config,
            optional=True,
            trade_date=trade_date,
            fields="ts_code,trade_date,turnover_rate,total_mv,circ_mv",
        )
        limits = _call_tushare_with_retry(
            pro,
            "stk_limit",
            config,
            optional=True,
            trade_date=trade_date,
            fields="ts_code,trade_date,up_limit,down_limit",
        )

        merged = daily.copy()
        for extra in (adj, basic, limits):
            if not extra.empty and {"ts_code", "trade_date"}.issubset(extra.columns):
                merged = merged.merge(extra, on=["ts_code", "trade_date"], how="left")
        if not stock_basic.empty and "ts_code" in stock_basic.columns:
            merged = merged.merge(stock_basic, on="ts_code", how="left")

        standardized = _standardize_tushare_daily(merged)
        daily_frames.append(standardized)
        download_log.append({"trade_date": trade_date, "rows": len(standardized), "status": "ok"})

    if not daily_frames:
        raise RuntimeError("Tushare daily 未下载到任何行情数据。")

    daily_panel = pd.concat(daily_frames, ignore_index=True, sort=False)
    daily_panel = daily_panel.sort_values(["code", "date"]).reset_index(drop=True)
    daily_panel.to_parquet(output_path, index=False)

    log_path = config.tables_dir / "tushare_download_log.csv"
    pd.DataFrame(download_log).to_csv(log_path, index=False, encoding="utf-8-sig")
    logger.info(
        "Tushare daily data cached: %s, rows=%s, codes=%s, dates=%s. Download log: %s",
        output_path,
        len(daily_panel),
        daily_panel["code"].nunique(),
        daily_panel["date"].nunique(),
        log_path,
    )
    return output_path


def read_market_file(path: Path) -> pd.DataFrame:
    """Read one local market-data file.

    Inputs:
        path: parquet/csv/feather file path.

    Outputs:
        Raw DataFrame exactly as stored on disk, before column normalization.
    """

    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        last_error: Exception | None = None
        for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
            try:
                return pd.read_csv(path, encoding=encoding)
            except UnicodeDecodeError as exc:
                last_error = exc
        if last_error is not None:
            raise last_error
        return pd.read_csv(path)

    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=0)

    if suffix == ".parquet":
        return pd.read_parquet(path)

    if suffix in {".pkl", ".pickle"}:
        obj = pd.read_pickle(path)
        if isinstance(obj, pd.DataFrame):
            return obj
        if isinstance(obj, dict) and all(isinstance(value, pd.DataFrame) for value in obj.values()):
            frames = []
            for key, frame in obj.items():
                copied = frame.copy()
                copied["_pickle_key"] = key
                frames.append(copied)
            return pd.concat(frames, ignore_index=True, sort=False)
        raise TypeError(f"pkl 文件内容不是 DataFrame 或 DataFrame 字典: {path}")

    if suffix == ".feather":
        return pd.read_feather(path)

    raise ValueError(f"不支持的文件类型: {path.suffix} ({path})")


def read_market_file_sample(path: Path, nrows: int = 5_000) -> tuple[pd.DataFrame, int | float]:
    """Read a bounded sample for schema inspection without loading huge files."""

    logger = logging.getLogger("alpha_coursework")
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        last_error: Exception | None = None
        for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
            try:
                return pd.read_csv(path, encoding=encoding, nrows=nrows), np.nan
            except UnicodeDecodeError as exc:
                last_error = exc
        if last_error is not None:
            raise last_error
        return pd.read_csv(path, nrows=nrows), np.nan

    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=0, nrows=nrows), np.nan

    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq

            parquet_file = pq.ParquetFile(path)
            total_rows = parquet_file.metadata.num_rows if parquet_file.metadata is not None else np.nan
            batches = parquet_file.iter_batches(batch_size=nrows)
            first_batch = next(batches, None)
            sample = first_batch.to_pandas() if first_batch is not None else pd.DataFrame()
            return sample.head(nrows), total_rows
        except Exception as exc:
            logger.warning(
                "Parquet sample read via pyarrow failed; falling back to pd.read_parquet(...).head(%s): %s | %s",
                nrows,
                path,
                exc,
            )
            sample = pd.read_parquet(path).head(nrows)
            return sample, np.nan

    if suffix in {".pkl", ".pickle"}:
        obj = pd.read_pickle(path)
        if isinstance(obj, pd.DataFrame):
            return obj.head(nrows), len(obj)
        if isinstance(obj, dict) and all(isinstance(value, pd.DataFrame) for value in obj.values()):
            frames = []
            total_rows = 0
            for key, frame in obj.items():
                copied = frame.head(nrows).copy()
                copied["_pickle_key"] = key
                frames.append(copied)
                total_rows += len(frame)
            sample = pd.concat(frames, ignore_index=True, sort=False).head(nrows)
            return sample, total_rows
        raise TypeError(f"pkl 文件内容不是 DataFrame 或 DataFrame 字典: {path}")

    if suffix == ".feather":
        try:
            import pyarrow.feather as feather

            table = feather.read_table(path)
            total_rows = table.num_rows
            return table.slice(0, nrows).to_pandas(), total_rows
        except Exception:
            df = pd.read_feather(path)
            return df.head(nrows), len(df)

    raise ValueError(f"不支持的文件类型: {path.suffix} ({path})")


def _standardize_code_values(series: pd.Series) -> pd.Series:
    """Normalize A-share code-like values without assuming one exchange format."""

    code = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    numeric_code = code.str.fullmatch(r"\d{1,6}", na=False)
    code.loc[numeric_code] = code.loc[numeric_code].str.zfill(6)
    return code.astype(str)


def _has_mapped_field(df: pd.DataFrame, mapping: Mapping[str, str], field: str, has_filename_date: bool = False) -> bool:
    """Whether a standard field is mapped to a real column or a filename date."""

    column = mapping.get(field)
    if column in df.columns:
        return True
    return bool(field == "date" and has_filename_date and column == "date")


def _has_duplicate_daily_rows(df: pd.DataFrame, mapping: Mapping[str, str]) -> bool:
    """Detect intraday-like files by repeated normalized date/code pairs."""

    date_col = mapping.get("date")
    code_col = mapping.get("code")
    if date_col not in df.columns or code_col not in df.columns:
        return False

    parsed_dates = _parse_date_series_for_coverage(df[date_col]).dt.normalize()
    codes = _standardize_code_values(df[code_col])
    key = pd.DataFrame({"date": parsed_dates, "code": codes}).dropna()
    if key.empty:
        return False
    return bool(key.duplicated(["date", "code"]).any())


def infer_file_role(
    df: pd.DataFrame,
    mapping: Mapping[str, str] | None = None,
    file_path: str | Path | Mapping[str, Any] | None = None,
) -> tuple[FileRole, str]:
    """Classify one data file as market data, supplemental data, or unknown."""

    mapping = dict(mapping or infer_column_mapping(df))
    file_row = file_path if isinstance(file_path, MappingABC) else None
    has_filename_date = False
    if file_row is not None:
        has_filename_date = pd.notna(file_row.get("file_date", pd.NaT)) or pd.notna(file_row.get("file_start_date", pd.NaT))

    has = lambda field: _has_mapped_field(df, mapping, field, has_filename_date)
    has_min_market = all(has(field) for field in ("date", "code", "close", "volume"))
    has_full_market = has_min_market and all(has(field) for field in ("open", "high", "low"))
    has_time = has("time")
    duplicated_daily_key = _has_duplicate_daily_rows(df, mapping)

    if has_min_market and (has_time or duplicated_daily_key):
        reason = "包含 time 字段" if has_time else "同一 date/code 在样本内出现多行"
        return "market_intraday", reason
    if has_full_market:
        return "market_daily", "包含 date/code/open/high/low/close/volume"
    if has_min_market:
        return "market_daily", "至少包含 date/code/close/volume"
    if all(has(field) for field in ("date", "code", "market_cap")):
        return "market_cap", "包含 date/code/market_cap 或总市值/流通市值字段"
    if has("code") and has("industry"):
        if has("effective_date") or has("ann_date") or has("date"):
            return "industry", "包含 code/industry 及可用于时点对齐的日期字段"
        return "industry", "包含 code/industry，但缺少可用于时点对齐的日期字段"

    stock_info_fields = [field for field in ("list_date", "is_st", "name") if has(field)]
    if has("code") and stock_info_fields:
        return "stock_info", "包含 code 及股票基本信息字段: " + ",".join(stock_info_fields)

    return "unknown", "未匹配到主行情或辅助数据的必要字段组合"


def attach_file_roles(files: pd.DataFrame, data_dictionary: pd.DataFrame | None) -> pd.DataFrame:
    """Attach file_role inferred during data-dictionary inspection to discovered files."""

    out = files.copy()
    if out.empty or data_dictionary is None or data_dictionary.empty:
        if "file_role" not in out.columns:
            out["file_role"] = "unknown"
            out["file_role_reason"] = ""
        return out

    role_columns = [column for column in ("path", "relative_path", "file_role", "file_role_reason") if column in data_dictionary.columns]
    if "file_role" not in role_columns:
        out["file_role"] = "unknown"
        out["file_role_reason"] = ""
        return out

    roles = data_dictionary.loc[:, role_columns].copy()
    if "path" in roles.columns:
        roles["path"] = roles["path"].astype(str)
    if "path" in out.columns:
        out["path"] = out["path"].astype(str)

    merge_key = "path" if "path" in roles.columns and "path" in out.columns else "relative_path"
    roles = roles.drop_duplicates(merge_key, keep="last")
    out = out.drop(columns=[column for column in ("file_role", "file_role_reason") if column in out.columns])
    out = out.merge(roles[[merge_key, "file_role", "file_role_reason"]], on=merge_key, how="left")
    out["file_role"] = out["file_role"].fillna("unknown")
    out["file_role_reason"] = out["file_role_reason"].fillna("")
    out["path"] = out["path"].map(Path)
    return out


def _ensure_file_roles(files: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Fill missing file roles with bounded sample inspection."""

    logger = logging.getLogger("alpha_coursework")
    out = files.copy()
    if "file_role" not in out.columns:
        out["file_role"] = "unknown"
        out["file_role_reason"] = ""

    missing_role = out["file_role"].isna() | out["file_role"].astype(str).eq("unknown")
    for idx, row in out.loc[missing_role].iterrows():
        try:
            sample, _ = read_market_file_sample(Path(row["path"]), nrows=5_000)
            sample.columns = [str(column).strip() for column in sample.columns]
            mapping = infer_column_mapping(sample)
            if "date" not in mapping and pd.notna(row.get("file_date", pd.NaT)):
                mapping = dict(mapping)
                mapping["date"] = "date"
            role, reason = infer_file_role(sample, mapping=mapping, file_path=row)
            out.at[idx, "file_role"] = role
            out.at[idx, "file_role_reason"] = reason
        except Exception as exc:
            logger.warning("无法为文件推断 file_role，按 unknown 处理: %s | %s", row.get("path"), exc)
            out.at[idx, "file_role"] = "unknown"
            out.at[idx, "file_role_reason"] = str(exc)

    return out


def inspect_data_dictionary(
    files: pd.DataFrame,
    config: Config,
    sample_size: int | None = None,
) -> pd.DataFrame:
    """Inspect schema and sample values from local data.

    Inputs:
        files: Output of `discover_data_files`.
        config: Used for output path and date range.
        sample_size: Number of files to inspect. None means inspect all files.

    Outputs:
        Data dictionary DataFrame with columns such as:
        - raw_column
        - dtype
        - non_null_ratio
        - sample_values
        - candidate_standard_field
        Also writes `output/csv/data_dictionary.csv`.
    """

    ensure_output_dirs(config)
    logger = logging.getLogger("alpha_coursework")

    if files.empty:
        raise FileNotFoundError(f"在 DATA_DIR 中没有找到支持的数据文件: {config.data_root}")

    logger.info(
        "Data dictionary inspection uses sample reads with nrows=%s; sample missing rates do not represent full-file missing rates. Full market data is still loaded later for backtests/models.",
        5_000,
    )

    inspect_files = files.copy()
    if sample_size is not None and sample_size > 0:
        inspect_files = inspect_files.head(sample_size)

    rows: list[dict[str, Any]] = []
    for i, file_row in inspect_files.iterrows():
        path = Path(file_row["path"])
        logger.info("Inspecting file %s/%s: %s", i + 1, len(inspect_files), path.name)
        try:
            df, full_row_count = read_market_file_sample(path, nrows=5_000)
            df.columns = [str(column).strip() for column in df.columns]
            date_candidates = find_candidate_columns(df, "date")
            if not date_candidates and pd.notna(file_row.get("file_date", pd.NaT)):
                date_candidates = ["<from_filename>"]
            code_candidates = find_candidate_columns(df, "code")
            missing_rate = df.isna().mean().round(6).to_dict()
            sample_head = df.head(5).astype(str).to_dict(orient="records")
            inferred_mapping = infer_column_mapping(df)
            if "date" not in inferred_mapping and "<from_filename>" in date_candidates:
                inferred_mapping = dict(inferred_mapping)
                inferred_mapping["date"] = "date"
            file_role, file_role_reason = infer_file_role(df, mapping=inferred_mapping, file_path=file_row)
            inspected_rows = int(df.shape[0])
            estimated_total_rows = int(full_row_count) if pd.notna(full_row_count) else np.nan
            is_sampled = bool(pd.isna(full_row_count) or inspected_rows < int(full_row_count))

            actual_min_date = pd.NaT
            actual_max_date = pd.NaT
            actual_date_source = ""
            mapped_date_column = inferred_mapping.get("date")
            if mapped_date_column in df.columns:
                parsed_dates = _parse_date_series_for_coverage(df[mapped_date_column])
                if parsed_dates.notna().any():
                    actual_min_date = parsed_dates.min()
                    actual_max_date = parsed_dates.max()
                    actual_date_source = mapped_date_column
            elif pd.notna(file_row.get("file_start_date", pd.NaT)) or pd.notna(file_row.get("file_date", pd.NaT)):
                start_candidate = file_row.get("file_start_date", pd.NaT)
                end_candidate = file_row.get("file_end_date", pd.NaT)
                if pd.isna(start_candidate):
                    start_candidate = file_row.get("file_date", pd.NaT)
                if pd.isna(end_candidate):
                    end_candidate = file_row.get("file_date", pd.NaT)
                actual_min_date = pd.to_datetime(start_candidate, errors="coerce")
                actual_max_date = pd.to_datetime(end_candidate, errors="coerce")
                actual_date_source = "<from_filename>"

            rows.append(
                {
                    "file_name": file_row["file_name"],
                    "relative_path": file_row["relative_path"],
                    "path": str(path),
                    "suffix": file_row["suffix"],
                    "size_bytes": file_row["size_bytes"],
                    "file_date": file_row.get("file_date", pd.NaT),
                    "file_start_date": file_row.get("file_start_date", pd.NaT),
                    "file_end_date": file_row.get("file_end_date", pd.NaT),
                    "file_role": file_role,
                    "file_role_reason": file_role_reason,
                    "actual_min_date": actual_min_date,
                    "actual_max_date": actual_max_date,
                    "actual_date_source": actual_date_source,
                    "row_count": estimated_total_rows if pd.notna(estimated_total_rows) else inspected_rows,
                    "estimated_total_rows": estimated_total_rows,
                    "inspected_rows": inspected_rows,
                    "is_sampled": is_sampled,
                    "column_count": int(df.shape[1]),
                    "columns": _json_dumps(list(df.columns)),
                    "date_column_candidates": _json_dumps(date_candidates),
                    "code_column_candidates": _json_dumps(code_candidates),
                    "sample_head": _json_dumps(sample_head),
                    "sample_missing_rate_by_column": _json_dumps(missing_rate),
                    "inferred_mapping": _json_dumps(inferred_mapping),
                    "read_error": "",
                }
            )
        except Exception as exc:  # Keep the dictionary useful even with a bad file.
            logger.warning("读取文件失败，已记录到数据字典: %s | %s", path, exc)
            rows.append(
                {
                    "file_name": file_row["file_name"],
                    "relative_path": file_row["relative_path"],
                    "path": str(path),
                    "suffix": file_row["suffix"],
                    "size_bytes": file_row["size_bytes"],
                    "file_date": file_row.get("file_date", pd.NaT),
                    "file_start_date": file_row.get("file_start_date", pd.NaT),
                    "file_end_date": file_row.get("file_end_date", pd.NaT),
                    "file_role": "unknown",
                    "file_role_reason": "文件读取失败，无法识别角色",
                    "actual_min_date": pd.NaT,
                    "actual_max_date": pd.NaT,
                    "actual_date_source": "",
                    "row_count": np.nan,
                    "estimated_total_rows": np.nan,
                    "inspected_rows": np.nan,
                    "is_sampled": True,
                    "column_count": np.nan,
                    "columns": "[]",
                    "date_column_candidates": "[]",
                    "code_column_candidates": "[]",
                    "sample_head": "[]",
                    "sample_missing_rate_by_column": "{}",
                    "inferred_mapping": "{}",
                    "read_error": str(exc),
                }
            )

    dictionary = pd.DataFrame(rows)
    output_path = config.tables_dir / "data_dictionary.csv"
    dictionary.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info("Data dictionary saved to %s", output_path)
    return dictionary


def load_raw_market_data(files: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Load primary market data only, streaming intraday files into daily panels.

    Inputs:
        files: Discovered files filtered to research date range.
        config: Date range, cache path, and input frequency.

    Outputs:
        Concatenated canonical DataFrame. Intraday files are aggregated to daily
        before concatenation to avoid holding the full minute-level panel.
    """

    logger = logging.getLogger("alpha_coursework")
    if files.empty:
        raise FileNotFoundError(f"没有可读取的数据文件: {config.data_root}")

    files_to_load = _ensure_file_roles(files, config)
    allowed_roles = {"market_daily"}
    if config.include_intraday:
        allowed_roles.add("market_intraday")
    skipped_by_role = files_to_load.loc[~files_to_load["file_role"].isin(allowed_roles), "file_role"].value_counts(dropna=False)
    files_to_load = files_to_load.loc[files_to_load["file_role"].isin(allowed_roles)].copy()
    if skipped_by_role.sum() > 0:
        logger.info(
            "Skipped non-primary-market files before loading: %s",
            skipped_by_role.to_dict(),
        )
    if files_to_load.empty:
        raise ValueError(
            "没有可加载的主行情文件。请确认数据字典中存在 file_role=market_daily，"
            "或在需要使用分钟数据时显式传入 --include-intraday。"
        )

    if "file_date" in files_to_load.columns:
        start = pd.Timestamp(config.start_date)
        end = pd.Timestamp(config.end_date)
        file_dates = pd.to_datetime(files_to_load["file_date"], errors="coerce")
        in_range = file_dates.isna() | ((file_dates >= start) & (file_dates <= end))
        files_to_load = files_to_load.loc[in_range].copy()

    frames: list[pd.DataFrame] = []
    for i, file_row in files_to_load.iterrows():
        path = Path(file_row["path"])
        logger.info(
            "Loading market file %s/%s: %s role=%s",
            len(frames) + 1,
            len(files_to_load),
            path.name,
            file_row.get("file_role", "unknown"),
        )
        df = read_market_file(path)
        df.columns = [str(column).strip() for column in df.columns]

        mapping = infer_column_mapping(df)
        file_date = file_row.get("file_date", pd.NaT)
        if "date" not in mapping and pd.notna(file_date):
            df.insert(0, "date", pd.Timestamp(file_date).normalize())
            mapping = infer_column_mapping(df)

        if not set(REQUIRED_FIELDS).issubset(mapping.keys()):
            raise ValueError(
                f"文件 {path} 缺少必要字段映射，无法读取主行情数据: "
                f"required={REQUIRED_FIELDS}, mapping={mapping}"
            )

        canonical = normalize_raw_columns(df, _field_map_from_mapping(mapping))
        canonical["_source_file"] = file_row["relative_path"]
        try:
            frequency = "intraday" if file_row.get("file_role") == "market_intraday" else infer_input_frequency(canonical, config)
            if frequency == "intraday":
                canonical = aggregate_intraday_to_daily(canonical, config)
                canonical["_source_file"] = file_row["relative_path"]
        except Exception as exc:
            logger.warning("逐文件日频聚合失败，将保留标准化原始数据: %s | %s", path, exc)
        frames.append(canonical)

    if not frames:
        raise ValueError(
            f"研究区间 {config.start_date} 至 {config.end_date} 内没有可加载的数据文件。"
        )
    loaded = pd.concat(frames, ignore_index=True, sort=False)
    logger.info("Loaded canonical market panel with streaming aggregation: shape=%s", loaded.shape)
    return loaded


def _standardize_supplemental_frame(raw: pd.DataFrame, role: str, file_row: Mapping[str, Any]) -> pd.DataFrame:
    """Standardize one supplemental table to canonical helper columns."""

    df = raw.copy()
    df.columns = [str(column).strip() for column in df.columns]
    mapping = infer_column_mapping(df)

    file_date = file_row.get("file_date", pd.NaT)
    if "date" not in mapping and pd.notna(file_date) and role in {"market_cap", "industry"}:
        df.insert(0, "date", pd.Timestamp(file_date).normalize())
        mapping = infer_column_mapping(df)

    wanted = {
        "market_cap": ("date", "code", "market_cap"),
        "industry": ("date", "code", "industry", "effective_date", "ann_date"),
        "stock_info": ("code", "list_date", "is_st", "name"),
    }.get(role, ())

    rename_map: dict[str, str] = {}
    for standard_field in wanted:
        real_field = mapping.get(standard_field)
        if real_field in df.columns and real_field not in rename_map:
            rename_map[real_field] = standard_field
    df = df.rename(columns=rename_map)

    if "code" in df.columns:
        df["code"] = _standardize_code_values(df["code"])

    for column in ("date", "effective_date", "ann_date", "list_date"):
        if column in df.columns:
            df[column] = _parse_date_series_for_coverage(df[column]).dt.normalize()

    if role == "industry":
        if "effective_date" not in df.columns:
            if "ann_date" in df.columns:
                df["effective_date"] = df["ann_date"]
            elif "date" in df.columns:
                df["effective_date"] = df["date"]
        if "industry" in df.columns:
            df["industry"] = df["industry"].astype("string").str.strip()
        keep = [column for column in ("code", "industry", "effective_date", "ann_date", "date") if column in df.columns]
        return df.loc[:, keep].copy()

    if role == "market_cap":
        if "market_cap" in df.columns:
            df["market_cap"] = pd.to_numeric(df["market_cap"], errors="coerce")
        keep = [column for column in ("date", "code", "market_cap") if column in df.columns]
        return df.loc[:, keep].copy()

    if role == "stock_info":
        if "is_st" in df.columns:
            df["is_st"] = _coerce_bool_flag(df["is_st"], "is_st")
        elif "name" in df.columns:
            df["is_st"] = df["name"].astype("string").str.lower().str.contains("st", na=False)
        if "name" in df.columns:
            df["name"] = df["name"].astype("string").str.strip()
        keep = [column for column in ("code", "list_date", "is_st", "name") if column in df.columns]
        return df.loc[:, keep].copy()

    return pd.DataFrame()


def _deduplicate_supplemental_frame(df: pd.DataFrame, role: str) -> pd.DataFrame:
    """Drop unusable or duplicate supplemental records with stable keys."""

    if df.empty:
        return df

    out = df.copy()
    if role == "market_cap":
        required = {"date", "code", "market_cap"}
        if not required.issubset(out.columns):
            return pd.DataFrame(columns=sorted(required))
        out = out.dropna(subset=["date", "code"]).sort_values(["code", "date"])
        return out.drop_duplicates(["date", "code"], keep="last").reset_index(drop=True)

    if role == "industry":
        if not {"code", "industry"}.issubset(out.columns):
            return pd.DataFrame(columns=["code", "industry"])
        out = out.dropna(subset=["code", "industry"]).copy()
        out["industry"] = out["industry"].astype("string").str.strip()
        if "effective_date" in out.columns and out["effective_date"].notna().any():
            out = out.sort_values(["code", "effective_date"])
            return out.drop_duplicates(["code", "effective_date"], keep="last").reset_index(drop=True)
        return out.sort_values("code").drop_duplicates("code", keep="last").reset_index(drop=True)

    if role == "stock_info":
        if "code" not in out.columns:
            return pd.DataFrame(columns=["code"])
        out = out.dropna(subset=["code"]).sort_values("code")
        return out.drop_duplicates("code", keep="last").reset_index(drop=True)

    return out.reset_index(drop=True)


def load_supplemental_data(
    files: pd.DataFrame,
    data_dictionary: pd.DataFrame | None,
    config: Config,
) -> dict[str, pd.DataFrame]:
    """Load market_cap, industry, and stock_info tables separately from prices."""

    logger = logging.getLogger("alpha_coursework")
    files_with_roles = attach_file_roles(files, data_dictionary)
    files_with_roles = _ensure_file_roles(files_with_roles, config)
    supplemental_roles = {"market_cap", "industry", "stock_info"}
    supplemental_files = files_with_roles.loc[files_with_roles["file_role"].isin(supplemental_roles)].copy()

    frames: dict[str, list[pd.DataFrame]] = {role: [] for role in supplemental_roles}
    if supplemental_files.empty:
        logger.info("No supplemental files detected by file_role.")
        return {role: pd.DataFrame() for role in supplemental_roles}

    for _, file_row in supplemental_files.iterrows():
        role = str(file_row["file_role"])
        path = Path(file_row["path"])
        try:
            logger.info("Loading supplemental file role=%s: %s", role, path.name)
            raw = read_market_file(path)
            raw.columns = [str(column).strip() for column in raw.columns]
            mapping = infer_column_mapping(raw)
            candidate_roles = [role]
            if role in {"industry", "stock_info"}:
                if "industry" in mapping and "industry" not in candidate_roles:
                    candidate_roles.append("industry")
                if any(field in mapping for field in ("list_date", "is_st", "name")) and "stock_info" not in candidate_roles:
                    candidate_roles.append("stock_info")

            for candidate_role in candidate_roles:
                standardized = _standardize_supplemental_frame(raw, candidate_role, file_row)
                if standardized.empty:
                    logger.warning(
                        "Supplemental file standardized to empty frame, skipped: role=%s path=%s",
                        candidate_role,
                        path,
                    )
                    continue
                standardized["_source_file"] = file_row.get("relative_path", path.name)
                frames[candidate_role].append(standardized)
        except Exception as exc:
            logger.warning("读取辅助数据失败，已跳过: role=%s path=%s | %s", role, path, exc)

    supplemental: dict[str, pd.DataFrame] = {}
    for role in ("market_cap", "industry", "stock_info"):
        if frames[role]:
            combined = pd.concat(frames[role], ignore_index=True, sort=False)
            supplemental[role] = _deduplicate_supplemental_frame(combined, role)
        else:
            supplemental[role] = pd.DataFrame()
        logger.info("Supplemental role=%s loaded rows=%s", role, len(supplemental[role]))

    return supplemental


def _combine_supplemental_column(df: pd.DataFrame, column: str, suffix: str = "__supp") -> pd.DataFrame:
    """Fill an existing market column from a supplemental merge column."""

    supplement_column = f"{column}{suffix}"
    if supplement_column not in df.columns:
        return df
    if column in df.columns:
        df[column] = df[column].combine_first(df[supplement_column])
        df = df.drop(columns=[supplement_column])
    else:
        df = df.rename(columns={supplement_column: column})
    return df


def _coverage_ratio(df: pd.DataFrame, columns: Sequence[str]) -> float:
    """Share of rows with at least one non-null value among requested columns."""

    existing = [column for column in columns if column in df.columns]
    if not existing or df.empty:
        return 0.0
    return float(df[existing].notna().any(axis=1).mean())


def _merge_industry_asof(market: pd.DataFrame, industry: pd.DataFrame) -> pd.Series:
    """Point-in-time industry merge by code/date using backward asof."""

    left = market[["date", "code"]].copy()
    left["__row_id"] = np.arange(len(left))
    right = industry[["code", "industry", "effective_date"]].dropna(subset=["code", "industry", "effective_date"]).copy()
    if right.empty:
        return pd.Series(pd.NA, index=market.index, dtype="object")

    merged_parts: list[pd.DataFrame] = []
    right_groups = {code: part.sort_values("effective_date") for code, part in right.groupby("code", sort=False)}
    for code, left_part in left.groupby("code", sort=False):
        right_part = right_groups.get(code)
        if right_part is None or right_part.empty:
            temp = left_part[["__row_id"]].copy()
            temp["industry__supp"] = pd.NA
            merged_parts.append(temp)
            continue
        merged = pd.merge_asof(
            left_part.sort_values("date"),
            right_part[["effective_date", "industry"]].sort_values("effective_date"),
            left_on="date",
            right_on="effective_date",
            direction="backward",
        )
        merged = merged.rename(columns={"industry": "industry__supp"})
        merged_parts.append(merged[["__row_id", "industry__supp"]])

    if not merged_parts:
        return pd.Series(pd.NA, index=market.index, dtype="object")

    merged_all = pd.concat(merged_parts, ignore_index=True)
    result = pd.Series(pd.NA, index=np.arange(len(market)), dtype="object")
    row_ids = merged_all["__row_id"].to_numpy(dtype=int)
    result.iloc[row_ids] = merged_all["industry__supp"].to_numpy()
    result.index = market.index
    return result


def merge_supplemental_data(
    market_df: pd.DataFrame,
    supplemental: Mapping[str, pd.DataFrame],
    config: Config,
) -> pd.DataFrame:
    """Left-join supplemental data into the primary market panel and audit coverage."""

    ensure_output_dirs(config)
    logger = logging.getLogger("alpha_coursework")
    market = market_df.copy()
    market["date"] = pd.to_datetime(market["date"], errors="coerce").dt.normalize()
    market["code"] = _standardize_code_values(market["code"])

    audit_rows: list[dict[str, Any]] = []

    market_cap = supplemental.get("market_cap", pd.DataFrame())
    if market_cap is not None and not market_cap.empty:
        cap = market_cap.dropna(subset=["date", "code"]).copy()
        cap["date"] = pd.to_datetime(cap["date"], errors="coerce").dt.normalize()
        cap = cap.drop_duplicates(["date", "code"], keep="last")
        before_rows = len(market)
        market = market.merge(cap[["date", "code", "market_cap"]], on=["date", "code"], how="left", suffixes=("", "__supp"))
        market = _combine_supplemental_column(market, "market_cap")
        audit_rows.append(
            {
                "data_type": "market_cap",
                "found": True,
                "files_found": int(cap["_source_file"].nunique()) if "_source_file" in cap.columns else np.nan,
                "rows_loaded": int(len(cap)),
                "matched_rows": int(market["market_cap"].notna().sum()) if "market_cap" in market.columns else 0,
                "coverage": _coverage_ratio(market, ["market_cap"]),
                "point_in_time_aligned": True,
                "merge_method": "left join on date/code",
                "notes": f"市值表按 date/code 左连接；合并前主行情行数 {before_rows}。",
            }
        )
    else:
        audit_rows.append(
            {
                "data_type": "market_cap",
                "found": False,
                "files_found": 0,
                "rows_loaded": 0,
                "matched_rows": int(market["market_cap"].notna().sum()) if "market_cap" in market.columns else 0,
                "coverage": _coverage_ratio(market, ["market_cap"]),
                "point_in_time_aligned": False,
                "merge_method": "not merged",
                "notes": "未发现独立市值辅助表；若主行情自身包含 market_cap，则沿用该字段。",
            }
        )

    industry = supplemental.get("industry", pd.DataFrame())
    if industry is not None and not industry.empty:
        ind = industry.copy()
        has_time_field = "effective_date" in ind.columns and ind["effective_date"].notna().any()
        if has_time_field:
            market["industry__supp"] = _merge_industry_asof(market, ind)
            market = _combine_supplemental_column(market, "industry")
            merge_method = "merge_asof by code/date, backward"
            notes = "行业表按 code 分组，并以 effective_date/ann_date/date 对 date 做 backward asof，避免使用未来行业信息。"
        else:
            ind = ind.dropna(subset=["code", "industry"]).drop_duplicates("code", keep="last")
            market = market.merge(ind[["code", "industry"]], on="code", how="left", suffixes=("", "__supp"))
            market = _combine_supplemental_column(market, "industry")
            merge_method = "left join on code"
            notes = "行业表缺少 effective_date/ann_date/date，无法做时点对齐；仅按 code 合并，这是数据限制。"

        audit_rows.append(
            {
                "data_type": "industry",
                "found": True,
                "files_found": int(ind["_source_file"].nunique()) if "_source_file" in ind.columns else np.nan,
                "rows_loaded": int(len(ind)),
                "matched_rows": int(market["industry"].notna().sum()) if "industry" in market.columns else 0,
                "coverage": _coverage_ratio(market, ["industry"]),
                "point_in_time_aligned": bool(has_time_field),
                "merge_method": merge_method,
                "notes": notes,
            }
        )
    else:
        audit_rows.append(
            {
                "data_type": "industry",
                "found": False,
                "files_found": 0,
                "rows_loaded": 0,
                "matched_rows": int(market["industry"].notna().sum()) if "industry" in market.columns else 0,
                "coverage": _coverage_ratio(market, ["industry"]),
                "point_in_time_aligned": False,
                "merge_method": "not merged",
                "notes": "未发现独立行业辅助表；若主行情自身包含 industry，则沿用该字段。",
            }
        )

    stock_info = supplemental.get("stock_info", pd.DataFrame())
    if stock_info is not None and not stock_info.empty:
        info_files_found = int(stock_info["_source_file"].nunique()) if "_source_file" in stock_info.columns else np.nan
        info_columns = [column for column in ("code", "list_date", "is_st", "name") if column in stock_info.columns]
        info = stock_info.loc[:, info_columns].drop_duplicates("code", keep="last")
        market = market.merge(info, on="code", how="left", suffixes=("", "__supp"))
        for column in ("list_date", "is_st", "name"):
            market = _combine_supplemental_column(market, column)
        audit_rows.append(
            {
                "data_type": "stock_info",
                "found": True,
                "files_found": info_files_found,
                "rows_loaded": int(len(info)),
                "matched_rows": int(_coverage_ratio(market, ["list_date", "is_st", "name"]) * len(market)),
                "coverage": _coverage_ratio(market, ["list_date", "is_st", "name"]),
                "point_in_time_aligned": False,
                "merge_method": "left join on code",
                "notes": "股票基本信息按 code 合并；list_date 用于新股过滤，is_st 若无时点字段则视为静态辅助信息。",
            }
        )
    else:
        audit_rows.append(
            {
                "data_type": "stock_info",
                "found": False,
                "files_found": 0,
                "rows_loaded": 0,
                "matched_rows": int(_coverage_ratio(market, ["list_date", "is_st", "name"]) * len(market)),
                "coverage": _coverage_ratio(market, ["list_date", "is_st", "name"]),
                "point_in_time_aligned": False,
                "merge_method": "not merged",
                "notes": "未发现独立股票基本信息表；若主行情自身包含 list_date/is_st，则沿用原字段。",
            }
        )

    audit = pd.DataFrame(audit_rows)
    if not audit.empty:
        # Keep legacy column names for existing report readers while exposing
        # the clearer coursework-facing names requested in the assignment.
        audit["supplemental_type"] = audit["data_type"]
        audit["rows"] = audit["rows_loaded"]
        audit["coverage_ratio"] = audit["coverage"]
        audit["time_aligned"] = audit["point_in_time_aligned"]
        preferred_columns = [
            "supplemental_type",
            "found",
            "rows",
            "coverage_ratio",
            "time_aligned",
            "notes",
            "data_type",
            "files_found",
            "rows_loaded",
            "matched_rows",
            "coverage",
            "point_in_time_aligned",
            "merge_method",
        ]
        audit = audit.loc[:, [column for column in preferred_columns if column in audit.columns]]
    audit_path = config.tables_dir / "supplemental_merge_audit.csv"
    audit.to_csv(audit_path, index=False, encoding="utf-8-sig")
    logger.info("Supplemental merge audit saved to %s: %s", audit_path, audit.to_dict(orient="records"))
    return market


# =============================================================================
# Field Auto-Recognition
# =============================================================================


def infer_field_map(data_dictionary: pd.DataFrame) -> FieldMap:
    """Infer canonical field names from inspected raw columns.

    Inputs:
        data_dictionary: Output of `inspect_data_dictionary`.

    Outputs:
        FieldMap with canonical names mapped to actual local columns.
    """

    source = data_dictionary.copy()
    if "file_role" in source.columns:
        market_source = source.loc[source["file_role"].isin(["market_daily", "market_intraday"])].copy()
        if not market_source.empty:
            source = market_source
        else:
            logging.getLogger("alpha_coursework").warning(
                "数据字典中未找到 market_daily/market_intraday 文件，字段映射将退回使用全部文件。"
            )

    columns: list[str] = []
    has_filename_date = False

    for _, row in source.iterrows():
        try:
            columns.extend(json.loads(row.get("columns", "[]")))
        except (TypeError, json.JSONDecodeError):
            pass
        try:
            date_candidates = json.loads(row.get("date_column_candidates", "[]"))
            has_filename_date = has_filename_date or "<from_filename>" in date_candidates
        except (TypeError, json.JSONDecodeError):
            pass

    if has_filename_date and "date" not in columns:
        columns.append("date")

    columns = list(dict.fromkeys(str(column).strip() for column in columns if str(column).strip()))
    mapping = infer_column_mapping(pd.DataFrame(columns=columns))
    return _field_map_from_mapping(mapping)


def infer_column_mapping(df: pd.DataFrame) -> dict[str, str]:
    """Infer standard field names from one DataFrame's real columns.

    Inputs:
        df: Raw DataFrame read from a local csv/xlsx/xls/parquet/pkl/feather file.

    Outputs:
        Dictionary mapping standard names such as date, code, close, volume to
        the actual column names in `df`.
    """

    columns = [str(column).strip() for column in df.columns]
    exact_lookup: dict[str, str] = {}
    normalised_lookup: dict[str, str] = {}
    for column in columns:
        exact_lookup.setdefault(column.lower(), column)
        normalised_lookup.setdefault(_normalise_column_name(column), column)

    mapping: dict[str, str] = {}
    used_columns: set[str] = set()

    for standard_field, aliases in FIELD_CANDIDATES.items():
        matched: str | None = None

        for alias in aliases:
            candidate = exact_lookup.get(str(alias).strip().lower())
            if candidate is not None and candidate not in used_columns:
                matched = candidate
                break

        if matched is None:
            for alias in aliases:
                candidate = normalised_lookup.get(_normalise_column_name(alias))
                if candidate is not None and candidate not in used_columns:
                    matched = candidate
                    break

        if matched is not None:
            mapping[standard_field] = matched
            used_columns.add(matched)

    return mapping


def validate_field_map(field_map: FieldMap, require_daily_ohlcv: bool = True) -> None:
    """Validate required fields before downstream processing.

    Inputs:
        field_map: Inferred field mapping.
        require_daily_ohlcv: Whether to require symbol/open/high/low/close/volume/amount.

    Outputs:
        None. Raises a clear ValueError if a required field is missing.
    """

    mapping = asdict(field_map)
    required = REQUIRED_FIELDS if require_daily_ohlcv else ("date", "code")
    missing_required = [field for field in required if not mapping.get(field)]
    if missing_required:
        available = {field: value for field, value in mapping.items() if value}
        raise ValueError(
            "缺少必要字段，无法继续读取主行情表: "
            f"{missing_required}. 已识别字段映射: {available}. "
            "请检查 DATA_DIR 数据列名，或在 FIELD_CANDIDATES 中补充别名。"
        )

    missing_optional = [field for field in OPTIONAL_FIELDS if not mapping.get(field)]
    if missing_optional:
        message = "缺少非必要字段，不中断程序: " + ", ".join(missing_optional)
        logging.getLogger("alpha_coursework").warning(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)


def normalize_raw_columns(raw: pd.DataFrame, field_map: FieldMap) -> pd.DataFrame:
    """Rename raw data to canonical column names.

    Inputs:
        raw: Original DataFrame from local files.
        field_map: Inferred mapping.

    Outputs:
        DataFrame using canonical columns such as date, symbol, open, high,
        low, close, pre_close, volume, amount, and trade_num when available.
    """

    df = raw.copy()
    df.columns = [str(column).strip() for column in df.columns]

    rename_map: dict[str, str] = {}
    field_map_dict = asdict(field_map)
    for standard_field in STANDARD_RENAME_FIELDS:
        real_field = field_map_dict.get(standard_field)
        if real_field and real_field in df.columns and real_field not in rename_map:
            rename_map[real_field] = standard_field

    df = df.rename(columns=rename_map)

    missing_required = [field for field in REQUIRED_FIELDS if field not in df.columns]
    if missing_required:
        raise ValueError(
            f"标准化后仍缺少必要字段: {missing_required}. "
            f"当前列: {list(df.columns)}. 字段映射: {rename_map}"
        )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().all():
        raise ValueError("date 字段无法转换为 datetime，请检查日期列格式。")

    code = df["code"].astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    numeric_code = code.str.fullmatch(r"\d{1,6}", na=False)
    code.loc[numeric_code] = code.loc[numeric_code].str.zfill(6)
    df["code"] = code.astype(str)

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
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in ("list_date",):
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")

    sort_columns = ["code", "date"]
    if "time" in df.columns:
        sort_columns.append("time")
    df = df.sort_values(sort_columns).reset_index(drop=True)
    return df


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


# =============================================================================
# Data Preprocessing
# =============================================================================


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

    missing_required = [column for column in ("date", "code", "open", "high", "low", "close", "volume") if column not in daily.columns]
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


# =============================================================================
# Factor Calculation
# =============================================================================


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
    denominator = np.sum(x_centered * x_centered)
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
        df.groupby("code", sort=False)[column]
        .rolling(window, min_periods=min_periods)
        .apply(_linear_slope, raw=True)
    )
    return result.reset_index(level=0, drop=True).reindex(df.index)


def _save_factor_definitions(factor_cols: Sequence[str], config: Config) -> Path:
    """Save factor definitions for computed factor columns."""

    lookup = _factor_definition_lookup()
    definitions = [lookup[name] for name in factor_cols if name in lookup]
    definition_df = pd.DataFrame(definitions, columns=["factor_name", "category", "formula", "economic_logic"])
    path = config.tables_dir / "factor_definition.csv"
    definition_df.to_csv(path, index=False, encoding="utf-8-sig")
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

    lookup = _factor_definition_lookup()
    categories = {
        "动量与反转类": "momentum_reversal",
        "波动率与风险类": "volatility_risk",
        "成交量与流动性类": "volume_liquidity",
        "量价关系类": "price_volume",
        "日内结构类": "intraday_structure",
    }
    return [
        FactorSpec(
            name=definition["factor_name"],
            family=categories.get(definition["category"], "price_volume"),
            lookback=120 if definition["factor_name"] == "high_120_ratio" else 20,
            required_fields=("adj_close", "volume"),
            description=lookup[definition["factor_name"]]["economic_logic"],
        )
        for definition in FACTOR_DEFINITIONS
    ]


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
        raise ValueError(f"因子计算要求日频唯一 (date, code)，但发现重复行: {duplicate_count}")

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


def lag_factors_for_prediction(factors: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Lag all factor values by one trading day per stock.

    Inputs:
        factors: Raw factor panel indexed by (date, symbol).
        config: factor_lag_days, normally 1.

    Outputs:
        Feature panel indexed by prediction/return date. For date T+1, values
        come from factors computed no later than date T.
    """

    logger = logging.getLogger("alpha_coursework")
    panel = _ensure_panel_index(factors)
    if isinstance(panel, pd.Series):
        panel = panel.to_frame()

    if config.factor_lag_days < 1:
        raise ValueError("factor_lag_days 必须 >= 1，才能避免使用当日刚计算出的 raw factor。")

    lagged = panel.groupby(level="code", sort=False).shift(config.factor_lag_days)
    lagged.index = panel.index
    logger.info(
        "Lagged raw factors by %s trading day(s). Effective factor at date=t uses raw factor from t-%s.",
        config.factor_lag_days,
        config.factor_lag_days,
    )
    return lagged


# =============================================================================
# Factor Preprocessing
# =============================================================================


def winsorize_cross_section(features: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Winsorize factors by trading-date cross section.

    Inputs:
        features: Lagged factor panel indexed by (date, symbol).
        config: winsor_lower and winsor_upper quantiles.

    Outputs:
        Winsorized factor panel with same shape and index.
    """

    panel = _ensure_panel_index(features)
    if isinstance(panel, pd.Series):
        panel = panel.to_frame()

    output = panel.replace([np.inf, -np.inf], np.nan).copy()
    min_count = config.min_factor_cross_section_count
    warning_rows: list[dict[str, Any]] = []

    for date, idx in output.groupby(level="date", sort=True).indices.items():
        for column in output.columns:
            values = output.iloc[idx][column]
            valid_count = int(values.notna().sum())
            if valid_count < min_count:
                output.iloc[idx, output.columns.get_loc(column)] = np.nan
                warning_rows.append(
                    {
                        "date": date,
                        "factor": column,
                        "stage": "mad_winsorize",
                        "valid_count": valid_count,
                        "message": f"valid samples fewer than {min_count}",
                    }
                )
                continue

            median = values.median()
            mad = (values - median).abs().median()
            if not np.isfinite(median) or not np.isfinite(mad):
                output.iloc[idx, output.columns.get_loc(column)] = np.nan
                continue
            lower = median - 5.0 * mad
            upper = median + 5.0 * mad
            output.iloc[idx, output.columns.get_loc(column)] = values.clip(lower, upper).to_numpy()

    if warning_rows:
        logging.getLogger("alpha_coursework").warning(
            "MAD winsorization skipped %s date-factor slices due to valid samples < %s.",
            len(warning_rows),
            min_count,
        )
    return output


def standardize_cross_section(features: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Z-score factors by trading-date cross section.

    Inputs:
        features: Winsorized factor panel indexed by (date, symbol).
        config: Minimum cross-section count.

    Outputs:
        Standardized factor panel with mean approximately 0 and std 1 per date.
    """

    panel = _ensure_panel_index(features)
    if isinstance(panel, pd.Series):
        panel = panel.to_frame()

    output = panel.replace([np.inf, -np.inf], np.nan).copy()
    min_count = config.min_factor_cross_section_count

    for date, idx in output.groupby(level="date", sort=True).indices.items():
        for column in output.columns:
            values = output.iloc[idx][column]
            valid_count = int(values.notna().sum())
            if valid_count < min_count:
                output.iloc[idx, output.columns.get_loc(column)] = np.nan
                continue

            median = values.median()
            filled = values.fillna(median)
            mean = filled.mean()
            std = filled.std(ddof=0)
            if not np.isfinite(mean) or not np.isfinite(std) or std == 0:
                output.iloc[idx, output.columns.get_loc(column)] = np.nan
                continue
            output.iloc[idx, output.columns.get_loc(column)] = ((filled - mean) / std).to_numpy()

    return output


def _mad_fill_zscore_by_date(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    config: Config,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """MAD clip, median-fill, and z-score raw/effective factors by date."""

    output = df.copy()
    output[list(factor_cols)] = output[list(factor_cols)].replace([np.inf, -np.inf], np.nan)
    min_count = config.min_factor_cross_section_count
    warning_rows: list[dict[str, Any]] = []

    for date, idx in output.groupby("date", sort=True).indices.items():
        for factor in factor_cols:
            values = output.loc[idx, factor].astype(float)
            valid_count = int(values.notna().sum())

            if valid_count < min_count:
                output.loc[idx, factor] = np.nan
                warning_rows.append(
                    {
                        "date": pd.Timestamp(date),
                        "factor": factor,
                        "stage": "mad_fill_zscore",
                        "valid_count": valid_count,
                        "message": f"valid samples fewer than {min_count}; set to NaN",
                    }
                )
                continue

            median = values.median()
            mad = (values - median).abs().median()
            if not np.isfinite(median) or not np.isfinite(mad):
                output.loc[idx, factor] = np.nan
                warning_rows.append(
                    {
                        "date": pd.Timestamp(date),
                        "factor": factor,
                        "stage": "mad_fill_zscore",
                        "valid_count": valid_count,
                        "message": "median or MAD is not finite; set to NaN",
                    }
                )
                continue

            lower = median - 5.0 * mad
            upper = median + 5.0 * mad
            clipped = values.clip(lower, upper)
            fill_value = clipped.median()
            if not np.isfinite(fill_value):
                fill_value = median
            filled = clipped.fillna(fill_value)
            mean = filled.mean()
            std = filled.std(ddof=0)

            if not np.isfinite(mean) or not np.isfinite(std) or std == 0:
                output.loc[idx, factor] = np.nan
                warning_rows.append(
                    {
                        "date": pd.Timestamp(date),
                        "factor": factor,
                        "stage": "mad_fill_zscore",
                        "valid_count": valid_count,
                        "message": "cross-sectional standard deviation is zero or invalid; set to NaN",
                    }
                )
                continue

            output.loc[idx, factor] = ((filled - mean) / std).to_numpy()

    return output, warning_rows


def _neutralize_factors_by_date(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    config: Config,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Neutralize factors against log market cap and industry dummies by date."""

    output = df.copy()
    warning_rows: list[dict[str, Any]] = []
    min_count = config.min_factor_cross_section_count

    for date, idx in output.groupby("date", sort=True).indices.items():
        date_slice = output.loc[idx]
        log_cap = date_slice["log_market_cap"].astype(float).replace([np.inf, -np.inf], np.nan)

        finite_cap_count = int(np.isfinite(log_cap).sum())
        if finite_cap_count < min_count:
            warning_rows.append(
                {
                    "date": pd.Timestamp(date),
                    "factor": "__all__",
                    "stage": "neutralize",
                    "valid_count": finite_cap_count,
                    "message": f"finite log_market_cap samples fewer than {min_count}; keep z-scored factors",
                }
            )
            continue

        cap_fill = log_cap.median()
        cap = log_cap.fillna(cap_fill)
        cap_std = cap.std(ddof=0)
        if np.isfinite(cap_std) and cap_std > 0:
            cap = (cap - cap.mean()) / cap_std
        else:
            cap = pd.Series(0.0, index=cap.index)

        industry = date_slice["industry"].astype("string").fillna("UNKNOWN")
        industry_dummies = pd.get_dummies(industry, prefix="ind", drop_first=True, dtype=float)
        design = pd.concat(
            [
                pd.Series(1.0, index=date_slice.index, name="const"),
                cap.rename("log_market_cap"),
                industry_dummies,
            ],
            axis=1,
        )

        X = design.to_numpy(dtype=float)
        if X.shape[0] < min_count or X.shape[0] <= X.shape[1]:
            warning_rows.append(
                {
                    "date": pd.Timestamp(date),
                    "factor": "__all__",
                    "stage": "neutralize",
                    "valid_count": int(X.shape[0]),
                    "message": "regression design has too few rows relative to controls; keep z-scored factors",
                }
            )
            continue

        for factor in factor_cols:
            y = date_slice[factor].astype(float)
            valid = np.isfinite(y.to_numpy()) & np.isfinite(X).all(axis=1)
            valid_count = int(valid.sum())
            if valid_count < min_count or valid_count <= X.shape[1]:
                warning_rows.append(
                    {
                        "date": pd.Timestamp(date),
                        "factor": factor,
                        "stage": "neutralize",
                        "valid_count": valid_count,
                        "message": "valid regression samples too few; keep z-scored factor",
                    }
                )
                continue

            X_valid = X[valid]
            y_valid = y.to_numpy(dtype=float)[valid]
            try:
                beta, *_ = np.linalg.lstsq(X_valid, y_valid, rcond=None)
            except np.linalg.LinAlgError as exc:
                warning_rows.append(
                    {
                        "date": pd.Timestamp(date),
                        "factor": factor,
                        "stage": "neutralize",
                        "valid_count": valid_count,
                        "message": f"lstsq failed: {exc}; keep z-scored factor",
                    }
                )
                continue

            if not np.isfinite(beta).all():
                warning_rows.append(
                    {
                        "date": pd.Timestamp(date),
                        "factor": factor,
                        "stage": "neutralize",
                        "valid_count": valid_count,
                        "message": "non-finite regression coefficient; keep z-scored factor",
                    }
                )
                continue

            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                predicted = X_valid @ beta
                residual = y_valid - predicted
            finite_residual = np.isfinite(residual)
            finite_residual_count = int(finite_residual.sum())
            if finite_residual_count < min_count:
                warning_rows.append(
                    {
                        "date": pd.Timestamp(date),
                        "factor": factor,
                        "stage": "neutralize",
                        "valid_count": finite_residual_count,
                        "message": "finite residual samples too few; keep z-scored factor",
                    }
                )
                continue
            if finite_residual_count < valid_count:
                warning_rows.append(
                    {
                        "date": pd.Timestamp(date),
                        "factor": factor,
                        "stage": "neutralize",
                        "valid_count": finite_residual_count,
                        "message": "some non-finite residuals ignored during neutralization",
                    }
                )

            target_index = date_slice.index[valid][finite_residual]
            output.loc[target_index, factor] = residual[finite_residual]

    return output, warning_rows


def post_neutralize_zscore_by_date(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    config: Config,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Median-fill and z-score neutralized residual factors by date."""

    output = df.copy()
    output[list(factor_cols)] = output[list(factor_cols)].replace([np.inf, -np.inf], np.nan)
    min_count = config.min_factor_cross_section_count
    warning_rows: list[dict[str, Any]] = []

    for date, idx in output.groupby("date", sort=True).indices.items():
        for factor in factor_cols:
            values = output.loc[idx, factor].astype(float)
            valid_count = int(values.notna().sum())

            if valid_count < min_count:
                output.loc[idx, factor] = np.nan
                warning_rows.append(
                    {
                        "date": pd.Timestamp(date),
                        "factor": factor,
                        "stage": "post_neutralize_zscore",
                        "valid_count": valid_count,
                        "message": f"valid neutralized samples fewer than {min_count}; set to NaN",
                    }
                )
                continue

            median = values.median()
            if not np.isfinite(median):
                output.loc[idx, factor] = np.nan
                warning_rows.append(
                    {
                        "date": pd.Timestamp(date),
                        "factor": factor,
                        "stage": "post_neutralize_zscore",
                        "valid_count": valid_count,
                        "message": "neutralized median is not finite; set to NaN",
                    }
                )
                continue

            filled = values.fillna(median)
            mean = filled.mean()
            std = filled.std(ddof=0)
            if not np.isfinite(mean) or not np.isfinite(std) or std == 0:
                output.loc[idx, factor] = np.nan
                warning_rows.append(
                    {
                        "date": pd.Timestamp(date),
                        "factor": factor,
                        "stage": "post_neutralize_zscore",
                        "valid_count": valid_count,
                        "message": "neutralized residual standard deviation is zero or invalid; set to NaN",
                    }
                )
                continue

            output.loc[idx, factor] = ((filled - mean) / std).to_numpy()

    return output, warning_rows


def preprocess_factors(
    raw_factor_df: pd.DataFrame,
    factor_cols: Sequence[str],
    config: Config,
) -> tuple[pd.DataFrame, list[str]]:
    """Prepare factors for IC, backtest, and model training.

    Inputs:
        raw_factor_df:
            DataFrame containing date, code, and raw factor columns.
        factor_cols:
            Raw factor column names to shift and preprocess.
        config:
            Factor lag, cross-sectional minimum sample, and output paths.

    Outputs:
        processed_df:
            DataFrame with effective, MAD-clipped, median-filled, z-scored, and
            optionally neutralized factor columns. Factor column names are kept.
        processed_factor_cols:
            Factor columns that were processed.
    """

    logger = logging.getLogger("alpha_coursework")
    if not factor_cols:
        raise ValueError("factor_cols 为空，无法进行因子预处理。")

    missing_base = [column for column in ("date", "code") if column not in raw_factor_df.columns]
    if missing_base:
        raise ValueError(f"raw_factor_df 缺少必要列: {missing_base}")

    missing_factors = [factor for factor in factor_cols if factor not in raw_factor_df.columns]
    if missing_factors:
        raise ValueError(f"raw_factor_df 缺少以下 raw factor 列: {missing_factors[:20]}")

    processed_factor_cols = list(dict.fromkeys(factor_cols))
    processed = raw_factor_df.copy()
    processed = _coerce_standard_columns(processed)
    processed = processed.sort_values(["code", "date"]).reset_index(drop=True)

    logger.info(
        "Shifting %s raw factors by %s trading day(s) within each code before cross-sectional preprocessing.",
        len(processed_factor_cols),
        config.factor_lag_days,
    )
    if config.factor_lag_days < 1:
        raise ValueError("factor_lag_days 必须 >= 1，因子预处理前必须先滞后一日以避免未来信息。")
    processed[processed_factor_cols] = (
        processed.groupby("code", sort=False)[processed_factor_cols].shift(config.factor_lag_days)
    )

    if "market_cap" in processed.columns:
        processed["log_market_cap"] = np.where(
            processed["market_cap"].astype(float) > 0,
            np.log(processed["market_cap"].astype(float)),
            np.nan,
        )
        logger.info("market_cap found; added log_market_cap for optional neutralization.")
    else:
        logger.info("market_cap not found; skip log_market_cap and market-cap neutralization.")

    processed, warning_rows = _mad_fill_zscore_by_date(processed, processed_factor_cols, config)

    neutralize_enabled = {"industry", "log_market_cap"}.issubset(processed.columns)
    if neutralize_enabled:
        logger.info("industry and market_cap found; neutralizing factors by date using log_market_cap and industry dummies.")
        processed, neutralize_warnings = _neutralize_factors_by_date(processed, processed_factor_cols, config)
        warning_rows.extend(neutralize_warnings)
        logger.info("Re-standardizing neutralized factor residuals by date before equal-weight/model use.")
        processed, post_neutralize_warnings = post_neutralize_zscore_by_date(
            processed,
            processed_factor_cols,
            config,
        )
        warning_rows.extend(post_neutralize_warnings)
    else:
        missing = [column for column in ("industry", "market_cap") if column not in processed.columns]
        logger.info(
            "Skip industry/market-cap neutralization because required field(s) missing: %s. Only MAD/fill/zscore applied.",
            ", ".join(missing),
        )

    processed[processed_factor_cols] = processed[processed_factor_cols].replace([np.inf, -np.inf], np.nan)

    warning_path = config.tables_dir / "factor_preprocess_warnings.csv"
    if warning_rows:
        warning_df = pd.DataFrame(warning_rows)
        warning_df.to_csv(warning_path, index=False, encoding="utf-8-sig")
        summary = warning_df.groupby(["stage", "factor"], dropna=False).size().reset_index(name="n_events")
        logger.warning(
            "Factor preprocessing recorded %s warning events; details saved to %s; first summary rows: %s",
            len(warning_rows),
            warning_path,
            summary.head(10).to_dict(orient="records"),
        )
    else:
        pd.DataFrame(columns=["date", "factor", "stage", "valid_count", "message"]).to_csv(
            warning_path,
            index=False,
            encoding="utf-8-sig",
        )
        logger.info("Factor preprocessing completed with no low-sample or neutralization warnings.")

    processed_path = config.tables_dir / "factors_processed.parquet"
    processed.to_parquet(processed_path, index=False)
    non_null_ratio = processed[processed_factor_cols].notna().mean().mean()
    logger.info(
        "Processed factors saved to %s. shape=%s, factor_count=%s, average_non_null_ratio=%.4f",
        processed_path,
        processed.shape,
        len(processed_factor_cols),
        float(non_null_ratio) if np.isfinite(non_null_ratio) else np.nan,
    )
    return processed, processed_factor_cols


# =============================================================================
# Label Alignment
# =============================================================================


def make_realized_returns(daily: pd.DataFrame, config: Config) -> pd.Series:
    """Build next-period realized stock returns for backtests and labels.

    Inputs:
        daily: Clean daily panel with close prices.
        config: label_horizon_days.

    Outputs:
        Series indexed by (date, symbol), where date is the realization date.
        With factor lagging, feature(date=T+1) predicts return realized on T+1.
    """

    if not {"date", "code"}.issubset(daily.columns):
        raise ValueError("make_realized_returns 需要 date/code 列。")

    if "label_ret_fwd1" in daily.columns:
        label = daily.set_index(["date", "code"])["label_ret_fwd1"].copy()
    else:
        if "adj_close" not in daily.columns:
            raise ValueError("缺少 label_ret_fwd1 和 adj_close，无法计算未来收益标签。")
        sorted_daily = daily.sort_values(["code", "date"]).copy()
        label_values = (
            sorted_daily.groupby("code", sort=False)["adj_close"].shift(-config.label_horizon_days)
            / sorted_daily["adj_close"]
            - 1
        )
        label = pd.Series(
            label_values.to_numpy(),
            index=pd.MultiIndex.from_frame(sorted_daily[["date", "code"]]),
            name="label_ret_fwd1",
        )

    label.index = pd.MultiIndex.from_arrays(
        [
            pd.to_datetime(label.index.get_level_values("date")),
            label.index.get_level_values("code").astype(str),
        ],
        names=["date", "code"],
    )
    label = label.sort_index()
    label.name = "label_ret_fwd1"
    logging.getLogger("alpha_coursework").info(
        "Built forward return labels: count=%s, non_null=%s",
        len(label),
        int(label.notna().sum()),
    )
    return label


def align_features_labels(
    features: pd.DataFrame,
    realized_returns: pd.Series,
    sample_filter: pd.Series,
    config: Config,
) -> tuple[pd.DataFrame, pd.Series]:
    """Align feature matrix and prediction target without future information.

    Inputs:
        features: Lagged, preprocessed factor panel.
        realized_returns: Return Series from `make_realized_returns`.
        sample_filter: Eligibility mask.
        config: Date range and minimum sample settings.

    Outputs:
        X, y with identical (date, symbol) index and no look-ahead leakage.
    """

    logger = logging.getLogger("alpha_coursework")
    X = _ensure_panel_index(features)
    if isinstance(X, pd.Series):
        X = X.to_frame("score")

    y = realized_returns.copy()
    if not isinstance(y.index, pd.MultiIndex):
        raise ValueError("realized_returns 必须使用 (date, code) MultiIndex。")
    y.index = pd.MultiIndex.from_arrays(
        [
            pd.to_datetime(y.index.get_level_values("date")),
            y.index.get_level_values("code").astype(str),
        ],
        names=["date", "code"],
    )
    y = y.sort_index().rename("label_ret_fwd1")

    if isinstance(sample_filter, pd.DataFrame):
        if "is_tradable" in sample_filter.columns:
            mask = _ensure_panel_index(sample_filter)["is_tradable"]
        else:
            raise ValueError("sample_filter DataFrame 需要 is_tradable 列。")
    else:
        mask = sample_filter.copy()
        if not isinstance(mask.index, pd.MultiIndex):
            raise ValueError("sample_filter Series 必须使用 (date, code) MultiIndex。")
        mask.index = pd.MultiIndex.from_arrays(
            [
                pd.to_datetime(mask.index.get_level_values("date")),
                mask.index.get_level_values("code").astype(str),
            ],
            names=["date", "code"],
        )
    mask = mask.sort_index().astype(bool).rename("is_tradable")

    aligned = X.join(y, how="inner").join(mask, how="inner")
    before = len(aligned)
    aligned = aligned.loc[aligned["is_tradable"]].drop(columns=["is_tradable"])
    aligned = aligned.replace([np.inf, -np.inf], np.nan)
    aligned = aligned.dropna(subset=["label_ret_fwd1"])

    feature_columns = [column for column in aligned.columns if column != "label_ret_fwd1"]
    aligned = aligned.dropna(subset=feature_columns, how="all")
    X_aligned = aligned[feature_columns]
    y_aligned = aligned["label_ret_fwd1"]

    logger.info(
        "Aligned effective factors and labels without look-ahead: before=%s, after=%s, features=%s",
        before,
        len(aligned),
        len(feature_columns),
    )
    return X_aligned, y_aligned


def split_by_time(
    X: pd.DataFrame,
    y: pd.Series,
    config: Config,
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Split panel samples into train, validation, and test periods.

    Inputs:
        X: Feature matrix indexed by (date, symbol).
        y: Label Series with the same index.
        config: Train/valid/test date boundaries.

    Outputs:
        Dictionary with keys train, valid, and test. Each value is (X_part, y_part).
    """

    X_panel = _ensure_panel_index(X)
    if isinstance(X_panel, pd.Series):
        X_panel = X_panel.to_frame()

    y_panel = y.copy()
    if not isinstance(y_panel.index, pd.MultiIndex):
        raise ValueError("y 必须使用 (date, code) MultiIndex。")
    y_panel = y_panel.sort_index()

    dates = pd.to_datetime(X_panel.index.get_level_values("date"))

    def select(start: str, end: str) -> tuple[pd.DataFrame, pd.Series]:
        mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
        part_X = X_panel.loc[mask]
        part_y = y_panel.reindex(part_X.index)
        return part_X, part_y

    return {
        "train": select(config.train_start, config.train_end),
        "valid": select(config.valid_start, config.valid_end),
        "test": select(config.test_start, config.test_end),
    }


# =============================================================================
# Single-Factor Backtest
# =============================================================================


def _safe_artifact_name(name: str) -> str:
    """Convert a factor/model name into a safe filename stem."""

    cleaned = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", str(name)).strip("_")
    return cleaned or "factor"


def _as_panel_series(series: pd.Series, name: str) -> pd.Series:
    """Normalize a Series to a sorted (date, code) MultiIndex."""

    out = series.copy()
    out.name = name
    if not isinstance(out.index, pd.MultiIndex):
        raise ValueError(f"{name} 必须使用 (date, code) MultiIndex。")
    if "date" not in out.index.names or "code" not in out.index.names:
        if out.index.nlevels < 2:
            raise ValueError(f"{name} 的 MultiIndex 至少需要 date/code 两层。")
        out.index = out.index.set_names(["date", "code"] + list(out.index.names[2:]))
    out.index = pd.MultiIndex.from_arrays(
        [
            pd.to_datetime(out.index.get_level_values("date")),
            out.index.get_level_values("code").astype(str),
        ],
        names=["date", "code"],
    )
    return out.sort_index()


def _annualized_return_from_daily(daily_returns: pd.Series, annualization_days: int) -> float:
    """Annualized arithmetic return from a daily return series."""

    values = daily_returns.dropna()
    if values.empty:
        return np.nan
    return float(values.mean() * annualization_days)


def _annualized_vol_from_daily(daily_returns: pd.Series, annualization_days: int) -> float:
    """Annualized volatility from daily returns."""

    values = daily_returns.dropna()
    if len(values) < 2:
        return np.nan
    return float(values.std(ddof=1) * np.sqrt(annualization_days))


def _information_ratio(daily_returns: pd.Series, annualization_days: int) -> float:
    """Annualized mean/std ratio for an active-return series."""

    values = daily_returns.dropna()
    if len(values) < 2:
        return np.nan
    std = values.std(ddof=1)
    if not np.isfinite(std) or std == 0:
        return np.nan
    return float(values.mean() / std * np.sqrt(annualization_days))


def calculate_max_drawdown(nav: pd.Series) -> float:
    """Calculate positive maximum drawdown magnitude from a NAV series.

    Inputs:
        nav: Net asset value or relative wealth series. It should usually start
            around 1. Values <= 0 are treated as invalid.

    Outputs:
        Positive maximum drawdown magnitude, e.g. 0.25 means -25%.
    """

    wealth = pd.Series(nav).replace([np.inf, -np.inf], np.nan).dropna()
    wealth = wealth.loc[wealth > 0]
    if wealth.empty:
        return np.nan
    running_peak = wealth.cummax()
    drawdown = wealth / running_peak - 1.0
    return float(max(0.0, -drawdown.min()))


def assign_factor_groups(
    scores: pd.Series,
    config: Config,
    descending: bool = True,
) -> pd.Series:
    """Assign daily cross-sectional 20 groups by score.

    Inputs:
        scores: Series indexed by (date, symbol).
        config: n_groups, normally 20.
        descending: If True, group 1 contains the highest score values.

    Outputs:
        Integer Series indexed by (date, symbol). Group labels run from 1 to 20.
    """

    logger = logging.getLogger("alpha_coursework")
    score_series = _as_panel_series(scores.dropna(), "score")
    n_groups = config.n_groups
    group_pieces: list[pd.Series] = []
    skipped: list[dict[str, Any]] = []

    for date, date_scores in score_series.groupby(level="date", sort=True):
        date_scores = date_scores.droplevel("date")
        n = len(date_scores)
        unique_count = int(date_scores.nunique(dropna=True))
        if n < n_groups or unique_count < n_groups:
            skipped.append(
                {
                    "date": pd.Timestamp(date),
                    "sample_count": n,
                    "unique_count": unique_count,
                    "reason": "sample_count_or_unique_count_less_than_group_num",
                }
            )
            continue

        try:
            qcut_key = -date_scores if descending else date_scores
            labels = list(range(1, n_groups + 1))
            groups = pd.qcut(qcut_key, q=n_groups, labels=labels, duplicates="raise")
            groups = pd.Series(groups.astype(int), index=date_scores.index)
        except Exception as exc:
            if unique_count < n_groups:
                skipped.append(
                    {
                        "date": pd.Timestamp(date),
                        "sample_count": n,
                        "unique_count": unique_count,
                        "reason": f"qcut_failed_and_too_few_unique_values: {exc}",
                    }
                )
                continue

            rank = date_scores.rank(method="first", ascending=not descending)
            groups = np.floor((rank - 1) * n_groups / n).astype(int) + 1
            groups = groups.clip(lower=1, upper=n_groups).astype(int)

        if set(groups.dropna().astype(int).unique()) != set(range(1, n_groups + 1)):
            skipped.append(
                {
                    "date": pd.Timestamp(date),
                    "sample_count": n,
                    "unique_count": unique_count,
                    "reason": "not_all_groups_present_after_assignment",
                }
            )
            continue

        groups.index = pd.MultiIndex.from_arrays(
            [[pd.Timestamp(date)] * len(groups), groups.index.astype(str)],
            names=["date", "code"],
        )
        group_pieces.append(groups.rename("group"))

    if skipped:
        logger.warning(
            "Skipped %s trading days during %s-group assignment; first examples: %s",
            len(skipped),
            n_groups,
            skipped[:5],
        )

    if not group_pieces:
        return pd.Series(dtype="Int64", name="group", index=pd.MultiIndex.from_arrays([[], []], names=["date", "code"]))

    return pd.concat(group_pieces).sort_index().astype(int)


def run_group_backtest(
    name: str,
    scores: pd.Series,
    realized_returns: pd.Series,
    sample_filter: pd.Series,
    config: Config,
) -> BacktestResult:
    """Run the 20-group equal-weight backtest for one factor or model score.

    Inputs:
        name: Factor/model score name.
        scores: Prediction scores indexed by (date, symbol).
        realized_returns: Same-date realized returns.
        sample_filter: Eligibility mask.
        config: Group count and annualization settings.

    Outputs:
        BacktestResult containing group returns, market equal-weight benchmark,
        cumulative excess curves, top-bottom return series, and metrics.
    """

    logger = logging.getLogger("alpha_coursework")
    n_groups = config.n_groups

    score_series = _as_panel_series(scores, name).rename("factor")
    return_series = _as_panel_series(realized_returns, "label_ret_fwd1").rename("label_ret_fwd1")

    if isinstance(sample_filter, pd.DataFrame):
        if "is_tradable" not in sample_filter.columns:
            raise ValueError("sample_filter DataFrame 必须包含 is_tradable 列。")
        mask_series = _ensure_panel_index(sample_filter)["is_tradable"]
    else:
        mask_series = sample_filter
    mask_series = _as_panel_series(mask_series.astype(bool), "is_tradable").rename("is_tradable")

    aligned = pd.concat([score_series, return_series, mask_series], axis=1, join="inner")
    aligned = aligned.replace([np.inf, -np.inf], np.nan)
    aligned = aligned.loc[
        aligned["is_tradable"]
        & aligned["factor"].notna()
        & aligned["label_ret_fwd1"].notna()
    ].copy()

    if aligned.empty:
        raise ValueError(f"{name}: 没有满足 is_tradable 且 factor/label 非缺失的样本。")

    groups = assign_factor_groups(aligned["factor"], config=config, descending=True)
    if groups.empty:
        raise ValueError(f"{name}: 所有交易日均无法分成 {n_groups} 组。")

    aligned = aligned.join(groups, how="inner")
    if aligned.empty:
        raise ValueError(f"{name}: 分组后没有剩余样本。")

    grouped_returns = (
        aligned.groupby(["date", "group"], sort=True)["label_ret_fwd1"]
        .mean()
        .unstack("group")
        .sort_index()
    )
    full_group_cols = list(range(1, n_groups + 1))
    grouped_returns = grouped_returns.reindex(columns=full_group_cols)
    grouped_returns = grouped_returns.dropna(how="any")
    if grouped_returns.empty:
        raise ValueError(f"{name}: 没有任何交易日同时拥有完整 {n_groups} 组收益。")

    valid_dates = grouped_returns.index
    benchmark_returns = (
        aligned.loc[aligned.index.get_level_values("date").isin(valid_dates)]
        .groupby(level="date")["label_ret_fwd1"]
        .mean()
        .reindex(valid_dates)
        .rename("benchmark_ret")
    )

    group_returns = grouped_returns.rename(columns={i: f"group_{i}" for i in full_group_cols})
    excess_returns = group_returns.sub(benchmark_returns, axis=0)
    excess_returns = excess_returns.rename(columns={col: f"excess_ret_{col}" for col in group_returns.columns})

    group_nav = (1.0 + group_returns).cumprod()
    benchmark_nav = (1.0 + benchmark_returns).cumprod()
    cumulative_excess = group_nav.div(benchmark_nav, axis=0) - 1.0
    cumulative_excess = cumulative_excess.rename(columns={col: f"excess_nav_{col}" for col in group_returns.columns})

    top_bottom_returns = (group_returns["group_1"] - group_returns[f"group_{n_groups}"]).rename("top_bottom_ret")

    metrics = calculate_backtest_metrics(
        name=name,
        group_returns=group_returns,
        benchmark_returns=benchmark_returns,
        scores=aligned["factor"],
        realized_returns=aligned["label_ret_fwd1"],
        config=config,
    )

    logger.info(
        "%s backtest completed: valid_days=%s, samples=%s, groups=%s",
        name,
        len(group_returns),
        len(aligned),
        n_groups,
    )
    return BacktestResult(
        name=name,
        group_returns=group_returns,
        benchmark_returns=benchmark_returns,
        excess_returns=excess_returns,
        cumulative_excess=cumulative_excess,
        top_bottom_returns=top_bottom_returns,
        metrics=metrics,
    )


def get_backtest_group_assignments(
    scores: pd.Series,
    realized_returns: pd.Series,
    sample_filter: pd.Series,
    config: Config,
) -> pd.Series:
    """Rebuild valid group membership for a backtest using the existing grouping rules."""

    score_series = _as_panel_series(scores, "factor").rename("factor")
    return_series = _as_panel_series(realized_returns, "label_ret_fwd1").rename("label_ret_fwd1")

    if isinstance(sample_filter, pd.DataFrame):
        if "is_tradable" not in sample_filter.columns:
            raise ValueError("sample_filter DataFrame 必须包含 is_tradable 列。")
        mask_series = _ensure_panel_index(sample_filter)["is_tradable"]
    else:
        mask_series = sample_filter
    mask_series = _as_panel_series(mask_series.astype(bool), "is_tradable").rename("is_tradable")

    aligned = pd.concat([score_series, return_series, mask_series], axis=1, join="inner")
    aligned = aligned.replace([np.inf, -np.inf], np.nan)
    aligned = aligned.loc[
        aligned["is_tradable"]
        & aligned["factor"].notna()
        & aligned["label_ret_fwd1"].notna()
    ].copy()
    if aligned.empty:
        return pd.Series(dtype="Int64", name="group", index=pd.MultiIndex.from_arrays([[], []], names=["date", "code"]))

    groups = assign_factor_groups(aligned["factor"], config=config, descending=True)
    if groups.empty:
        return groups

    grouped_returns = (
        aligned.join(groups, how="inner")
        .groupby(["date", "group"], sort=True)["label_ret_fwd1"]
        .mean()
        .unstack("group")
        .reindex(columns=list(range(1, config.n_groups + 1)))
        .dropna(how="any")
    )
    if grouped_returns.empty:
        return pd.Series(dtype="Int64", name="group", index=pd.MultiIndex.from_arrays([[], []], names=["date", "code"]))

    valid_dates = grouped_returns.index
    return groups.loc[groups.index.get_level_values("date").isin(valid_dates)].sort_index()


def calculate_backtest_metrics(
    name: str,
    group_returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    scores: pd.Series,
    realized_returns: pd.Series,
    config: Config,
) -> pd.Series:
    """Calculate performance and IC metrics.

    Inputs:
        name: Factor/model name.
        group_returns: Date x group return table.
        benchmark_returns: Equal-weight market benchmark by date.
        scores: Cross-sectional factor/model scores.
        realized_returns: Same-date realized returns.
        config: Annualization settings.

    Outputs:
        Series containing:
        - annualized excess return for each group or key groups
        - information ratio
        - excess maximum drawdown
        - top-bottom annualized return
        - top-bottom IR
        - mean RankIC and RankIC IR
    """

    n_groups = config.n_groups
    ann_days = config.annualization_days
    group_1 = "group_1"
    bottom_group = f"group_{n_groups}"
    if group_1 not in group_returns.columns or bottom_group not in group_returns.columns:
        raise ValueError(f"group_returns 必须包含 {group_1} 和 {bottom_group}。")

    benchmark_returns = benchmark_returns.reindex(group_returns.index)
    excess_returns = group_returns.sub(benchmark_returns, axis=0)
    group_nav = (1.0 + group_returns).cumprod()
    benchmark_nav = (1.0 + benchmark_returns).cumprod()
    relative_nav = group_nav.div(benchmark_nav, axis=0)

    top_excess = excess_returns[group_1]
    top_bottom = (group_returns[group_1] - group_returns[bottom_group]).rename("top_bottom_ret")
    top_bottom_nav = (1.0 + top_bottom.fillna(0.0)).cumprod()

    scores = _as_panel_series(scores, "factor")
    realized_returns = _as_panel_series(realized_returns, "label_ret_fwd1")
    ic_input = pd.concat([scores, realized_returns], axis=1, join="inner").dropna()
    ic_input = ic_input.loc[ic_input.index.get_level_values("date").isin(group_returns.index)]

    rank_ic = ic_input.groupby(level="date").apply(
        lambda x: x["factor"].corr(x["label_ret_fwd1"], method="spearman")
        if len(x) >= 2 and x["factor"].nunique() > 1 and x["label_ret_fwd1"].nunique() > 1
        else np.nan
    )
    rank_ic = rank_ic.dropna()
    rank_ic_mean = float(rank_ic.mean()) if not rank_ic.empty else np.nan
    rank_ic_std = rank_ic.std(ddof=1) if len(rank_ic) >= 2 else np.nan
    rank_ic_ir = (
        float(rank_ic_mean / rank_ic_std * np.sqrt(ann_days))
        if np.isfinite(rank_ic_std) and rank_ic_std != 0
        else np.nan
    )

    metrics: dict[str, Any] = {
        "factor_name": name,
        "start_date": group_returns.index.min(),
        "end_date": group_returns.index.max(),
        "valid_days": int(len(group_returns)),
        "ann_excess_return": _annualized_return_from_daily(top_excess, ann_days),
        "excess_vol": _annualized_vol_from_daily(top_excess, ann_days),
        "information_ratio": _information_ratio(top_excess, ann_days),
        "excess_max_drawdown": calculate_max_drawdown(relative_nav[group_1]),
        "top_bottom_ann_return": _annualized_return_from_daily(top_bottom, ann_days),
        "top_bottom_ir": _information_ratio(top_bottom, ann_days),
        "top_bottom_max_drawdown": calculate_max_drawdown(top_bottom_nav),
        "rank_ic_mean": rank_ic_mean,
        "rank_ic_ir": rank_ic_ir,
        "rank_ic_count": int(len(rank_ic)),
        "benchmark_ann_return": _annualized_return_from_daily(benchmark_returns, ann_days),
        "group_1_ann_return": _annualized_return_from_daily(group_returns[group_1], ann_days),
        f"group_{n_groups}_ann_return": _annualized_return_from_daily(group_returns[bottom_group], ann_days),
    }

    for column in group_returns.columns:
        excess = excess_returns[column]
        metrics[f"{column}_ann_excess_return"] = _annualized_return_from_daily(excess, ann_days)
        metrics[f"{column}_information_ratio"] = _information_ratio(excess, ann_days)
        metrics[f"{column}_excess_max_drawdown"] = calculate_max_drawdown(relative_nav[column])

    return pd.Series(metrics, name=name)


def run_single_factor_group_backtest(
    processed_df: pd.DataFrame,
    factor_col: str,
    config: Config,
    label_col: str = "label_ret_fwd1",
    benchmark: Literal["equal_weight"] = "equal_weight",
    group_num: int = 20,
    save_outputs: bool = True,
) -> BacktestResult:
    """Run and optionally save a 20-group single-factor backtest.

    Example:
        config = Config()
        processed_df = pd.read_parquet("output/tables/factors_processed.parquet")
        result = run_single_factor_group_backtest(processed_df, "mom_5", config)
    """

    if benchmark != "equal_weight":
        raise ValueError("当前实现仅支持 benchmark='equal_weight'。")
    required = {"date", "code", factor_col, label_col, "is_tradable"}
    missing = sorted(required - set(processed_df.columns))
    if missing:
        raise ValueError(f"processed_df 缺少回测必要列: {missing}")

    local_config = replace(config, n_groups=group_num) if group_num != config.n_groups else config
    panel = processed_df.copy()
    panel["date"] = pd.to_datetime(panel["date"], errors="coerce")
    panel["code"] = panel["code"].astype(str)
    panel = panel.sort_values(["date", "code"]).set_index(["date", "code"])

    result = run_group_backtest(
        name=factor_col,
        scores=panel[factor_col],
        realized_returns=panel[label_col],
        sample_filter=panel["is_tradable"],
        config=local_config,
    )

    if save_outputs:
        plot_group_excess_curves(result, local_config)
        plot_top_bottom_curve(result, local_config)
        save_backtest_curves(result, local_config)
    return result


# =============================================================================
# Batch Factor Evaluation
# =============================================================================


def evaluate_single_factor_batch(
    processed_df: pd.DataFrame,
    factor_cols: Sequence[str],
    config: Config,
    train_start: DateLike | None = None,
    train_end: DateLike | None = None,
    valid_start: DateLike | None = None,
    valid_end: DateLike | None = None,
    label_col: str = "label_ret_fwd1",
    group_num: int = 20,
    save_individual_outputs: bool = False,
) -> tuple[pd.DataFrame, dict[str, BacktestResult], list[str]]:
    """Evaluate all factors with the same single-factor framework.

    Inputs:
        processed_df:
            Factor panel after preprocessing. Must contain date, code,
            is_tradable, label_col, and factor_cols.
        factor_cols:
            Candidate factor names.
        config:
            Backtest/output settings.
        train_start/train_end:
            Training period used only for factor correlation.
        valid_start/valid_end:
            Validation period used for factor performance summary.
        label_col:
            Forward return label column, normally label_ret_fwd1.
        group_num:
            Number of daily factor groups, normally 20.
        save_individual_outputs:
            If True, save each factor's detailed group plots/CSVs.

    Outputs:
        summary_df:
            One row per factor with coverage, RankIC, group1 excess, and
            top-bottom metrics.
        results:
            Mapping from factor name to BacktestResult for successful factors.
        selected_factors:
            Screened factor list, using train/validation information only.
    """

    logger = logging.getLogger("alpha_coursework")
    config.tables_dir.mkdir(parents=True, exist_ok=True)
    config.figure_dir.mkdir(parents=True, exist_ok=True)

    if not factor_cols:
        raise ValueError("factor_cols 为空，无法批量评价。")

    required = {"date", "code", "is_tradable", label_col}
    missing = sorted(required - set(processed_df.columns))
    if missing:
        raise ValueError(f"processed_df 缺少批量评价必要列: {missing}")

    missing_factors = [factor for factor in factor_cols if factor not in processed_df.columns]
    if missing_factors:
        raise ValueError(f"processed_df 缺少以下因子列: {missing_factors[:20]}")

    train_start = pd.Timestamp(train_start or config.train_start)
    train_end = pd.Timestamp(train_end or config.train_end)
    valid_start = pd.Timestamp(valid_start or config.valid_start)
    valid_end = pd.Timestamp(valid_end or config.valid_end)

    df = processed_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["code"] = df["code"].astype(str)
    df = df.sort_values(["date", "code"]).reset_index(drop=True)

    if valid_end >= pd.Timestamp(config.test_start):
        logger.warning(
            "Validation end %s reaches or exceeds configured test_start %s. "
            "Batch factor selection should not include test data; please check date ranges.",
            valid_end.date(),
            config.test_start,
        )

    train_df = df.loc[df["date"].between(train_start, train_end)].copy()
    valid_df = df.loc[df["date"].between(valid_start, valid_end)].copy()
    if valid_df.empty:
        raise ValueError(f"验证集为空: {valid_start.date()} 至 {valid_end.date()}。")

    local_config = replace(config, n_groups=group_num) if group_num != config.n_groups else config
    summary_rows: list[dict[str, Any]] = []
    results: dict[str, BacktestResult] = {}
    valid_universe = valid_df["is_tradable"].astype(bool) & valid_df[label_col].notna()
    valid_universe_count = int(valid_universe.sum())
    if valid_universe_count == 0:
        raise ValueError("验证集没有 is_tradable=True 且 label 非缺失的样本。")

    logger.info(
        "Evaluating %s factors on validation period %s to %s; correlation uses train period %s to %s.",
        len(factor_cols),
        valid_start.date(),
        valid_end.date(),
        train_start.date(),
        train_end.date(),
    )

    for factor in factor_cols:
        coverage = float((valid_universe & valid_df[factor].notna()).sum() / valid_universe_count)
        row: dict[str, Any] = {
            "factor_name": factor,
            "coverage": coverage,
            "RankIC_mean": np.nan,
            "RankIC_IR": np.nan,
            "group1_ann_excess_return": np.nan,
            "group1_information_ratio": np.nan,
            "top_bottom_ann_return": np.nan,
            "top_bottom_ir": np.nan,
            "top_bottom_max_drawdown": np.nan,
            "valid_days": 0,
            "error": "",
        }

        try:
            result = run_single_factor_group_backtest(
                processed_df=valid_df,
                factor_col=factor,
                config=local_config,
                label_col=label_col,
                benchmark="equal_weight",
                group_num=group_num,
                save_outputs=save_individual_outputs,
            )
            results[factor] = result
            metrics = result.metrics
            row.update(
                {
                    "RankIC_mean": metrics.get("rank_ic_mean", np.nan),
                    "RankIC_IR": metrics.get("rank_ic_ir", np.nan),
                    "group1_ann_excess_return": metrics.get("group_1_ann_excess_return", np.nan),
                    "group1_information_ratio": metrics.get("group_1_information_ratio", np.nan),
                    "top_bottom_ann_return": metrics.get("top_bottom_ann_return", np.nan),
                    "top_bottom_ir": metrics.get("top_bottom_ir", np.nan),
                    "top_bottom_max_drawdown": metrics.get("top_bottom_max_drawdown", np.nan),
                    "valid_days": metrics.get("valid_days", 0),
                }
            )
        except Exception as exc:
            row["error"] = str(exc)
            logger.warning("Factor %s batch evaluation skipped/failed: %s", factor, exc)

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df["abs_top_bottom_ir"] = summary_df["top_bottom_ir"].abs()
    summary_df["abs_RankIC_mean"] = summary_df["RankIC_mean"].abs()
    summary_df = summary_df.sort_values(
        ["abs_top_bottom_ir", "coverage", "abs_RankIC_mean"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)
    summary_path = config.tables_dir / "single_factor_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig", float_format="%.10g")
    logger.info("Single-factor summary saved to %s", summary_path)

    _plot_factor_summary_bars(summary_df, config)

    corr = compute_factor_corr_matrix(
        processed_df=train_df,
        factor_cols=factor_cols,
        config=config,
        label_col=label_col,
    )
    plot_factor_corr_heatmap(corr, config)

    selected_factors = select_factors_from_summary(
        summary_df=summary_df,
        factor_corr=corr,
        config=config,
        max_factors=15,
        min_factors=8,
        corr_threshold=0.7,
    )
    selected_path = config.tables_dir / "selected_factors.csv"
    pd.DataFrame({"factor_name": selected_factors}).to_csv(
        selected_path,
        index=False,
        encoding="utf-8-sig",
    )
    logger.info("Selected %s factors saved to %s: %s", len(selected_factors), selected_path, selected_factors)

    return summary_df, results, selected_factors


def _plot_metric_bar(
    summary_df: pd.DataFrame,
    metric: str,
    config: Config,
    filename: str,
    title: str,
    top_n: int | None = None,
) -> Path:
    """Plot a single metric bar chart for factor summary."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config.figure_dir.mkdir(parents=True, exist_ok=True)
    plot_df = summary_df[["factor_name", metric]].dropna().copy()
    if metric in {"top_bottom_ir", "RankIC_IR", "RankIC_mean"}:
        plot_df["_sort"] = plot_df[metric].abs()
        plot_df = plot_df.sort_values("_sort", ascending=False)
    else:
        plot_df = plot_df.sort_values(metric, ascending=False)
    if top_n is not None:
        plot_df = plot_df.head(top_n)

    path = config.figure_dir / filename
    fig_width = max(10.0, min(18.0, 0.42 * max(len(plot_df), 8)))
    fig, ax = plt.subplots(figsize=(fig_width, 6.0))
    if plot_df.empty:
        ax.text(0.5, 0.5, "No valid data", ha="center", va="center")
        ax.set_axis_off()
    else:
        colors = np.where(plot_df[metric].to_numpy(dtype=float) >= 0, "#2f6f9f", "#b24c45")
        ax.bar(plot_df["factor_name"], plot_df[metric], color=colors)
        ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
        ax.set_title(title)
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", labelrotation=75, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    logging.getLogger("alpha_coursework").info("Factor summary bar chart saved to %s", path)
    return path


def _plot_factor_summary_bars(summary_df: pd.DataFrame, config: Config) -> dict[str, Path]:
    """Save required single-factor summary bar charts."""

    return {
        "top_bottom_ann_return": _plot_metric_bar(
            summary_df,
            "top_bottom_ann_return",
            config,
            "single_factor_top_bottom_ann_return.png",
            "Single Factor Top-Bottom Annualized Return",
        ),
        "top_bottom_ir": _plot_metric_bar(
            summary_df,
            "top_bottom_ir",
            config,
            "single_factor_top_bottom_ir.png",
            "Single Factor Top-Bottom IR",
        ),
        "RankIC_mean": _plot_metric_bar(
            summary_df,
            "RankIC_mean",
            config,
            "single_factor_rankic_mean.png",
            "Single Factor RankIC Mean",
        ),
        "RankIC_IR": _plot_metric_bar(
            summary_df,
            "RankIC_IR",
            config,
            "single_factor_rankic_ir.png",
            "Single Factor RankIC IR",
        ),
    }


def compute_factor_corr_matrix(
    processed_df: pd.DataFrame,
    factor_cols: Sequence[str],
    config: Config,
    label_col: str = "label_ret_fwd1",
    method: Literal["stacked", "daily_average"] = "stacked",
) -> pd.DataFrame:
    """Compute factor correlation matrix using training-period data only."""

    logger = logging.getLogger("alpha_coursework")
    factor_cols = list(dict.fromkeys(factor_cols))
    if processed_df.empty:
        logger.warning("Training data is empty; factor correlation matrix will be all NaN.")
        corr = pd.DataFrame(np.nan, index=factor_cols, columns=factor_cols)
        corr.to_csv(config.tables_dir / "factor_corr.csv", encoding="utf-8-sig", float_format="%.10g")
        return corr

    df = processed_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    universe = df["is_tradable"].astype(bool)
    if label_col in df.columns:
        universe &= df[label_col].notna()
    usable = df.loc[universe, ["date", *factor_cols]].replace([np.inf, -np.inf], np.nan)

    if usable.empty:
        logger.warning("Training universe has no usable factor rows; factor correlation matrix will be all NaN.")
        corr = pd.DataFrame(np.nan, index=factor_cols, columns=factor_cols)
    elif method == "daily_average":
        daily_corrs = []
        for _, date_slice in usable.groupby("date", sort=True):
            if len(date_slice) < config.min_factor_cross_section_count:
                continue
            daily_corrs.append(date_slice[factor_cols].corr(min_periods=config.min_factor_cross_section_count))
        if daily_corrs:
            corr = sum(daily_corrs) / len(daily_corrs)
        else:
            corr = pd.DataFrame(np.nan, index=factor_cols, columns=factor_cols)
    else:
        corr = usable[factor_cols].corr(min_periods=config.min_factor_cross_section_count)

    corr = corr.reindex(index=factor_cols, columns=factor_cols)
    corr_path = config.tables_dir / "factor_corr.csv"
    corr.to_csv(corr_path, encoding="utf-8-sig", float_format="%.10g")
    logger.info("Factor correlation matrix saved to %s using method=%s", corr_path, method)
    return corr


def plot_factor_corr_heatmap(factor_corr: pd.DataFrame, config: Config) -> Path:
    """Plot and save factor correlation heatmap."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config.figure_dir.mkdir(parents=True, exist_ok=True)
    path = config.figure_dir / "factor_corr_heatmap.png"
    fig_size = max(8.0, min(18.0, 0.38 * max(len(factor_corr), 10)))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    if factor_corr.empty or factor_corr.notna().sum().sum() == 0:
        ax.text(0.5, 0.5, "No training correlation data", ha="center", va="center")
        ax.set_axis_off()
    else:
        matrix = factor_corr.astype(float).to_numpy()
        image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(factor_corr.columns)))
        ax.set_yticks(range(len(factor_corr.index)))
        ax.set_xticklabels(factor_corr.columns, rotation=75, ha="right", fontsize=7)
        ax.set_yticklabels(factor_corr.index, fontsize=7)
        ax.set_title("Factor Correlation Heatmap")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    logging.getLogger("alpha_coursework").info("Factor correlation heatmap saved to %s", path)
    return path


def select_factors_from_summary(
    summary_df: pd.DataFrame,
    factor_corr: pd.DataFrame,
    config: Config,
    max_factors: int = 15,
    min_factors: int = 8,
    corr_threshold: float = 0.7,
    coverage_threshold: float = 0.7,
    rankic_threshold: float = 0.01,
    top_bottom_ir_threshold: float = 0.3,
) -> list[str]:
    """Select factors using validation metrics and training correlations only."""

    logger = logging.getLogger("alpha_coursework")
    if summary_df.empty:
        return []

    df = summary_df.copy()
    df["abs_rank_ic"] = df["RankIC_mean"].abs()
    df["abs_top_bottom_ir"] = df["top_bottom_ir"].abs()
    error_series = df["error"] if "error" in df.columns else pd.Series("", index=df.index)
    df["_has_error"] = error_series.fillna("").astype(str).ne("")

    def is_low_corr(candidate: str, selected: Sequence[str]) -> bool:
        for existing in selected:
            if candidate in factor_corr.index and existing in factor_corr.columns:
                corr_value = factor_corr.loc[candidate, existing]
                if pd.notna(corr_value) and abs(float(corr_value)) > corr_threshold:
                    return False
        return True

    selected: list[str] = []
    strict = df.loc[
        ~df["_has_error"]
        & (df["coverage"] >= coverage_threshold)
        & ((df["abs_rank_ic"] >= rankic_threshold) | (df["abs_top_bottom_ir"] >= top_bottom_ir_threshold))
    ].copy()
    strict = strict.sort_values(
        ["abs_top_bottom_ir", "coverage", "abs_rank_ic"],
        ascending=[False, False, False],
        na_position="last",
    )

    for factor in strict["factor_name"]:
        if len(selected) >= max_factors:
            break
        if is_low_corr(factor, selected):
            selected.append(factor)

    if len(selected) < min_factors:
        relaxed = df.loc[~df["_has_error"]].copy()
        relaxed = relaxed.sort_values(
            ["top_bottom_ir", "coverage", "abs_rank_ic"],
            ascending=[False, False, False],
            na_position="last",
        )
        for factor in relaxed["factor_name"]:
            if len(selected) >= min_factors or len(selected) >= max_factors:
                break
            if factor in selected:
                continue
            if is_low_corr(factor, selected):
                selected.append(factor)

    if len(selected) < min_factors:
        logger.warning(
            "Selected factors fewer than %s after relaxed thresholds with correlation filter. "
            "Filling by top_bottom_ir without correlation filter to satisfy minimum when possible.",
            min_factors,
        )
        relaxed = df.loc[~df["_has_error"]].copy()
        relaxed = relaxed.sort_values(
            ["top_bottom_ir", "coverage", "abs_rank_ic"],
            ascending=[False, False, False],
            na_position="last",
        )
        for factor in relaxed["factor_name"]:
            if len(selected) >= min_factors or len(selected) >= max_factors:
                break
            if factor not in selected:
                selected.append(factor)

    if len(selected) > max_factors:
        selected = selected[:max_factors]

    logger.info("Factor selection completed with %s factors.", len(selected))
    return selected


def select_best_single_factor(
    metrics_df: pd.DataFrame,
    criterion: str = "rank_ic_ir",
) -> str:
    """Select the best single factor on validation or training evidence.

    Inputs:
        metrics_df: Factor evaluation table.
        criterion: Metric column used for selection.

    Outputs:
        Name of the selected factor.
    """

    if metrics_df.empty:
        raise ValueError("metrics_df 为空，无法选择最佳单因子。")

    df = metrics_df.copy()
    criterion_map = {
        "rank_ic_ir": "RankIC_IR",
        "RankIC_IR": "RankIC_IR",
        "rank_ic_mean": "RankIC_mean",
        "RankIC_mean": "RankIC_mean",
        "top_bottom_ir": "top_bottom_ir",
        "abs_top_bottom_ir": "abs_top_bottom_ir",
    }
    column = criterion_map.get(criterion, criterion)
    if column not in df.columns:
        raise ValueError(f"metrics_df 不包含筛选指标列: {column}")
    sort_values = df[column].abs() if column in {"RankIC_IR", "RankIC_mean", "top_bottom_ir"} else df[column]
    df = df.assign(_criterion=sort_values)
    df = df.sort_values(["_criterion", "coverage"], ascending=[False, False], na_position="last")
    best = df.iloc[0]["factor_name"]
    if pd.isna(best):
        raise ValueError("无法从 metrics_df 中选择有效因子。")
    return str(best)


def determine_factor_directions(
    summary_df: pd.DataFrame,
    method: str = "top_bottom_ir",
    config: Config | None = None,
) -> pd.DataFrame:
    """Determine train/validation factor directions so larger values mean better returns.

    Inputs:
        summary_df: Single-factor summary produced before any test-set use.
        method: Primary metric. Default uses validation top_bottom_ir.
        config: Optional config; when provided, saves factor_direction.csv.

    Outputs:
        DataFrame with factor_name, direction, direction_metric, direction_value.
    """

    if summary_df is None or summary_df.empty:
        raise ValueError("summary_df 为空，无法判断因子方向。")
    if "factor_name" not in summary_df.columns:
        raise ValueError("summary_df 缺少 factor_name 列，无法判断因子方向。")

    primary = method if method in summary_df.columns else "top_bottom_ir"
    fallback = "RankIC_mean"
    rows: list[dict[str, Any]] = []
    for _, row in summary_df.iterrows():
        factor_name = str(row["factor_name"])
        metric_name = primary
        metric_value = pd.to_numeric(pd.Series([row.get(primary, np.nan)]), errors="coerce").iloc[0]
        if pd.isna(metric_value):
            metric_name = fallback
            metric_value = pd.to_numeric(pd.Series([row.get(fallback, np.nan)]), errors="coerce").iloc[0]

        if pd.isna(metric_value):
            direction = 1
            metric_name = ""
            direction_value = np.nan
        else:
            direction = 1 if float(metric_value) >= 0 else -1
            direction_value = float(metric_value)

        rows.append(
            {
                "factor_name": factor_name,
                "direction": int(direction),
                "direction_metric": metric_name,
                "direction_value": direction_value,
            }
        )

    direction_df = pd.DataFrame(rows)
    if config is not None:
        ensure_output_dirs(config)
        output_path = config.tables_dir / "factor_direction.csv"
        direction_df.to_csv(output_path, index=False, encoding="utf-8-sig", float_format="%.10g")
        logging.getLogger("alpha_coursework").info(
            "Factor directions saved to %s. Negative directions are flipped before model training and test backtests.",
            output_path,
        )
    return direction_df


def apply_factor_directions(
    processed_df: pd.DataFrame,
    factor_cols: Sequence[str],
    factor_direction: pd.DataFrame | Mapping[str, Any],
) -> tuple[pd.DataFrame, list[str]]:
    """Create oriented factor columns using train/validation direction evidence only.

    Outputs:
        oriented_df:
            Copy of processed_df with oriented_ prefixed factor columns.
        oriented_factor_cols:
            Oriented factor column names in the same order as factor_cols.
    """

    if not factor_cols:
        raise ValueError("factor_cols 为空，无法应用因子方向。")

    if isinstance(factor_direction, pd.DataFrame):
        if not {"factor_name", "direction"}.issubset(factor_direction.columns):
            raise ValueError("factor_direction 必须包含 factor_name 和 direction 列。")
        direction_map = {
            str(row["factor_name"]): int(-1 if float(row["direction"]) < 0 else 1)
            for _, row in factor_direction.iterrows()
            if pd.notna(row.get("factor_name"))
        }
    else:
        direction_map = {
            str(key): int(-1 if float(value) < 0 else 1)
            for key, value in factor_direction.items()
        }

    oriented = processed_df.copy()
    oriented_cols: list[str] = []
    for factor in dict.fromkeys(factor_cols):
        if factor not in oriented.columns:
            raise ValueError(f"processed_df 缺少因子列，无法应用方向: {factor}")
        oriented_col = f"oriented_{factor}" if not str(factor).startswith("oriented_") else str(factor)
        direction = direction_map.get(str(factor), 1)
        oriented[oriented_col] = direction * pd.to_numeric(oriented[factor], errors="coerce")
        oriented_cols.append(oriented_col)

    logging.getLogger("alpha_coursework").info(
        "Applied factor directions to %s factors; oriented columns use prefix oriented_.",
        len(oriented_cols),
    )
    return oriented, oriented_cols


def save_selected_factors(
    selected_original_factors: Sequence[str],
    oriented_mapping: Mapping[str, str],
    factor_direction: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    """Save selected factor mapping from original names to oriented names."""

    direction_lookup = factor_direction.set_index("factor_name") if not factor_direction.empty else pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for factor in selected_original_factors:
        direction_row = direction_lookup.loc[factor] if factor in direction_lookup.index else pd.Series(dtype=object)
        oriented_name = oriented_mapping.get(str(factor), f"oriented_{factor}")
        rows.append(
            {
                "factor_name": oriented_name,
                "original_factor_name": factor,
                "oriented_factor_name": oriented_name,
                "direction": int(direction_row.get("direction", 1)) if not direction_row.empty else 1,
                "direction_metric": direction_row.get("direction_metric", "") if not direction_row.empty else "",
                "direction_value": direction_row.get("direction_value", np.nan) if not direction_row.empty else np.nan,
            }
        )

    columns = [
        "factor_name",
        "original_factor_name",
        "oriented_factor_name",
        "direction",
        "direction_metric",
        "direction_value",
    ]
    selected_df = pd.DataFrame(rows, columns=columns)
    output_path = config.tables_dir / "selected_factors.csv"
    selected_df.to_csv(output_path, index=False, encoding="utf-8-sig", float_format="%.10g")
    logging.getLogger("alpha_coursework").info(
        "Selected oriented factors saved to %s: %s",
        output_path,
        selected_df["oriented_factor_name"].tolist() if not selected_df.empty else [],
    )
    return selected_df


# =============================================================================
# Multi-Factor Model Module
# =============================================================================


def _make_model_target(
    df: pd.DataFrame,
    label_col: str,
    target_mode: TargetMode,
) -> pd.Series:
    """Create model target by date without using feature information."""

    if target_mode == "excess_return":
        daily_benchmark = df.groupby("date", sort=False)[label_col].transform("mean")
        return (df[label_col] - daily_benchmark).rename("model_target")

    if target_mode == "cross_section_zscore":
        grouped = df.groupby("date", sort=False)[label_col]
        mean = grouped.transform("mean")
        std = grouped.transform(lambda x: x.std(ddof=0))
        return _safe_divide(df[label_col] - mean, std).rename("model_target")

    raise ValueError(f"未知 target_mode: {target_mode}")


def prepare_model_data(
    processed_df: pd.DataFrame,
    selected_factors: Sequence[str],
    config: Config,
    label_col: str = "label_ret_fwd1",
    target_mode: TargetMode | None = None,
) -> pd.DataFrame:
    """Prepare filtered model samples and target without shuffling time.

    Inputs:
        processed_df: Processed factor panel with date/code/label/filter fields.
        selected_factors: Factors selected using train/validation evidence.
        config: Date ranges and feature non-null threshold.
        label_col: Forward return label.
        target_mode: excess_return or cross_section_zscore.

    Outputs:
        Filtered model DataFrame sorted by date/code, with selected factors
        filled by 0 after requiring most factors to be present, plus model_target.
    """

    logger = logging.getLogger("alpha_coursework")
    selected_factors = list(dict.fromkeys(selected_factors))
    if not selected_factors:
        raise ValueError("selected_factors 为空，无法训练多因子模型。")

    required = {"date", "code", "is_tradable", label_col, *selected_factors}
    missing = sorted(required - set(processed_df.columns))
    if missing:
        raise ValueError(f"processed_df 缺少模型训练必要列: {missing[:20]}")

    target_mode = target_mode or config.model_target_mode
    df = processed_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["code"] = df["code"].astype(str)
    df = df.sort_values(["date", "code"]).reset_index(drop=True)

    feature_non_null = df[selected_factors].notna().mean(axis=1)
    mask = (
        df["is_tradable"].astype(bool)
        & df[label_col].notna()
        & (feature_non_null >= config.min_model_feature_non_null_ratio)
    )
    if "is_limit_up" in df.columns:
        mask &= ~df["is_limit_up"].fillna(False).astype(bool)
    else:
        logger.info("is_limit_up missing; model training cannot explicitly remove limit-up samples.")
    if "is_limit_down" in df.columns:
        mask &= ~df["is_limit_down"].fillna(False).astype(bool)
    else:
        logger.info("is_limit_down missing; model training cannot explicitly remove limit-down samples.")

    model_df = df.loc[mask, ["date", "code", label_col, "is_tradable", *selected_factors]].copy()
    if model_df.empty:
        raise ValueError("模型样本为空：请检查 selected_factors、is_tradable、label 和涨跌停过滤。")

    model_df[selected_factors] = model_df[selected_factors].fillna(0.0)
    model_df["model_target"] = _make_model_target(model_df, label_col, target_mode)
    model_df = model_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["model_target"])
    if model_df.empty:
        raise ValueError(f"模型目标 {target_mode} 生成后样本为空。")

    logger.info(
        "Prepared model data: shape=%s, factors=%s, target_mode=%s, dates=%s to %s.",
        model_df.shape,
        len(selected_factors),
        target_mode,
        model_df["date"].min().date(),
        model_df["date"].max().date(),
    )
    return model_df.sort_values(["date", "code"]).reset_index(drop=True)


def _split_model_data(
    model_df: pd.DataFrame,
    selected_factors: Sequence[str],
    config: Config,
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Split model data by configured dates without random shuffling."""

    selected_factors = list(selected_factors)
    dates = pd.to_datetime(model_df["date"])
    index = pd.MultiIndex.from_frame(model_df[["date", "code"]])

    def part(start: str, end: str) -> tuple[pd.DataFrame, pd.Series]:
        mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
        X = model_df.loc[mask, selected_factors].copy()
        y = model_df.loc[mask, "model_target"].copy()
        X.index = index[mask]
        y.index = index[mask]
        return X, y.rename("model_target")

    return {
        "train": part(config.train_start, config.train_end),
        "valid": part(config.valid_start, config.valid_end),
        "test": part(config.test_start, config.test_end),
    }


def _daily_ic_series(scores: pd.Series, y: pd.Series, method: Literal["pearson", "spearman"]) -> pd.Series:
    """Daily IC series for prediction scores and target."""

    scores = _as_panel_series(scores, "score")
    y = _as_panel_series(y, "model_target")
    data = pd.concat([scores, y], axis=1, join="inner").dropna()
    if data.empty:
        return pd.Series(dtype=float)

    def corr_one_day(day: pd.DataFrame) -> float:
        if len(day) < 2 or day["score"].nunique() <= 1 or day["model_target"].nunique() <= 1:
            return np.nan
        return float(day["score"].corr(day["model_target"], method=method))

    return data.groupby(level="date", sort=True).apply(corr_one_day).dropna()


def calculate_prediction_metrics(
    scores: pd.Series,
    y: pd.Series,
    config: Config,
    model_name: str,
    split_name: str,
) -> pd.Series:
    """Calculate prediction IC, RankIC, MSE, and MAE."""

    scores = _as_panel_series(scores, "score")
    y = _as_panel_series(y, "model_target")
    aligned = pd.concat([scores, y], axis=1, join="inner").dropna()
    if aligned.empty:
        return pd.Series(
            {
                "model": model_name,
                "split": split_name,
                "sample_count": 0,
                "IC_mean": np.nan,
                "RankIC_mean": np.nan,
                "IC_IR": np.nan,
                "RankIC_IR": np.nan,
                "MSE": np.nan,
                "MAE": np.nan,
            }
        )

    ic = _daily_ic_series(aligned["score"], aligned["model_target"], "pearson")
    rank_ic = _daily_ic_series(aligned["score"], aligned["model_target"], "spearman")

    def ic_ir(series: pd.Series) -> float:
        if len(series) < 2:
            return np.nan
        std = series.std(ddof=1)
        if not np.isfinite(std) or std == 0:
            return np.nan
        return float(series.mean() / std * np.sqrt(config.annualization_days))

    error = aligned["score"] - aligned["model_target"]
    return pd.Series(
        {
            "model": model_name,
            "split": split_name,
            "sample_count": int(len(aligned)),
            "IC_mean": float(ic.mean()) if not ic.empty else np.nan,
            "RankIC_mean": float(rank_ic.mean()) if not rank_ic.empty else np.nan,
            "IC_IR": ic_ir(ic),
            "RankIC_IR": ic_ir(rank_ic),
            "MSE": float(np.mean(np.square(error))),
            "MAE": float(np.mean(np.abs(error))),
        }
    )


def build_equal_weight_score(features: pd.DataFrame) -> pd.Series:
    """Build an equal-weight multi-factor score.

    Inputs:
        features: Cross-sectionally standardized factor matrix.

    Outputs:
        Series indexed by (date, symbol), computed as the row-wise mean of
        available standardized factor values.
    """

    if features.empty:
        return pd.Series(dtype=float, index=features.index, name="equal_weight_score")
    return features.mean(axis=1, skipna=True).rename("equal_weight_score")


def _pick_best_model_candidate(candidates: list[tuple[Mapping[str, Any], Any, pd.Series]]) -> tuple[Mapping[str, Any], Any, pd.Series]:
    """Select model candidate by validation RankIC_IR, then RankIC_mean, then MSE."""

    if not candidates:
        raise ValueError("没有可选择的模型候选。")

    def key(item: tuple[Mapping[str, Any], Any, pd.Series]) -> tuple[float, float, float]:
        metrics = item[2]
        rank_ir = metrics.get("RankIC_IR", np.nan)
        rank_mean = metrics.get("RankIC_mean", np.nan)
        mse = metrics.get("MSE", np.nan)
        return (
            abs(float(rank_ir)) if pd.notna(rank_ir) else -np.inf,
            abs(float(rank_mean)) if pd.notna(rank_mean) else -np.inf,
            -float(mse) if pd.notna(mse) else -np.inf,
        )

    return max(candidates, key=key)


def train_ridge_model(
    train: tuple[pd.DataFrame, pd.Series],
    valid: tuple[pd.DataFrame, pd.Series],
    test_X: pd.DataFrame,
    config: Config,
) -> ModelResult:
    """Train and validate a Ridge Regression multi-factor model.

    Inputs:
        train: (X_train, y_train) from 2010-01-01 to 2015-12-31.
        valid: (X_valid, y_valid) from 2016-01-01 to 2016-12-31.
        test_X: Test features from 2017-01-01 to 2018-12-31.
        config: Alpha grid and random seed.

    Outputs:
        ModelResult with selected Ridge estimator, validation metrics, and
        test-set prediction scores.
    """

    from sklearn.linear_model import Ridge

    X_train, y_train = train
    X_valid, y_valid = valid
    if X_train.empty or y_train.empty:
        raise ValueError("Ridge 训练集为空，无法训练线性模型。")

    eval_X = X_valid if not X_valid.empty else X_train
    eval_y = y_valid if not y_valid.empty else y_train
    eval_split = "valid" if not X_valid.empty else "train"

    candidates: list[tuple[Mapping[str, Any], Any, pd.Series]] = []
    for alpha in config.ridge_alpha_grid:
        estimator = Ridge(alpha=alpha, random_state=config.random_state)
        estimator.fit(X_train, y_train)
        eval_scores = pd.Series(estimator.predict(eval_X), index=eval_X.index, name="linear_score")
        metrics = calculate_prediction_metrics(eval_scores, eval_y, config, "linear", eval_split)
        candidates.append(({"alpha": alpha}, estimator, metrics))

    selected_params, estimator, valid_metrics = _pick_best_model_candidate(candidates)
    train_scores = pd.Series(estimator.predict(X_train), index=X_train.index, name="linear_score")
    valid_scores = pd.Series(estimator.predict(X_valid), index=X_valid.index, name="linear_score") if not X_valid.empty else pd.Series(dtype=float, name="linear_score")
    test_scores = pd.Series(estimator.predict(test_X), index=test_X.index, name="linear_score") if not test_X.empty else pd.Series(dtype=float, name="linear_score")

    logging.getLogger("alpha_coursework").info("Trained Ridge model with params=%s", selected_params)
    return ModelResult(
        name="ridge",
        estimator=estimator,
        selected_params=selected_params,
        valid_metrics=valid_metrics,
        train_scores=train_scores,
        valid_scores=valid_scores,
        test_scores=test_scores,
    )


def train_nonlinear_model(
    train: tuple[pd.DataFrame, pd.Series],
    valid: tuple[pd.DataFrame, pd.Series],
    test_X: pd.DataFrame,
    config: Config,
) -> ModelResult:
    """Train a nonlinear model with LightGBM fallback.

    Inputs:
        train: (X_train, y_train).
        valid: (X_valid, y_valid).
        test_X: Test features.
        config: Nonlinear hyperparameter grid and random seed.

    Outputs:
        ModelResult with:
        - LightGBM regressor if lightgbm is installed
        - otherwise sklearn HistGradientBoostingRegressor
        - validation metrics and test-set scores
    """

    from itertools import product

    X_train, y_train = train
    X_valid, y_valid = valid
    if X_train.empty or y_train.empty:
        raise ValueError("非线性模型训练集为空，无法训练。")

    try:
        from lightgbm import LGBMRegressor

        model_backend = "lightgbm"
    except Exception:
        from sklearn.ensemble import HistGradientBoostingRegressor

        LGBMRegressor = None
        model_backend = "hist_gradient_boosting"

    eval_X = X_valid if not X_valid.empty else X_train
    eval_y = y_valid if not y_valid.empty else y_train
    eval_split = "valid" if not X_valid.empty else "train"

    grid = config.nonlinear_param_grid
    keys = list(grid.keys())
    values = [list(grid[key]) for key in keys]
    param_dicts = [dict(zip(keys, combo)) for combo in product(*values)] if keys else [{}]

    candidates: list[tuple[Mapping[str, Any], Any, pd.Series]] = []
    for raw_params in param_dicts:
        max_iter = int(raw_params.get("max_iter", 200))
        learning_rate = float(raw_params.get("learning_rate", 0.05))
        max_leaf_nodes = int(raw_params.get("max_leaf_nodes", 31))

        if model_backend == "lightgbm":
            estimator = LGBMRegressor(
                n_estimators=max_iter,
                learning_rate=learning_rate,
                num_leaves=max_leaf_nodes,
                objective="regression",
                random_state=config.random_state,
                n_jobs=config.n_jobs,
                verbosity=-1,
            )
        else:
            estimator = HistGradientBoostingRegressor(
                max_iter=max_iter,
                learning_rate=learning_rate,
                max_leaf_nodes=max_leaf_nodes,
                random_state=config.random_state,
                loss="squared_error",
            )

        estimator.fit(X_train, y_train)
        eval_scores = pd.Series(estimator.predict(eval_X), index=eval_X.index, name="nonlinear_score")
        metrics = calculate_prediction_metrics(eval_scores, eval_y, config, "nonlinear", eval_split)
        params = {
            "backend": model_backend,
            "max_iter": max_iter,
            "learning_rate": learning_rate,
            "max_leaf_nodes": max_leaf_nodes,
        }
        candidates.append((params, estimator, metrics))

    selected_params, estimator, valid_metrics = _pick_best_model_candidate(candidates)
    train_scores = pd.Series(estimator.predict(X_train), index=X_train.index, name="nonlinear_score")
    valid_scores = pd.Series(estimator.predict(X_valid), index=X_valid.index, name="nonlinear_score") if not X_valid.empty else pd.Series(dtype=float, name="nonlinear_score")
    test_scores = pd.Series(estimator.predict(test_X), index=test_X.index, name="nonlinear_score") if not test_X.empty else pd.Series(dtype=float, name="nonlinear_score")

    logging.getLogger("alpha_coursework").info("Trained nonlinear model with params=%s", selected_params)
    return ModelResult(
        name="nonlinear",
        estimator=estimator,
        selected_params=selected_params,
        valid_metrics=valid_metrics,
        train_scores=train_scores,
        valid_scores=valid_scores,
        test_scores=test_scores,
    )


def train_multifactor_models(
    processed_df: pd.DataFrame,
    selected_factors: Sequence[str],
    config: Config,
    label_col: str = "label_ret_fwd1",
    target_mode: TargetMode | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, ModelResult]]:
    """Train equal-weight, Ridge, and nonlinear multi-factor models.

    Inputs:
        processed_df: Processed factor panel.
        selected_factors: Factors chosen using train/validation data.
        config: Train/valid/test dates and model settings.
        label_col: Forward return label.
        target_mode: excess_return or cross_section_zscore.

    Outputs:
        model_scores:
            DataFrame containing train/valid/test samples and score columns.
        metrics_df:
            Prediction metrics by model and split.
        model_results:
            Fitted Ridge and nonlinear model containers.
    """

    logger = logging.getLogger("alpha_coursework")
    ensure_output_dirs(config)
    selected_factors = list(dict.fromkeys(selected_factors))
    model_df = prepare_model_data(
        processed_df=processed_df,
        selected_factors=selected_factors,
        config=config,
        label_col=label_col,
        target_mode=target_mode,
    )
    splits = _split_model_data(model_df, selected_factors, config)
    X_train, y_train = splits["train"]
    X_valid, y_valid = splits["valid"]
    X_test, y_test = splits["test"]

    if X_train.empty:
        raise ValueError(
            f"训练集为空：{config.train_start} 至 {config.train_end} 内没有满足过滤条件的样本。"
        )

    logger.info(
        "Model split sizes: train=%s, valid=%s, test=%s",
        len(X_train),
        len(X_valid),
        len(X_test),
    )

    ridge_result = train_ridge_model((X_train, y_train), (X_valid, y_valid), X_test, config)
    nonlinear_result = train_nonlinear_model((X_train, y_train), (X_valid, y_valid), X_test, config)
    model_results = {"ridge": ridge_result, "nonlinear": nonlinear_result}

    score_frames: list[pd.DataFrame] = []
    metrics_rows: list[pd.Series] = []

    for split_name, (X_part, y_part) in splits.items():
        if X_part.empty:
            continue

        split_scores = pd.DataFrame(index=X_part.index)
        split_scores["equal_weight_score"] = build_equal_weight_score(X_part)

        if split_name == "train":
            split_scores["linear_score"] = ridge_result.train_scores.reindex(X_part.index)
            split_scores["nonlinear_score"] = nonlinear_result.train_scores.reindex(X_part.index)
        elif split_name == "valid":
            split_scores["linear_score"] = ridge_result.valid_scores.reindex(X_part.index)
            split_scores["nonlinear_score"] = nonlinear_result.valid_scores.reindex(X_part.index)
        else:
            split_scores["linear_score"] = ridge_result.test_scores.reindex(X_part.index)
            split_scores["nonlinear_score"] = nonlinear_result.test_scores.reindex(X_part.index)

        split_scores["model_target"] = y_part
        split_scores["split"] = split_name
        score_frames.append(split_scores)

        for model_name, score_col in (
            ("equal_weight", "equal_weight_score"),
            ("linear", "linear_score"),
            ("nonlinear", "nonlinear_score"),
        ):
            metrics_rows.append(
                calculate_prediction_metrics(
                    split_scores[score_col],
                    y_part,
                    config,
                    model_name=model_name,
                    split_name=split_name,
                )
            )

    if score_frames:
        scores_panel = pd.concat(score_frames).sort_index()
    else:
        scores_panel = pd.DataFrame(
            columns=["equal_weight_score", "linear_score", "nonlinear_score", "model_target", "split"]
        )
    scores_panel = scores_panel.reset_index()

    base_cols = ["date", "code", label_col, "is_tradable", *selected_factors]
    model_scores = model_df[base_cols].merge(
        scores_panel,
        on=["date", "code"],
        how="inner",
    )
    model_scores_path = config.tables_dir / "model_scores.parquet"
    model_scores.to_parquet(model_scores_path, index=False)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df["target_mode"] = target_mode or config.model_target_mode
    metrics_df["selected_factors"] = ",".join(selected_factors)
    metrics_path = config.tables_dir / "model_prediction_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig", float_format="%.10g")

    logger.info(
        "Model scores saved to %s; prediction metrics saved to %s.",
        model_scores_path,
        metrics_path,
    )
    return model_scores, metrics_df, model_results


def compare_models_on_test(
    model_scores: pd.DataFrame,
    score_cols: Sequence[str],
    config: Config,
    factors_processed: pd.DataFrame | None = None,
    best_factor_col: str | None = None,
    label_col: str = "label_ret_fwd1",
    test_start: DateLike | None = None,
    test_end: DateLike | None = None,
) -> tuple[pd.DataFrame, dict[str, BacktestResult]]:
    """Run final test-set 20-group backtests for model scores and best factor.

    Inputs:
        model_scores:
            DataFrame containing date, code, label_col, is_tradable, and score_cols.
        score_cols:
            Model score columns, e.g. equal_weight_score, linear_score, nonlinear_score.
        config:
            Runtime/output settings.
        factors_processed:
            Optional processed factor panel for best single-factor test comparison.
        best_factor_col:
            Optional best single factor selected from train/validation evidence.
        label_col:
            Forward return column used for backtest realized returns.
        test_start/test_end:
            Test date range. Defaults to config.test_start/config.test_end.

    Outputs:
        comparison_df:
            One row per model/factor with test-set backtest metrics.
        results:
            BacktestResult dictionary keyed by model/factor display name.
    """

    logger = logging.getLogger("alpha_coursework")
    ensure_output_dirs(config)
    score_cols = list(dict.fromkeys(score_cols))
    if not score_cols:
        raise ValueError("score_cols 为空，无法进行模型测试集回测。")

    required = {"date", "code", "is_tradable", label_col, *score_cols}
    missing = sorted(required - set(model_scores.columns))
    if missing:
        raise ValueError(f"model_scores 缺少测试回测必要列: {missing}")

    start = pd.Timestamp(test_start or config.test_start)
    end = pd.Timestamp(test_end or config.test_end)
    scores_df = model_scores.copy()
    scores_df["date"] = pd.to_datetime(scores_df["date"], errors="coerce")
    scores_df["code"] = scores_df["code"].astype(str)
    test_scores = scores_df.loc[scores_df["date"].between(start, end)].copy()
    if "split" in test_scores.columns:
        split_test = test_scores.loc[test_scores["split"].astype(str).eq("test")]
        if not split_test.empty:
            test_scores = split_test.copy()

    if test_scores.empty:
        raise ValueError(f"模型分数测试集为空: {start.date()} 至 {end.date()}。")

    results: dict[str, BacktestResult] = {}
    rows: list[dict[str, Any]] = []

    display_names = {
        "equal_weight_score": "equal_weight_model",
        "linear_score": "linear_model",
        "nonlinear_score": "nonlinear_model",
    }

    for score_col in score_cols:
        model_name = display_names.get(score_col, score_col)
        try:
            result = run_single_factor_group_backtest(
                processed_df=test_scores.rename(columns={score_col: model_name}),
                factor_col=model_name,
                config=config,
                label_col=label_col,
                benchmark="equal_weight",
                group_num=config.n_groups,
                save_outputs=True,
            )
            results[model_name] = result
            rows.append(_model_comparison_row(model_name, score_col, result))
        except Exception as exc:
            logger.warning("Model score %s test backtest failed/skipped: %s", score_col, exc)
            rows.append(_failed_model_comparison_row(model_name, score_col, str(exc)))

    if factors_processed is not None and best_factor_col:
        required_best = {"date", "code", "is_tradable", label_col, best_factor_col}
        missing_best = sorted(required_best - set(factors_processed.columns))
        if missing_best:
            logger.warning("Best single-factor comparison skipped; missing columns: %s", missing_best)
        else:
            factor_df = factors_processed.copy()
            factor_df["date"] = pd.to_datetime(factor_df["date"], errors="coerce")
            factor_df["code"] = factor_df["code"].astype(str)
            factor_test = factor_df.loc[factor_df["date"].between(start, end)].copy()
            if factor_test.empty:
                logger.warning(
                    "Best single-factor comparison skipped because test period is empty: %s to %s",
                    start.date(),
                    end.date(),
                )
            else:
                display_name = f"best_single_{best_factor_col}"
                try:
                    result = run_single_factor_group_backtest(
                        processed_df=factor_test.rename(columns={best_factor_col: display_name}),
                        factor_col=display_name,
                        config=config,
                        label_col=label_col,
                        benchmark="equal_weight",
                        group_num=config.n_groups,
                        save_outputs=True,
                    )
                    results[display_name] = result
                    rows.append(_model_comparison_row(display_name, best_factor_col, result))
                except Exception as exc:
                    logger.warning("Best single factor %s test backtest failed/skipped: %s", best_factor_col, exc)
                    rows.append(_failed_model_comparison_row(display_name, best_factor_col, str(exc)))

    comparison_df = pd.DataFrame(rows)
    comparison_path = config.tables_dir / "model_backtest_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False, encoding="utf-8-sig", float_format="%.10g")
    logger.info("Model backtest comparison saved to %s", comparison_path)

    if results:
        plot_model_comparison(results, config)
        plot_model_metric_comparison(comparison_df, config)
        print_model_comparison_conclusions(comparison_df)
    else:
        logger.warning("No successful model/factor test backtests to plot or conclude.")

    try:
        run_model_robustness_tests(
            model_scores=model_scores,
            score_cols=score_cols,
            config=config,
            factors_processed=factors_processed,
            best_factor_col=best_factor_col,
            ideal_comparison=comparison_df,
            label_col=label_col,
            test_start=start,
            test_end=end,
            cost_bps=(5, 10, 20),
            market_cap_quantile=0.3,
        )
    except Exception as exc:
        logger.warning("Robustness tests skipped after model comparison: %s", exc)

    return comparison_df, results


# =============================================================================
# Robustness Checks
# =============================================================================


def apply_market_cap_filter(df: pd.DataFrame, quantile: float = 0.3) -> pd.DataFrame:
    """Exclude the smallest market-cap quantile within each trading date."""

    logger = logging.getLogger("alpha_coursework")
    out = df.copy()
    cap_col = "market_cap" if "market_cap" in out.columns else ("log_market_cap" if "log_market_cap" in out.columns else None)
    if cap_col is None:
        logger.warning("稳健性检验：缺少 market_cap/log_market_cap，跳过小市值剔除。")
        out.attrs["market_cap_filter_applied"] = False
        out.attrs["market_cap_filter_reason"] = "missing market_cap/log_market_cap"
        return out

    if "is_tradable" not in out.columns:
        out["is_tradable"] = True

    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    cap = pd.to_numeric(out[cap_col], errors="coerce")
    original_tradable = out["is_tradable"].fillna(False).astype(bool)
    keep = pd.Series(False, index=out.index)

    for date, positions in out.groupby("date", sort=True).indices.items():
        idx = out.index.take(positions)
        eligible = original_tradable.loc[idx] & cap.loc[idx].notna() & np.isfinite(cap.loc[idx])
        if int(eligible.sum()) == 0:
            continue
        threshold = cap.loc[idx[eligible.to_numpy()]].quantile(quantile)
        keep.loc[idx] = eligible & (cap.loc[idx] > threshold)

    out["is_tradable"] = original_tradable & keep
    before = int(original_tradable.sum())
    after = int(out["is_tradable"].sum())
    logger.info(
        "Applied market-cap robustness filter using %s: quantile=%.2f, tradable before=%s, after=%s.",
        cap_col,
        quantile,
        before,
        after,
    )
    out.attrs["market_cap_filter_applied"] = True
    out.attrs["market_cap_filter_reason"] = f"exclude bottom {quantile:.0%} by {cap_col}"
    return out


def _turnover_from_weight_dict(previous: dict[str, float] | None, current: dict[str, float]) -> float:
    """One-sided equal-weight turnover between two daily portfolios."""

    if not current:
        return 0.0
    if previous is None:
        return 1.0
    codes = set(previous) | set(current)
    return float(0.5 * sum(abs(current.get(code, 0.0) - previous.get(code, 0.0)) for code in codes))


def calculate_group_turnover(groups: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Calculate equal-weight daily turnover for each factor group."""

    if isinstance(groups, pd.Series):
        group_series = _as_panel_series(groups.rename("group"), "group").dropna().astype(int)
        if group_series.empty:
            return pd.DataFrame()
        rows: list[dict[str, Any]] = []
        previous_weights: dict[int, dict[str, float]] = {}
        all_groups = sorted(group_series.unique().tolist())
        for date, date_groups in group_series.groupby(level="date", sort=True):
            row: dict[str, Any] = {"date": pd.Timestamp(date)}
            current_weights: dict[int, dict[str, float]] = {}
            date_values = date_groups.droplevel("date")
            for group in all_groups:
                codes = date_values.loc[date_values.eq(group)].index.astype(str).tolist()
                weight = 1.0 / len(codes) if codes else 0.0
                current = {code: weight for code in codes}
                current_weights[group] = current
                row[f"group_{group}_turnover"] = _turnover_from_weight_dict(previous_weights.get(group), current)
            previous_weights = current_weights
            rows.append(row)

        turnover = pd.DataFrame(rows).set_index("date").sort_index()
    else:
        required = {"date", "group", "code"}
        missing = required - set(groups.columns)
        if missing:
            raise ValueError(f"groups DataFrame 缺少必要列: {sorted(missing)}")
        temp = groups.copy()
        if "weight" not in temp.columns:
            temp["weight"] = temp.groupby(["date", "group"])["code"].transform(lambda x: 1.0 / len(x))
        rows = []
        previous_weights: dict[int, dict[str, float]] = {}
        all_groups = sorted(pd.to_numeric(temp["group"], errors="coerce").dropna().astype(int).unique().tolist())
        for date, date_slice in temp.groupby("date", sort=True):
            row = {"date": pd.Timestamp(date)}
            current_weights = {}
            for group in all_groups:
                part = date_slice.loc[date_slice["group"].astype(int).eq(group)]
                current = dict(zip(part["code"].astype(str), pd.to_numeric(part["weight"], errors="coerce").fillna(0.0)))
                current_weights[group] = current
                row[f"group_{group}_turnover"] = _turnover_from_weight_dict(previous_weights.get(group), current)
            previous_weights = current_weights
            rows.append(row)
        turnover = pd.DataFrame(rows).set_index("date").sort_index()

    group_numbers = sorted(
        int(match.group(1))
        for column in turnover.columns
        for match in [re.match(r"group_(\d+)_turnover", str(column))]
        if match
    )
    if group_numbers:
        top_group = min(group_numbers)
        bottom_group = max(group_numbers)
        turnover["top_turnover"] = turnover.get(f"group_{top_group}_turnover", np.nan)
        turnover["bottom_turnover"] = turnover.get(f"group_{bottom_group}_turnover", np.nan)
        turnover["top_bottom_turnover"] = turnover["top_turnover"].fillna(0.0) + turnover["bottom_turnover"].fillna(0.0)
    return turnover


def run_cost_adjusted_top_bottom_backtest(
    backtest_result: BacktestResult,
    groups: pd.Series | pd.DataFrame | None = None,
    cost_bps: Sequence[int | float] = (5, 10, 20),
) -> pd.DataFrame:
    """Apply transaction costs to a Top-Bottom return series using group turnover."""

    if groups is None:
        raise ValueError("计算扣费 Top-Bottom 回测需要每日 group 成分或权重。")

    turnover = calculate_group_turnover(groups)
    if turnover.empty:
        raise ValueError("无法根据 group 成分计算换手率。")

    result = pd.DataFrame(index=backtest_result.top_bottom_returns.index)
    result["top_bottom_ret_gross"] = backtest_result.top_bottom_returns.reindex(result.index)
    turnover = turnover.reindex(result.index).fillna(0.0)
    for column in ("top_turnover", "bottom_turnover", "top_bottom_turnover"):
        result[column] = turnover[column] if column in turnover.columns else np.nan

    for bps in cost_bps:
        bps_int = int(bps)
        cost = result["top_bottom_turnover"].fillna(0.0) * float(bps) / 10_000.0
        result[f"top_bottom_ret_cost_{bps_int}bps"] = result["top_bottom_ret_gross"] - cost
    return result


def _top_bottom_metrics_from_returns(returns: pd.Series, config: Config) -> dict[str, float]:
    """Top-Bottom annualized return, IR, and max drawdown for one return series."""

    values = pd.Series(returns).replace([np.inf, -np.inf], np.nan).dropna()
    nav = (1.0 + values.fillna(0.0)).cumprod()
    return {
        "ann_return": _annualized_return_from_daily(values, config.annualization_days),
        "ir": _information_ratio(values, config.annualization_days),
        "max_drawdown": calculate_max_drawdown(nav),
    }


def _merge_robustness_cap_columns(base: pd.DataFrame, factors_processed: pd.DataFrame | None) -> pd.DataFrame:
    """Attach market-cap columns from the processed factor panel when needed."""

    out = base.copy()
    if factors_processed is None or factors_processed.empty:
        return out
    cap_cols = [column for column in ("market_cap", "log_market_cap") if column in factors_processed.columns]
    if not cap_cols:
        return out
    existing_missing = [column for column in cap_cols if column not in out.columns]
    if not existing_missing:
        return out
    cap_panel = factors_processed[["date", "code", *existing_missing]].copy()
    cap_panel["date"] = pd.to_datetime(cap_panel["date"], errors="coerce")
    cap_panel["code"] = cap_panel["code"].astype(str)
    cap_panel = cap_panel.drop_duplicates(["date", "code"], keep="last")
    return out.merge(cap_panel, on=["date", "code"], how="left")


def _run_one_robust_backtest(
    model_name: str,
    source_column: str,
    base_df: pd.DataFrame,
    score_col: str,
    config: Config,
    label_col: str,
    ideal_row: pd.Series | None,
    market_cap_quantile: float,
    cost_bps: Sequence[int | float],
) -> tuple[dict[str, Any], pd.DataFrame | None]:
    """Run one robust model/factor backtest and return summary row plus cost curves."""

    robust_df = base_df.copy()
    robust_df = apply_market_cap_filter(robust_df, quantile=market_cap_quantile)
    market_cap_applied = bool(robust_df.attrs.get("market_cap_filter_applied", False))
    market_cap_reason = str(robust_df.attrs.get("market_cap_filter_reason", ""))

    result = run_single_factor_group_backtest(
        processed_df=robust_df.rename(columns={score_col: model_name}),
        factor_col=model_name,
        config=config,
        label_col=label_col,
        benchmark="equal_weight",
        group_num=config.n_groups,
        save_outputs=False,
    )

    panel = robust_df.set_index(["date", "code"]).sort_index()
    groups = get_backtest_group_assignments(
        scores=panel[score_col],
        realized_returns=panel[label_col],
        sample_filter=panel["is_tradable"],
        config=config,
    )
    cost_curves = run_cost_adjusted_top_bottom_backtest(result, groups=groups, cost_bps=cost_bps)

    gross_metrics = _top_bottom_metrics_from_returns(cost_curves["top_bottom_ret_gross"], config)
    row: dict[str, Any] = {
        "model_name": model_name,
        "source_column": source_column,
        "valid_days": result.metrics.get("valid_days", np.nan),
        "market_cap_filter_applied": market_cap_applied,
        "market_cap_filter_quantile": market_cap_quantile if market_cap_applied else np.nan,
        "market_cap_filter_note": market_cap_reason,
        "avg_top_turnover": float(cost_curves["top_turnover"].mean()) if "top_turnover" in cost_curves else np.nan,
        "avg_bottom_turnover": float(cost_curves["bottom_turnover"].mean()) if "bottom_turnover" in cost_curves else np.nan,
        "avg_top_bottom_turnover": float(cost_curves["top_bottom_turnover"].mean()) if "top_bottom_turnover" in cost_curves else np.nan,
        "ideal_top_bottom_ann_return": ideal_row.get("top_bottom_ann_return", np.nan) if ideal_row is not None else np.nan,
        "ideal_top_bottom_ir": ideal_row.get("top_bottom_ir", np.nan) if ideal_row is not None else np.nan,
        "ideal_top_bottom_max_drawdown": ideal_row.get("top_bottom_max_drawdown", np.nan) if ideal_row is not None else np.nan,
        "robust_top_bottom_ann_return_gross": gross_metrics["ann_return"],
        "robust_top_bottom_ir_gross": gross_metrics["ir"],
        "robust_top_bottom_max_drawdown_gross": gross_metrics["max_drawdown"],
        "error": "",
    }

    for bps in cost_bps:
        bps_int = int(bps)
        metrics = _top_bottom_metrics_from_returns(cost_curves[f"top_bottom_ret_cost_{bps_int}bps"], config)
        row[f"top_bottom_ann_return_cost_{bps_int}bps"] = metrics["ann_return"]
        row[f"top_bottom_ir_cost_{bps_int}bps"] = metrics["ir"]
        row[f"top_bottom_max_drawdown_cost_{bps_int}bps"] = metrics["max_drawdown"]

    cost_curves = cost_curves.copy()
    cost_curves["model_name"] = model_name
    return row, cost_curves


def run_model_robustness_tests(
    model_scores: pd.DataFrame,
    score_cols: Sequence[str],
    config: Config,
    factors_processed: pd.DataFrame | None,
    best_factor_col: str | None,
    ideal_comparison: pd.DataFrame | None,
    label_col: str = "label_ret_fwd1",
    test_start: DateLike | None = None,
    test_end: DateLike | None = None,
    cost_bps: Sequence[int | float] = (5, 10, 20),
    market_cap_quantile: float = 0.3,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run final robustness checks without changing training or parameter selection."""

    logger = logging.getLogger("alpha_coursework")
    ensure_output_dirs(config)
    start = pd.Timestamp(test_start or config.test_start)
    end = pd.Timestamp(test_end or config.test_end)

    ideal_lookup: dict[str, pd.Series] = {}
    if ideal_comparison is not None and not ideal_comparison.empty and "model_name" in ideal_comparison.columns:
        for _, row in ideal_comparison.iterrows():
            ideal_lookup[str(row["model_name"])] = row

    rows: list[dict[str, Any]] = []
    cost_curve_map: dict[str, pd.DataFrame] = {}
    display_names = {
        "equal_weight_score": "equal_weight_model",
        "linear_score": "linear_model",
        "nonlinear_score": "nonlinear_model",
    }

    scores_df = model_scores.copy()
    scores_df["date"] = pd.to_datetime(scores_df["date"], errors="coerce")
    scores_df["code"] = scores_df["code"].astype(str)
    test_scores = scores_df.loc[scores_df["date"].between(start, end)].copy()
    if "split" in test_scores.columns:
        split_test = test_scores.loc[test_scores["split"].astype(str).eq("test")]
        if not split_test.empty:
            test_scores = split_test.copy()
    test_scores = _merge_robustness_cap_columns(test_scores, factors_processed)

    for score_col in dict.fromkeys(score_cols):
        model_name = display_names.get(score_col, score_col)
        try:
            required = {"date", "code", "is_tradable", label_col, score_col}
            missing = sorted(required - set(test_scores.columns))
            if missing:
                raise ValueError(f"缺少稳健性回测必要列: {missing}")
            row, curves = _run_one_robust_backtest(
                model_name=model_name,
                source_column=score_col,
                base_df=test_scores[["date", "code", "is_tradable", label_col, score_col, *[c for c in ("market_cap", "log_market_cap") if c in test_scores.columns]]].copy(),
                score_col=score_col,
                config=config,
                label_col=label_col,
                ideal_row=ideal_lookup.get(model_name),
                market_cap_quantile=market_cap_quantile,
                cost_bps=cost_bps,
            )
            rows.append(row)
            cost_curve_map[model_name] = curves
        except Exception as exc:
            logger.warning("Robustness test failed/skipped for %s: %s", model_name, exc)
            rows.append(
                {
                    "model_name": model_name,
                    "source_column": score_col,
                    "market_cap_filter_applied": False,
                    "market_cap_filter_note": "",
                    "error": str(exc),
                }
            )

    if factors_processed is not None and best_factor_col:
        try:
            factor_df = factors_processed.copy()
            factor_df["date"] = pd.to_datetime(factor_df["date"], errors="coerce")
            factor_df["code"] = factor_df["code"].astype(str)
            factor_test = factor_df.loc[factor_df["date"].between(start, end)].copy()
            display_name = f"best_single_{best_factor_col}"
            required = {"date", "code", "is_tradable", label_col, best_factor_col}
            missing = sorted(required - set(factor_test.columns))
            if missing:
                raise ValueError(f"最佳单因子稳健性回测缺少列: {missing}")
            row, curves = _run_one_robust_backtest(
                model_name=display_name,
                source_column=best_factor_col,
                base_df=factor_test[["date", "code", "is_tradable", label_col, best_factor_col, *[c for c in ("market_cap", "log_market_cap") if c in factor_test.columns]]].copy(),
                score_col=best_factor_col,
                config=config,
                label_col=label_col,
                ideal_row=ideal_lookup.get(display_name),
                market_cap_quantile=market_cap_quantile,
                cost_bps=cost_bps,
            )
            rows.append(row)
            cost_curve_map[display_name] = curves
        except Exception as exc:
            logger.warning("Best single-factor robustness test failed/skipped: %s", exc)
            rows.append(
                {
                    "model_name": f"best_single_{best_factor_col}",
                    "source_column": best_factor_col,
                    "market_cap_filter_applied": False,
                    "market_cap_filter_note": "",
                    "error": str(exc),
                }
            )

    robust_df = pd.DataFrame(rows)
    robust_path = config.tables_dir / "model_backtest_comparison_robust.csv"
    robust_df.to_csv(robust_path, index=False, encoding="utf-8-sig", float_format="%.10g")
    logger.info("Robustness comparison saved to %s", robust_path)

    plot_cost_adjusted_top_bottom_comparison(cost_curve_map, config, cost_bps=10)
    plot_robustness_metric_comparison(robust_df, config, cost_bps=10)
    return robust_df, cost_curve_map


def plot_cost_adjusted_top_bottom_comparison(
    cost_curves: Mapping[str, pd.DataFrame],
    config: Config,
    cost_bps: int = 10,
) -> Path:
    """Plot cost-adjusted Top-Bottom NAV comparison for robustness tests."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = config.figure_dir / "model_top_bottom_comparison_cost_adjusted.png"
    fig, ax = plt.subplots(figsize=(12, 6))
    plotted = False
    ret_col = f"top_bottom_ret_cost_{int(cost_bps)}bps"
    for name, curves in cost_curves.items():
        if curves is None or curves.empty or ret_col not in curves.columns:
            continue
        returns = curves[ret_col].dropna()
        if returns.empty:
            continue
        nav = (1.0 + returns).cumprod() - 1.0
        ax.plot(nav.index, nav, linewidth=2.0, label=name)
        plotted = True
    if not plotted:
        ax.text(0.5, 0.5, "No successful cost-adjusted robustness backtests", ha="center", va="center")
        ax.set_axis_off()
    else:
        ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
        ax.set_title(f"Cost-Adjusted Top-Bottom Comparison ({cost_bps} bps, robustness)")
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative Return")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    logging.getLogger("alpha_coursework").info("Cost-adjusted robustness figure saved to %s", path)
    return path


def plot_robustness_metric_comparison(
    robust_df: pd.DataFrame,
    config: Config,
    cost_bps: int = 10,
) -> Path:
    """Plot ideal vs robust Top-Bottom metrics."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = config.figure_dir / "model_robustness_metric_comparison.png"
    plot_df = robust_df.copy()
    if "error" in plot_df.columns:
        plot_df = plot_df.loc[plot_df["error"].fillna("").astype(str).eq("")]

    metrics = [
        ("Top-Bottom Annualized Return", "ideal_top_bottom_ann_return", "robust_top_bottom_ann_return_gross", f"top_bottom_ann_return_cost_{cost_bps}bps"),
        ("Top-Bottom IR", "ideal_top_bottom_ir", "robust_top_bottom_ir_gross", f"top_bottom_ir_cost_{cost_bps}bps"),
        ("Top-Bottom Max Drawdown", "ideal_top_bottom_max_drawdown", "robust_top_bottom_max_drawdown_gross", f"top_bottom_max_drawdown_cost_{cost_bps}bps"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    if plot_df.empty:
        axes[0].text(0.5, 0.5, "No robustness metrics", ha="center", va="center")
        axes[0].set_axis_off()
        for ax in axes[1:]:
            ax.set_axis_off()
    else:
        x = np.arange(len(plot_df))
        width = 0.25
        labels = plot_df["model_name"].astype(str).tolist()
        for ax, (title, ideal_col, robust_col, cost_col) in zip(axes, metrics):
            for offset, column, label in [(-width, ideal_col, "ideal"), (0.0, robust_col, "robust gross"), (width, cost_col, f"cost {cost_bps}bps")]:
                values = pd.to_numeric(plot_df[column], errors="coerce") if column in plot_df.columns else pd.Series(np.nan, index=plot_df.index)
                ax.bar(x + offset, values, width=width, label=label)
            ax.axhline(0, color="black", linewidth=0.7, alpha=0.55)
            ax.set_title(title)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    logging.getLogger("alpha_coursework").info("Robustness metric comparison figure saved to %s", path)
    return path


def _model_comparison_row(model_name: str, source_col: str, result: BacktestResult) -> dict[str, Any]:
    """Extract required model comparison metrics from BacktestResult."""

    metrics = result.metrics
    return {
        "model_name": model_name,
        "source_column": source_col,
        "valid_days": metrics.get("valid_days", np.nan),
        "group1_ann_excess_return": metrics.get("group_1_ann_excess_return", np.nan),
        "group1_ir": metrics.get("group_1_information_ratio", np.nan),
        "top_bottom_ann_return": metrics.get("top_bottom_ann_return", np.nan),
        "top_bottom_ir": metrics.get("top_bottom_ir", np.nan),
        "top_bottom_max_drawdown": metrics.get("top_bottom_max_drawdown", np.nan),
        "RankIC_mean": metrics.get("rank_ic_mean", np.nan),
        "RankIC_IR": metrics.get("rank_ic_ir", np.nan),
        "error": "",
    }


def _failed_model_comparison_row(model_name: str, source_col: str, error: str) -> dict[str, Any]:
    """Build a failed comparison row with NaN metrics."""

    return {
        "model_name": model_name,
        "source_column": source_col,
        "valid_days": 0,
        "group1_ann_excess_return": np.nan,
        "group1_ir": np.nan,
        "top_bottom_ann_return": np.nan,
        "top_bottom_ir": np.nan,
        "top_bottom_max_drawdown": np.nan,
        "RankIC_mean": np.nan,
        "RankIC_IR": np.nan,
        "error": error,
    }


# =============================================================================
# Chart and CSV Output
# =============================================================================


def plot_group_excess_curves(result: BacktestResult, config: Config) -> Path:
    """Plot cumulative excess returns of all 20 groups.

    Inputs:
        result: BacktestResult for one factor/model.
        config: figure output path.

    Outputs:
        Path to saved PNG/PDF figure.
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config.figure_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_artifact_name(result.name)
    path = config.figure_dir / f"{safe_name}_group_nav.png"

    fig, ax = plt.subplots(figsize=(12, 7))
    for column in result.cumulative_excess.columns:
        label = column.replace("excess_nav_", "")
        line_width = 2.2 if label in {"group_1", f"group_{config.n_groups}"} else 0.9
        alpha = 1.0 if label in {"group_1", f"group_{config.n_groups}"} else 0.55
        ax.plot(result.cumulative_excess.index, result.cumulative_excess[column], label=label, linewidth=line_width, alpha=alpha)

    ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    oriented_note = " (oriented)" if "oriented" in str(result.name).lower() else ""
    ax.set_title(f"{result.name}{oriented_note} - 20 Group Cumulative Excess Return")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Excess Return")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    logging.getLogger("alpha_coursework").info("Group NAV figure saved to %s", path)
    return path


def plot_top_bottom_curve(result: BacktestResult, config: Config) -> Path:
    """Plot cumulative Top-Bottom return curve.

    Inputs:
        result: BacktestResult for one factor/model.
        config: figure output path.

    Outputs:
        Path to saved figure.
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config.figure_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_artifact_name(result.name)
    path = config.figure_dir / f"{safe_name}_top_bottom_nav.png"
    top_bottom_nav = (1.0 + result.top_bottom_returns.fillna(0.0)).cumprod() - 1.0

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(top_bottom_nav.index, top_bottom_nav, color="#1f77b4", linewidth=2.0)
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    oriented_note = " (oriented)" if "oriented" in str(result.name).lower() else ""
    ax.set_title(f"{result.name}{oriented_note} - Top minus Bottom Cumulative Return")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    logging.getLogger("alpha_coursework").info("Top-Bottom NAV figure saved to %s", path)
    return path


def plot_model_comparison(results: Mapping[str, BacktestResult], config: Config) -> Path:
    """Plot test-set comparison across model families.

    Inputs:
        results: Backtest outputs for best single factor, equal-weight, Ridge,
        and nonlinear models.
        config: figure output path.

    Outputs:
        Path to saved model comparison figure.
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config.figure_dir.mkdir(parents=True, exist_ok=True)
    path = config.figure_dir / "model_top_bottom_comparison.png"

    fig, ax = plt.subplots(figsize=(12, 6))
    for name, result in results.items():
        top_bottom_nav = (1.0 + result.top_bottom_returns.fillna(0.0)).cumprod() - 1.0
        ax.plot(top_bottom_nav.index, top_bottom_nav, linewidth=2.0, label=name)

    ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    ax.set_title("Model Top-Bottom Cumulative Return Comparison (oriented factors)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    logging.getLogger("alpha_coursework").info("Model Top-Bottom comparison figure saved to %s", path)
    return path


def plot_model_metric_comparison(comparison_df: pd.DataFrame, config: Config) -> Path:
    """Plot key model/factor test metrics as grouped bar charts."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config.figure_dir.mkdir(parents=True, exist_ok=True)
    path = config.figure_dir / "model_metric_comparison.png"

    metrics = [
        "group1_ann_excess_return",
        "group1_ir",
        "top_bottom_ann_return",
        "top_bottom_ir",
        "top_bottom_max_drawdown",
        "RankIC_mean",
        "RankIC_IR",
    ]
    plot_df = comparison_df.loc[comparison_df["error"].fillna("").astype(str).eq("")].copy()

    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    fig.suptitle("Model Metric Comparison (oriented factors)", fontsize=13)
    axes_flat = axes.ravel()
    if plot_df.empty:
        axes_flat[0].text(0.5, 0.5, "No successful model backtests", ha="center", va="center")
        axes_flat[0].set_axis_off()
        for ax in axes_flat[1:]:
            ax.set_axis_off()
    else:
        x = np.arange(len(plot_df))
        labels = plot_df["model_name"].tolist()
        for ax, metric in zip(axes_flat, metrics):
            values = plot_df[metric].astype(float)
            colors = np.where(values >= 0, "#2f6f9f", "#b24c45")
            ax.bar(x, values, color=colors)
            ax.axhline(0, color="black", linewidth=0.7, alpha=0.55)
            ax.set_title(metric)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
            ax.grid(axis="y", alpha=0.25)
        for ax in axes_flat[len(metrics):]:
            ax.set_axis_off()
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    logging.getLogger("alpha_coursework").info("Model metric comparison figure saved to %s", path)
    return path


def print_model_comparison_conclusions(comparison_df: pd.DataFrame) -> None:
    """Print concise model comparison conclusions to console and log."""

    logger = logging.getLogger("alpha_coursework")
    valid = comparison_df.loc[comparison_df["error"].fillna("").astype(str).eq("")].copy()
    if valid.empty:
        message = "模型测试集比较无成功结果，无法给出结论。"
        print(message)
        logger.warning(message)
        return

    best_ir_row = valid.loc[valid["top_bottom_ir"].astype(float).idxmax()]
    best_dd_row = valid.loc[valid["top_bottom_max_drawdown"].astype(float).idxmin()]

    def get_metric(model_name: str, metric: str) -> float:
        rows = valid.loc[valid["model_name"].eq(model_name), metric]
        return float(rows.iloc[0]) if not rows.empty and pd.notna(rows.iloc[0]) else np.nan

    nonlinear_ir = get_metric("nonlinear_model", "top_bottom_ir")
    linear_ir = get_metric("linear_model", "top_bottom_ir")
    nonlinear_better = (
        "无法判断"
        if not np.isfinite(nonlinear_ir) or not np.isfinite(linear_ir)
        else ("是" if nonlinear_ir > linear_ir else "否")
    )

    model_rows = valid.loc[valid["model_name"].isin(["equal_weight_model", "linear_model", "nonlinear_model"])]
    single_rows = valid.loc[valid["model_name"].str.startswith("best_single_")]
    if model_rows.empty or single_rows.empty:
        multifactor_better = "无法判断"
    else:
        best_model_ir = float(model_rows["top_bottom_ir"].max())
        best_single_ir = float(single_rows["top_bottom_ir"].max())
        multifactor_better = "是" if best_model_ir > best_single_ir else "否"

    lines = [
        f"测试集Top-Bottom IR最高：{best_ir_row['model_name']} ({best_ir_row['top_bottom_ir']:.4f})",
        f"测试集Top-Bottom最大回撤最低：{best_dd_row['model_name']} ({best_dd_row['top_bottom_max_drawdown']:.4f})",
        f"非线性模型是否优于线性模型（按Top-Bottom IR）：{nonlinear_better}",
        f"多因子模型是否优于最佳单因子（按Top-Bottom IR）：{multifactor_better}",
    ]
    for line in lines:
        print(line)
        logger.info(line)


def save_metrics_csv(metrics: pd.DataFrame, filename: str, config: Config) -> Path:
    """Save a metrics table to output/csv.

    Inputs:
        metrics: DataFrame of factor or model metrics.
        filename: CSV filename.
        config: CSV output path.

    Outputs:
        Path to saved CSV.
    """

    config.tables_dir.mkdir(parents=True, exist_ok=True)
    path = config.tables_dir / filename
    metrics.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.10g")
    logging.getLogger("alpha_coursework").info("Metrics CSV saved to %s", path)
    return path


def save_backtest_curves(result: BacktestResult, config: Config) -> dict[str, Path]:
    """Save raw backtest curves for reproducibility.

    Inputs:
        result: BacktestResult with returns and cumulative excess data.
        config: CSV output path.

    Outputs:
        Dictionary of artifact names to saved CSV paths.
    """

    config.tables_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_artifact_name(result.name)

    returns_table = pd.concat(
        [
            result.group_returns,
            result.benchmark_returns,
            result.excess_returns,
            result.top_bottom_returns,
        ],
        axis=1,
    )
    returns_path = config.tables_dir / f"{safe_name}_group_returns.csv"
    returns_table.to_csv(returns_path, index_label="date", encoding="utf-8-sig", float_format="%.10g")

    metrics_df = result.metrics.to_frame().T
    metrics_path = config.tables_dir / f"{safe_name}_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig", float_format="%.10g")

    nav_table = pd.concat(
        [
            result.cumulative_excess,
            ((1.0 + result.top_bottom_returns.fillna(0.0)).cumprod() - 1.0).rename("top_bottom_nav"),
        ],
        axis=1,
    )
    nav_path = config.tables_dir / f"{safe_name}_nav.csv"
    nav_table.to_csv(nav_path, index_label="date", encoding="utf-8-sig", float_format="%.10g")

    logging.getLogger("alpha_coursework").info(
        "Backtest CSVs saved: returns=%s, metrics=%s, nav=%s",
        returns_path,
        metrics_path,
        nav_path,
    )
    return {
        "group_returns": returns_path,
        "metrics": metrics_path,
        "nav": nav_path,
    }


# =============================================================================
# Report Material Output
# =============================================================================


MISSING_RESULT_TEXT = "该部分结果尚未生成"


def _read_result_csv(config: Config, filename: str) -> pd.DataFrame | None:
    """Read one generated result CSV if it exists; otherwise return None."""

    path = config.tables_dir / filename
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        logging.getLogger("alpha_coursework").warning("Failed to read %s: %s", path, exc)
        return None


def _format_markdown_value(value: Any) -> str:
    """Format a scalar for a compact Markdown table."""

    if pd.isna(value):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6g}"
    text = str(value).replace("\n", " ").replace("\r", " ")
    return text.replace("|", "\\|")


def _markdown_table(df: pd.DataFrame, columns: Sequence[str] | None = None, max_rows: int | None = None) -> str:
    """Render a small DataFrame as a dependency-free Markdown table."""

    if df is None or df.empty:
        return MISSING_RESULT_TEXT

    table = df.copy()
    if columns is not None:
        existing = [column for column in columns if column in table.columns]
        if not existing:
            return MISSING_RESULT_TEXT
        table = table[existing]
    if max_rows is not None:
        table = table.head(max_rows)

    headers = [str(column) for column in table.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(_format_markdown_value(row[column]) for column in table.columns) + " |")
    return "\n".join(lines)


def _result_status(df: pd.DataFrame | None) -> str:
    """Return a simple generated/missing status line."""

    if df is None:
        return MISSING_RESULT_TEXT
    return f"已生成，共 {len(df)} 行、{len(df.columns)} 列。"


def _summarize_data_overview(data_dictionary: pd.DataFrame | None) -> str:
    """Build Markdown bullet summary for data dictionary."""

    if data_dictionary is None or data_dictionary.empty:
        return f"- {MISSING_RESULT_TEXT}"

    row_counts = pd.to_numeric(data_dictionary.get("row_count"), errors="coerce")
    col_counts = pd.to_numeric(data_dictionary.get("column_count"), errors="coerce")
    file_dates = pd.to_datetime(data_dictionary.get("file_date"), errors="coerce")
    read_error = (
        data_dictionary["read_error"]
        if "read_error" in data_dictionary.columns
        else pd.Series("", index=data_dictionary.index)
    )
    readable_files = data_dictionary.loc[read_error.fillna("").astype(str).eq("")]

    lines = [
        "- 本文主研究使用本地日频行情数据；Tushare 仅作为可选补数工具，默认未启用。",
        "- 数据字典阶段为提高效率采用样本读取，正式回测阶段仍读取完整主行情数据。",
        f"- 已扫描文件数：{len(data_dictionary)}",
        f"- 可正常读取文件数：{len(readable_files)}",
        f"- 样例总行数：{int(row_counts.dropna().sum()) if row_counts.notna().any() else '未知'}",
        f"- 平均列数：{col_counts.dropna().mean():.2f}" if col_counts.notna().any() else "- 平均列数：未知",
    ]
    if file_dates.notna().any():
        lines.append(f"- 文件日期范围：{file_dates.min().date()} 至 {file_dates.max().date()}")
    if "file_role" in data_dictionary.columns:
        role_counts = data_dictionary["file_role"].fillna("unknown").astype(str).value_counts().to_dict()
        lines.append(f"- 文件角色识别：`{_json_dumps(role_counts)}`")
    actual_min, actual_max = get_content_date_coverage(data_dictionary)
    if pd.notna(actual_min) and pd.notna(actual_max):
        lines.append(f"- 数据字典真实日期范围：{actual_min.date()} 至 {actual_max.date()}")

    if "columns" in data_dictionary.columns and data_dictionary["columns"].notna().any():
        first_columns = data_dictionary["columns"].dropna().iloc[0]
        lines.append(f"- 首个样例文件字段：`{first_columns}`")
    if "date_column_candidates" in data_dictionary.columns and data_dictionary["date_column_candidates"].notna().any():
        lines.append(f"- 日期列候选示例：`{data_dictionary['date_column_candidates'].dropna().iloc[0]}`")
    if "code_column_candidates" in data_dictionary.columns and data_dictionary["code_column_candidates"].notna().any():
        lines.append(f"- 股票代码列候选示例：`{data_dictionary['code_column_candidates'].dropna().iloc[0]}`")
    return "\n".join(lines)


def _sample_period_text(data_dictionary: pd.DataFrame | None, config: Config) -> str:
    """Summarize sample period and configured splits."""

    lines = [
        f"- 研究区间配置：{config.start_date} 至 {config.end_date}",
        f"- 训练集配置：{config.train_start} 至 {config.train_end}",
        f"- 验证集配置：{config.valid_start} 至 {config.valid_end}",
        f"- 测试集配置：{config.test_start} 至 {config.test_end}",
    ]
    if data_dictionary is not None and "file_date" in data_dictionary.columns:
        file_dates = pd.to_datetime(data_dictionary["file_date"], errors="coerce")
        if file_dates.notna().any():
            lines.append(f"- 当前已扫描文件日期范围：{file_dates.min().date()} 至 {file_dates.max().date()}")
    actual_min, actual_max = get_content_date_coverage(data_dictionary)
    if pd.notna(actual_min) and pd.notna(actual_max):
        passed = actual_min <= pd.Timestamp(config.start_date) and actual_max >= pd.Timestamp(config.end_date)
        lines.append(f"- 当前数据真实日期范围：{actual_min.date()} 至 {actual_max.date()}，覆盖检查：{'通过' if passed else '未通过'}")
    return "\n".join(lines)


def _single_factor_top10(summary: pd.DataFrame | None) -> str:
    """Return top-10 single-factor performance table."""

    if summary is None or summary.empty:
        return MISSING_RESULT_TEXT
    df = summary.copy()
    if "error" in df.columns:
        df = df.loc[df["error"].fillna("").astype(str).eq("")]
    if df.empty:
        return MISSING_RESULT_TEXT
    sort_col = "top_bottom_ir" if "top_bottom_ir" in df.columns else "RankIC_IR"
    df["_abs_sort"] = pd.to_numeric(df[sort_col], errors="coerce").abs()
    df = df.sort_values("_abs_sort", ascending=False, na_position="last")
    columns = [
        "factor_name",
        "coverage",
        "RankIC_mean",
        "RankIC_IR",
        "group1_ann_excess_return",
        "group1_information_ratio",
        "top_bottom_ann_return",
        "top_bottom_ir",
        "top_bottom_max_drawdown",
    ]
    return _markdown_table(df, columns=columns, max_rows=10)


def _selected_factors_text(selected_factors: pd.DataFrame | None) -> str:
    """Return selected factors as bullets."""

    if selected_factors is None or selected_factors.empty:
        return MISSING_RESULT_TEXT
    if {"original_factor_name", "oriented_factor_name"}.issubset(selected_factors.columns):
        lines: list[str] = []
        for _, row in selected_factors.iterrows():
            original = row.get("original_factor_name", "")
            oriented = row.get("oriented_factor_name", "")
            direction = row.get("direction", "")
            lines.append(f"- `{oriented}`（原始因子 `{original}`，方向 {direction}）")
        return "\n".join(lines)
    if "factor_name" in selected_factors.columns:
        return "\n".join(f"- `{factor}`" for factor in selected_factors["factor_name"].dropna().astype(str))
    return MISSING_RESULT_TEXT


def _to_bool(value: Any) -> bool:
    """Parse bool-like values from CSV-backed report tables."""

    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "y", "是"}


def _supplemental_processing_text(audit: pd.DataFrame | None) -> str:
    """Summarize market-cap and industry supplemental-data handling."""

    post_neutralize_note = "- 若行业和市值字段可用，本文先对因子进行行业市值中性化，再对残差进行截面标准化，以避免残差尺度差异影响等权合成。"
    if audit is None or audit.empty:
        return f"- {MISSING_RESULT_TEXT}\n{post_neutralize_note}"

    def row_of(data_type: str) -> pd.Series | None:
        type_column = "data_type" if "data_type" in audit.columns else "supplemental_type"
        rows = audit.loc[audit[type_column].astype(str).eq(data_type)] if type_column in audit.columns else pd.DataFrame()
        return rows.iloc[0] if not rows.empty else None

    def coverage(row: pd.Series | None) -> float:
        if row is None:
            return 0.0
        coverage_column = "coverage" if "coverage" in row.index else "coverage_ratio"
        if coverage_column not in row.index:
            return 0.0
        value = pd.to_numeric(pd.Series([row[coverage_column]]), errors="coerce").iloc[0]
        return float(value) if pd.notna(value) else 0.0

    market_cap_row = row_of("market_cap")
    industry_row = row_of("industry")
    stock_info_row = row_of("stock_info")
    cap_coverage = coverage(market_cap_row)
    industry_coverage = coverage(industry_row)
    neutralization_enabled = cap_coverage > 0 and industry_coverage > 0

    lines = [
        f"- 市值字段覆盖率：{cap_coverage:.2%}；{'已找到市值辅助表或主行情市值字段' if cap_coverage > 0 else '未找到可用市值字段'}。",
        f"- 行业字段覆盖率：{industry_coverage:.2%}；{'已找到行业辅助表或主行情行业字段' if industry_coverage > 0 else '未找到可用行业字段'}。",
    ]

    if industry_row is not None:
        aligned = _to_bool(industry_row.get("point_in_time_aligned", industry_row.get("time_aligned", False)))
        notes = str(industry_row.get("notes", ""))
        lines.append(
            "- 行业时点对齐："
            + ("已使用 backward asof，避免使用未来行业信息。" if aligned else "未能按时间字段对齐，仅按 code 合并或未合并。")
        )
        if notes:
            lines.append(f"- 行业处理备注：{notes}")

    if stock_info_row is not None:
        stock_coverage = coverage(stock_info_row)
        stock_found = _to_bool(stock_info_row.get("found", False))
        if stock_found:
            lines.append(f"- 股票基本信息覆盖率：{stock_coverage:.2%}，用于 list_date/is_st/name 等辅助过滤字段。")
        else:
            lines.append("- 股票基本信息：未发现独立 stock_info 辅助表，list_date/is_st/name 等字段仅在主行情自身提供时使用。")

    lines.append(
        "- 因子中性化："
        + (
            "市值和行业字段均存在，因子预处理阶段会尝试按日做 log_market_cap 与行业哑变量中性化。"
            if neutralization_enabled
            else "市值或行业字段缺失，因子预处理阶段跳过行业、市值中性化，仅做去极值、填充和标准化。"
        )
    )
    lines.append(post_neutralize_note)
    lines.append("- 具体覆盖率和合并方式见 `output/tables/supplemental_merge_audit.csv`。")
    return "\n".join(lines)


def _model_test_conclusions(comparison: pd.DataFrame | None) -> str:
    """Generate brief conclusions from model backtest comparison table."""

    if comparison is None or comparison.empty:
        return f"- 测试集模型表现比较：{MISSING_RESULT_TEXT}"

    valid = comparison.copy()
    if "error" in valid.columns:
        valid = valid.loc[valid["error"].fillna("").astype(str).eq("")]
    if valid.empty:
        return f"- 测试集模型表现比较：{MISSING_RESULT_TEXT}"

    lines: list[str] = []
    if "top_bottom_ir" in valid.columns:
        top_ir = valid.loc[pd.to_numeric(valid["top_bottom_ir"], errors="coerce").idxmax()]
        lines.append(f"- Top-Bottom IR 最高：`{top_ir['model_name']}`，IR={float(top_ir['top_bottom_ir']):.4f}")
    if "top_bottom_max_drawdown" in valid.columns:
        min_dd = valid.loc[pd.to_numeric(valid["top_bottom_max_drawdown"], errors="coerce").idxmin()]
        lines.append(f"- Top-Bottom 最大回撤最低：`{min_dd['model_name']}`，MDD={float(min_dd['top_bottom_max_drawdown']):.4f}")

    def metric(model_name: str, column: str) -> float:
        rows = valid.loc[valid["model_name"].eq(model_name), column]
        return float(rows.iloc[0]) if not rows.empty and pd.notna(rows.iloc[0]) else np.nan

    nonlinear_ir = metric("nonlinear_model", "top_bottom_ir")
    linear_ir = metric("linear_model", "top_bottom_ir")
    if np.isfinite(nonlinear_ir) and np.isfinite(linear_ir):
        lines.append("- 非线性模型相对线性模型：" + ("更优" if nonlinear_ir > linear_ir else "未更优"))

    model_rows = valid.loc[valid["model_name"].isin(["equal_weight_model", "linear_model", "nonlinear_model"])]
    single_rows = valid.loc[valid["model_name"].astype(str).str.startswith("best_single_")]
    if not model_rows.empty and not single_rows.empty:
        best_model_ir = pd.to_numeric(model_rows["top_bottom_ir"], errors="coerce").max()
        best_single_ir = pd.to_numeric(single_rows["top_bottom_ir"], errors="coerce").max()
        if pd.notna(best_model_ir) and pd.notna(best_single_ir):
            lines.append("- 多因子模型相对最佳单因子：" + ("更优" if best_model_ir > best_single_ir else "未更优"))

    return "\n".join(lines) if lines else f"- {MISSING_RESULT_TEXT}"


def _robustness_text(robust: pd.DataFrame | None) -> str:
    """Summarize robustness checks for the Markdown report."""

    if robust is None or robust.empty:
        return f"- {MISSING_RESULT_TEXT}"

    valid = robust.copy()
    if "error" in valid.columns:
        error_notes = valid.loc[valid["error"].fillna("").astype(str).ne(""), ["model_name", "error"]]
        valid = valid.loc[valid["error"].fillna("").astype(str).eq("")]
    else:
        error_notes = pd.DataFrame()

    lines: list[str] = []
    if valid.empty:
        lines.append(f"- 稳健性检验未得到成功结果：{MISSING_RESULT_TEXT}")
    else:
        cap_applied = valid["market_cap_filter_applied"].astype(str).str.lower().isin(["true", "1", "yes"]).any()
        if cap_applied:
            lines.append("- 小市值过滤：已在每日截面剔除市值最低 30% 样本。")
        else:
            notes = valid.get("market_cap_filter_note", pd.Series("", index=valid.index)).dropna().astype(str).unique().tolist()
            note_text = "；".join([note for note in notes if note]) or "缺少 market_cap/log_market_cap。"
            lines.append(f"- 小市值过滤：未执行，原因：{note_text}")
        lines.append("- 交易成本：对 Top-Bottom 组合按换手率扣除 5bps、10bps、20bps 的单边交易费用。")

        columns = [
            "model_name",
            "ideal_top_bottom_ann_return",
            "ideal_top_bottom_ir",
            "ideal_top_bottom_max_drawdown",
            "robust_top_bottom_ann_return_gross",
            "robust_top_bottom_ir_gross",
            "robust_top_bottom_max_drawdown_gross",
            "top_bottom_ann_return_cost_10bps",
            "top_bottom_ir_cost_10bps",
            "top_bottom_max_drawdown_cost_10bps",
            "avg_top_bottom_turnover",
        ]
        lines.append("")
        lines.append(_markdown_table(valid, columns=columns, max_rows=None))

    if not error_notes.empty:
        lines.append("")
        lines.append("- 部分稳健性检验失败或跳过：")
        for _, row in error_notes.head(8).iterrows():
            lines.append(f"  - `{row.get('model_name', '')}`：{row.get('error', '')}")

    return "\n".join(lines)


def _daily_data_rationale_text() -> str:
    """Explain why daily data is the primary research frequency."""

    return "\n".join(
        [
            "- 本地数据可能同时包含日频行情和分钟级行情，因此需要先通过数据字典识别文件角色，再决定主研究数据源。",
            "- 本文主研究区间为 2010-01-01 至 2018-12-31，训练、验证和测试均围绕这一完整区间展开。",
            "- 若分钟数据只覆盖 2016-2018，则无法覆盖训练期 2010-2015，不适合作为主模型数据；否则会造成样本期不一致。",
            "- 日频开高低收、成交量、成交额、换手率等价量字段已经可以构造动量、反转、波动率、流动性和量价关系等多类因子，能够满足课程作业对多因子 Alpha 模型的要求。",
            "- 因此本文以本地日频数据作为正式研究路径，分钟数据仅作为后续拓展方向，例如构造日内流动性或微观结构因子。",
        ]
    )


def _equal_weight_benchmark_rationale_text() -> str:
    """Explain benchmark choice for the report."""

    return "\n".join(
        [
            "- 本文研究对象是全 A 股票的价量因子，而不是某一个指数成分内的增强策略。",
            "- 分层回测每日使用 `is_tradable=True` 且因子和标签非缺失的股票池，全市场等权基准与该可交易股票池保持一致。",
            "- 使用等权基准可以把组合表现解释为相对同一截面股票池的选股能力，避免指数成分变化和权重数据缺失带来的额外假设。",
            "- 若本地数据缺少中证 500 成分、权重及调仓历史，则不宜把中证 500 作为主基准；否则会引入无法复现的指数约束。",
            "- 因此本文主回测采用每日全市场等权收益作为基准，并在结果中报告各组相对该基准的超额收益。",
        ]
    )


def _market_crash_retention_text() -> str:
    """Explain why the 2015 crash remains in the sample."""

    return "\n".join(
        [
            "- 2015 年 A 股市场经历了极端波动和快速去杠杆，是检验因子稳健性的重要压力场景。",
            "- 如果简单删除股灾区间，回测结果可能低估尾部风险、回撤和换手压力，从而高估策略稳定性。",
            "- 本文保留 2015 年股灾样本，使训练期包含牛熊切换和极端行情，有助于观察因子在不同市场状态下是否仍具有解释力。",
            "- 相关风险不通过删除样本处理，而通过最大回撤、Top-Bottom 表现、交易成本和剔小盘稳健性检验进行呈现。",
        ]
    )


def _short_reversal_explanation_text() -> str:
    """Economic interpretation of short-term reversal factors."""

    return "\n".join(
        [
            "- 短期反转因子通常刻画过去短窗口收益较高的股票在随后出现回落、过去短期下跌的股票在随后出现修复的现象。",
            "- 在 A 股市场中，散户交易占比较高、短线资金行为活跃，容易在利好或利空出现后产生短期过度反应。",
            "- 涨跌停制度会限制价格在单日内充分调整，信息可能在后续交易日继续释放，也可能在情绪退潮后出现反向修正。",
            "- 因此，短期反转可能来自投资者行为偏差、交易拥挤和价格发现滞后等机制。",
            "- 但反转因子通常伴随较高换手，能否转化为可交易收益需要结合交易成本、冲击成本和组合容量进一步判断。",
        ]
    )


def _liquidity_factor_risk_text() -> str:
    """Risk interpretation for turnover and volume-related factors."""

    return "\n".join(
        [
            "- 换手率、成交量和成交额类因子可以反映资金关注度、交易拥挤度和流动性状态，但高 IR 并不直接等于可交易。",
            "- 这类因子可能隐含微盘股暴露、流动性溢价暴露或情绪交易暴露，尤其在小市值股票较多的截面中更需要谨慎解释。",
            "- 若因子收益主要来自低流动性或高换手股票，实际交易中可能受到买卖价差、冲击成本、停牌和涨跌停约束影响。",
            "- 因此，本文不仅观察 RankIC 和 Top-Bottom IR，也结合最大回撤、交易成本扣减以及剔除小市值股票后的稳健性表现进行解释。",
        ]
    )


def _nonlinear_model_explanation_text(comparison: pd.DataFrame | None) -> str:
    """Explain nonlinear model results in report language."""

    lines = [
        "- GBDT/LightGBM 这类非线性模型能够刻画因子之间的交互关系，也能拟合因子与未来收益之间的非线性映射。",
        "- Ridge Regression 属于线性模型，更适合检验多个标准化因子的线性加权效果，解释性相对更强。",
    ]

    if comparison is not None and not comparison.empty and {"model_name", "top_bottom_ir"}.issubset(comparison.columns):
        valid = comparison.copy()
        if "error" in valid.columns:
            valid = valid.loc[valid["error"].fillna("").astype(str).eq("")]

        def metric(model_name: str) -> float:
            rows = valid.loc[valid["model_name"].astype(str).eq(model_name), "top_bottom_ir"]
            value = pd.to_numeric(rows, errors="coerce").dropna()
            return float(value.iloc[0]) if not value.empty else np.nan

        nonlinear_ir = metric("nonlinear_model")
        linear_ir = metric("linear_model")
        if np.isfinite(nonlinear_ir) and np.isfinite(linear_ir):
            if nonlinear_ir > linear_ir:
                lines.append(
                    f"- 在当前测试集结果中，非线性模型 Top-Bottom IR 为 {nonlinear_ir:.4f}，高于 Ridge 的 {linear_ir:.4f}，说明该样本外测试中非线性模型捕捉到更多非线性信息。"
                )
            else:
                lines.append(
                    f"- 在当前测试集结果中，非线性模型 Top-Bottom IR 为 {nonlinear_ir:.4f}，未高于 Ridge 的 {linear_ir:.4f}，说明更复杂模型并不必然带来更优样本外表现。"
                )
        else:
            lines.append("- 当前结果文件不足以直接比较非线性模型与 Ridge 的测试集 Top-Bottom IR。")
    else:
        lines.append("- 若非线性模型表现优于 Ridge，只能说明在本次样本内训练和样本外测试中捕捉到更多非线性信息。")

    lines.extend(
        [
            "- 该结论不能直接等同于实盘收益，因为本文尚未完整考虑组合容量、冲击成本、卖空约束、成交排队和实时风控等交易条件。",
            "- 因此，非线性模型结果应作为因子信息挖掘能力的证据，而不是对实盘盈利能力的直接承诺。",
        ]
    )
    return "\n".join(lines)


def _research_replication_note_text() -> str:
    """Clarify that this is not a line-by-line research report replication."""

    return "\n".join(
        [
            "- 本文参考短周期价量因子的研究框架，但并非逐项复刻某一篇研报的全部数据、股票池、指数基准和交易约束。",
            "- 由于课程作业要求使用本地数据，本文根据本地字段可得性自主构造可复现的价量因子，并通过字段自动识别适配不同数据源。",
            "- 因子逻辑、计算公式、样本过滤、方向处理和模型训练流程均在报告正文、结果表和代码中给出，便于复核和复现实证结果。",
            "- 这种处理更强调课程场景下的完整研究流程：数据字典浏览、避免未来信息、样本外测试、多模型比较和稳健性检验。",
        ]
    )


def _suggest_figure_section(file_name: str) -> str:
    """Suggest where a generated figure should be inserted in the report."""

    lower = file_name.lower()
    if "corr_heatmap" in lower:
        return "因子相关性分析"
    if lower.startswith("single_factor") or "rankic" in lower:
        return "单因子表现分析"
    if "model_top_bottom_comparison_cost_adjusted" in lower or "robustness" in lower:
        return "稳健性检验"
    if "model_top_bottom_comparison" in lower or "model_metric_comparison" in lower:
        return "测试集模型表现比较"
    if "top_bottom_nav" in lower:
        return "单因子或模型 Top-Bottom 回测分析"
    if "group_nav" in lower:
        return "20 组分层回测分析"
    return "结果展示或附录"


def _is_diagnostic_figure(path: Path) -> bool:
    """Return True for optional diagnostic figures that should not enter reports by default."""

    return path.name.lower().startswith("diagnostic_valid_")


def _figure_insert_checklist(config: Config) -> str:
    """Build a report-ready checklist of generated figures."""

    figure_dir = config.figure_dir
    if not figure_dir.exists():
        return f"- {MISSING_RESULT_TEXT}"

    figures = sorted(
        [
            path
            for pattern in ("*.png", "*.jpg", "*.jpeg", "*.pdf")
            for path in figure_dir.glob(pattern)
            if path.is_file() and not _is_diagnostic_figure(path)
        ],
        key=lambda path: path.name,
    )
    if not figures:
        return f"- {MISSING_RESULT_TEXT}"

    lines = ["- 建议在 Word 报告中按以下位置插入图表："]
    for path in figures:
        lines.append(f"- 建议章节：{_suggest_figure_section(path.name)}；【插入图：{path.name}】")
    return "\n".join(lines)


def generate_report_material(config: Config) -> Path:
    """Generate a Markdown report material file from existing output artifacts.

    Missing files are noted inside Markdown instead of raising errors.
    """

    ensure_output_dirs(config)
    logger = logging.getLogger("alpha_coursework")

    data_dictionary = _read_result_csv(config, "data_dictionary.csv")
    factor_definition = _read_result_csv(config, "factor_definition.csv")
    single_factor_summary = _read_result_csv(config, "single_factor_summary.csv")
    factor_direction = _read_result_csv(config, "factor_direction.csv")
    selected_factors = _read_result_csv(config, "selected_factors.csv")
    supplemental_audit = _read_result_csv(config, "supplemental_merge_audit.csv")
    factor_corr = None
    factor_corr_path = config.tables_dir / "factor_corr.csv"
    if factor_corr_path.exists():
        try:
            factor_corr = pd.read_csv(factor_corr_path, index_col=0)
        except Exception as exc:
            logger.warning("Failed to read %s: %s", factor_corr_path, exc)
    model_prediction_metrics = _read_result_csv(config, "model_prediction_metrics.csv")
    model_backtest_comparison = _read_result_csv(config, "model_backtest_comparison.csv")
    model_backtest_comparison_robust = _read_result_csv(config, "model_backtest_comparison_robust.csv")

    factor_definition_table = (
        _markdown_table(
            factor_definition,
            columns=["factor_name", "category", "formula", "economic_logic"],
            max_rows=None,
        )
        if factor_definition is not None
        else MISSING_RESULT_TEXT
    )

    model_prediction_table = (
        _markdown_table(
            model_prediction_metrics,
            columns=["model", "split", "sample_count", "IC_mean", "RankIC_mean", "IC_IR", "RankIC_IR", "MSE", "MAE"],
            max_rows=20,
        )
        if model_prediction_metrics is not None
        else MISSING_RESULT_TEXT
    )

    model_backtest_table = (
        _markdown_table(
            model_backtest_comparison,
            columns=[
                "model_name",
                "valid_days",
                "group1_ann_excess_return",
                "group1_ir",
                "top_bottom_ann_return",
                "top_bottom_ir",
                "top_bottom_max_drawdown",
                "RankIC_mean",
                "RankIC_IR",
                "error",
            ],
            max_rows=None,
        )
        if model_backtest_comparison is not None
        else MISSING_RESULT_TEXT
    )

    corr_text = MISSING_RESULT_TEXT
    if factor_corr is not None:
        corr_text = f"因子相关性矩阵已生成，维度约为 {factor_corr.shape[0]} 行 x {factor_corr.shape[1]} 列，详见 `output/tables/factor_corr.csv`。"

    lines = [
        "# 量化投资课程作业报告素材",
        "",
        "## 1. 数据概况",
        _summarize_data_overview(data_dictionary),
        "",
        "## 2. 样本区间",
        _sample_period_text(data_dictionary, config),
        "",
        "## 3. 为什么使用日频数据",
        _daily_data_rationale_text(),
        "",
        "## 4. 为什么使用全市场等权基准",
        _equal_weight_benchmark_rationale_text(),
        "",
        "## 5. 为什么保留2015年股灾",
        _market_crash_retention_text(),
        "",
        "## 6. 样本过滤规则",
        "- 仅保留价格大于 0、成交量大于 0 的样本。",
        "- 若存在成交额字段，则要求成交额大于 0；若不存在，则该条件默认通过并在日志中提示。",
        "- 若存在 ST、停牌、上市日期字段，则剔除 ST、停牌、上市未满 60 日样本；若字段缺失，则不剔除对应条件并在日志中提示。",
        "- 若存在涨跌停价格字段，则按收盘价接近涨跌停判断；若不存在，则使用单日收益约 ±9.5% 近似判断。",
        "- 模型训练阶段进一步剔除涨停和跌停样本，并要求入选因子大部分非缺失。",
        "",
        "## 7. 行业和市值数据处理",
        _supplemental_processing_text(supplemental_audit),
        "",
        "## 8. 未来信息处理说明",
        "- 所有 raw factor 仅使用当日及历史行情计算。",
        "- 进入回测和模型前，所有因子按股票 `code` 分组执行 `shift(1)`，即 T 日截面使用 T-1 日已知因子。",
        "- 标签 `label_ret_fwd1` 表示 T 日到 T+1 日的未来收益，只作为预测目标或回测收益，不参与 T 日因子计算。",
        "- 单因子筛选仅使用训练集和验证集；测试集仅用于最终模型评价。",
        "- 为保证因子值越大代表预期收益越高，本文在训练验证阶段根据单因子 Top-Bottom 表现确定因子方向，并在测试集固定使用该方向。该步骤不使用测试集信息。",
        "- 模型训练只使用训练集，验证集仅用于参数选择，测试集不参与训练和调参。",
        "",
        "## 9. 不是逐项复刻研报的说明",
        _research_replication_note_text(),
        "",
        "## 10. 因子构造表",
        factor_definition_table,
        "",
        "## 11. 短期反转因子的经济解释",
        _short_reversal_explanation_text(),
        "",
        "## 12. 换手率/成交量因子的风险解释",
        _liquidity_factor_risk_text(),
        "",
        "## 13. 单因子表现 Top 10",
        _single_factor_top10(single_factor_summary),
        "",
        "## 14. 入选因子列表",
        _selected_factors_text(selected_factors),
        "",
        "## 15. 因子相关性矩阵",
        corr_text,
        "",
        "## 16. 多因子模型结构说明",
        "- 等权多因子：对入选因子的标准化值取行均值，得到 `equal_weight_score`。",
        "- 线性模型：使用 Ridge Regression，候选 alpha 为 `[0.01, 0.1, 1, 10, 100]`。",
        "- 非线性模型：优先使用 LightGBMRegressor；若本地环境不可用，则自动降级为 `sklearn.ensemble.HistGradientBoostingRegressor`。",
        f"- 标签处理方式配置为 `{config.model_target_mode}`：`excess_return` 表示扣除当日全市场等权收益，`cross_section_zscore` 表示每日截面标准化标签。",
        "- 模型按时间顺序切分 train/valid/test，不进行随机打乱。",
        "",
        "### 七、模型预测指标",
        model_prediction_table,
        "",
        "## 17. 非线性模型结果解释",
        _nonlinear_model_explanation_text(model_backtest_comparison),
        "",
        "## 18. 测试集模型表现比较",
        model_backtest_table,
        "",
        "## 19. 稳健性检验",
        _robustness_text(model_backtest_comparison_robust),
        "",
        "## 20. 初步结论",
        _model_test_conclusions(model_backtest_comparison),
        "",
        "## 21. 图表插入清单",
        _figure_insert_checklist(config),
        "",
        "## 22. 结果文件生成状态",
        f"- data_dictionary.csv：{_result_status(data_dictionary)}",
        f"- supplemental_merge_audit.csv：{_result_status(supplemental_audit)}",
        f"- factor_definition.csv：{_result_status(factor_definition)}",
        f"- single_factor_summary.csv：{_result_status(single_factor_summary)}",
        f"- factor_direction.csv：{_result_status(factor_direction)}",
        f"- selected_factors.csv：{_result_status(selected_factors)}",
        f"- factor_corr.csv：{_result_status(factor_corr)}",
        f"- model_prediction_metrics.csv：{_result_status(model_prediction_metrics)}",
        f"- model_backtest_comparison.csv：{_result_status(model_backtest_comparison)}",
        f"- model_backtest_comparison_robust.csv：{_result_status(model_backtest_comparison_robust)}",
        "",
        "## 23. AI辅助说明",
        "本文代码框架和部分函数实现曾使用AI工具辅助生成，但所有研究设计、参数选择、结果解释和最终代码均由作者检查、修改和确认。回测中特别对因子滞后和样本外测试进行了处理，以降低未来信息风险。",
        "",
    ]

    report_path = config.output_dir / "report_material.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report material saved to %s", report_path)
    return report_path


# =============================================================================
# Final Submission Helpers
# =============================================================================


def _read_report_material_sections(report_path: Path) -> dict[str, str]:
    """Parse report_material.md into a simple section map."""

    if not report_path.exists():
        return {}

    sections: dict[str, list[str]] = {}
    current = "正文"
    sections[current] = []
    for raw_line in report_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip()
        if line.startswith("## "):
            current = line[3:].strip()
            sections.setdefault(current, [])
            continue
        if line.startswith("# "):
            continue
        sections.setdefault(current, []).append(line)
    return {key: "\n".join(value).strip() for key, value in sections.items()}


def _section_text(sections: Mapping[str, str], *names: str) -> str:
    """Join selected Markdown sections for docx rendering."""

    pieces: list[str] = []
    for name in names:
        direct = sections.get(name, "").strip()
        if direct:
            pieces.append(direct)
            continue
        suffix_matches = [
            value.strip()
            for key, value in sections.items()
            if str(key).strip().endswith(name) and value.strip()
        ]
        pieces.extend(suffix_matches[:1])
    return "\n\n".join(pieces) if pieces else MISSING_RESULT_TEXT


def _xml_escape(text: Any) -> str:
    """Escape text for WordprocessingML."""

    return html.escape(str(text), quote=True)


def _docx_paragraph(text: str = "", style: str | None = None) -> str:
    """Create a basic WordprocessingML paragraph."""

    style_xml = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    if text == "":
        return f"<w:p>{style_xml}</w:p>"
    return (
        f"<w:p>{style_xml}<w:r><w:t xml:space=\"preserve\">"
        f"{_xml_escape(text)}</w:t></w:r></w:p>"
    )


def _docx_heading(text: str, level: int = 1) -> str:
    """Create a heading paragraph."""

    style = "Title" if level == 0 else f"Heading{min(max(level, 1), 3)}"
    return _docx_paragraph(text, style=style)


def _docx_markdown_block(markdown_text: str) -> list[str]:
    """Convert simple Markdown lines into paragraphs for a draft Word report."""

    parts: list[str] = []
    if not markdown_text or markdown_text == MISSING_RESULT_TEXT:
        return [_docx_paragraph(MISSING_RESULT_TEXT)]

    for raw_line in markdown_text.splitlines():
        line = raw_line.rstrip()
        if not line:
            parts.append(_docx_paragraph(""))
        elif line.startswith("### "):
            parts.append(_docx_heading(line[4:].strip(), level=3))
        elif line.startswith("## "):
            parts.append(_docx_heading(line[3:].strip(), level=2))
        elif line.startswith("# "):
            parts.append(_docx_heading(line[2:].strip(), level=1))
        elif line.startswith("- "):
            parts.append(_docx_paragraph("• " + line[2:].strip()))
        elif line.startswith("|"):
            parts.append(_docx_paragraph(line))
        else:
            parts.append(_docx_paragraph(line))
    return parts


def _docx_image_paragraph(rid: str, file_name: str, width_inch: float = 6.2, height_inch: float = 3.7) -> str:
    """Create an inline image paragraph using a relationship id."""

    cx = int(width_inch * 914_400)
    cy = int(height_inch * 914_400)
    name = _xml_escape(file_name)
    return f"""
<w:p>
  <w:r>
    <w:drawing>
      <wp:inline distT="0" distB="0" distL="0" distR="0">
        <wp:extent cx="{cx}" cy="{cy}"/>
        <wp:docPr id="{_xml_escape(rid.replace('rId', '') or '1')}" name="{name}"/>
        <a:graphic>
          <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
            <pic:pic>
              <pic:nvPicPr>
                <pic:cNvPr id="0" name="{name}"/>
                <pic:cNvPicPr/>
              </pic:nvPicPr>
              <pic:blipFill>
                <a:blip r:embed="{rid}"/>
                <a:stretch><a:fillRect/></a:stretch>
              </pic:blipFill>
              <pic:spPr>
                <a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
                <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
              </pic:spPr>
            </pic:pic>
          </a:graphicData>
        </a:graphic>
      </wp:inline>
    </w:drawing>
  </w:r>
</w:p>
"""


def _find_figures(
    config: Config,
    patterns: Sequence[str],
    limit: int | None = None,
    include_diagnostic: bool = False,
) -> list[Path]:
    """Find generated figure files by glob patterns."""

    found: list[Path] = []
    for pattern in patterns:
        found.extend(sorted(config.figure_dir.glob(pattern), key=lambda path: path.name))
    unique = list(
        dict.fromkeys(
            path
            for path in found
            if path.exists() and path.is_file() and (include_diagnostic or not _is_diagnostic_figure(path))
        )
    )
    return unique[:limit] if limit is not None else unique


def _append_docx_figure_block(
    parts: list[str],
    image_paths: list[Path],
    rels: list[dict[str, str]],
    title: str,
    missing_hint: str,
) -> None:
    """Append figure heading, images or a missing-image note to document parts."""

    parts.append(_docx_heading(title, level=3))
    if not image_paths:
        parts.append(_docx_paragraph(f"该图尚未生成：{missing_hint}"))
        return

    for path in image_paths:
        rid = f"rId{len(rels) + 10}"
        media_name = f"image{len(rels) + 1}{path.suffix.lower()}"
        rels.append({"id": rid, "target": f"media/{media_name}", "path": str(path), "media_name": media_name})
        parts.append(_docx_paragraph(f"图：{path.name}"))
        parts.append(_docx_image_paragraph(rid, path.name))


def _docx_content_types(image_rels: Sequence[Mapping[str, str]]) -> str:
    """Build [Content_Types].xml for the generated docx."""

    extensions = {Path(rel["media_name"]).suffix.lower().lstrip(".") for rel in image_rels}
    image_defaults = []
    for ext in sorted(extensions):
        content_type = "image/jpeg" if ext in {"jpg", "jpeg"} else f"image/{ext}"
        image_defaults.append(f'<Default Extension="{ext}" ContentType="{content_type}"/>')
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  {''.join(image_defaults)}
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""


def _docx_root_rels() -> str:
    """Build root relationships for a minimal docx."""

    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""


def _docx_document_rels(image_rels: Sequence[Mapping[str, str]]) -> str:
    """Build document relationships including embedded images."""

    image_xml = "\n".join(
        f'  <Relationship Id="{rel["id"]}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{rel["target"]}"/>'
        for rel in image_rels
    )
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
{image_xml}
</Relationships>"""


def _docx_styles() -> str:
    """Minimal style definitions for the draft Word report."""

    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>
  <w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:qFormat/><w:rPr><w:b/><w:sz w:val="36"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:qFormat/><w:rPr><w:b/><w:sz w:val="32"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:qFormat/><w:rPr><w:b/><w:sz w:val="28"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:qFormat/><w:rPr><w:b/><w:sz w:val="24"/></w:rPr></w:style>
</w:styles>"""


def _docx_core_properties() -> str:
    """Core document metadata."""

    timestamp = pd.Timestamp.now().strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
  xmlns:dc="http://purl.org/dc/elements/1.1/"
  xmlns:dcterms="http://purl.org/dc/terms/"
  xmlns:dcmitype="http://purl.org/dc/dcmitype/"
  xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>量化投资课程作业报告</dc:title>
  <dc:creator>quantum project</dc:creator>
  <cp:lastModifiedBy>quantum project</cp:lastModifiedBy>
  <dcterms:created xsi:type="dcterms:W3CDTF">{timestamp}</dcterms:created>
  <dcterms:modified xsi:type="dcterms:W3CDTF">{timestamp}</dcterms:modified>
</cp:coreProperties>"""


def _docx_app_properties() -> str:
    """Extended document metadata."""

    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"
  xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Python</Application>
</Properties>"""


def _docx_document_xml(parts: Sequence[str]) -> str:
    """Build word/document.xml from paragraph/image XML parts."""

    body = "\n".join(parts)
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document
  xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
  xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
  xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
  xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
  xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
  <w:body>
    {body}
    <w:sectPr>
      <w:pgSz w:w="11906" w:h="16838"/>
      <w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/>
    </w:sectPr>
  </w:body>
</w:document>"""


def build_report_docx(config: Config) -> Path:
    """Build a Word report from report_material.md, tables, and figures."""

    ensure_output_dirs(config)
    logger = logging.getLogger("alpha_coursework")
    report_material_path = config.output_dir / "report_material.md"
    if not report_material_path.exists():
        generate_report_material(config)

    script_path = config.project_root / "scripts" / "build_report_docx.py"
    if script_path.exists():
        try:
            spec = importlib.util.spec_from_file_location("coursework_report_docx_builder", script_path)
            if spec is not None and spec.loader is not None:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                output_path = config.output_dir / "report.docx"
                generated = module.build_report_docx(
                    report_material=report_material_path,
                    tables_dir=config.tables_dir,
                    figures_dir=config.figure_dir,
                    output_docx=output_path,
                )
                logger.info("Word report saved to %s", generated)
                return Path(generated)
        except Exception as exc:
            logger.warning("正式 Word 报告脚本执行失败，将使用内置轻量 docx 兜底: %s", exc)

    sections = _read_report_material_sections(report_material_path)
    image_rels: list[dict[str, str]] = []
    parts: list[str] = [
        _docx_heading("基于A股本地日频价量数据的股票多因子Alpha模型", level=0),
        _docx_paragraph("课题：基于A股本地日频价量数据的股票多因子Alpha模型"),
        _docx_paragraph("姓名：________________"),
        _docx_paragraph("学号：________________"),
        _docx_paragraph("课程：量化投资"),
        _docx_paragraph(""),
        _docx_heading("摘要", level=1),
        _docx_paragraph(
            "本文基于本地A股价量数据，先进行数据字典浏览和字段自动识别，再构造价量因子、开展20组分层回测，并比较等权多因子、线性模型和非线性模型。"
            "研究中特别处理因子滞后、训练验证测试划分、因子方向统一和稳健性检验，以降低未来信息风险并提高结果可解释性。"
        ),
        _docx_heading("课题说明与研究目标", level=1),
        _docx_paragraph(
            "本课程作业的目标是在2010-2018年研究区间内，使用本地A股行情数据完成一个可复现的多因子Alpha研究流程。"
            "核心任务包括数据读取、字段识别、因子构造、单因子评价、因子筛选、多因子建模、测试集比较和报告素材汇总。"
        ),
        _docx_heading("数据说明与预处理", level=1),
    ]
    for block in _docx_markdown_block(
        _section_text(
            sections,
            "数据概况",
            "样本区间",
            "为什么使用日频数据",
            "为什么使用全市场等权基准",
            "为什么保留2015年股灾",
            "样本过滤规则",
            "行业和市值数据处理",
            "未来信息处理说明",
        )
    ):
        parts.append(block)

    parts.extend(
        [
            _docx_heading("因子构造逻辑与公式", level=1),
            *_docx_markdown_block(_section_text(sections, "因子构造表", "短期反转因子的经济解释", "换手率/成交量因子的风险解释")),
            _docx_heading("单因子评价框架", level=1),
            _docx_paragraph(
                "单因子评价采用每日截面20组分层回测。每个交易日按因子值从高到低排序，group 1 为因子值最高组，group 20 为因子值最低组。"
                "每组收益为组内股票未来一日收益的等权平均，基准收益为当日有效股票池的等权平均收益。"
                "评价指标包括年化超额收益、信息比率、最大回撤、Top-Bottom收益、Top-Bottom IR 和 RankIC。"
            ),
            _docx_heading("单因子有效性分析", level=1),
            *_docx_markdown_block(_section_text(sections, "单因子表现 Top 10")),
        ]
    )
    _append_docx_figure_block(
        parts,
        _find_figures(config, ["*_group_nav.png"], limit=5),
        image_rels,
        "20组分层累计超额收益图",
        "*_group_nav.png",
    )
    _append_docx_figure_block(
        parts,
        _find_figures(config, ["single_factor_top_bottom_ann_return.png", "single_factor_top_bottom_ir.png"]),
        image_rels,
        "Top-Bottom收益和IR柱状图",
        "single_factor_top_bottom_ann_return.png / single_factor_top_bottom_ir.png",
    )

    parts.extend(
        [
            _docx_heading("因子筛选与相关性分析", level=1),
            *_docx_markdown_block(_section_text(sections, "入选因子列表", "因子相关性矩阵")),
        ]
    )
    _append_docx_figure_block(
        parts,
        _find_figures(config, ["factor_corr_heatmap.png"]),
        image_rels,
        "因子相关性热力图",
        "factor_corr_heatmap.png",
    )

    parts.extend(
        [
            _docx_heading("多因子模型", level=1),
            *_docx_markdown_block(_section_text(sections, "多因子模型结构说明", "非线性模型结果解释")),
            _docx_heading("测试集结果分析", level=1),
            *_docx_markdown_block(_section_text(sections, "测试集模型表现比较", "初步结论")),
        ]
    )
    _append_docx_figure_block(
        parts,
        _find_figures(config, ["model_top_bottom_comparison.png"]),
        image_rels,
        "模型Top-Bottom累计收益对比图",
        "model_top_bottom_comparison.png",
    )

    parts.extend(
        [
            _docx_heading("稳健性检验", level=1),
            *_docx_markdown_block(_section_text(sections, "稳健性检验")),
        ]
    )
    _append_docx_figure_block(
        parts,
        _find_figures(config, ["model_top_bottom_comparison_cost_adjusted.png", "model_robustness_metric_comparison.png"]),
        image_rels,
        "模型稳健性图",
        "model_top_bottom_comparison_cost_adjusted.png / model_robustness_metric_comparison.png",
    )

    parts.extend(
        [
            _docx_heading("因子思考与改进方向", level=1),
            _docx_paragraph(
                "后续改进可以从三个方向展开：第一，引入更完整的行业、市值、指数成分和交易状态数据，增强样本过滤和中性化处理；"
                "第二，进一步检验因子在不同市场状态、不同市值分组和不同行业中的稳定性；第三，加入容量、冲击成本、停牌和涨跌停不可交易约束，"
                "使回测更接近真实组合管理场景。"
            ),
            _docx_heading("AI辅助说明", level=1),
            *_docx_markdown_block(_section_text(sections, "AI辅助说明")),
            _docx_heading("源代码说明", level=1),
            _docx_paragraph(
                "项目核心代码位于 code.py，包含配置、日志、数据读取、字段识别、预处理、因子计算、因子预处理、单因子回测、批量评价、"
                "多因子模型、稳健性检验、报告素材汇总和最终提交检查等模块。主要结果输出在 output/tables、output/figures 和 output/report_material.md。"
            ),
        ]
    )

    output_path = config.output_dir / "report.docx"
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as docx_zip:
        docx_zip.writestr("[Content_Types].xml", _docx_content_types(image_rels))
        docx_zip.writestr("_rels/.rels", _docx_root_rels())
        docx_zip.writestr("word/document.xml", _docx_document_xml(parts))
        docx_zip.writestr("word/styles.xml", _docx_styles())
        docx_zip.writestr("word/_rels/document.xml.rels", _docx_document_rels(image_rels))
        docx_zip.writestr("docProps/core.xml", _docx_core_properties())
        docx_zip.writestr("docProps/app.xml", _docx_app_properties())
        for rel in image_rels:
            docx_zip.write(rel["path"], f"word/media/{rel['media_name']}")

    draft_path = config.output_dir / "report_draft.docx"
    if draft_path != output_path:
        shutil.copyfile(output_path, draft_path)
    logger.info("Word report saved to %s", output_path)
    return output_path


def _read_docx_text_for_check(path: Path) -> str:
    """Read plain text from a generated docx for final checklist checks."""

    if not path.exists():
        return ""
    try:
        with zipfile.ZipFile(path) as docx_zip:
            xml = docx_zip.read("word/document.xml").decode("utf-8", errors="ignore")
    except Exception:
        return ""
    return html.unescape(re.sub(r"<[^>]+>", "", xml))


def final_checklist(config: Config) -> Path:
    """Write a final submission checklist for the required coursework files."""

    ensure_output_dirs(config)
    project_root = config.project_root
    report_material_path = config.output_dir / "report_material.md"
    report_docx_path = config.output_dir / "report.docx"
    report_pdf_path = config.output_dir / "report.pdf"
    checklist_path = config.output_dir / "final_submission_checklist.txt"

    ai_text = report_material_path.read_text(encoding="utf-8", errors="ignore") if report_material_path.exists() else ""
    docx_text = _read_docx_text_for_check(report_docx_path)
    code_path = project_root / "code.py"
    code_text = code_path.read_text(encoding="utf-8", errors="ignore") if code_path.exists() else ""
    forbidden_tokens = (
        "TO" + "DO",
        "待" + "补充",
        "待" + "填入",
        "草稿",
        "正式" + "提交前",
        "自动" + "生成",
        "16.1",
    )
    forbidden_hits = [token for token in forbidden_tokens if token in docx_text]
    required_code_tokens = (
        "determine_factor_directions",
        "factor_direction.csv",
        "run_model_robustness_tests",
        "model_backtest_comparison_robust.csv",
        "validate_actual_data_range",
        "actual_data_range.csv",
        "supplemental_merge_audit.csv",
        "final_checklist",
    )
    missing_code_tokens = [token for token in required_code_tokens if token not in code_text]
    report_material_has_ai = "AI辅助说明" in ai_text and "AI工具辅助生成" in ai_text
    report_docx_has_ai = "AI辅助说明" in docx_text and "AI工具辅助生成" in docx_text
    checks = [
        ("code.py 是否存在", code_path, code_path.exists()),
        ("report.docx 是否存在", report_docx_path, report_docx_path.exists()),
        ("report.pdf 是否存在", report_pdf_path, report_pdf_path.exists()),
        ("data_dictionary.csv 是否存在", config.tables_dir / "data_dictionary.csv", (config.tables_dir / "data_dictionary.csv").exists()),
        ("single_factor_summary.csv 是否存在", config.tables_dir / "single_factor_summary.csv", (config.tables_dir / "single_factor_summary.csv").exists()),
        ("model_backtest_comparison.csv 是否存在", config.tables_dir / "model_backtest_comparison.csv", (config.tables_dir / "model_backtest_comparison.csv").exists()),
        ("factor_direction.csv 是否存在", config.tables_dir / "factor_direction.csv", (config.tables_dir / "factor_direction.csv").exists()),
        ("report_material.md 是否含 AI辅助说明", report_material_path, report_material_has_ai),
        ("report.docx 是否含 AI辅助说明", report_docx_path, report_docx_has_ai),
        ("报告占位和草稿类字样检查", report_docx_path, len(forbidden_hits) == 0),
        ("code.py 是否包含因子方向和稳健性等模块", code_path, len(missing_code_tokens) == 0),
    ]

    lines = [
        "量化投资课程作业最终提交检查清单",
        "",
        "课程要求提交结构：",
        "学号+姓名/",
        "├── report.docx 或 report.pdf",
        "└── code.py 或 code.ipynb",
        "",
        "本项目已生成的建议文件：",
        f"- Word报告：{report_docx_path}",
        f"- PDF报告：{report_pdf_path}",
        f"- 代码文件：{code_path}",
        "",
        "检查结果：",
    ]
    for name, path, passed in checks:
        status = "PASS" if passed else "WARN"
        lines.append(f"- [{status}] {name}: {path}")

    if forbidden_hits:
        lines.append("")
        lines.append("报告禁用字样命中：")
        for hit in forbidden_hits:
            lines.append(f"- {hit}")
    if missing_code_tokens:
        lines.append("")
        lines.append("code.py 缺少关键实现标识：")
        for token in missing_code_tokens:
            lines.append(f"- {token}")

    lines.extend(
        [
            "",
            "提交建议：",
            "- 建立“学号+姓名”文件夹，并放入最终 report 文件和 code.py。",
            "- 检查 Word 中图片、表格、页码、姓名学号和参考说明是否排版完整。",
            "- 本脚本不自动压缩文件，也不写死学号姓名。",
        ]
    )

    checklist_path.write_text("\n".join(lines), encoding="utf-8")
    logging.getLogger("alpha_coursework").info("Final submission checklist saved to %s", checklist_path)
    return checklist_path


def final_submission_checklist(config: Config) -> Path:
    """Alias kept for coursework wording; writes the same final checklist."""

    return final_checklist(config)


# =============================================================================
# Main Workflow
# =============================================================================


def main() -> None:
    """Run the full coursework pipeline.

    Inputs:
        Command-line arguments and local files under config.data_root.

    Outputs:
        Artifacts under output/:
        - tables/data_dictionary.csv
        - tables/field_mapping.csv
        - tables/preprocessed_sample.parquet
        - logs/*.log

    High-level flow:
        1. Create config, logger, and output directories.
        2. Discover files and inspect the real local data dictionary.
        3. Infer fields and preprocess daily data.
        4. Build investable sample filters.
        5. Compute raw factors, lag them by one trading day, and preprocess.
        6. Align labels and split train/validation/test by time.
        7. Run single-factor 20-group evaluation.
        8. Train Ridge and nonlinear models.
        9. Compare best single factor, equal-weight score, Ridge, and nonlinear
           model on test-set 20-group backtests.
        10. Save CSV tables and figures to output/.
    """

    args = parse_args()
    config = make_config(args)
    ensure_output_dirs(config)
    logger = setup_logging(config)

    logger.info("DATA_DIR: %s", config.data_root)
    logger.info("OUTPUT_DIR: %s", config.output_dir)
    logger.info("本文主研究使用本地日频行情数据；Tushare 仅作为可选补数工具，默认未启用。")

    discovered_files = discover_data_files(config)
    if discovered_files.empty:
        raise FileNotFoundError(f"没有在 DATA_DIR 中找到支持的数据文件: {config.data_root}")

    discovered_path = config.tables_dir / "discovered_files.csv"
    files_for_csv = discovered_files.copy()
    files_for_csv["path"] = files_for_csv["path"].astype(str)
    files_for_csv.to_csv(discovered_path, index=False, encoding="utf-8-sig")
    logger.info("Discovered %s files. File list saved to %s", len(discovered_files), discovered_path)

    files = get_included_data_files(discovered_files)
    if files.empty:
        raise FileNotFoundError(
            f"没有在 DATA_DIR 中找到未被排除的支持数据文件: {config.data_root}. "
            "如需显式使用分钟数据，请传入 --include-intraday。"
        )

    data_dictionary = inspect_data_dictionary(
        files=files,
        config=config,
        sample_size=args.max_inspect_files,
    )
    files = attach_file_roles(files, data_dictionary)
    excluded_files = discovered_files.loc[
        discovered_files.get("excluded_reason", pd.Series("", index=discovered_files.index)).fillna("").astype(str).ne("")
    ].copy()
    files_for_csv = pd.concat([files, excluded_files], ignore_index=True, sort=False)
    files_for_csv["path"] = files_for_csv["path"].astype(str)
    files_for_csv.to_csv(discovered_path, index=False, encoding="utf-8-sig")

    refreshed_files = ensure_research_data_coverage(files, config, data_dictionary=data_dictionary)
    if not refreshed_files.equals(files):
        discovered_files = refreshed_files
        files = get_included_data_files(discovered_files)
        files_for_csv = discovered_files.copy()
        files_for_csv["path"] = files_for_csv["path"].astype(str)
        files_for_csv.to_csv(discovered_path, index=False, encoding="utf-8-sig")
        logger.info("Discovered file list refreshed after optional Tushare step: %s files.", len(files))
        data_dictionary = inspect_data_dictionary(
            files=files,
            config=config,
            sample_size=args.max_inspect_files,
        )
        files = attach_file_roles(files, data_dictionary)
        excluded_files = discovered_files.loc[
            discovered_files.get("excluded_reason", pd.Series("", index=discovered_files.index)).fillna("").astype(str).ne("")
        ].copy()
        files_for_csv = pd.concat([files, excluded_files], ignore_index=True, sort=False)
        files_for_csv["path"] = files_for_csv["path"].astype(str)
        files_for_csv.to_csv(discovered_path, index=False, encoding="utf-8-sig")

    field_map = infer_field_map(data_dictionary)
    validate_field_map(field_map)

    field_mapping = pd.DataFrame(
        [
            {"standard_field": key, "source_column": value}
            for key, value in asdict(field_map).items()
            if value is not None
        ]
    ).drop_duplicates()
    mapping_path = config.tables_dir / "field_mapping.csv"
    field_mapping.to_csv(mapping_path, index=False, encoding="utf-8-sig")
    logger.info("Field mapping saved to %s", mapping_path)

    max_load_files = args.max_load_files
    if max_load_files == 0:
        logger.info("Skip normalized market-data sample because --max-load-files=0.")
        generate_report_material(config)
        build_report_docx(config)
        final_checklist(config)
        return

    if max_load_files is not None and max_load_files > 0:
        files_to_load = files.head(max_load_files).copy()
    else:
        files_to_load = files.copy()

    raw_market = load_raw_market_data(files_to_load, config)
    supplemental_data = load_supplemental_data(files_to_load, data_dictionary, config)
    raw_market = merge_supplemental_data(raw_market, supplemental_data, config)
    preprocessed_market = preprocess_daily_data(raw_market, field_map, config)
    validate_actual_data_range(preprocessed_market, config)
    factors_raw, factor_cols = compute_price_volume_factors(
        daily=preprocessed_market,
        specs=get_factor_specs(),
        config=config,
    )
    factors_processed, processed_factor_cols = preprocess_factors(
        raw_factor_df=factors_raw,
        factor_cols=factor_cols,
        config=config,
    )
    sample_filter = build_sample_filter(preprocessed_market, config)
    realized_returns = make_realized_returns(preprocessed_market, config)

    if config.run_example_backtest:
        logger.info(
            "Example backtest is diagnostic only and is not used for model training, factor selection, or final test comparison."
        )
        factor_dates = pd.to_datetime(factors_processed["date"], errors="coerce")
        valid_mask = factor_dates.between(pd.Timestamp(config.valid_start), pd.Timestamp(config.valid_end))
        diagnostic_df = factors_processed.loc[valid_mask].copy()
        backtest_candidates = []
        for factor in processed_factor_cols:
            valid_count = int(
                (
                    diagnostic_df["is_tradable"].astype(bool)
                    & diagnostic_df[factor].notna()
                    & diagnostic_df["label_ret_fwd1"].notna()
                ).sum()
            )
            backtest_candidates.append((factor, valid_count))

        example_factor, example_count = max(backtest_candidates, key=lambda x: x[1])
        if example_count >= config.n_groups:
            try:
                diagnostic_factor = f"diagnostic_valid_{example_factor}"
                diagnostic_df = diagnostic_df.rename(columns={example_factor: diagnostic_factor})
                example_result = run_single_factor_group_backtest(
                    processed_df=diagnostic_df,
                    factor_col=diagnostic_factor,
                    config=config,
                    label_col="label_ret_fwd1",
                    benchmark="equal_weight",
                    group_num=config.n_groups,
                    save_outputs=True,
                )
                logger.info(
                    "Validation-only diagnostic example backtest finished for %s: IR=%.4f, RankIC=%.4f",
                    example_factor,
                    example_result.metrics.get("information_ratio", np.nan),
                    example_result.metrics.get("rank_ic_mean", np.nan),
                )
            except ValueError as exc:
                logger.warning("Validation-only diagnostic example backtest skipped: %s", exc)
        else:
            logger.warning(
                "Validation-only diagnostic example backtest skipped because no factor has enough valid samples; best=%s count=%s",
                example_factor,
                example_count,
            )
    else:
        logger.info(
            "Example backtest skipped by default. Use --run-example-backtest for validation-period diagnostic plots only."
        )

    single_factor_summary, single_factor_results, selected_factors = evaluate_single_factor_batch(
        processed_df=factors_processed,
        factor_cols=processed_factor_cols,
        config=config,
        train_start=config.train_start,
        train_end=config.train_end,
        valid_start=config.valid_start,
        valid_end=config.valid_end,
        label_col="label_ret_fwd1",
        group_num=config.n_groups,
        save_individual_outputs=False,
    )
    factor_direction = determine_factor_directions(
        single_factor_summary,
        method="top_bottom_ir",
        config=config,
    )
    factors_oriented, oriented_factor_cols = apply_factor_directions(
        processed_df=factors_processed,
        factor_cols=processed_factor_cols,
        factor_direction=factor_direction,
    )
    oriented_mapping = {
        original_factor: oriented_factor
        for original_factor, oriented_factor in zip(dict.fromkeys(processed_factor_cols), oriented_factor_cols)
    }
    oriented_path = config.tables_dir / "factors_processed.parquet"
    factors_oriented.to_parquet(oriented_path, index=False)
    logger.info("Processed factors with oriented columns saved to %s.", oriented_path)
    selected_original_factors = list(selected_factors)
    selected_factors = [oriented_mapping[factor] for factor in selected_original_factors if factor in oriented_mapping]
    selected_factors_table = save_selected_factors(
        selected_original_factors=selected_original_factors,
        oriented_mapping=oriented_mapping,
        factor_direction=factor_direction,
        config=config,
    )
    logger.info(
        "Batch single-factor evaluation finished: summary_rows=%s, successful_backtests=%s, selected_oriented_factors=%s",
        len(single_factor_summary),
        len(single_factor_results),
        selected_factors,
    )

    model_scores = None
    if selected_factors:
        try:
            model_scores, model_prediction_metrics, model_results = train_multifactor_models(
                processed_df=factors_oriented,
                selected_factors=selected_factors,
                config=config,
                label_col="label_ret_fwd1",
                target_mode=config.model_target_mode,
            )
            logger.info(
                "Multi-factor model training finished: score_shape=%s, metrics_rows=%s, models=%s",
                model_scores.shape,
                len(model_prediction_metrics),
                list(model_results.keys()),
            )
            try:
                best_single_factor_original = select_best_single_factor(single_factor_summary, criterion="abs_top_bottom_ir")
                best_single_factor = oriented_mapping.get(best_single_factor_original, f"oriented_{best_single_factor_original}")
                compare_models_on_test(
                    model_scores=model_scores,
                    score_cols=["equal_weight_score", "linear_score", "nonlinear_score"],
                    config=config,
                    factors_processed=factors_oriented,
                    best_factor_col=best_single_factor,
                    label_col="label_ret_fwd1",
                    test_start=config.test_start,
                    test_end=config.test_end,
                )
            except ValueError as exc:
                logger.warning("Model test-set backtest comparison skipped: %s", exc)
        except ValueError as exc:
            logger.warning("Multi-factor model training skipped: %s", exc)
    else:
        logger.warning("Multi-factor model training skipped because selected_factors is empty.")

    preprocessed_path = config.tables_dir / "preprocessed_sample.parquet"
    preprocessed_market.to_parquet(preprocessed_path, index=False)

    csv_sample_path = config.tables_dir / "preprocessed_sample_head.csv"
    preprocessed_market.head(10_000).to_csv(csv_sample_path, index=False, encoding="utf-8-sig")

    label_check = pd.DataFrame(
        {
            "is_tradable": sample_filter,
            "label_ret_fwd1": realized_returns,
        }
    )
    label_check_path = config.tables_dir / "label_alignment_check.csv"
    label_check.head(10_000).to_csv(label_check_path, encoding="utf-8-sig")

    logger.info(
        "Preprocessed sample saved to %s; csv head saved to %s; label check saved to %s; loaded shape=%s, preprocessed shape=%s, raw factor shape=%s, processed factor shape=%s, factor_count=%s",
        preprocessed_path,
        csv_sample_path,
        label_check_path,
        raw_market.shape,
        preprocessed_market.shape,
        factors_raw.shape,
        factors_processed.shape,
        len(processed_factor_cols),
    )
    generate_report_material(config)
    build_report_docx(config)
    final_checklist(config)


if __name__ == "__main__":
    main()
