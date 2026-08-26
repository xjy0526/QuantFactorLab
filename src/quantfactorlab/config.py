"""Configuration, shared types, logging, and CLI options."""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence, Union

import pandas as pd


DateLike = Union[str, pd.Timestamp]


PanelIndex = pd.MultiIndex


Frequency = Literal["auto", "daily", "intraday"]


FileRole = Literal["market_daily", "market_intraday", "market_cap", "industry", "stock_info", "unknown"]


ModelName = Literal["best_single_factor", "equal_weight", "ridge", "nonlinear"]


TargetMode = Literal["excess_return", "cross_section_zscore"]


BacktestMode = Literal["legacy", "realistic"]


ModelSplitMode = Literal["fixed", "walk_forward"]


def _discover_project_root(
    module_file: Path | None = None,
    current_dir: Path | None = None,
) -> Path:
    """Resolve the source checkout or the caller's working directory after wheel install."""

    source_root = (module_file or Path(__file__)).resolve().parents[2]
    if (source_root / "configs" / "default.yaml").exists():
        return source_root
    return (current_dir or Path.cwd()).resolve()


PROJECT_ROOT = _discover_project_root()


DATA_DIR = "./量化课程数据/data"


OUTPUT_DIR = "./output"


DEFAULT_CONFIG_FILE = PROJECT_ROOT / "configs" / "default.yaml"


ENV_PREFIX = "QUANTFACTORLAB_"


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
    config_path: Path | None = None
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
    column_overrides: Mapping[str, str] = field(default_factory=dict)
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
    neutralize_industry_market_cap: bool = True
    factor_enable_lag: bool = True
    factor_enable_mad: bool = True
    factor_enable_impute: bool = True
    factor_enable_zscore: bool = True
    factor_neutralize_industry: bool = True
    factor_neutralize_market_cap: bool = True
    factor_enable_extreme_check: bool = True
    factor_extreme_abs_threshold: float = 1e12
    random_state: int = 42
    n_jobs: int = -1

    model_target_mode: TargetMode = "excess_return"
    min_model_feature_non_null_ratio: float = 0.8
    model_split_mode: ModelSplitMode = "fixed"
    walk_forward_train_years: int = 6
    walk_forward_valid_years: int = 1
    walk_forward_test_years: int = 1
    walk_forward_step_years: int = 1
    ridge_alpha_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
    nonlinear_param_grid: Mapping[str, Sequence[Any]] = field(
        default_factory=lambda: {
            "max_iter": (200,),
            "learning_rate": (0.03, 0.05),
            "max_leaf_nodes": (31, 63),
        }
    )
    transaction_cost_bps: tuple[float, ...] = (5.0, 10.0, 20.0)
    market_cap_filter_quantile: float = 0.3
    backtest_mode: BacktestMode = "legacy"
    commission_bps: float = 0.0
    slippage_bps: float = 0.0
    stamp_duty_bps: float = 0.0
    rebalance_frequency: str = "daily"
    max_position_weight: float = 1.0
    min_trade_amount: float = 0.0
    portfolio_notional: float = 10_000_000.0
    limit_move_policy: str = "carry"
    suspended_policy: str = "carry"
    auto_download_tushare: bool = False
    strict_data_range: bool = False
    tushare_token: str | None = field(
        default_factory=lambda: os.environ.get("TUSHARE_TOKEN") or os.environ.get("TUSHARE_PRO_TOKEN")
    )
    tushare_sleep_seconds: float = 0.25
    tushare_retry_count: int = 3
    run_example_backtest: bool = False
    run_id: str | None = None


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
    announcement_date: str | None = None
    effective_date: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class FactorSpec:
    """Complete metadata contract for one registered factor."""

    name: str
    display_name: str
    category: str
    description: str
    formula: str
    required_columns: tuple[str, ...]
    lookback_window: int
    direction: Literal["higher_better", "lower_better", "unknown"] = "unknown"
    expected_frequency: Literal["daily"] = "daily"
    raw_or_processed: Literal["raw", "processed"] = "raw"
    author: str = "QuantFactorLab"
    version: str = "1.0.0"
    min_valid_samples: int = 1
    failure_scenarios: str = "Insufficient history or invalid denominator produces NaN."
    demo_validatable: bool = True

    @property
    def family(self) -> str:
        """Backward-compatible alias for category."""

        return self.category

    @property
    def lookback(self) -> int:
        """Backward-compatible alias for lookback_window."""

        return self.lookback_window

    @property
    def required_fields(self) -> tuple[str, ...]:
        """Backward-compatible alias for required_columns."""

        return self.required_columns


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
    rank_ic_series: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    daily_valid_counts: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))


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
    "market_cap": (
        "market_cap",
        "mkt_cap",
        "total_mv",
        "circ_mv",
        "tot_cap",
        "total_cap",
        "freefloata",
        "总市值",
        "流通市值",
    ),
    "industry": ("industry", "申万行业", "industry_name", "tag"),
    "is_st": ("is_st", "st", "是否ST"),
    "is_suspended": ("is_suspended", "suspend", "ptflag", "PTFlag", "停牌"),
    "list_date": ("list_date", "ipo_date", "上市日期"),
    "limit_up": ("limit_up", "up_limit", "涨停价"),
    "limit_down": ("limit_down", "down_limit", "跌停价"),
    "vwap": ("vwap", "avg_price", "均价"),
    "trade_num": ("trade_num", "num_trades", "trades", "transactions", "成交笔数"),
    "effective_date": ("effective_date", "eff_date", "生效日期"),
    "announcement_date": ("announcement_date", "ann_date", "announce_date", "infopubldate", "公告日"),
    "name": ("name", "stock_name", "sec_name", "证券简称", "股票简称", "名称"),
}


REQUIRED_FIELDS = ("date", "code", "open", "high", "low", "close", "volume", "amount")


OPTIONAL_FIELDS = (
    "pre_close",
    "turnover",
    "adj_factor",
    "market_cap",
    "industry",
    "is_st",
    "is_suspended",
    "list_date",
    "limit_up",
    "limit_down",
    "announcement_date",
    "effective_date",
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
    "announcement_date",
    "name",
)


def _normalise_column_name(name: object) -> str:
    """Normalize column names for alias matching while preserving Chinese text."""

    text = str(name).strip().lower()
    return re.sub(r"[\s_\-./\\()（）\[\]【】]+", "", text)


def _json_dumps(value: Any) -> str:
    """Dump values into UTF-8 JSON that is stable inside CSV cells."""

    return json.dumps(value, ensure_ascii=False, default=str)


def _extract_file_date(path: Path) -> Any:
    """Infer a trading date from a filename such as 2018-01-02.parquet."""

    stem = path.stem
    match = re.search(r"(20\d{2})[-_]?([01]\d)[-_]?([0-3]\d)", stem)
    if not match:
        return pd.NaT
    year, month, day = match.groups()
    return pd.to_datetime(f"{year}-{month}-{day}", errors="coerce")


def _extract_file_date_range(path: Path) -> tuple[Any, Any]:
    """Infer start/end dates from filenames that may contain one or two dates."""

    matches = re.findall(r"(20\d{2})[-_]?([01]\d)[-_]?([0-3]\d)", path.stem)
    if matches:
        dates = [pd.to_datetime(f"{year}-{month}-{day}", errors="coerce") for year, month, day in matches]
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

    candidates = _candidate_by_alias(list(df.columns), standard_field)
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
        announcement_date=mapping.get("announcement_date"),
        effective_date=mapping.get("effective_date"),
        name=mapping.get("name"),
    )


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


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Load a YAML mapping without making PyYAML a mandatory dependency.

    The repository configuration files use JSON-compatible YAML. When PyYAML
    is installed, regular YAML syntax is accepted as well.
    """

    text = path.read_text(encoding="utf-8")
    try:
        yaml = importlib.import_module("yaml")
    except ImportError:
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"无法读取配置文件 {path}。基础环境支持 JSON-compatible YAML；如需常规 YAML 语法，请安装 PyYAML。"
            ) from exc
    else:
        loaded = yaml.safe_load(text)

    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"配置文件顶层必须是 mapping: {path}")
    return loaded


def _nested_config_value(mapping: Mapping[str, Any], dotted_key: str) -> Any:
    """Read a dot-delimited value from a nested configuration mapping."""

    current: Any = mapping
    for part in dotted_key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def _parse_bool(value: Any) -> bool:
    """Convert CLI, environment, or YAML boolean values consistently."""

    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on", "y"}:
        return True
    if normalized in {"0", "false", "no", "off", "n"}:
        return False
    raise ValueError(f"无法解析布尔配置值: {value!r}")


def _parse_tuple(value: Any, cast: Any = float) -> tuple[Any, ...]:
    """Convert comma-separated or YAML sequence values to an immutable tuple."""

    if isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        items = list(value)
    else:
        items = [value]
    return tuple(cast(item) for item in items)


def _parse_string_mapping(value: Any) -> dict[str, str]:
    """Convert YAML/JSON mappings or comma-separated key=value pairs."""

    if isinstance(value, Mapping):
        return {str(key): str(item) for key, item in value.items()}
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError:
            pairs = [part.strip() for part in text.split(",") if part.strip()]
            result: dict[str, str] = {}
            for pair in pairs:
                if "=" not in pair:
                    raise ValueError(f"无法解析字段覆盖配置: {pair!r}")
                key, item = pair.split("=", 1)
                result[key.strip()] = item.strip()
            return result
        if not isinstance(loaded, Mapping):
            raise ValueError("字段覆盖配置必须为 mapping。")
        return {str(key): str(item) for key, item in loaded.items()}
    raise ValueError(f"无法解析字段覆盖配置: {value!r}")


def make_config(args: argparse.Namespace | None = None) -> Config:
    """Build configuration using CLI > environment > YAML > defaults."""

    if args is None:
        return Config()

    defaults = Config()
    cli_config_path = getattr(args, "config", None)
    env_config_path = os.environ.get(f"{ENV_PREFIX}CONFIG")
    config_path = _resolve_project_path(cli_config_path or env_config_path or DEFAULT_CONFIG_FILE)
    if config_path.exists():
        yaml_config = load_yaml_config(config_path)
    elif cli_config_path or env_config_path:
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    else:
        yaml_config = {}

    def setting(
        cli_name: str,
        env_name: str,
        yaml_key: str,
        default: Any,
        converter: Any = None,
    ) -> Any:
        cli_value = getattr(args, cli_name, None)
        if cli_value is not None:
            value = cli_value
        elif env_name in os.environ:
            value = os.environ[env_name]
        else:
            yaml_value = _nested_config_value(yaml_config, yaml_key)
            value = default if yaml_value is None else yaml_value
        return converter(value) if converter is not None else value

    data_dir = setting("data_dir", f"{ENV_PREFIX}DATA_DIR", "paths.data_dir", DATA_DIR)
    output_value = setting("output_dir", f"{ENV_PREFIX}OUTPUT_DIR", "paths.output_dir", OUTPUT_DIR)
    data_root = _resolve_project_path(data_dir)
    output_dir = _resolve_project_path(output_value)

    include_intraday = setting(
        "include_intraday",
        f"{ENV_PREFIX}INCLUDE_INTRADAY",
        "data.include_intraday",
        defaults.include_intraday,
        _parse_bool,
    )
    if bool(getattr(args, "no_include_intraday", False)):
        include_intraday = False

    auto_download_tushare = setting(
        "auto_download_tushare",
        f"{ENV_PREFIX}AUTO_DOWNLOAD_TUSHARE",
        "downloads.auto_download_tushare",
        defaults.auto_download_tushare,
        _parse_bool,
    )
    if bool(getattr(args, "no_auto_download_tushare", False)):
        auto_download_tushare = False

    strict_data_range = setting(
        "strict_data_range",
        f"{ENV_PREFIX}STRICT_DATA_RANGE",
        "data.strict_data_range",
        defaults.strict_data_range,
        _parse_bool,
    )
    if bool(getattr(args, "no_strict_data_range", False)):
        strict_data_range = False

    neutralize = setting(
        "neutralize_industry_market_cap",
        f"{ENV_PREFIX}NEUTRALIZE_INDUSTRY_MARKET_CAP",
        "factor_preprocessing.neutralize_industry_market_cap",
        defaults.neutralize_industry_market_cap,
        _parse_bool,
    )
    if bool(getattr(args, "no_neutralize_industry_market_cap", False)):
        neutralize = False

    nonlinear_max_iter = setting(
        "nonlinear_max_iter",
        f"{ENV_PREFIX}NONLINEAR_MAX_ITER",
        "models.nonlinear.max_iter",
        defaults.nonlinear_param_grid["max_iter"],
        lambda value: _parse_tuple(value, int),
    )
    nonlinear_learning_rate = setting(
        "nonlinear_learning_rate",
        f"{ENV_PREFIX}NONLINEAR_LEARNING_RATE",
        "models.nonlinear.learning_rate",
        defaults.nonlinear_param_grid["learning_rate"],
        lambda value: _parse_tuple(value, float),
    )
    nonlinear_max_leaf_nodes = setting(
        "nonlinear_max_leaf_nodes",
        f"{ENV_PREFIX}NONLINEAR_MAX_LEAF_NODES",
        "models.nonlinear.max_leaf_nodes",
        defaults.nonlinear_param_grid["max_leaf_nodes"],
        lambda value: _parse_tuple(value, int),
    )

    preferred_subdir = setting(
        "preferred_data_subdir",
        f"{ENV_PREFIX}PREFERRED_DATA_SUBDIR",
        "data.preferred_data_subdir",
        defaults.preferred_data_subdir,
    )
    if preferred_subdir == "":
        preferred_subdir = None

    run_example_backtest = setting(
        "run_example_backtest",
        f"{ENV_PREFIX}RUN_EXAMPLE_BACKTEST",
        "diagnostics.run_example_backtest",
        defaults.run_example_backtest,
        _parse_bool,
    )
    if bool(getattr(args, "no_run_example_backtest", False)):
        run_example_backtest = False

    run_id = setting("run_id", f"{ENV_PREFIX}RUN_ID", "runtime.run_id", defaults.run_id)
    if not run_id:
        data_tag = "demo" if data_root.name.lower() == "demo" else "local"
        backtest_tag = str(
            setting("backtest_mode", f"{ENV_PREFIX}BACKTEST_MODE", "backtest.mode", defaults.backtest_mode)
        )
        split_tag = str(
            setting("model_split_mode", f"{ENV_PREFIX}MODEL_SPLIT_MODE", "models.split_mode", defaults.model_split_mode)
        )
        run_id = f"{pd.Timestamp.now():%Y%m%dT%H%M%S}-{data_tag}-{backtest_tag}-{split_tag}"

    return Config(
        project_root=defaults.project_root,
        config_path=config_path if config_path.exists() else None,
        data_root=data_root,
        output_dir=output_dir,
        cache_dir=output_dir / "cache",
        figure_dir=output_dir / "figures",
        tables_dir=output_dir / "tables",
        csv_dir=output_dir / "tables",
        log_dir=output_dir / "logs",
        start_date=str(setting("start_date", f"{ENV_PREFIX}START_DATE", "periods.research.start", defaults.start_date)),
        end_date=str(setting("end_date", f"{ENV_PREFIX}END_DATE", "periods.research.end", defaults.end_date)),
        train_start=str(
            setting("train_start", f"{ENV_PREFIX}TRAIN_START", "periods.train.start", defaults.train_start)
        ),
        train_end=str(setting("train_end", f"{ENV_PREFIX}TRAIN_END", "periods.train.end", defaults.train_end)),
        valid_start=str(
            setting("valid_start", f"{ENV_PREFIX}VALID_START", "periods.valid.start", defaults.valid_start)
        ),
        valid_end=str(setting("valid_end", f"{ENV_PREFIX}VALID_END", "periods.valid.end", defaults.valid_end)),
        test_start=str(setting("test_start", f"{ENV_PREFIX}TEST_START", "periods.test.start", defaults.test_start)),
        test_end=str(setting("test_end", f"{ENV_PREFIX}TEST_END", "periods.test.end", defaults.test_end)),
        input_frequency=setting(
            "input_frequency",
            f"{ENV_PREFIX}INPUT_FREQUENCY",
            "data.input_frequency",
            defaults.input_frequency,
        ),
        include_intraday=include_intraday,
        preferred_data_subdir=preferred_subdir,
        exclude_dir_keywords=tuple(
            setting(
                "exclude_dir_keywords",
                f"{ENV_PREFIX}EXCLUDE_DIR_KEYWORDS",
                "data.exclude_dir_keywords",
                defaults.exclude_dir_keywords,
                lambda value: _parse_tuple(value, str),
            )
        ),
        column_overrides=setting(
            "column_overrides",
            f"{ENV_PREFIX}COLUMN_OVERRIDES",
            "data.column_overrides",
            defaults.column_overrides,
            _parse_string_mapping,
        ),
        n_groups=int(setting("n_groups", f"{ENV_PREFIX}N_GROUPS", "backtest.group_count", defaults.n_groups)),
        factor_lag_days=int(
            setting(
                "factor_lag_days",
                f"{ENV_PREFIX}FACTOR_LAG_DAYS",
                "factor_preprocessing.lag_trading_days",
                defaults.factor_lag_days,
            )
        ),
        label_horizon_days=int(
            setting(
                "label_horizon_days",
                f"{ENV_PREFIX}LABEL_HORIZON_DAYS",
                "label.horizon_trading_days",
                defaults.label_horizon_days,
            )
        ),
        min_listing_days=int(
            setting(
                "min_listing_days",
                f"{ENV_PREFIX}MIN_LISTING_DAYS",
                "data.min_listing_days",
                defaults.min_listing_days,
            )
        ),
        annualization_days=int(
            setting(
                "annualization_days",
                f"{ENV_PREFIX}ANNUALIZATION_DAYS",
                "backtest.annualization_days",
                defaults.annualization_days,
            )
        ),
        winsor_lower=float(
            setting(
                "winsor_lower",
                f"{ENV_PREFIX}WINSOR_LOWER",
                "factor_preprocessing.winsor_lower",
                defaults.winsor_lower,
            )
        ),
        winsor_upper=float(
            setting(
                "winsor_upper",
                f"{ENV_PREFIX}WINSOR_UPPER",
                "factor_preprocessing.winsor_upper",
                defaults.winsor_upper,
            )
        ),
        min_cross_section_count=int(
            setting(
                "min_cross_section_count",
                f"{ENV_PREFIX}MIN_CROSS_SECTION_COUNT",
                "backtest.min_cross_section_count",
                defaults.min_cross_section_count,
            )
        ),
        min_factor_cross_section_count=int(
            setting(
                "min_factor_cross_section_count",
                f"{ENV_PREFIX}MIN_FACTOR_CROSS_SECTION_COUNT",
                "factor_preprocessing.min_cross_section_count",
                defaults.min_factor_cross_section_count,
            )
        ),
        neutralize_industry_market_cap=neutralize,
        factor_enable_lag=setting(
            "factor_enable_lag",
            f"{ENV_PREFIX}FACTOR_ENABLE_LAG",
            "factor_preprocessing.enable_lag",
            defaults.factor_enable_lag,
            _parse_bool,
        ),
        factor_enable_mad=setting(
            "factor_enable_mad",
            f"{ENV_PREFIX}FACTOR_ENABLE_MAD",
            "factor_preprocessing.enable_mad",
            defaults.factor_enable_mad,
            _parse_bool,
        ),
        factor_enable_impute=setting(
            "factor_enable_impute",
            f"{ENV_PREFIX}FACTOR_ENABLE_IMPUTE",
            "factor_preprocessing.enable_impute",
            defaults.factor_enable_impute,
            _parse_bool,
        ),
        factor_enable_zscore=setting(
            "factor_enable_zscore",
            f"{ENV_PREFIX}FACTOR_ENABLE_ZSCORE",
            "factor_preprocessing.enable_zscore",
            defaults.factor_enable_zscore,
            _parse_bool,
        ),
        factor_neutralize_industry=setting(
            "factor_neutralize_industry",
            f"{ENV_PREFIX}FACTOR_NEUTRALIZE_INDUSTRY",
            "factor_preprocessing.neutralize_industry",
            defaults.factor_neutralize_industry,
            _parse_bool,
        ),
        factor_neutralize_market_cap=setting(
            "factor_neutralize_market_cap",
            f"{ENV_PREFIX}FACTOR_NEUTRALIZE_MARKET_CAP",
            "factor_preprocessing.neutralize_market_cap",
            defaults.factor_neutralize_market_cap,
            _parse_bool,
        ),
        factor_enable_extreme_check=setting(
            "factor_enable_extreme_check",
            f"{ENV_PREFIX}FACTOR_ENABLE_EXTREME_CHECK",
            "factor_preprocessing.enable_extreme_check",
            defaults.factor_enable_extreme_check,
            _parse_bool,
        ),
        factor_extreme_abs_threshold=float(
            setting(
                "factor_extreme_abs_threshold",
                f"{ENV_PREFIX}FACTOR_EXTREME_ABS_THRESHOLD",
                "factor_preprocessing.extreme_abs_threshold",
                defaults.factor_extreme_abs_threshold,
            )
        ),
        random_state=int(
            setting("random_state", f"{ENV_PREFIX}RANDOM_STATE", "runtime.random_state", defaults.random_state)
        ),
        n_jobs=int(setting("n_jobs", f"{ENV_PREFIX}N_JOBS", "runtime.n_jobs", defaults.n_jobs)),
        model_target_mode=setting(
            "model_target_mode",
            f"{ENV_PREFIX}MODEL_TARGET_MODE",
            "label.type",
            defaults.model_target_mode,
        ),
        min_model_feature_non_null_ratio=float(
            setting(
                "min_model_feature_non_null_ratio",
                f"{ENV_PREFIX}MIN_MODEL_FEATURE_NON_NULL_RATIO",
                "models.min_feature_non_null_ratio",
                defaults.min_model_feature_non_null_ratio,
            )
        ),
        model_split_mode=setting(
            "model_split_mode",
            f"{ENV_PREFIX}MODEL_SPLIT_MODE",
            "models.split_mode",
            defaults.model_split_mode,
        ),
        walk_forward_train_years=int(
            setting(
                "walk_forward_train_years",
                f"{ENV_PREFIX}WALK_FORWARD_TRAIN_YEARS",
                "models.walk_forward.train_years",
                defaults.walk_forward_train_years,
            )
        ),
        walk_forward_valid_years=int(
            setting(
                "walk_forward_valid_years",
                f"{ENV_PREFIX}WALK_FORWARD_VALID_YEARS",
                "models.walk_forward.valid_years",
                defaults.walk_forward_valid_years,
            )
        ),
        walk_forward_test_years=int(
            setting(
                "walk_forward_test_years",
                f"{ENV_PREFIX}WALK_FORWARD_TEST_YEARS",
                "models.walk_forward.test_years",
                defaults.walk_forward_test_years,
            )
        ),
        walk_forward_step_years=int(
            setting(
                "walk_forward_step_years",
                f"{ENV_PREFIX}WALK_FORWARD_STEP_YEARS",
                "models.walk_forward.step_years",
                defaults.walk_forward_step_years,
            )
        ),
        ridge_alpha_grid=setting(
            "ridge_alpha_grid",
            f"{ENV_PREFIX}RIDGE_ALPHA_GRID",
            "models.ridge.alpha_grid",
            defaults.ridge_alpha_grid,
            lambda value: _parse_tuple(value, float),
        ),
        nonlinear_param_grid={
            "max_iter": nonlinear_max_iter,
            "learning_rate": nonlinear_learning_rate,
            "max_leaf_nodes": nonlinear_max_leaf_nodes,
        },
        transaction_cost_bps=setting(
            "transaction_cost_bps",
            f"{ENV_PREFIX}TRANSACTION_COST_BPS",
            "backtest.transaction_cost_bps",
            defaults.transaction_cost_bps,
            lambda value: _parse_tuple(value, float),
        ),
        market_cap_filter_quantile=float(
            setting(
                "market_cap_filter_quantile",
                f"{ENV_PREFIX}MARKET_CAP_FILTER_QUANTILE",
                "backtest.market_cap_filter_quantile",
                defaults.market_cap_filter_quantile,
            )
        ),
        backtest_mode=setting("backtest_mode", f"{ENV_PREFIX}BACKTEST_MODE", "backtest.mode", defaults.backtest_mode),
        commission_bps=float(
            setting("commission_bps", f"{ENV_PREFIX}COMMISSION_BPS", "backtest.commission_bps", defaults.commission_bps)
        ),
        slippage_bps=float(
            setting("slippage_bps", f"{ENV_PREFIX}SLIPPAGE_BPS", "backtest.slippage_bps", defaults.slippage_bps)
        ),
        stamp_duty_bps=float(
            setting("stamp_duty_bps", f"{ENV_PREFIX}STAMP_DUTY_BPS", "backtest.stamp_duty_bps", defaults.stamp_duty_bps)
        ),
        rebalance_frequency=str(
            setting(
                "rebalance_frequency",
                f"{ENV_PREFIX}REBALANCE_FREQUENCY",
                "backtest.rebalance_frequency",
                defaults.rebalance_frequency,
            )
        ),
        max_position_weight=float(
            setting(
                "max_position_weight",
                f"{ENV_PREFIX}MAX_POSITION_WEIGHT",
                "backtest.max_position_weight",
                defaults.max_position_weight,
            )
        ),
        min_trade_amount=float(
            setting(
                "min_trade_amount",
                f"{ENV_PREFIX}MIN_TRADE_AMOUNT",
                "backtest.min_trade_amount",
                defaults.min_trade_amount,
            )
        ),
        portfolio_notional=float(
            setting(
                "portfolio_notional",
                f"{ENV_PREFIX}PORTFOLIO_NOTIONAL",
                "backtest.portfolio_notional",
                defaults.portfolio_notional,
            )
        ),
        limit_move_policy=str(
            setting(
                "limit_move_policy",
                f"{ENV_PREFIX}LIMIT_MOVE_POLICY",
                "backtest.limit_move_policy",
                defaults.limit_move_policy,
            )
        ),
        suspended_policy=str(
            setting(
                "suspended_policy",
                f"{ENV_PREFIX}SUSPENDED_POLICY",
                "backtest.suspended_policy",
                defaults.suspended_policy,
            )
        ),
        auto_download_tushare=auto_download_tushare,
        strict_data_range=strict_data_range,
        tushare_token=(
            getattr(args, "tushare_token", None)
            or os.environ.get("TUSHARE_TOKEN")
            or os.environ.get("TUSHARE_PRO_TOKEN")
        ),
        tushare_sleep_seconds=float(
            setting(
                "tushare_sleep_seconds",
                f"{ENV_PREFIX}TUSHARE_SLEEP_SECONDS",
                "downloads.sleep_seconds",
                defaults.tushare_sleep_seconds,
            )
        ),
        tushare_retry_count=int(
            setting(
                "tushare_retry_count",
                f"{ENV_PREFIX}TUSHARE_RETRY_COUNT",
                "downloads.retry_count",
                defaults.tushare_retry_count,
            )
        ),
        run_example_backtest=run_example_backtest,
        run_id=str(run_id),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line options.

    Inputs:
        None; reads from sys.argv.

    Outputs:
        Namespace containing optional data/output/date overrides.
    """

    parser = argparse.ArgumentParser(description="Inspect local A-share market data schema.")
    parser.add_argument("--config", default=None, help="YAML 配置文件；默认 configs/default.yaml")
    parser.add_argument("--data-dir", default=None, help="本地数据目录，例如 ./data/raw")
    parser.add_argument("--output-dir", default=None, help="输出目录，默认 ./output")
    parser.add_argument("--run-id", default=None, help="artifacts 运行标识；默认使用当前时间。")
    parser.add_argument("--start-date", default=None, help="研究起始日期")
    parser.add_argument("--end-date", default=None, help="研究结束日期")
    parser.add_argument("--train-start", default=None, help="训练集起始日期")
    parser.add_argument("--train-end", default=None, help="训练集结束日期")
    parser.add_argument("--valid-start", default=None, help="验证集起始日期")
    parser.add_argument("--valid-end", default=None, help="验证集结束日期")
    parser.add_argument("--test-start", default=None, help="测试集起始日期")
    parser.add_argument("--test-end", default=None, help="测试集结束日期")
    parser.add_argument("--input-frequency", choices=("auto", "daily", "intraday"), default=None)
    parser.add_argument(
        "--include-intraday",
        action="store_true",
        default=None,
        help="允许扫描分钟级或 intraday 目录；默认排除 bar1m/1m/minute/分钟 等路径。",
    )
    parser.add_argument("--no-include-intraday", action="store_true", help="覆盖配置并排除分钟数据。")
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
        help=("main 中最多读取多少个文件；0 表示只生成数据字典/报告素材，-1 表示读取全部。调试时可设为较小数值。"),
    )
    parser.add_argument(
        "--tushare-token",
        default=None,
        help="Tushare Pro token；也可通过环境变量 TUSHARE_TOKEN 或 TUSHARE_PRO_TOKEN 提供。",
    )
    parser.add_argument(
        "--auto-download-tushare",
        action="store_true",
        default=None,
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
        default=None,
        help="如果最终数据文件日期不能覆盖 start-date 到 end-date，则直接报错。",
    )
    parser.add_argument("--no-strict-data-range", action="store_true", help="覆盖配置并关闭严格日期检查。")
    parser.add_argument(
        "--tushare-sleep-seconds",
        type=float,
        default=None,
        help="Tushare 请求之间的等待秒数，用于降低限频风险。",
    )
    parser.add_argument(
        "--run-example-backtest",
        action="store_true",
        default=None,
        help="显式运行验证集诊断用 example_factor 回测；默认不运行，且该结果不用于训练、筛选或测试比较。",
    )
    parser.add_argument("--no-run-example-backtest", action="store_true", help="覆盖配置并关闭诊断回测。")
    parser.add_argument("--n-groups", type=int, default=None, help="截面分组数量，默认 20。")
    parser.add_argument("--factor-lag-days", type=int, default=None, help="raw factor 按股票滞后交易日数。")
    parser.add_argument("--label-horizon-days", type=int, default=None, help="未来收益标签期限。")
    parser.add_argument("--min-listing-days", type=int, default=None)
    parser.add_argument("--annualization-days", type=int, default=None)
    parser.add_argument("--winsor-lower", type=float, default=None)
    parser.add_argument("--winsor-upper", type=float, default=None)
    parser.add_argument("--min-cross-section-count", type=int, default=None)
    parser.add_argument("--min-factor-cross-section-count", type=int, default=None)
    parser.add_argument("--neutralize-industry-market-cap", action="store_true", default=None)
    parser.add_argument("--no-neutralize-industry-market-cap", action="store_true")
    parser.add_argument(
        "--model-target-mode",
        choices=("excess_return", "cross_section_zscore"),
        default=None,
    )
    parser.add_argument("--min-model-feature-non-null-ratio", type=float, default=None)
    parser.add_argument("--model-split-mode", choices=("fixed", "walk_forward"), default=None)
    parser.add_argument("--walk-forward-train-years", type=int, default=None)
    parser.add_argument("--walk-forward-valid-years", type=int, default=None)
    parser.add_argument("--walk-forward-test-years", type=int, default=None)
    parser.add_argument("--walk-forward-step-years", type=int, default=None)
    parser.add_argument("--ridge-alpha-grid", default=None, help="逗号分隔的 Ridge alpha。")
    parser.add_argument("--nonlinear-max-iter", default=None, help="逗号分隔的迭代轮数。")
    parser.add_argument("--nonlinear-learning-rate", default=None, help="逗号分隔的学习率。")
    parser.add_argument("--nonlinear-max-leaf-nodes", default=None, help="逗号分隔的叶节点数。")
    parser.add_argument("--random-state", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--transaction-cost-bps", default=None, help="逗号分隔的交易成本 bps。")
    parser.add_argument("--market-cap-filter-quantile", type=float, default=None)
    parser.add_argument("--backtest-mode", choices=("legacy", "realistic"), default=None)
    parser.add_argument("--commission-bps", type=float, default=None)
    parser.add_argument("--slippage-bps", type=float, default=None)
    parser.add_argument("--stamp-duty-bps", type=float, default=None)
    parser.add_argument("--rebalance-frequency", choices=("daily", "weekly", "monthly"), default=None)
    parser.add_argument("--max-position-weight", type=float, default=None)
    parser.add_argument("--min-trade-amount", type=float, default=None)
    parser.add_argument("--portfolio-notional", type=float, default=None)
    parser.add_argument("--limit-move-policy", choices=("carry", "ignore"), default=None)
    parser.add_argument("--suspended-policy", choices=("carry", "ignore"), default=None)
    return parser.parse_args(argv)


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
