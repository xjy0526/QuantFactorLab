"""Local market-data discovery, schema inference, and supplemental-data loading."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping as MappingABC
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from quantfactorlab.config import (
    Config,
    FieldMap,
    FileRole,
    REQUIRED_FIELDS,
    STANDARD_RENAME_FIELDS,
    SUPPORTED_FILE_SUFFIXES,
    _extract_file_date,
    _extract_file_date_range,
    _field_map_from_mapping,
    _is_relative_to,
    _json_dumps,
    _looks_like_date_series,
    _parse_date_series_for_coverage,
    ensure_output_dirs,
    find_candidate_columns,
)
from quantfactorlab.exceptions import DataQualityError, DataReadError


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
        raise FileNotFoundError(f"DATA_DIR 不存在: {config.data_root}. 请在配置区修改 DATA_DIR 或使用 --data-dir。")

    scan_root = config.data_root
    if config.preferred_data_subdir:
        preferred = Path(config.preferred_data_subdir).expanduser()
        scan_root = preferred if preferred.is_absolute() else (config.data_root / preferred)
        scan_root = scan_root.resolve()
        if not scan_root.exists():
            raise FileNotFoundError(
                f"preferred_data_subdir 不存在: {scan_root}. 请检查 --preferred-data-subdir 或 --data-dir。"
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
        relative_for_filter = str(
            path.relative_to(config.data_root) if _is_relative_to(path, config.data_root) else path
        ).lower()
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
                "relative_path": str(
                    path.relative_to(config.data_root) if _is_relative_to(path, config.data_root) else path
                ),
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

    files = files.sort_values(["file_start_date", "file_date", "relative_path"], na_position="last").reset_index(
        drop=True
    )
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
    starts = (
        pd.to_datetime(start_source, errors="coerce") if start_source is not None else pd.Series(dtype="datetime64[ns]")
    )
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
        logger.info(
            "Unable to infer local data coverage from filenames; will rely on actual date values when available."
        )

    if pd.notna(actual_start) and pd.notna(actual_end):
        logger.info(
            "Content-based actual data coverage: actual_min_date=%s, actual_max_date=%s.",
            actual_start.date(),
            actual_end.date(),
        )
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


def validate_loaded_market_coverage(
    market_df: pd.DataFrame, config: Config, source: str = "loaded_market"
) -> tuple[pd.Timestamp | pd.NaT, pd.Timestamp | pd.NaT]:
    """Validate actual date coverage from the loaded market table."""

    logger = logging.getLogger("alpha_coursework")
    if "date" not in market_df.columns:
        raise DataQualityError("主行情表缺少 date 列，请检查字段映射后再执行日期覆盖检查。")

    dates = _parse_date_series_for_coverage(market_df["date"])
    actual_min = dates.min() if dates.notna().any() else pd.NaT
    actual_max = dates.max() if dates.notna().any() else pd.NaT
    required_start, required_end, required_source = get_required_coverage_bounds(config)
    passed = (
        pd.notna(actual_min) and pd.notna(actual_max) and actual_min <= required_start and actual_max >= required_end
    )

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
        raise DataQualityError(
            f"主行情表真实日期范围 {actual_min} 至 {actual_max} 未覆盖研究区间 "
            f"内目标交易日期 {required_start.date()} 至 {required_end.date()}。"
            "请补充本地数据或关闭 strict_data_range 仅做诊断运行。"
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
        raise DataQualityError("主行情表缺少 date 列，请检查字段映射后再执行日期区间检查。")

    dates = _parse_date_series_for_coverage(df["date"])
    actual_min = dates.min() if dates.notna().any() else pd.NaT
    actual_max = dates.max() if dates.notna().any() else pd.NaT
    required_start, required_end, required_source = get_required_coverage_bounds(config)
    passed = (
        pd.notna(actual_min) and pd.notna(actual_max) and actual_min <= required_start and actual_max >= required_end
    )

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
        raise DataQualityError(
            f"主行情表真实日期范围 {actual_min} 至 {actual_max} 未覆盖研究区间内目标交易日期 "
            f"{required_start.date()} 至 {required_end.date()}。"
            "请补充本地数据或关闭 strict_data_range 仅做诊断运行。"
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
    basic["is_st"] = (
        basic.get("name", pd.Series("", index=basic.index)).astype(str).str.upper().str.contains("ST", na=False)
    )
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

    try:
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
            raise TypeError("pkl 内容不是 DataFrame 或 DataFrame 字典")
        if suffix == ".feather":
            return pd.read_feather(path)
        raise ValueError(f"不支持的文件类型: {path.suffix}")
    except DataReadError:
        raise
    except Exception as exc:
        raise DataReadError(path, "<file>", exc) from exc


def read_market_file_sample(path: Path, nrows: int = 5_000) -> tuple[pd.DataFrame, int | float]:
    """Read a bounded sample for schema inspection without loading huge files."""

    logger = logging.getLogger("alpha_coursework")
    path = Path(path)
    suffix = path.suffix.lower()

    try:
        return _read_market_file_sample_impl(path, suffix, nrows, logger)
    except DataReadError:
        raise
    except Exception as exc:
        raise DataReadError(path, "<file>", exc) from exc


def _read_market_file_sample_impl(
    path: Path,
    suffix: str,
    nrows: int,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, int | float]:
    """Implement bounded reads while the public wrapper adds file context."""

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
        except Exception as exc:
            logging.getLogger("alpha_coursework").warning(
                "pyarrow feather 样本读取失败，降级为 pandas.read_feather: %s | %s",
                path,
                exc,
            )
            df = pd.read_feather(path)
            return df.head(nrows), len(df)

    raise ValueError(f"不支持的文件类型: {path.suffix}")


def _standardize_code_values(series: pd.Series) -> pd.Series:
    """Normalize A-share code-like values without assuming one exchange format."""

    code = series.astype("string").str.strip().str.upper().str.replace(r"\.0$", "", regex=True)
    numeric_code = code.str.fullmatch(r"\d{1,6}", na=False)
    code.loc[numeric_code] = code.loc[numeric_code].str.zfill(6)
    return code.astype(str)


def _has_mapped_field(
    df: pd.DataFrame, mapping: Mapping[str, str], field: str, has_filename_date: bool = False
) -> bool:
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
        has_filename_date = pd.notna(file_row.get("file_date", pd.NaT)) or pd.notna(
            file_row.get("file_start_date", pd.NaT)
        )

    def has(field: str) -> bool:
        return _has_mapped_field(df, mapping, field, has_filename_date)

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
        if has("effective_date") or has("announcement_date") or has("date"):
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

    role_columns = [
        column
        for column in ("path", "relative_path", "file_role", "file_role_reason")
        if column in data_dictionary.columns
    ]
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


def _applicable_column_overrides(df: pd.DataFrame, config: Config) -> dict[str, str]:
    """Apply only explicit overrides whose source column exists in this file."""

    columns = {str(column).strip() for column in df.columns}
    return {
        str(standard_field): str(source_column)
        for standard_field, source_column in config.column_overrides.items()
        if str(source_column) in columns
    }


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
            mapping = infer_column_mapping(sample, overrides=_applicable_column_overrides(sample, config))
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
            inferred_mapping = infer_column_mapping(df, overrides=_applicable_column_overrides(df, config))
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
            if mapped_date_column is not None and mapped_date_column in df.columns:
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

    from quantfactorlab.data.preprocess import aggregate_intraday_to_daily, infer_input_frequency

    logger = logging.getLogger("alpha_coursework")
    if files.empty:
        raise FileNotFoundError(f"没有可读取的数据文件: {config.data_root}")

    files_to_load = _ensure_file_roles(files, config)
    allowed_roles = {"market_daily"}
    if config.include_intraday:
        allowed_roles.add("market_intraday")
    skipped_by_role = files_to_load.loc[~files_to_load["file_role"].isin(allowed_roles), "file_role"].value_counts(
        dropna=False
    )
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

        mapping = infer_column_mapping(df, overrides=_applicable_column_overrides(df, config))
        file_date = file_row.get("file_date", pd.NaT)
        if "date" not in mapping and pd.notna(file_date):
            df.insert(0, "date", pd.Timestamp(file_date).normalize())
            mapping = infer_column_mapping(df, overrides=_applicable_column_overrides(df, config))

        if not set(REQUIRED_FIELDS).issubset(mapping.keys()):
            raise ValueError(
                f"文件 {path} 缺少必要字段映射，无法读取主行情数据: required={REQUIRED_FIELDS}, mapping={mapping}"
            )

        canonical = normalize_raw_columns(df, _field_map_from_mapping(mapping))
        canonical["_source_file"] = file_row["relative_path"]
        try:
            frequency = (
                "intraday"
                if file_row.get("file_role") == "market_intraday"
                else infer_input_frequency(canonical, config)
            )
            if frequency == "intraday":
                canonical = aggregate_intraday_to_daily(canonical, config)
                canonical["_source_file"] = file_row["relative_path"]
        except Exception as exc:
            logger.warning("逐文件日频聚合失败，将保留标准化原始数据: %s | %s", path, exc)
        frames.append(canonical)

    if not frames:
        raise ValueError(f"研究区间 {config.start_date} 至 {config.end_date} 内没有可加载的数据文件。")
    loaded = pd.concat(frames, ignore_index=True, sort=False)
    logger.info("Loaded canonical market panel with streaming aggregation: shape=%s", loaded.shape)
    return loaded


def _standardize_supplemental_frame(
    raw: pd.DataFrame,
    role: str,
    file_row: Mapping[str, Any],
    config: Config,
) -> pd.DataFrame:
    """Standardize one supplemental table to canonical helper columns."""

    from quantfactorlab.data.preprocess import _coerce_bool_flag

    df = raw.copy()
    df.columns = [str(column).strip() for column in df.columns]
    mapping = infer_column_mapping(df, overrides=_applicable_column_overrides(df, config))

    file_date = file_row.get("file_date", pd.NaT)
    if "date" not in mapping and pd.notna(file_date) and role in {"market_cap", "industry"}:
        df.insert(0, "date", pd.Timestamp(file_date).normalize())
        mapping = infer_column_mapping(df, overrides=_applicable_column_overrides(df, config))

    wanted = {
        "market_cap": ("date", "code", "market_cap"),
        "industry": ("date", "code", "industry", "effective_date", "announcement_date"),
        "stock_info": ("code", "list_date", "is_st", "name"),
    }.get(role, ())

    rename_map: dict[str, str] = {}
    for standard_field in wanted:
        real_field = mapping.get(standard_field)
        if real_field is not None and real_field in df.columns and real_field not in rename_map:
            rename_map[real_field] = standard_field
    df = df.rename(columns=rename_map)

    if "code" in df.columns:
        df["code"] = _standardize_code_values(df["code"])

    for column in ("date", "effective_date", "announcement_date", "list_date"):
        if column in df.columns:
            df[column] = _parse_date_series_for_coverage(df[column]).dt.normalize()

    if role == "industry":
        available_candidates = [column for column in ("effective_date", "announcement_date") if column in df.columns]
        if available_candidates:
            df["available_date"] = df[available_candidates].max(axis=1)
        elif "date" in df.columns:
            df["available_date"] = df["date"]
        if "industry" in df.columns:
            df["industry"] = df["industry"].astype("string").str.strip()
        keep = [
            column
            for column in ("code", "industry", "available_date", "effective_date", "announcement_date", "date")
            if column in df.columns
        ]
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
        if "available_date" in out.columns and out["available_date"].notna().any():
            out = out.sort_values(["code", "available_date"])
            return out.drop_duplicates(["code", "available_date"], keep="last").reset_index(drop=True)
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
            mapping = infer_column_mapping(raw, overrides=_applicable_column_overrides(raw, config))
            candidate_roles = [role]
            if role in {"industry", "stock_info"}:
                if "industry" in mapping and "industry" not in candidate_roles:
                    candidate_roles.append("industry")
                if (
                    any(field in mapping for field in ("list_date", "is_st", "name"))
                    and "stock_info" not in candidate_roles
                ):
                    candidate_roles.append("stock_info")

            for candidate_role in candidate_roles:
                standardized = _standardize_supplemental_frame(raw, candidate_role, file_row, config)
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
    left["date"] = pd.to_datetime(left["date"], errors="coerce").astype("datetime64[ns]")
    left["__row_id"] = np.arange(len(left))
    right = (
        industry[["code", "industry", "available_date"]].dropna(subset=["code", "industry", "available_date"]).copy()
    )
    right["available_date"] = pd.to_datetime(right["available_date"], errors="coerce").astype("datetime64[ns]")
    if right.empty:
        return pd.Series(pd.NA, index=market.index, dtype="object")

    merged_parts: list[pd.DataFrame] = []
    right_groups = {code: part.sort_values("available_date") for code, part in right.groupby("code", sort=False)}
    for code, left_part in left.groupby("code", sort=False):
        right_part = right_groups.get(code)
        if right_part is None or right_part.empty:
            temp = left_part[["__row_id"]].copy()
            temp["industry__supp"] = pd.NA
            merged_parts.append(temp)
            continue
        merged = pd.merge_asof(
            left_part.sort_values("date"),
            right_part[["available_date", "industry"]].sort_values("available_date"),
            left_on="date",
            right_on="available_date",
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


def _merge_market_cap_asof(market: pd.DataFrame, market_cap: pd.DataFrame) -> pd.Series:
    """Use only the latest market capitalization strictly before each trading date."""

    left = market[["date", "code"]].copy()
    left["date"] = pd.to_datetime(left["date"], errors="coerce").astype("datetime64[ns]")
    left["__row_id"] = np.arange(len(left))
    right = market_cap[["date", "code", "market_cap"]].dropna(subset=["date", "code", "market_cap"]).copy()
    right["date"] = pd.to_datetime(right["date"], errors="coerce").astype("datetime64[ns]")
    merged_parts: list[pd.DataFrame] = []
    right_groups = {code: part.sort_values("date") for code, part in right.groupby("code", sort=False)}
    for code, left_part in left.groupby("code", sort=False):
        right_part = right_groups.get(code)
        if right_part is None or right_part.empty:
            temp = left_part[["__row_id"]].copy()
            temp["market_cap__supp"] = np.nan
            merged_parts.append(temp)
            continue
        merged = pd.merge_asof(
            left_part.sort_values("date"),
            right_part[["date", "market_cap"]].sort_values("date"),
            on="date",
            direction="backward",
            allow_exact_matches=False,
        ).rename(columns={"market_cap": "market_cap__supp"})
        merged_parts.append(merged[["__row_id", "market_cap__supp"]])
    if not merged_parts:
        return pd.Series(np.nan, index=market.index, dtype=float)
    merged_all = pd.concat(merged_parts, ignore_index=True)
    result = pd.Series(np.nan, index=np.arange(len(market)), dtype=float)
    result.iloc[merged_all["__row_id"].to_numpy(dtype=int)] = merged_all["market_cap__supp"].to_numpy()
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
        market["market_cap"] = _merge_market_cap_asof(market, cap)
        audit_rows.append(
            {
                "data_type": "market_cap",
                "found": True,
                "files_found": int(cap["_source_file"].nunique()) if "_source_file" in cap.columns else np.nan,
                "rows_loaded": int(len(cap)),
                "matched_rows": int(market["market_cap"].notna().sum()) if "market_cap" in market.columns else 0,
                "coverage": _coverage_ratio(market, ["market_cap"]),
                "point_in_time_aligned": True,
                "merge_method": "merge_asof by code/date, backward, exact match disabled",
                "notes": f"市值表按 code/date 严格 backward asof；T 日仅使用 T 日之前最近市值，合并前主行情行数 {before_rows}。",
            }
        )
    else:
        if "market_cap" in market.columns:
            market["market_cap"] = market.groupby("code", sort=False)["market_cap"].shift(1)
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
                "notes": "未发现独立市值辅助表；主行情自身 market_cap 已按 code 滞后一日后使用。",
            }
        )

    industry = supplemental.get("industry", pd.DataFrame())
    if industry is not None and not industry.empty:
        ind = industry.copy()
        if "available_date" not in ind.columns:
            available_candidates = [
                column for column in ("effective_date", "announcement_date") if column in ind.columns
            ]
            if available_candidates:
                ind["available_date"] = ind[available_candidates].max(axis=1)
        has_time_field = "available_date" in ind.columns and ind["available_date"].notna().any()
        if has_time_field:
            market["industry__supp"] = _merge_industry_asof(market, ind)
            market = _combine_supplemental_column(market, "industry")
            merge_method = "merge_asof by code/date, backward"
            notes = "行业表按 code 分组，以公告日与生效日较晚者作为 available_date，并对 date 做 backward asof。"
        else:
            ind = ind.dropna(subset=["code", "industry"]).drop_duplicates("code", keep="last")
            market = market.merge(ind[["code", "industry"]], on="code", how="left", suffixes=("", "__supp"))
            market = _combine_supplemental_column(market, "industry")
            merge_method = "left join on code"
            notes = "行业表缺少 effective_date/announcement_date/date，无法做时点对齐；仅按 code 合并，这是数据限制。"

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
        info_columns = [column for column in ("code", "list_date", "name") if column in stock_info.columns]
        info = stock_info.loc[:, info_columns].drop_duplicates("code", keep="last")
        market = market.merge(info, on="code", how="left", suffixes=("", "__supp"))
        for column in ("list_date", "name"):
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
                "notes": "股票基本信息按 code 合并 list_date/name；静态 is_st 不回填历史日期，避免使用未来状态。",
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


def infer_field_map(data_dictionary: pd.DataFrame) -> FieldMap:
    """Infer canonical field names from inspected raw columns.

    Inputs:
        data_dictionary: Output of `inspect_data_dictionary`.

    Outputs:
        FieldMap with canonical names mapped to actual local columns.
    """

    from quantfactorlab.data.mapping import infer_field_map as _strict_infer_field_map

    return _strict_infer_field_map(data_dictionary)


def infer_column_mapping(
    df: pd.DataFrame,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Infer standard field names from one DataFrame's real columns.

    Inputs:
        df: Raw DataFrame read from a local csv/xlsx/xls/parquet/pkl/feather file.

    Outputs:
        Dictionary mapping standard names such as date, code, close, volume to
        the actual column names in `df`.
    """

    from quantfactorlab.data.mapping import infer_column_mapping as _strict_infer_column_mapping

    return _strict_infer_column_mapping(df, overrides=overrides)


def validate_field_map(field_map: FieldMap, require_daily_ohlcv: bool = True) -> None:
    """Validate required fields before downstream processing.

    Inputs:
        field_map: Inferred field mapping.
        require_daily_ohlcv: Whether to require symbol/open/high/low/close/volume/amount.

    Outputs:
        None. Raises a clear ValueError if a required field is missing.
    """

    from quantfactorlab.data.mapping import validate_field_map as _strict_validate_field_map

    _strict_validate_field_map(field_map, require_daily_ohlcv=require_daily_ohlcv)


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
            f"标准化后仍缺少必要字段: {missing_required}. 当前列: {list(df.columns)}. 字段映射: {rename_map}"
        )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().all():
        raise ValueError("date 字段无法转换为 datetime，请检查日期列格式。")

    code = df["code"].astype("string").str.strip().str.upper().str.replace(r"\.0$", "", regex=True)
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

    for column in ("list_date", "announcement_date", "effective_date"):
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")

    sort_columns = ["code", "date"]
    if "time" in df.columns:
        sort_columns.append("time")
    df = df.sort_values(sort_columns).reset_index(drop=True)
    return df
