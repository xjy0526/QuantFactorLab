"""Strict field inference and canonical column-mapping entry points."""

from __future__ import annotations

import json
import logging
import re
import warnings
from dataclasses import asdict
from typing import Mapping

import pandas as pd

from quantfactorlab.config import (
    FIELD_CANDIDATES,
    OPTIONAL_FIELDS,
    REQUIRED_FIELDS,
    FieldMap,
    _field_map_from_mapping,
    find_candidate_columns,
)
from quantfactorlab.exceptions import AmbiguousFieldError, DataSchemaError


def _normalize_column_name(name: object) -> str:
    """Normalize aliases while retaining Chinese characters."""

    return re.sub(r"[\s_\-./\\()（）\[\]【】]+", "", str(name).strip().lower())


def infer_column_mapping(
    df: pd.DataFrame,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Infer a unique canonical-to-source mapping and reject ambiguity."""

    columns = [str(column).strip() for column in df.columns]
    overrides = dict(overrides or {})
    mapping: dict[str, str] = {}
    used_columns: set[str] = set()
    for standard_field, aliases in FIELD_CANDIDATES.items():
        if standard_field in overrides:
            selected = overrides[standard_field]
            if selected not in columns:
                raise DataSchemaError(
                    f"字段覆盖无效: standard_field={standard_field}, source_column={selected}, available={columns}"
                )
            if selected in used_columns:
                raise AmbiguousFieldError(f"源字段 {selected} 被多个标准字段重复指定。")
            mapping[standard_field] = selected
            used_columns.add(selected)
            continue

        exact_aliases = {str(alias).strip().lower() for alias in aliases}
        normalized_aliases = {_normalize_column_name(alias) for alias in aliases}
        candidates = [
            column
            for column in columns
            if column.lower() in exact_aliases or _normalize_column_name(column) in normalized_aliases
        ]
        candidates = list(dict.fromkeys(candidates))
        if len(candidates) > 1:
            raise AmbiguousFieldError(
                "字段无法唯一识别: "
                f"standard_field={standard_field}, candidates={candidates}. "
                "请删除重复列，或通过 infer_column_mapping(..., overrides={...}) 明确指定。"
            )
        if candidates and candidates[0] not in used_columns:
            mapping[standard_field] = candidates[0]
            used_columns.add(candidates[0])
    return mapping


def infer_field_map(
    data_dictionary: pd.DataFrame,
    overrides: Mapping[str, str] | None = None,
) -> FieldMap:
    """Build a typed field map from market-file columns in the data dictionary."""

    source = data_dictionary.copy()
    if "file_role" in source.columns:
        market_source = source.loc[source["file_role"].isin(["market_daily", "market_intraday"])]
        if not market_source.empty:
            source = market_source

    columns: list[str] = []
    has_filename_date = False
    for _, row in source.iterrows():
        try:
            columns.extend(json.loads(row.get("columns", "[]")))
        except (TypeError, json.JSONDecodeError) as exc:
            logging.getLogger("alpha_coursework").warning(
                "Skipping malformed data-dictionary columns: file=%s, reason=%s",
                row.get("file_name", "<unknown>"),
                exc,
            )
            continue
        try:
            has_filename_date = has_filename_date or "<from_filename>" in json.loads(
                row.get("date_column_candidates", "[]")
            )
        except (TypeError, json.JSONDecodeError) as exc:
            logging.getLogger("alpha_coursework").warning(
                "Ignoring malformed date candidates: file=%s, reason=%s",
                row.get("file_name", "<unknown>"),
                exc,
            )
    columns = list(dict.fromkeys(str(column).strip() for column in columns if str(column).strip()))
    date_aliases = {_normalize_column_name(alias) for alias in FIELD_CANDIDATES["date"]}
    if has_filename_date and not any(_normalize_column_name(column) in date_aliases for column in columns):
        columns.append("date")
    return _field_map_from_mapping(infer_column_mapping(pd.DataFrame(columns=columns), overrides=overrides))


def validate_field_map(field_map: FieldMap, require_daily_ohlcv: bool = True) -> None:
    """Validate mandatory fields and warn about documented optional fallbacks."""

    mapping = asdict(field_map)
    required = REQUIRED_FIELDS if require_daily_ohlcv else ("date", "code")
    missing = [field for field in required if not mapping.get(field)]
    if missing:
        available = {field: value for field, value in mapping.items() if value}
        raise DataSchemaError(f"缺少数据契约必需字段: {missing}. 已识别字段映射: {available}.")
    missing_optional = [field for field in OPTIONAL_FIELDS if not mapping.get(field)]
    if missing_optional:
        message = "缺少可降级字段，不中断程序: " + ", ".join(missing_optional)
        logging.getLogger("alpha_coursework").warning(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)


def normalize_raw_columns(raw: pd.DataFrame, field_map: FieldMap) -> pd.DataFrame:
    """Rename source columns using the legacy-equivalent normalization routine."""

    from quantfactorlab.data.loader import normalize_raw_columns as _normalize_raw_columns

    return _normalize_raw_columns(raw, field_map)


__all__ = [
    "find_candidate_columns",
    "infer_column_mapping",
    "infer_field_map",
    "normalize_raw_columns",
    "validate_field_map",
]
