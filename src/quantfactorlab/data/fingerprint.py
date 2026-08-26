"""Privacy-safe fingerprints for the exact files used by one research run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


USED_FILE_ROLES = {"market_daily", "market_cap", "industry", "stock_info"}


def _sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Hash one local input file without loading it into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_used_input_files(files: pd.DataFrame, include_intraday: bool = False) -> pd.DataFrame:
    """Return files consumed by the market and supplemental loaders."""

    roles = set(USED_FILE_ROLES)
    if include_intraday:
        roles.add("market_intraday")
    if files.empty or "path" not in files.columns:
        return pd.DataFrame(columns=files.columns)
    role = files.get("file_role", pd.Series("unknown", index=files.index)).fillna("unknown")
    excluded = files.get("excluded_reason", pd.Series("", index=files.index)).fillna("").astype(str)
    return files.loc[role.isin(roles) & excluded.eq("")].copy()


def build_data_fingerprint(
    panel: pd.DataFrame,
    files: pd.DataFrame,
    *,
    data_mode: str,
    include_intraday: bool = False,
) -> dict[str, Any]:
    """Build a one-way fingerprint without recording private directory names."""

    used_files = select_used_input_files(files, include_intraday=include_intraday)
    file_records: list[dict[str, Any]] = []
    for sequence, row in enumerate(used_files.sort_values("path").itertuples(index=False), start=1):
        path = Path(getattr(row, "path"))
        if not path.is_file():
            continue
        role = str(getattr(row, "file_role", "unknown"))
        file_records.append(
            {
                "source_id": f"{role}-{sequence:03d}",
                "file_name": path.name,
                "file_role": role,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )

    dates = pd.to_datetime(panel.get("date", pd.Series(dtype="datetime64[ns]")), errors="coerce")
    columns = sorted(str(column) for column in panel.columns)
    dtypes = {str(column): str(dtype) for column, dtype in panel.dtypes.items()}
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "data_mode": data_mode,
        "demo_only": data_mode == "synthetic_demo",
        "date_min": dates.min().date().isoformat() if dates.notna().any() else None,
        "date_max": dates.max().date().isoformat() if dates.notna().any() else None,
        "record_count": int(len(panel)),
        "stock_count": int(panel["code"].nunique()) if "code" in panel.columns else 0,
        "trading_day_count": int(dates.nunique()),
        "columns": columns,
        "dtypes": dtypes,
        "files": file_records,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    payload["aggregate_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    payload["privacy_note"] = "No source directory, credential, token, or raw observation is stored."
    return payload


def write_data_fingerprint(payload: dict[str, Any], path: Path) -> Path:
    """Write one machine-readable data fingerprint."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


__all__ = ["build_data_fingerprint", "select_used_input_files", "write_data_fingerprint"]
