"""Unified providers for local, synthetic, and optional Tushare data."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, runtime_checkable

import pandas as pd

from quantfactorlab.config import Config, PROJECT_ROOT
from quantfactorlab.data.loader import (
    attach_file_roles,
    discover_data_files,
    download_tushare_daily_data,
    get_included_data_files,
    inspect_data_dictionary,
    load_raw_market_data,
    load_supplemental_data,
    merge_supplemental_data,
)
from quantfactorlab.exceptions import ConfigurationError


@dataclass
class ProviderResult:
    """Canonical provider payload before daily preprocessing."""

    market: pd.DataFrame
    files: pd.DataFrame
    data_dictionary: pd.DataFrame
    supplemental: dict[str, pd.DataFrame]
    source: str


@runtime_checkable
class DataProvider(Protocol):
    """Protocol implemented by all supported market-data sources."""

    def load(self, config: Config) -> ProviderResult:
        """Load canonical primary and supplemental data."""


class LocalFileProvider:
    """Load authorized user-owned files from a local directory."""

    def __init__(self, data_root: Path | None = None) -> None:
        self.data_root = data_root

    def load(self, config: Config) -> ProviderResult:
        """Discover, classify, load, and merge local files."""

        active = replace(config, data_root=self.data_root) if self.data_root is not None else config
        discovered = discover_data_files(active)
        files = get_included_data_files(discovered)
        if files.empty:
            raise FileNotFoundError(f"本地数据目录没有可用文件: {active.data_root}")
        dictionary = inspect_data_dictionary(files, active)
        files = attach_file_roles(files, dictionary)
        market = load_raw_market_data(files, active)
        supplemental = load_supplemental_data(files, dictionary, active)
        market = merge_supplemental_data(market, supplemental, active)
        return ProviderResult(market, files, dictionary, supplemental, "local")


class SyntheticDemoProvider(LocalFileProvider):
    """Load the repository's copyright-free deterministic synthetic demo."""

    def __init__(self, data_root: Path | None = None) -> None:
        super().__init__(data_root or PROJECT_ROOT / "data" / "demo")

    def load(self, config: Config) -> ProviderResult:
        """Load synthetic demo files and label the result accordingly."""

        if self.data_root is None or not self.data_root.exists():
            raise FileNotFoundError("合成 Demo 尚未生成。请先运行 `python scripts/generate_synthetic_market.py`。")
        result = super().load(config)
        result.source = "synthetic_demo"
        return result


class OptionalTushareProvider(LocalFileProvider):
    """Explicitly enabled Tushare fallback that never persists its token."""

    def __init__(self, enabled: bool = False) -> None:
        super().__init__()
        self.enabled = enabled

    def load(self, config: Config) -> ProviderResult:
        """Download authorized Tushare data only after explicit opt-in."""

        if not self.enabled:
            raise ConfigurationError("Tushare Provider 默认关闭；请显式启用后再调用。")
        token = os.environ.get("TUSHARE_TOKEN") or os.environ.get("TUSHARE_PRO_TOKEN")
        if not token:
            raise ConfigurationError("未设置 TUSHARE_TOKEN 或 TUSHARE_PRO_TOKEN 环境变量。")
        active = replace(config, auto_download_tushare=True, tushare_token=token)
        download_tushare_daily_data(active)
        result = super().load(active)
        result.source = "optional_tushare"
        return result


__all__ = [
    "DataProvider",
    "LocalFileProvider",
    "OptionalTushareProvider",
    "ProviderResult",
    "SyntheticDemoProvider",
]
