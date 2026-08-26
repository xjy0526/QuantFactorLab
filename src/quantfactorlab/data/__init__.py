"""Data discovery, loading, field inference, and daily preprocessing."""

from quantfactorlab.data.loader import (
    discover_data_files,
    infer_file_role,
    inspect_data_dictionary,
    load_raw_market_data,
    load_supplemental_data,
    merge_supplemental_data,
    read_market_file,
    read_market_file_sample,
    validate_actual_data_range,
)
from quantfactorlab.data.filters import build_sample_filter
from quantfactorlab.data.mapping import infer_column_mapping
from quantfactorlab.data.preprocess import (
    aggregate_intraday_to_daily,
    preprocess_daily_data,
)
from quantfactorlab.data.providers import (
    DataProvider,
    LocalFileProvider,
    OptionalTushareProvider,
    SyntheticDemoProvider,
)
from quantfactorlab.data.quality import DataQualityReport, build_data_quality_report
from quantfactorlab.data.schema import FIELD_CONTRACTS, validate_market_contract

__all__ = [
    "aggregate_intraday_to_daily",
    "DataProvider",
    "DataQualityReport",
    "FIELD_CONTRACTS",
    "LocalFileProvider",
    "OptionalTushareProvider",
    "SyntheticDemoProvider",
    "build_data_quality_report",
    "build_sample_filter",
    "discover_data_files",
    "infer_column_mapping",
    "infer_file_role",
    "inspect_data_dictionary",
    "load_raw_market_data",
    "load_supplemental_data",
    "merge_supplemental_data",
    "preprocess_daily_data",
    "read_market_file",
    "read_market_file_sample",
    "validate_actual_data_range",
    "validate_market_contract",
]
