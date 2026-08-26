"""Unit tests proving canonical module facades match legacy modules."""

from __future__ import annotations

import pandas as pd

from quantfactorlab.config import Config, FieldMap, ensure_output_dirs
from quantfactorlab.data.filters import build_sample_filter
from quantfactorlab.data.mapping import infer_column_mapping
from quantfactorlab.data.preprocess import build_sample_filter as legacy_build_sample_filter
from quantfactorlab.data.preprocess import preprocess_daily_data
from quantfactorlab.factors.core import compute_price_volume_factors as legacy_compute_factors
from quantfactorlab.factors.price_volume import compute_price_volume_factors
from quantfactorlab.factors.registry import get_factor_specs
from tests.fixtures.synthetic_data import make_raw_market


def _preprocessed_market(tmp_path) -> tuple[pd.DataFrame, Config]:
    """Return a deterministic canonical daily panel and lightweight config."""

    raw = make_raw_market(n_codes=8, n_dates=30)
    mapping = infer_column_mapping(raw)
    config = Config(
        output_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        figure_dir=tmp_path / "figures",
        tables_dir=tmp_path / "tables",
        csv_dir=tmp_path / "tables",
        log_dir=tmp_path / "logs",
        start_date="2015-11-02",
        end_date="2015-12-31",
        min_cross_section_count=2,
        min_factor_cross_section_count=2,
        neutralize_industry_market_cap=False,
    )
    ensure_output_dirs(config)
    return preprocess_daily_data(raw, FieldMap(**mapping), config), config


def test_sample_filter_matches_legacy_entry_point(tmp_path) -> None:
    """The dedicated filters module must preserve boolean filter values."""

    daily, config = _preprocessed_market(tmp_path)
    pd.testing.assert_series_equal(
        build_sample_filter(daily, config),
        legacy_build_sample_filter(daily, config),
    )


def test_price_volume_factors_match_legacy_entry_point(tmp_path) -> None:
    """The canonical factor entry point must preserve all raw factor values."""

    daily, config = _preprocessed_market(tmp_path)
    specs = get_factor_specs()
    canonical, canonical_cols = compute_price_volume_factors(daily, specs, config)
    legacy, legacy_cols = legacy_compute_factors(daily, specs, config)

    assert canonical_cols == legacy_cols
    pd.testing.assert_frame_equal(
        canonical[["date", "code", *canonical_cols]],
        legacy[["date", "code", *legacy_cols]],
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
