"""Integration coverage for the public synthetic provider."""

from __future__ import annotations

from quantfactorlab.config import Config, PROJECT_ROOT
from quantfactorlab.data.mapping import infer_field_map, validate_field_map
from quantfactorlab.data.preprocess import preprocess_daily_data
from quantfactorlab.data.providers import SyntheticDemoProvider
from quantfactorlab.data.quality import build_data_quality_report
from quantfactorlab.data.schema import validate_market_contract


def test_synthetic_demo_provider_contract_and_quality(tmp_path) -> None:
    """The committed demo loads through the same contract as local research data."""

    config = Config(
        data_root=PROJECT_ROOT / "data" / "demo",
        output_dir=tmp_path,
        tables_dir=tmp_path / "tables",
        csv_dir=tmp_path / "tables",
        figure_dir=tmp_path / "figures",
        cache_dir=tmp_path / "cache",
        log_dir=tmp_path / "logs",
        start_date="2017-01-02",
        end_date="2018-05-18",
    )
    result = SyntheticDemoProvider().load(config)
    field_map = infer_field_map(result.data_dictionary)
    validate_field_map(field_map)
    validate_market_contract(result.market)
    daily = preprocess_daily_data(result.market, field_map, config)
    report = build_data_quality_report(daily, len(result.files), result.source, "provider-test")
    assert report.stock_count == 80
    assert report.record_count >= 80 * 300
    assert report.duplicate_key_count == 0
    assert report.ohlc_logic_error_count == 0
    assert report.industry_coverage > 0.95
    assert report.market_cap_coverage > 0.95
