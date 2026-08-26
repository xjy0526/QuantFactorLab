"""Tests for one-time alignment and independently configurable preprocessing stages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantfactorlab.config import Config
from quantfactorlab.factors.alignment import SignalAlignmentPolicy, apply_factor_lag_once, build_alignment_audit
from quantfactorlab.factors.preprocess import (
    FactorPipelineOptions,
    FactorPreprocessPipeline,
    _mad_fill_zscore_by_date,
)


def _config(tmp_path: Path, **kwargs) -> Config:
    return Config(
        output_dir=tmp_path,
        tables_dir=tmp_path / "tables",
        csv_dir=tmp_path / "tables",
        figure_dir=tmp_path / "figures",
        cache_dir=tmp_path / "cache",
        log_dir=tmp_path / "logs",
        min_factor_cross_section_count=3,
        neutralize_industry_market_cap=False,
        **kwargs,
    )


def _cross_section_panel() -> pd.DataFrame:
    dates = pd.bdate_range("2020-01-02", periods=4)
    rows = []
    for code_index in range(6):
        for date_index, date in enumerate(dates):
            rows.append(
                {
                    "date": date,
                    "code": f"{code_index:06d}",
                    "factor": code_index + date_index * 0.1,
                    "market_cap": float(np.exp(10 + code_index / 10)),
                    "industry": "A" if code_index < 3 else "B",
                }
            )
    return pd.DataFrame(rows)


def test_alignment_is_applied_once_and_audit_matches() -> None:
    """The policy shifts within stocks and rejects a second lag call."""

    raw = _cross_section_panel().sort_values(["code", "date"]).reset_index(drop=True)
    policy = SignalAlignmentPolicy()
    lagged = apply_factor_lag_once(raw, ["factor"], policy)
    first_code = lagged.loc[lagged["code"].eq("000000"), "factor"]
    assert first_code.iloc[0] != first_code.iloc[0]
    assert first_code.iloc[1:].tolist() == [0.0, 0.1, 0.2]
    with pytest.raises(ValueError, match="重复"):
        apply_factor_lag_once(lagged, ["factor"], policy)
    audit = build_alignment_audit(raw, lagged, ["factor"], policy)
    assert audit["value_match"].all()
    assert (audit["raw_factor_date"] < audit["signal_date"]).all()
    assert (audit["label_end_date"] > audit["label_start_date"]).all()


def test_default_pipeline_matches_legacy_combined_transform(tmp_path: Path) -> None:
    """Split stages preserve the frozen lag/MAD/fill/z-score numerical output."""

    raw = _cross_section_panel().sort_values(["code", "date"]).reset_index(drop=True)
    config = _config(tmp_path)
    legacy = raw.copy()
    legacy[["factor"]] = legacy.groupby("code", sort=False)[["factor"]].shift(1)
    legacy, _ = _mad_fill_zscore_by_date(legacy, ["factor"], config)
    pipeline = FactorPreprocessPipeline(FactorPipelineOptions.from_config(config))
    current, _, _ = pipeline.run(raw, ["factor"], config)
    np.testing.assert_allclose(current["factor"], legacy["factor"], equal_nan=True, rtol=0, atol=1e-12)


def test_pipeline_stages_can_be_enabled_independently(tmp_path: Path) -> None:
    """Lag, clipping, fill, z-score, neutralization, direction, and checks are separable."""

    config = _config(tmp_path, factor_extreme_abs_threshold=10.0)
    raw = _cross_section_panel()
    date = raw["date"].min()
    raw.loc[(raw["date"].eq(date)) & raw["code"].eq("000005"), "factor"] = 100.0
    raw.loc[(raw["date"].eq(date)) & raw["code"].eq("000002"), "factor"] = np.nan

    no_op = FactorPreprocessPipeline(
        FactorPipelineOptions(
            enable_lag=False,
            enable_mad=False,
            enable_impute=False,
            enable_zscore=False,
            neutralize_industry=False,
            neutralize_market_cap=False,
            enable_extreme_check=False,
        )
    )
    unchanged, _, _ = no_op.run(raw, ["factor"], config)
    pd.testing.assert_series_equal(unchanged["factor"], raw["factor"], check_names=False)

    transformed = FactorPreprocessPipeline(
        FactorPipelineOptions(
            enable_lag=False,
            enable_mad=True,
            enable_impute=True,
            enable_zscore=True,
            neutralize_industry=False,
            neutralize_market_cap=False,
            enable_extreme_check=True,
        )
    )
    result, warnings_out, _ = transformed.run(raw, ["factor"], config)
    first_date = result.loc[result["date"].eq(date), "factor"]
    assert first_date.notna().all()
    assert np.isclose(first_date.mean(), 0.0)
    assert np.isclose(first_date.std(ddof=0), 1.0)
    assert not any(row["stage"] == "extreme_check" for row in warnings_out)

    direction = FactorPreprocessPipeline(
        FactorPipelineOptions(
            enable_lag=False,
            enable_mad=False,
            enable_impute=False,
            enable_zscore=False,
            neutralize_industry=False,
            neutralize_market_cap=False,
            enable_direction=True,
            enable_extreme_check=False,
        )
    )
    directed, _, _ = direction.run(raw.fillna({"factor": 0.0}), ["factor"], config, {"factor": -1})
    assert np.allclose(directed["factor"], -raw["factor"].fillna(0.0))

    neutral_raw = _cross_section_panel()
    neutral_raw["factor"] = (
        2.0 * np.log(neutral_raw["market_cap"])
        + neutral_raw["industry"].map({"A": -3.0, "B": 3.0})
        + np.sin(neutral_raw["code"].str[-1].astype(float)) * 0.01
    )
    neutralizer = FactorPreprocessPipeline(
        FactorPipelineOptions(
            enable_lag=False,
            enable_mad=False,
            enable_impute=False,
            enable_zscore=False,
            neutralize_industry=True,
            neutralize_market_cap=True,
            enable_extreme_check=False,
        )
    )
    neutralized, _, _ = neutralizer.run(neutral_raw, ["factor"], config)
    for _, date_slice in neutralized.groupby("date"):
        assert abs(date_slice["factor"].corr(np.log(date_slice["market_cap"]))) < 1e-8
        assert date_slice.groupby("industry")["factor"].mean().abs().max() < 1e-8


def test_cross_section_processing_is_causal_across_dates(tmp_path: Path) -> None:
    """Changing a future cross section does not change any earlier processed date."""

    config = _config(tmp_path)
    options = FactorPipelineOptions.from_config(config)
    raw = _cross_section_panel()
    first, _, _ = FactorPreprocessPipeline(options).run(raw, ["factor"], config)
    changed = raw.copy()
    future_date = changed["date"].max()
    changed.loc[changed["date"].eq(future_date), "factor"] *= 1000
    second, _, _ = FactorPreprocessPipeline(options).run(changed, ["factor"], config)
    past = first["date"].lt(future_date)
    np.testing.assert_allclose(first.loc[past, "factor"], second.loc[past, "factor"], equal_nan=True)
