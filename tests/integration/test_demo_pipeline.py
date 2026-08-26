"""Synthetic end-to-end regression tests against frozen expected values."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantfactorlab.backtest.grouped import (
    assign_factor_groups,
    run_group_backtest,
    run_single_factor_group_backtest,
)
from quantfactorlab.config import Config, FieldMap, ensure_output_dirs
from quantfactorlab.data.mapping import infer_column_mapping
from quantfactorlab.data.preprocess import preprocess_daily_data
from quantfactorlab.factors.price_volume import compute_price_volume_factors
from quantfactorlab.factors.preprocess import preprocess_factors
from quantfactorlab.factors.registry import get_factor_specs
from quantfactorlab.models.nonlinear import train_multifactor_models
from tests.fixtures.synthetic_data import make_group_panel, make_model_panel, make_raw_market


EXPECTED_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "baseline_expected.json"
RTOL = 1e-8
ATOL = 1e-10


def _expected() -> dict[str, object]:
    """Load immutable scalar and output-name expectations."""

    return json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))


def test_mapping_filter_factor_label_and_group_metrics(tmp_path: Path) -> None:
    """Core data, factor, label, grouping, and metric outputs match baseline."""

    expected = _expected()
    raw = make_raw_market()
    mapping = infer_column_mapping(raw)
    config = Config(
        project_root=tmp_path,
        output_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        figure_dir=tmp_path / "figures",
        tables_dir=tmp_path / "tables",
        csv_dir=tmp_path / "tables",
        log_dir=tmp_path / "logs",
        start_date="2015-11-02",
        end_date="2015-12-31",
        min_cross_section_count=20,
        min_factor_cross_section_count=20,
        neutralize_industry_market_cap=False,
    )
    ensure_output_dirs(config)
    daily = preprocess_daily_data(raw, FieldMap(**mapping), config)
    factors, factor_cols = compute_price_volume_factors(daily, get_factor_specs(), config)

    assert mapping == expected["field_mapping"]
    assert int(daily["is_tradable"].sum()) == expected["tradable_count"]
    assert len(factor_cols) == expected["factor_count"]
    probe_date = pd.Timestamp(expected["probe_date"])
    probe = factors.loc[factors["code"].eq("000010.SZ") & factors["date"].eq(probe_date)].iloc[0]
    for factor_name, value in expected["factor_probe"].items():
        assert np.isclose(float(probe[factor_name]), float(value), rtol=RTOL, atol=ATOL)
    assert np.isclose(float(probe["label_ret_fwd1"]), expected["label_probe"], rtol=RTOL, atol=ATOL)

    processed, processed_cols = preprocess_factors(factors, factor_cols, config)
    assert processed_cols == factor_cols
    effective_probe = processed.loc[processed["code"].eq("000010.SZ") & processed["date"].eq(probe_date)].iloc[0]
    for factor_name, value in expected["effective_factor_probe"].items():
        assert np.isclose(float(effective_probe[factor_name]), float(value), rtol=RTOL, atol=ATOL)
    assert sorted(path.name for path in config.tables_dir.iterdir()) == expected["factor_output_files"]

    scores, returns, sample_filter = make_group_panel()
    groups = assign_factor_groups(scores, config)
    result = run_group_backtest("synthetic_factor", scores, returns, sample_filter, config)
    assert int(groups.loc[(groups.index.get_level_values("date")[0], "000099")]) == 1
    assert int(groups.loc[(groups.index.get_level_values("date")[0], "000000")]) == 20
    for metric_name, value in expected["group_metrics"].items():
        assert np.isclose(float(result.metrics[metric_name]), float(value), rtol=RTOL, atol=ATOL)

    backtest_df = (
        pd.concat([scores, returns, sample_filter], axis=1)
        .reset_index()
        .rename(columns={"factor": "synthetic_factor", "ret": "label_ret_fwd1"})
    )
    run_single_factor_group_backtest(backtest_df, "synthetic_factor", config)
    backtest_table_files = sorted(path.name for path in config.tables_dir.glob("synthetic_factor_*"))
    backtest_figure_files = sorted(path.name for path in config.figure_dir.glob("synthetic_factor_*"))
    assert set(expected["backtest_table_files"]).issubset(backtest_table_files)
    assert "synthetic_factor_daily_statistics.csv" in backtest_table_files
    assert backtest_figure_files == expected["backtest_figure_files"]


def test_model_prediction_dimensions_and_output_structure(tmp_path: Path) -> None:
    """Model orchestration preserves split dimensions and output filenames."""

    expected = _expected()
    config = Config(
        project_root=tmp_path,
        output_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        figure_dir=tmp_path / "figures",
        tables_dir=tmp_path / "tables",
        csv_dir=tmp_path / "tables",
        log_dir=tmp_path / "logs",
        train_start="2015-12-28",
        train_end="2015-12-30",
        valid_start="2016-01-04",
        valid_end="2016-01-05",
        test_start="2017-01-03",
        test_end="2017-01-04",
        ridge_alpha_grid=(0.1,),
        nonlinear_param_grid={"max_iter": (10,), "learning_rate": (0.05,), "max_leaf_nodes": (15,)},
        n_jobs=1,
    )
    config.tables_dir.mkdir(parents=True, exist_ok=True)
    model_scores, metrics, results = train_multifactor_models(
        make_model_panel(),
        ["factor_1", "factor_2", "factor_3"],
        config,
    )

    assert model_scores.shape == tuple(expected["model_scores_shape"])
    assert metrics.shape[0] == expected["model_metric_rows"]
    assert set(results) == {"ridge", "nonlinear"}
    assert model_scores.groupby("split").size().to_dict() == expected["model_split_counts"]
    generated = sorted(path.name for path in config.tables_dir.iterdir())
    assert set(expected["model_output_files"]).issubset(generated)
    assert {
        "alpha_model_predictions.parquet",
        "model_split_audit.csv",
        "ridge_standardized_coefficients.csv",
        "nonlinear_feature_importance.csv",
    }.issubset(generated)
    canonical = pd.read_parquet(config.tables_dir / "alpha_model_predictions.parquet")
    assert canonical.columns.tolist() == ["date", "code", "score", "model_name", "model_version", "run_id"]
    assert set(canonical["model_name"]) == {"equal_weight", "ridge", "nonlinear"}
    assert (tmp_path / "docs" / "MODEL_CARD.md").exists()
    assert (tmp_path / "artifacts" / "manual" / "model_card.json").exists()
    leakage_audit = pd.read_csv(config.tables_dir / "model_leakage_audit.csv")
    assert not leakage_audit["status"].eq("fail").any()
