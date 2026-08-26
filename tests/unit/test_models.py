"""Unified model-interface, fallback, and leakage-boundary tests."""

from __future__ import annotations

import builtins
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantfactorlab.config import Config
from quantfactorlab.models.base import _make_model_target, _split_model_data, prepare_model_data
from quantfactorlab.models.baseline import EqualWeightAlphaModel
from quantfactorlab.models.linear import RidgeAlphaModel
from quantfactorlab.models.nonlinear import NonlinearAlphaModel
from quantfactorlab.models.protocol import AlphaModel, PREDICTION_COLUMNS
from quantfactorlab.models.walk_forward import generate_walk_forward_folds
from tests.fixtures.synthetic_data import make_model_panel


FEATURES = ["factor_1", "factor_2", "factor_3"]


def _config(tmp_path: Path) -> Config:
    return Config(
        project_root=tmp_path,
        output_dir=tmp_path / "output",
        cache_dir=tmp_path / "output" / "cache",
        figure_dir=tmp_path / "output" / "figures",
        tables_dir=tmp_path / "output" / "tables",
        csv_dir=tmp_path / "output" / "tables",
        log_dir=tmp_path / "output" / "logs",
        train_start="2015-12-28",
        train_end="2015-12-30",
        valid_start="2016-01-04",
        valid_end="2016-01-05",
        test_start="2017-01-03",
        test_end="2017-01-04",
        ridge_alpha_grid=(0.1, 1.0),
        nonlinear_param_grid={"max_iter": (10,), "learning_rate": (0.05,), "max_leaf_nodes": (15,)},
        random_state=19,
        n_jobs=1,
        run_id="model-unit",
    )


def _splits(config: Config, panel: pd.DataFrame | None = None) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    model_df = prepare_model_data(panel if panel is not None else make_model_panel(), FEATURES, config)
    return _split_model_data(model_df, FEATURES, config)


def test_all_models_implement_canonical_alpha_model_interface(tmp_path: Path) -> None:
    """All three model families emit the same six-column prediction contract."""

    config = _config(tmp_path)
    splits = _splits(config)
    X_train, y_train = splits["train"]
    X_valid, y_valid = splits["valid"]
    X_test, _ = splits["test"]
    models = [
        EqualWeightAlphaModel(config.run_id or "manual").fit(X_train, y_train, X_valid, y_valid),
        RidgeAlphaModel(config).fit(X_train, y_train, X_valid, y_valid),
        NonlinearAlphaModel(config, force_backend="hist_gradient_boosting").fit(X_train, y_train, X_valid, y_valid),
    ]
    for model in models:
        assert isinstance(model, AlphaModel)
        predictions = model.predict(X_test)
        assert predictions.columns.tolist() == PREDICTION_COLUMNS
        assert len(predictions) == len(X_test)
        assert predictions["run_id"].nunique() == 1
        assert set(model.get_feature_importance()["feature"]) == set(FEATURES)
        assert model.get_params()
        assert model.save_metadata(tmp_path / f"{model.model_name}.json").exists()


def test_future_test_mutation_cannot_change_fit_or_validation_selection(tmp_path: Path) -> None:
    """Changing future test features and labels leaves fitted train/valid models unchanged."""

    config = _config(tmp_path)
    original = make_model_panel()
    changed = original.copy()
    test_mask = pd.to_datetime(changed["date"]).between(config.test_start, config.test_end)
    changed.loc[test_mask, FEATURES] = changed.loc[test_mask, FEATURES] * 10_000 + 777
    changed.loc[test_mask, "label_ret_fwd1"] = -999.0

    original_splits = _splits(config, original)
    changed_splits = _splits(config, changed)
    for split_name in ("train", "valid"):
        pd.testing.assert_frame_equal(original_splits[split_name][0], changed_splits[split_name][0])
        pd.testing.assert_series_equal(original_splits[split_name][1], changed_splits[split_name][1])

    models = (
        RidgeAlphaModel(config),
        NonlinearAlphaModel(config, force_backend="hist_gradient_boosting"),
    )
    for first_model in models:
        second_model = (
            RidgeAlphaModel(config)
            if isinstance(first_model, RidgeAlphaModel)
            else NonlinearAlphaModel(config, force_backend="hist_gradient_boosting")
        )
        first_model.fit(*original_splits["train"], *original_splits["valid"])
        second_model.fit(*changed_splits["train"], *changed_splits["valid"])
        assert first_model.get_params() == second_model.get_params()
        np.testing.assert_allclose(
            first_model.predict(original_splits["train"][0])["score"],
            second_model.predict(changed_splits["train"][0])["score"],
        )


def test_target_modes_are_same_date_cross_sectional(tmp_path: Path) -> None:
    """Both supported labels use only each date's forward-return cross section."""

    panel = make_model_panel()
    excess = _make_model_target(panel, "label_ret_fwd1", "excess_return")
    zscore = _make_model_target(panel, "label_ret_fwd1", "cross_section_zscore")
    assert np.allclose(excess.groupby(panel["date"]).mean(), 0.0, atol=1e-12)
    assert np.allclose(zscore.groupby(panel["date"]).mean(), 0.0, atol=1e-12)
    assert np.allclose(zscore.groupby(panel["date"]).std(ddof=0), 1.0, atol=1e-12)


def test_hist_gradient_boosting_fallback_is_explicit_and_deterministic(tmp_path: Path) -> None:
    """The documented fallback works without importing LightGBM."""

    config = _config(tmp_path)
    splits = _splits(config)
    model = NonlinearAlphaModel(config, force_backend="hist_gradient_boosting").fit(*splits["train"], *splits["valid"])
    assert model.backend == "hist_gradient_boosting"
    assert model.get_params()["backend"] == "hist_gradient_boosting"
    assert model.get_feature_importance()["importance_type"].eq("validation_permutation_mse").all()


def test_missing_lightgbm_automatically_uses_fallback(monkeypatch, tmp_path: Path) -> None:
    """An unavailable optional LightGBM import does not break base execution."""

    real_import = builtins.__import__

    def import_without_lightgbm(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "lightgbm":
            raise ImportError("simulated missing optional dependency")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_without_lightgbm)
    config = _config(tmp_path)
    splits = _splits(config)
    model = NonlinearAlphaModel(config).fit(*splits["train"], *splits["valid"])
    assert model.backend == "hist_gradient_boosting"


def test_tunable_models_reject_missing_validation_data(tmp_path: Path) -> None:
    """Tunable models cannot silently select parameters on their training set."""

    config = _config(tmp_path)
    X_train, y_train = _splits(config)["train"]
    for model in (
        RidgeAlphaModel(config),
        NonlinearAlphaModel(config, force_backend="hist_gradient_boosting"),
    ):
        with pytest.raises(ValueError, match="validation set"):
            model.fit(X_train, y_train)


def test_walk_forward_boundaries_are_ordered_and_do_not_replace_fixed_split(tmp_path: Path) -> None:
    """Walk-forward folds are sequential while the fixed config remains unchanged."""

    config = Config(project_root=tmp_path, run_id="walk", model_split_mode="walk_forward")
    folds = generate_walk_forward_folds(config)
    assert len(folds) == 2
    assert folds[0].train_start == pd.Timestamp("2010-01-01")
    assert folds[0].test_start == pd.Timestamp("2017-01-01")
    assert folds[1].test_start == pd.Timestamp("2018-01-01")
    assert config.train_start == "2010-01-01"
    for fold in folds:
        fold.validate()
        assert fold.train_end < fold.valid_start <= fold.valid_end < fold.test_start
