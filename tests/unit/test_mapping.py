"""Unit tests for configuration precedence and field mapping equivalence."""

from __future__ import annotations

from pathlib import Path

from quantfactorlab.config import _discover_project_root, make_config, parse_args
from quantfactorlab.data.loader import infer_column_mapping as legacy_infer_column_mapping
from quantfactorlab.data.mapping import infer_column_mapping
from tests.fixtures.synthetic_data import make_raw_market


def test_mapping_matches_legacy_entry_point() -> None:
    """The canonical mapping module must preserve the legacy mapping output."""

    raw = make_raw_market(n_codes=3, n_dates=3)
    assert infer_column_mapping(raw) == legacy_infer_column_mapping(raw)


def test_installed_package_uses_calling_project_as_root(tmp_path: Path) -> None:
    """A wheel installed in site-packages resolves relative configs from the caller project."""

    project = tmp_path / "project"
    (project / "configs").mkdir(parents=True)
    (project / "configs" / "default.yaml").write_text("{}", encoding="utf-8")
    installed_module = tmp_path / "python" / "site-packages" / "quantfactorlab" / "config.py"

    assert _discover_project_root(installed_module, project) == project.resolve()


def test_config_precedence_cli_environment_yaml(monkeypatch, tmp_path: Path) -> None:
    """CLI values override environment values, which override YAML values."""

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        '{"paths":{"data_dir":"yaml-data","output_dir":"yaml-output"},'
        '"backtest":{"group_count":11},"runtime":{"random_state":7}}',
        encoding="utf-8",
    )
    monkeypatch.setenv("QUANTFACTORLAB_DATA_DIR", "env-data")
    monkeypatch.setenv("QUANTFACTORLAB_N_GROUPS", "13")
    args = parse_args(["--config", str(config_path), "--data-dir", "cli-data", "--random-state", "9"])
    config = make_config(args)

    assert config.data_root.name == "cli-data"
    assert config.output_dir.name == "yaml-output"
    assert config.n_groups == 13
    assert config.random_state == 9


def test_default_yaml_preserves_frozen_defaults() -> None:
    """Repository YAML defaults must match the frozen research configuration."""

    config = make_config(parse_args([]))
    assert config.start_date == "2010-01-01"
    assert config.end_date == "2018-12-31"
    assert config.train_end == "2015-12-31"
    assert config.valid_start == "2016-01-01"
    assert config.test_start == "2017-01-01"
    assert config.factor_lag_days == 1
    assert config.label_horizon_days == 1
    assert config.n_groups == 20
    assert config.transaction_cost_bps == (5.0, 10.0, 20.0)
    assert config.auto_download_tushare is False
    assert config.backtest_mode == "legacy"
    assert config.model_split_mode == "fixed"
    assert config.column_overrides == {"market_cap": "freefloatA"}


def test_realistic_backtest_cli_overrides() -> None:
    """Realistic trading assumptions can be enabled without changing defaults."""

    args = parse_args(
        [
            "--backtest-mode",
            "realistic",
            "--commission-bps",
            "5",
            "--slippage-bps",
            "3",
            "--stamp-duty-bps",
            "10",
            "--rebalance-frequency",
            "weekly",
            "--max-position-weight",
            "0.05",
            "--min-trade-amount",
            "1000",
        ]
    )
    config = make_config(args)
    assert config.backtest_mode == "realistic"
    assert config.commission_bps == 5.0
    assert config.slippage_bps == 3.0
    assert config.stamp_duty_bps == 10.0
    assert config.rebalance_frequency == "weekly"
    assert config.max_position_weight == 0.05
    assert config.min_trade_amount == 1000.0


def test_walk_forward_cli_is_opt_in() -> None:
    """Walk-forward is explicit and leaves the fixed date definitions intact."""

    config = make_config(
        parse_args(
            [
                "--model-split-mode",
                "walk_forward",
                "--walk-forward-train-years",
                "5",
                "--walk-forward-valid-years",
                "1",
                "--walk-forward-test-years",
                "1",
                "--walk-forward-step-years",
                "1",
            ]
        )
    )
    assert config.model_split_mode == "walk_forward"
    assert config.walk_forward_train_years == 5
    assert config.train_start == "2010-01-01"
    assert config.test_end == "2018-12-31"
