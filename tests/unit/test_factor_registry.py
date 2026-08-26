"""Unit tests for factor metadata, dependency checks, and registry exports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from quantfactorlab.exceptions import DataSchemaError
from quantfactorlab.factors.registry import FactorRegistry, get_factor_registry


def test_registry_categories_dependencies_and_duplicate_names(tmp_path: Path) -> None:
    """All frozen factors are queryable and duplicate registration is rejected."""

    registry = get_factor_registry()
    assert len(registry.list()) == 36
    assert {spec.category for spec in registry.list()} == {
        "momentum",
        "reversal",
        "volatility",
        "liquidity",
        "volume_price",
        "intraday_structure",
    }
    assert len(registry.list("momentum")) == 6
    assert "amount" in registry.dependencies(["neg_amihud_20"])
    definition = registry.definition_frame()
    assert {"display_name", "formula", "min_valid_samples", "version"}.issubset(definition.columns)
    assert registry.write_definition_csv(tmp_path / "factor_definition.csv").exists()

    one = registry.get("mom_5")
    duplicate_registry = FactorRegistry([one])
    with pytest.raises(ValueError, match="重名"):
        duplicate_registry.register(one)


def test_registry_missing_dependencies_are_explicit() -> None:
    """Strict calculation refuses a requested factor with unavailable inputs."""

    registry = get_factor_registry()
    frame = pd.DataFrame(columns=["date", "code", "open", "high", "low", "close", "volume", "amount"])
    assert registry.missing_dependencies(frame, ["neg_turnover_20"]) == {"neg_turnover_20": ("turnover",)}
    from quantfactorlab.config import Config

    with pytest.raises(DataSchemaError, match="turnover"):
        registry.compute(frame, Config(), ["neg_turnover_20"], strict_dependencies=True)
