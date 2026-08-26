"""Canonical entry point for unchanged price-volume factor calculations."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from quantfactorlab.config import Config, FactorSpec
from quantfactorlab.factors.registry import get_factor_registry


def compute_price_volume_factors(
    daily: pd.DataFrame,
    specs: Sequence[FactorSpec] | None,
    config: Config,
) -> tuple[pd.DataFrame, list[str]]:
    """Compute raw factors using the frozen baseline formulas and outputs."""

    names = None if specs is None else [spec.name for spec in specs]
    return get_factor_registry().compute(daily=daily, config=config, names=names)


__all__ = ["compute_price_volume_factors"]
