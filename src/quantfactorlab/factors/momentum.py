"""Momentum and trend factor registry."""

from quantfactorlab.config import FactorSpec
from quantfactorlab.factors.core import get_factor_specs

FACTOR_NAMES = (
    "mom_5",
    "mom_10",
    "mom_20",
    "ma5_ma20",
    "close_ma20",
    "high_120_ratio",
)


def get_specs() -> list[FactorSpec]:
    """Return metadata for momentum and trend factors."""

    return [spec for spec in get_factor_specs() if spec.name in FACTOR_NAMES]
