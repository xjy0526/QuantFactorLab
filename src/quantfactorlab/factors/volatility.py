"""Volatility, tail-risk, and range factor registry."""

from quantfactorlab.config import FactorSpec
from quantfactorlab.factors.core import get_factor_specs

FACTOR_NAMES = (
    "neg_vol_10",
    "neg_vol_20",
    "neg_vol_60",
    "neg_range_20",
    "neg_atr_14",
    "neg_maxret_20",
    "minret_20",
    "ret_skew_20",
    "neg_ret_kurt_20",
)


def get_specs() -> list[FactorSpec]:
    """Return metadata for volatility and tail-risk factors."""

    return [spec for spec in get_factor_specs() if spec.name in FACTOR_NAMES]
