"""Price-volume relationship factor registry."""

from quantfactorlab.config import FactorSpec
from quantfactorlab.factors.registry import get_factor_specs

FACTOR_NAMES = (
    "ret_vol_corr_20",
    "ret_turn_corr_20",
    "price_vol_corr_20",
    "vwap_deviation",
    "obv_slope_20",
    "volume_weighted_ret_20",
)


def get_specs() -> list[FactorSpec]:
    """Return metadata for price-volume relationship factors."""

    return [spec for spec in get_factor_specs() if spec.name in FACTOR_NAMES]
