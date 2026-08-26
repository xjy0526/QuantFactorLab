"""Volume, turnover, and liquidity factor registry."""

from quantfactorlab.config import FactorSpec
from quantfactorlab.factors.core import get_factor_specs

FACTOR_NAMES = (
    "vol_ratio_5_20",
    "amount_ratio_5_20",
    "neg_turnover_20",
    "turnover_change_5_20",
    "neg_turnover_std_20",
    "neg_amihud_20",
    "volume_zscore_20",
)


def get_specs() -> list[FactorSpec]:
    """Return metadata for volume, turnover, and liquidity factors."""

    return [spec for spec in get_factor_specs() if spec.name in FACTOR_NAMES]
