"""Daily-bar intraday-structure factor registry."""

from quantfactorlab.config import FactorSpec
from quantfactorlab.factors.core import get_factor_specs

FACTOR_NAMES = (
    "intraday_ret",
    "overnight_gap",
    "close_position",
    "upper_shadow",
    "lower_shadow",
    "body_strength",
)


def get_specs() -> list[FactorSpec]:
    """Return metadata for daily OHLC structure factors."""

    return [spec for spec in get_factor_specs() if spec.name in FACTOR_NAMES]
