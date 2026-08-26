"""Short-horizon reversal factor registry."""

from quantfactorlab.config import FactorSpec
from quantfactorlab.factors.core import get_factor_specs

FACTOR_NAMES = ("rev_5", "rev_20")


def get_specs() -> list[FactorSpec]:
    """Return metadata for reversal factors."""

    return [spec for spec in get_factor_specs() if spec.name in FACTOR_NAMES]
