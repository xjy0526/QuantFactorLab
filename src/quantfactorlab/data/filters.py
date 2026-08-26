"""Tradability and sample-filter entry points."""

from __future__ import annotations

import pandas as pd

from quantfactorlab.config import Config
from quantfactorlab.data.preprocess import build_sample_filter as _build_sample_filter


def build_sample_filter(daily: pd.DataFrame, config: Config) -> pd.Series:
    """Return the existing boolean investable-sample filter."""

    return _build_sample_filter(daily, config)


__all__ = ["build_sample_filter"]
