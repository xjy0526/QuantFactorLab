"""FastAPI dependency providers with process-local SDK caching."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from quantfactorlab.sdk import QuantFactorLabSDK


@lru_cache(maxsize=1)
def get_sdk() -> QuantFactorLabSDK:
    """Return one SDK instance so the synthetic factor panel is reused."""

    project_root = Path(__file__).resolve().parents[1]
    return QuantFactorLabSDK(project_root=project_root, allow_real_artifacts=False)


__all__ = ["get_sdk"]
