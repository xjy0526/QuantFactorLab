"""Stable, JSON-safe contracts exposed by the QuantFactorLab SDK."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any, Mapping, Sequence


def json_safe(value: Any) -> Any:
    """Convert SDK payload values to JSON-compatible primitives."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


@dataclass(frozen=True)
class QuantEvidence:
    """One traceable quantitative fact available to downstream report systems."""

    metric_name: str
    metric_value: float | int
    unit: str
    definition: str
    data_start: str
    data_end: str
    universe: str
    benchmark: str
    cost_assumption: str
    source_run_id: str
    source_artifact: str
    audit_passed: bool
    caveats: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe representation without local filesystem paths."""

        return json_safe(asdict(self))


@dataclass(frozen=True)
class SDKResult:
    """Common response envelope for every public SDK operation."""

    operation: str
    run_id: str
    data_start: str
    data_end: str
    universe: str
    factors: tuple[str, ...]
    results: Mapping[str, Any]
    metric_definitions: Mapping[str, str]
    config: Mapping[str, Any]
    evidence_files: tuple[str, ...]
    audit_status: Mapping[str, Any]
    warnings: tuple[str, ...]
    is_real_data: bool
    demo_only: bool
    evidence: tuple[QuantEvidence, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Return the stable API payload shared by Python and FastAPI clients."""

        payload = asdict(self)
        payload["evidence"] = [item.to_dict() for item in self.evidence]
        return json_safe(payload)


__all__ = ["QuantEvidence", "SDKResult", "json_safe"]
