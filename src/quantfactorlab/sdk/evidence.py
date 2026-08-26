"""Deterministic validation of structured claims against QuantEvidence."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from quantfactorlab.sdk.contracts import QuantEvidence
from quantfactorlab.sdk.errors import EvidenceValidationError


@dataclass(frozen=True)
class QuantClaim:
    """A structured numeric claim emitted by a downstream report system."""

    metric_name: str
    metric_value: float | int
    unit: str
    data_start: str
    data_end: str
    universe: str
    benchmark: str
    cost_assumption: str
    source_run_id: str


@dataclass(frozen=True)
class EvidenceValidationResult:
    """Successful claim-validation summary."""

    valid: bool
    matched_claims: int
    warnings: tuple[str, ...] = ()


def _expected_claim_value(claim: QuantClaim, evidence: QuantEvidence) -> tuple[float, str | None]:
    """Normalize percentage claims while rejecting incompatible units."""

    claim_unit = claim.unit.strip().lower()
    evidence_unit = evidence.unit.strip().lower()
    if claim_unit == evidence_unit:
        return float(evidence.metric_value), None
    if claim_unit in {"%", "percent", "percentage"} and evidence_unit in {
        "decimal_return",
        "decimal_rate",
        "correlation",
    }:
        return float(evidence.metric_value) * 100.0, None
    return float(evidence.metric_value), f"单位不兼容: claim={claim.unit}, evidence={evidence.unit}"


def validate_quant_claims(
    claims: Sequence[QuantClaim],
    evidence: Sequence[QuantEvidence],
    *,
    require_audit_passed: bool = True,
    absolute_tolerance: float = 1e-8,
    relative_tolerance: float = 1e-6,
) -> EvidenceValidationResult:
    """Reject claims whose value, unit, date, cost, benchmark, or run differs."""

    if not claims:
        raise EvidenceValidationError(["未提供需要校验的量化 claim。"])
    by_key: dict[tuple[str, str], list[QuantEvidence]] = {}
    for item in evidence:
        by_key.setdefault((item.metric_name, item.source_run_id), []).append(item)

    errors: list[str] = []
    warnings: list[str] = []
    matched = 0
    for index, claim in enumerate(claims, start=1):
        matches = by_key.get((claim.metric_name, claim.source_run_id), [])
        label = f"claim[{index}] {claim.metric_name}"
        if not matches:
            errors.append(f"{label}: 在指定 run_id 中没有对应 QuantEvidence")
            continue
        if len(matches) != 1:
            errors.append(f"{label}: 对应多条证据，metric_name 不够唯一")
            continue
        item = matches[0]
        expected, unit_error = _expected_claim_value(claim, item)
        if unit_error:
            errors.append(f"{label}: {unit_error}")
        elif not math.isclose(
            float(claim.metric_value),
            expected,
            abs_tol=absolute_tolerance,
            rel_tol=relative_tolerance,
        ):
            errors.append(f"{label}: 数值与证据不一致")
        for field_name, claim_value, evidence_value in (
            ("data_start", claim.data_start, item.data_start),
            ("data_end", claim.data_end, item.data_end),
            ("universe", claim.universe, item.universe),
            ("benchmark", claim.benchmark, item.benchmark),
            ("cost_assumption", claim.cost_assumption, item.cost_assumption),
        ):
            if str(claim_value) != str(evidence_value):
                errors.append(f"{label}: {field_name} 与证据不一致")
        if require_audit_passed and not item.audit_passed:
            errors.append(f"{label}: 来源证据尚未通过全部审计")
        elif not item.audit_passed:
            warnings.append(f"{label}: 数值一致，但来源证据尚未通过全部审计")
        if not any(error.startswith(label) for error in errors):
            matched += 1

    if errors:
        raise EvidenceValidationError(errors)
    return EvidenceValidationResult(valid=True, matched_claims=matched, warnings=tuple(warnings))


__all__ = ["EvidenceValidationResult", "QuantClaim", "validate_quant_claims"]
