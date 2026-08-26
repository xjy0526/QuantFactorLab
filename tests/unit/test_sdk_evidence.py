"""Unit tests for deterministic QuantEvidence claim validation."""

from __future__ import annotations

import pytest

from quantfactorlab.sdk import QuantClaim, QuantEvidence, validate_quant_claims
from quantfactorlab.sdk.errors import EvidenceValidationError


def _evidence() -> QuantEvidence:
    return QuantEvidence(
        metric_name="model.ridge.top_bottom_net_ann_return",
        metric_value=0.123,
        unit="decimal_return",
        definition="Annualized net Top-Bottom return.",
        data_start="2017-01-01",
        data_end="2018-12-31",
        universe="daily_tradable_universe",
        benchmark="daily_equal_weight_market",
        cost_assumption='{"commission_bps":5}',
        source_run_id="real-run-001",
        source_artifact="artifact://real-run-001/model_backtest_comparison.csv",
        audit_passed=True,
    )


def _claim(**overrides: object) -> QuantClaim:
    values: dict[str, object] = {
        "metric_name": "model.ridge.top_bottom_net_ann_return",
        "metric_value": 12.3,
        "unit": "percent",
        "data_start": "2017-01-01",
        "data_end": "2018-12-31",
        "universe": "daily_tradable_universe",
        "benchmark": "daily_equal_weight_market",
        "cost_assumption": '{"commission_bps":5}',
        "source_run_id": "real-run-001",
    }
    values.update(overrides)
    return QuantClaim(**values)  # type: ignore[arg-type]


def test_percentage_claim_matches_decimal_evidence() -> None:
    """A percentage claim must equal the decimal evidence multiplied by 100."""

    result = validate_quant_claims([_claim()], [_evidence()])

    assert result.valid
    assert result.matched_claims == 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("metric_value", 12.4),
        ("unit", "seconds"),
        ("data_end", "2019-12-31"),
        ("benchmark", "CSI500"),
        ("cost_assumption", '{"commission_bps":10}'),
        ("source_run_id", "another-run"),
    ],
)
def test_claim_context_mismatch_is_rejected(field: str, value: object) -> None:
    """Every research-context field participates in validation."""

    with pytest.raises(EvidenceValidationError):
        validate_quant_claims([_claim(**{field: value})], [_evidence()])


def test_unaudited_evidence_requires_explicit_override() -> None:
    """An unaudited number cannot support a deterministic conclusion by default."""

    evidence = QuantEvidence(**{**_evidence().__dict__, "audit_passed": False})
    with pytest.raises(EvidenceValidationError):
        validate_quant_claims([_claim()], [evidence])

    result = validate_quant_claims([_claim()], [evidence], require_audit_passed=False)
    assert result.valid
    assert result.warnings
