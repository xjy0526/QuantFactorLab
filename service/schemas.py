"""Pydantic request and response schemas for the public v1 API."""

from __future__ import annotations

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field

from quantfactorlab.sdk import QuantClaim, SDKResult


class QuantEvidenceSchema(BaseModel):
    """Serializable evidence object consumed by PortfolioPilot."""

    metric_name: str
    metric_value: Union[float, int]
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
    caveats: list[str] = Field(default_factory=list)


class SDKResponse(BaseModel):
    """Common response envelope returned by every research endpoint."""

    operation: str
    run_id: str
    data_start: str
    data_end: str
    universe: str
    factors: list[str]
    results: dict[str, Any]
    metric_definitions: dict[str, str]
    config: dict[str, Any]
    evidence_files: list[str]
    audit_status: dict[str, Any]
    warnings: list[str]
    is_real_data: bool
    demo_only: bool
    evidence: list[QuantEvidenceSchema] = Field(default_factory=list)

    @classmethod
    def from_sdk(cls, result: SDKResult) -> "SDKResponse":
        """Build a validated API response from the shared SDK contract."""

        return cls(**result.to_dict())


class FactorEvaluateRequest(BaseModel):
    """Request one frozen single-factor evaluation."""

    run_id: str = "demo-showcase"
    factor_name: str


class UniverseScoreRequest(BaseModel):
    """Request a synchronous synthetic-universe score snapshot."""

    run_id: str = "demo-showcase"
    factors: list[str] = Field(min_length=1)
    as_of_date: Optional[str] = None
    codes: Optional[list[str]] = None
    max_results: int = Field(default=100, ge=1, le=1000)


class HoldingSchema(BaseModel):
    """One long-only portfolio holding supplied by PortfolioPilot."""

    code: str
    weight: float = Field(ge=0)


class PortfolioExposureRequest(BaseModel):
    """Request weighted factor exposure for a supplied portfolio."""

    run_id: str = "demo-showcase"
    holdings: list[HoldingSchema] = Field(min_length=1)
    factors: list[str] = Field(min_length=1)
    as_of_date: Optional[str] = None


class BacktestRequest(BaseModel):
    """Request a synchronous Demo backtest using the existing engine."""

    run_id: str = "demo-showcase"
    factor_name: str
    mode: Literal["realistic"] = "realistic"
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    commission_bps: float = Field(default=5.0, ge=0)
    slippage_bps: float = Field(default=5.0, ge=0)
    stamp_duty_bps: float = Field(default=10.0, ge=0)
    rebalance_frequency: Literal["daily", "weekly", "monthly"] = "daily"


class QuantClaimSchema(BaseModel):
    """Structured claim to validate before an LLM uses a numeric conclusion."""

    metric_name: str
    metric_value: Union[float, int]
    unit: str
    data_start: str
    data_end: str
    universe: str
    benchmark: str
    cost_assumption: str
    source_run_id: str

    def to_domain(self) -> QuantClaim:
        """Convert the API schema into the deterministic domain contract."""

        return QuantClaim(**self.model_dump())


class EvidenceValidationRequest(BaseModel):
    """Validate structured claims against one run's QuantEvidence."""

    run_id: str
    claims: list[QuantClaimSchema] = Field(min_length=1)
    require_audit_passed: bool = True


class EvidenceValidationResponse(BaseModel):
    """Successful numeric-consistency validation response."""

    valid: bool
    matched_claims: int
    warnings: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Service health and execution-boundary response."""

    status: Literal["ok"]
    service: str
    api_version: str
    execution_mode: str
    openapi_url: str


__all__ = [
    "BacktestRequest",
    "EvidenceValidationRequest",
    "EvidenceValidationResponse",
    "FactorEvaluateRequest",
    "HealthResponse",
    "HoldingSchema",
    "PortfolioExposureRequest",
    "QuantClaimSchema",
    "QuantEvidenceSchema",
    "SDKResponse",
    "UniverseScoreRequest",
]
