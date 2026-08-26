"""Run metadata and evidence endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from quantfactorlab.sdk import QuantFactorLabSDK, validate_quant_claims
from service.dependencies import get_sdk
from service.schemas import EvidenceValidationRequest, EvidenceValidationResponse, SDKResponse


router = APIRouter(prefix="/api/v1", tags=["runs and evidence"])


@router.get("/runs/{run_id}", response_model=SDKResponse)
def get_run_record(
    run_id: str,
    sdk: Annotated[QuantFactorLabSDK, Depends(get_sdk)],
) -> SDKResponse:
    """Return sanitized run metadata and its evidence index."""

    return SDKResponse.from_sdk(sdk.get_run_evidence(run_id))


@router.get("/runs/{run_id}/evidence", response_model=SDKResponse)
def get_run_evidence(
    run_id: str,
    sdk: Annotated[QuantFactorLabSDK, Depends(get_sdk)],
) -> SDKResponse:
    """Return QuantEvidence objects without raw market data or server paths."""

    return SDKResponse.from_sdk(sdk.get_run_evidence(run_id))


@router.post("/evidence/validate", response_model=EvidenceValidationResponse)
def validate_evidence(
    request: EvidenceValidationRequest,
    sdk: Annotated[QuantFactorLabSDK, Depends(get_sdk)],
) -> EvidenceValidationResponse:
    """Reject report numbers whose value or research context differs from evidence."""

    run_result = sdk.get_run_evidence(request.run_id)
    result = validate_quant_claims(
        [claim.to_domain() for claim in request.claims],
        run_result.evidence,
        require_audit_passed=request.require_audit_passed,
    )
    return EvidenceValidationResponse(
        valid=result.valid,
        matched_claims=result.matched_claims,
        warnings=list(result.warnings),
    )
