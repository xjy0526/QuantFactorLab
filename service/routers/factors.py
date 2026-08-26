"""Factor catalog and evaluation endpoints."""

from __future__ import annotations

from typing import Annotated, Optional

from fastapi import APIRouter, Depends, Query

from quantfactorlab.sdk import QuantFactorLabSDK
from service.dependencies import get_sdk
from service.schemas import FactorEvaluateRequest, SDKResponse


router = APIRouter(prefix="/api/v1/factors", tags=["factors"])


@router.get("", response_model=SDKResponse)
def list_factors(
    sdk: Annotated[QuantFactorLabSDK, Depends(get_sdk)],
    run_id: str = "demo-showcase",
    category: Optional[str] = None,
    names: Annotated[Optional[list[str]], Query()] = None,
) -> SDKResponse:
    """List registered factors and their availability in a selected run."""

    return SDKResponse.from_sdk(sdk.get_factor_catalog(run_id=run_id, names=names, category=category))


@router.post("/evaluate", response_model=SDKResponse)
def evaluate_factor(
    request: FactorEvaluateRequest,
    sdk: Annotated[QuantFactorLabSDK, Depends(get_sdk)],
) -> SDKResponse:
    """Return the stored training/validation evaluation for one factor."""

    return SDKResponse.from_sdk(sdk.evaluate_factor(request.factor_name, run_id=request.run_id))
