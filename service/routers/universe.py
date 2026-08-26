"""Synthetic Demo universe scoring endpoint."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from quantfactorlab.sdk import QuantFactorLabSDK
from service.dependencies import get_sdk
from service.schemas import SDKResponse, UniverseScoreRequest


router = APIRouter(prefix="/api/v1/universe", tags=["universe"])


@router.post("/score", response_model=SDKResponse)
def score_universe(
    request: UniverseScoreRequest,
    sdk: Annotated[QuantFactorLabSDK, Depends(get_sdk)],
) -> SDKResponse:
    """Score selected synthetic securities without returning market observations."""

    result = sdk.score_universe(
        request.factors,
        run_id=request.run_id,
        as_of_date=request.as_of_date,
        codes=request.codes,
        max_results=request.max_results,
    )
    return SDKResponse.from_sdk(result)
