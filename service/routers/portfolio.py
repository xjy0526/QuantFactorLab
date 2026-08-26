"""Portfolio factor-exposure endpoint."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from quantfactorlab.sdk import QuantFactorLabSDK
from service.dependencies import get_sdk
from service.schemas import PortfolioExposureRequest, SDKResponse


router = APIRouter(prefix="/api/v1/portfolio", tags=["portfolio"])


@router.post("/exposure", response_model=SDKResponse)
def analyze_portfolio_exposure(
    request: PortfolioExposureRequest,
    sdk: Annotated[QuantFactorLabSDK, Depends(get_sdk)],
) -> SDKResponse:
    """Calculate deterministic weighted factor exposure for supplied holdings."""

    codes = [item.code for item in request.holdings]
    if len(codes) != len(set(codes)):
        raise HTTPException(status_code=422, detail="holdings 中存在重复 code；请先明确聚合权重。")
    holdings = {item.code: item.weight for item in request.holdings}
    result = sdk.analyze_portfolio_exposure(
        holdings,
        request.factors,
        run_id=request.run_id,
        as_of_date=request.as_of_date,
    )
    return SDKResponse.from_sdk(result)
