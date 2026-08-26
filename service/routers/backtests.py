"""Synchronous synthetic Demo backtest endpoint."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from quantfactorlab.sdk import QuantFactorLabSDK
from service.dependencies import get_sdk
from service.schemas import BacktestRequest, SDKResponse


router = APIRouter(prefix="/api/v1/backtests", tags=["backtests"])


@router.post("", response_model=SDKResponse)
def run_backtest(
    request: BacktestRequest,
    sdk: Annotated[QuantFactorLabSDK, Depends(get_sdk)],
) -> SDKResponse:
    """Run the existing realistic engine synchronously on synthetic Demo data."""

    result = sdk.run_backtest(
        request.factor_name,
        run_id=request.run_id,
        start_date=request.start_date,
        end_date=request.end_date,
        commission_bps=request.commission_bps,
        slippage_bps=request.slippage_bps,
        stamp_duty_bps=request.stamp_duty_bps,
        rebalance_frequency=request.rebalance_frequency,
    )
    return SDKResponse.from_sdk(result)
