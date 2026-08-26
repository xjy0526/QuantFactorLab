"""Health endpoint."""

from fastapi import APIRouter

from service.schemas import HealthResponse


router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report service availability and the v1 synchronous execution limit."""

    return HealthResponse(
        status="ok",
        service="QuantFactorLab",
        api_version="v1",
        execution_mode="artifact queries plus synchronous synthetic-demo analytics",
        openapi_url="/docs",
    )
