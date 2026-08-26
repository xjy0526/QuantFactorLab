"""FastAPI application exposing the deterministic QuantFactorLab SDK."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from quantfactorlab.sdk.errors import (
    EvidenceValidationError,
    FactorNotFoundError,
    MissingEvidenceError,
    RunNotFoundError,
    SDKError,
    UnsupportedSDKOperationError,
)
from service.routers import backtests, factors, health, portfolio, runs, universe


app = FastAPI(
    title="QuantFactorLab API",
    description=(
        "Auditable factor, scoring, exposure, backtest, and evidence interfaces for PortfolioPilot. "
        "Security-level analytics are synchronous and synthetic-Demo-only in API v1."
    ),
    version="1.0.0",
)


def _message(exc: Exception) -> str:
    """Return an error message without KeyError's additional quote formatting."""

    return str(exc.args[0]) if exc.args else exc.__class__.__name__


@app.exception_handler(FactorNotFoundError)
async def factor_not_found(_: Request, exc: FactorNotFoundError) -> JSONResponse:
    """Translate unknown factors into a clear 404 response."""

    return JSONResponse(status_code=404, content={"error": "factor_not_found", "detail": _message(exc)})


@app.exception_handler(RunNotFoundError)
async def run_not_found(_: Request, exc: RunNotFoundError) -> JSONResponse:
    """Translate unknown run identifiers into a clear 404 response."""

    return JSONResponse(status_code=404, content={"error": "run_not_found", "detail": _message(exc)})


@app.exception_handler(EvidenceValidationError)
async def evidence_invalid(_: Request, exc: EvidenceValidationError) -> JSONResponse:
    """Return every deterministic evidence mismatch without inventing a fallback."""

    return JSONResponse(
        status_code=422,
        content={"error": "evidence_validation_failed", "detail": _message(exc), "mismatches": list(exc.errors)},
    )


@app.exception_handler(MissingEvidenceError)
async def evidence_missing(_: Request, exc: MissingEvidenceError) -> JSONResponse:
    """Reject operations whose required artifact or field is unavailable."""

    return JSONResponse(status_code=422, content={"error": "missing_evidence", "detail": _message(exc)})


@app.exception_handler(UnsupportedSDKOperationError)
async def operation_unsupported(_: Request, exc: UnsupportedSDKOperationError) -> JSONResponse:
    """Explain deliberate API v1 execution boundaries."""

    return JSONResponse(status_code=409, content={"error": "unsupported_operation", "detail": _message(exc)})


@app.exception_handler(SDKError)
async def sdk_error(_: Request, exc: SDKError) -> JSONResponse:
    """Translate remaining SDK domain failures without exposing server internals."""

    return JSONResponse(status_code=400, content={"error": "sdk_error", "detail": _message(exc)})


@app.exception_handler(ValueError)
async def invalid_request(_: Request, exc: ValueError) -> JSONResponse:
    """Translate deterministic date, weight, and configuration validation failures."""

    return JSONResponse(status_code=422, content={"error": "invalid_request", "detail": _message(exc)})


app.include_router(health.router)
app.include_router(factors.router)
app.include_router(universe.router)
app.include_router(portfolio.router)
app.include_router(backtests.router)
app.include_router(runs.router)
