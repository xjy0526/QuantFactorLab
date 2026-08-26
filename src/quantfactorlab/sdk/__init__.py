"""Public SDK for auditable QuantFactorLab research operations."""

from quantfactorlab.sdk.client import (
    QuantFactorLabSDK,
    analyze_portfolio_exposure,
    evaluate_factor,
    get_default_sdk,
    get_factor_catalog,
    get_run_evidence,
    run_backtest,
    score_universe,
)
from quantfactorlab.sdk.contracts import QuantEvidence, SDKResult
from quantfactorlab.sdk.evidence import EvidenceValidationResult, QuantClaim, validate_quant_claims

__all__ = [
    "EvidenceValidationResult",
    "QuantClaim",
    "QuantEvidence",
    "QuantFactorLabSDK",
    "SDKResult",
    "analyze_portfolio_exposure",
    "evaluate_factor",
    "get_default_sdk",
    "get_factor_catalog",
    "get_run_evidence",
    "run_backtest",
    "score_universe",
    "validate_quant_claims",
]
