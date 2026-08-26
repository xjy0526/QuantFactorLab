"""Errors raised by the stable SDK boundary."""

from __future__ import annotations

from quantfactorlab.exceptions import QuantFactorLabError


class SDKError(QuantFactorLabError):
    """Base class for errors safe to translate into API responses."""


class FactorNotFoundError(SDKError, KeyError):
    """Raised when a caller requests an unknown registered factor."""


class RunNotFoundError(SDKError, FileNotFoundError):
    """Raised when an artifact run identifier does not exist."""


class MissingEvidenceError(SDKError, ValueError):
    """Raised when a run lacks data required for the requested operation."""


class UnsupportedSDKOperationError(SDKError, ValueError):
    """Raised when an operation is outside the deliberately narrow SDK scope."""


class EvidenceValidationError(SDKError, ValueError):
    """Raised when one or more report claims are not supported by evidence."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = tuple(errors)
        super().__init__("证据校验失败: " + "; ".join(errors))


__all__ = [
    "EvidenceValidationError",
    "FactorNotFoundError",
    "MissingEvidenceError",
    "RunNotFoundError",
    "SDKError",
    "UnsupportedSDKOperationError",
]
