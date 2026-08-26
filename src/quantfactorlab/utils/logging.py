"""Logging configuration utilities."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from quantfactorlab.config import Config
from quantfactorlab.config import setup_logging as _setup_logging


_SECRET_ASSIGNMENT = re.compile(r"(?i)\b(token|api[_-]?key|secret|password)\b\s*[:=]\s*([^\s,;]+)")


class SecretRedactionFilter(logging.Filter):
    """Redact configured credentials and common secret assignments."""

    def __init__(self, secrets: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.secrets = tuple(secret for secret in secrets if secret)

    def filter(self, record: logging.LogRecord) -> bool:
        """Replace sensitive values before any handler renders the record."""

        message = record.getMessage()
        for secret in self.secrets:
            message = message.replace(secret, "<REDACTED>")
        message = _SECRET_ASSIGNMENT.sub(lambda match: f"{match.group(1)}=<REDACTED>", message)
        record.msg = message
        record.args = ()
        return True


def setup_logging(config: Config) -> logging.Logger:
    """Create console/file logging with credential redaction."""

    logger = _setup_logging(config)
    secrets = (str(config.tushare_token),) if config.tushare_token else ()
    for handler in logger.handlers:
        handler.addFilter(SecretRedactionFilter(secrets))
    return logger


def log_pipeline_event(
    logger: logging.Logger,
    *,
    run_id: str,
    pipeline_stage: str,
    status: str,
    elapsed_seconds: float | None = None,
    rows: int | None = None,
    columns: int | None = None,
    error_type: str | None = None,
    fallback_status: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Write one machine-readable pipeline event to the normal run log."""

    payload: dict[str, Any] = {
        "run_id": run_id,
        "pipeline_stage": pipeline_stage,
        "status": status,
        "elapsed_seconds": elapsed_seconds,
        "rows": rows,
        "columns": columns,
        "error_type": error_type,
        "fallback_status": fallback_status,
    }
    if details:
        payload["details"] = details
    logger.info("PIPELINE_EVENT %s", json.dumps(payload, ensure_ascii=False, sort_keys=True))


__all__ = ["SecretRedactionFilter", "log_pipeline_event", "setup_logging"]
