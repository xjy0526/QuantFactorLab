"""Path and output-directory utilities."""

from __future__ import annotations

from pathlib import Path

from quantfactorlab.config import Config, _resolve_project_path
from quantfactorlab.config import ensure_output_dirs as _ensure_output_dirs


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a path against the repository root using baseline semantics."""

    return _resolve_project_path(path_value)


def ensure_output_dirs(config: Config) -> None:
    """Create the unchanged output directory structure."""

    _ensure_output_dirs(config)


__all__ = ["ensure_output_dirs", "resolve_project_path"]
