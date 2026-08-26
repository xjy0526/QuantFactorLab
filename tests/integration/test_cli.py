"""Subprocess checks for legacy and module CLI entry points."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run_help(command: list[str]) -> subprocess.CompletedProcess[str]:
    """Run one help command with the src-layout package on PYTHONPATH."""

    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src") + (os.pathsep + existing if existing else "")
    return subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_legacy_code_entrypoint_help() -> None:
    """The historical ``python code.py --help`` command remains available."""

    result = _run_help([sys.executable, "code.py", "--help"])
    assert result.returncode == 0
    assert "--strict-data-range" in result.stdout
    assert "backward-compatible entry point" in result.stderr


def test_module_entrypoint_help() -> None:
    """The canonical ``python -m quantfactorlab --help`` command is available."""

    result = _run_help([sys.executable, "-m", "quantfactorlab", "--help"])
    assert result.returncode == 0
    assert "--config" in result.stdout
    assert "--auto-download-tushare" in result.stdout
