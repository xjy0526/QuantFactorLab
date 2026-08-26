"""Tests for the public-release audit's privacy boundary."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "public_release_check.py"
SPEC = importlib.util.spec_from_file_location("public_release_check", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_secret_finding_never_contains_secret_value() -> None:
    """A detected credential is reported without echoing the sensitive value."""

    sensitive_value = "actual-token-value-123456"  # public-release-check: allow
    findings = MODULE._line_findings(  # public-release-check: allow
        f'tushare_token = "{sensitive_value}"', "config.py:1"
    )

    assert any(finding.category == "credential_assignment" for finding in findings)
    assert all(sensitive_value not in str(finding) for finding in findings)


def test_documented_token_placeholder_is_allowed() -> None:
    """README command placeholders must not be reported as real credentials."""

    findings = MODULE._line_findings('tushare_token = "YOUR_TOKEN"', "README.md:1")

    assert not any(finding.category == "credential_assignment" for finding in findings)


def test_missing_software_license_requires_review(tmp_path: Path) -> None:
    """A public candidate set without a software license must be reviewed."""

    readme = tmp_path / "README.md"
    readme.write_text("# Public project\n", encoding="utf-8")
    findings = MODULE.scan_candidate_files(tmp_path, [readme], large_binary_mb=10)

    assert any(finding.category == "software_license" for finding in findings)

    license_file = tmp_path / "LICENSE"
    license_file.write_text("Example license\n", encoding="utf-8")
    findings = MODULE.scan_candidate_files(tmp_path, [readme, license_file], large_binary_mb=10)

    assert not any(finding.category == "software_license" for finding in findings)
