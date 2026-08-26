"""Optional integration smoke test for every Streamlit workbench page."""

from __future__ import annotations

from pathlib import Path

import pytest


streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest


def test_all_workbench_pages_render_from_demo_artifacts() -> None:
    """Render every page against the public Demo run without exceptions."""

    project_root = Path(__file__).resolve().parents[2]
    pages = [project_root / "app" / "Home.py", *sorted((project_root / "app" / "pages").glob("*.py"))]

    for page in pages:
        result = AppTest.from_file(str(page), default_timeout=30).run()
        assert not result.exception, f"{page.name}: {[item.value for item in result.exception]}"
