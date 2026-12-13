"""Smoke tests: every dashboard page renders without raising."""

import pytest
from streamlit.testing.v1 import AppTest

from raopa.config import PROJECT_ROOT

APP_PATH = str(PROJECT_ROOT / "app" / "dashboard.py")

PAGES = [
    "Summary",
    "Performance",
    "Risk control",
    "Decisions",
    "Hypothesis tests",
    "Regimes",
    "Sensitivity",
    "Development sandbox",
]


@pytest.mark.parametrize("page_name", PAGES)
def test_dashboard_page_renders_without_exception(page_name: str):
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception
    at.sidebar.radio[0].set_value(page_name).run()
    assert not at.exception, at.exception
    assert len(at.header) == 1
