"""Smoke tests verifying every Streamlit dashboard page renders cleanly."""

import pytest
from streamlit.testing.v1 import AppTest

from raopa.config import PROJECT_ROOT

APP_PATH = str(PROJECT_ROOT / "app" / "dashboard.py")

PAGES = [
    "Overview",
    "Performance",
    "Risk Control",
    "Decisions & Context",
    "Hypothesis Tests",
    "Regimes & Sensitivity",
]


@pytest.mark.parametrize("page_name", PAGES)
def test_dashboard_page_renders_without_exception(page_name: str):
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception
    at.sidebar.radio[0].set_value(page_name).run()
    assert not at.exception
    assert len(at.header) >= 1
