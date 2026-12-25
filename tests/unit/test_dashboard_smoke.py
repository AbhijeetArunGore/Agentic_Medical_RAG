"""Headless Streamlit AppTest smoke test covering app/dashboard.py rendering."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

DASHBOARD_PATH = Path(__file__).resolve().parent.parent.parent / "app" / "dashboard.py"


def test_dashboard_renders_without_exceptions():
    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=30)
    at.run()
    assert not at.exception, f"Dashboard raised exception on load: {at.exception}"
    assert len(at.tabs) == 3
