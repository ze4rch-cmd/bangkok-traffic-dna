# Smoke test: every dashboard page runs without an error (needs the processed data).
#   python -m pytest tests/test_dashboard.py -q
import pytest
from streamlit.testing.v1 import AppTest

import dashboard_pages

PAGES = ["overview", "traffic_conditions", "weather", "day_of_week", "holidays", "surroundings", "combined",
         "data_quality"]


def test_app_starts():
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    assert hasattr(dashboard_pages, page)
    at = AppTest.from_string(f"import dashboard_pages\ndashboard_pages.{page}()", default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
