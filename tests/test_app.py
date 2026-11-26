import pytest
from streamlit.testing.v1 import AppTest

from pathlib import Path
APP = Path(__file__).resolve().parents[1] / "app.py"
PAGES = ["Overview", "Failure Prediction", "Failure Type Analysis", "Model Comparison", "Explainable AI", "Dataset Analytics"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(page):
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception


def test_prediction_flow():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    at.sidebar.radio[0].set_value("Failure Prediction").run()
    at.button[0].click().run()
    assert not at.exception
