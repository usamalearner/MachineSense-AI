"""Capture screenshots of the running app (needs: streamlit run app.py --server.port 8599).
Usage: python tests/take_screenshots.py
"""
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "screenshots"
OUT.mkdir(exist_ok=True)
URL = "http://localhost:8599"
PAGES = [("01_overview", "Overview"), ("03_failure_types", "Failure Type Analysis"),
         ("04_model_comparison", "Model Comparison"), ("05_explainable_ai", "Explainable AI"),
         ("06_dataset_analytics", "Dataset Analytics")]

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1500, "height": 950})
    pg.goto(URL); pg.wait_for_selector("text=MachineSense AI | Intelligent", timeout=60000); pg.wait_for_timeout(4000)

    def go(label):
        pg.locator("section[data-testid='stSidebar'] label", has_text=label).first.click()
        pg.wait_for_timeout(4500)

    def shot(name):
        pg.screenshot(path=str(OUT / f"{name}.png"), full_page=False)
        print("saved", name)

    shot("01_overview")
    go("Failure Prediction")
    pg.get_by_role("button", name="Predict failure risk").click(); pg.wait_for_timeout(5000)
    shot("02_failure_prediction_default")
    # a risky example: low speed, high torque, heavy wear
    for label, val in [("Rotational speed [rpm]", "1300"), ("Torque [Nm]", "62"), ("Tool wear [min]", "215")]:
        f = pg.get_by_label(label); f.fill(val); f.press("Enter"); pg.wait_for_timeout(300)
    pg.get_by_role("button", name="Predict failure risk").click(); pg.wait_for_timeout(5000)
    pg.mouse.wheel(0, 250); pg.wait_for_timeout(500)
    shot("02b_failure_prediction_high_risk")
    for name, label in PAGES[1:]:
        go(label); shot(name)
    b.close()
