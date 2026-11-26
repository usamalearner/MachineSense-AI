"""Writes README.md using the saved results so the numbers always match the report and slides."""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import MET_DIR

S = json.load(open(MET_DIR / "summary.json"))
R = pd.read_csv(MET_DIR / "model_comparison.csv")
FT = pd.read_csv(MET_DIR / "failure_type_metrics.csv")
IMP = pd.read_csv(MET_DIR / "shap_importance.csv", index_col=0)["mean_abs_shap"].sort_values(ascending=False)
M = S["test_metrics_tuned_threshold"]


def md_table(df):
    h = "| " + " | ".join(df.columns) + " |\n|" + "|".join("---" for _ in df.columns) + "|\n"
    return h + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.values)


t = R[["model", "cv_pr_auc", "test_precision", "test_recall", "test_f1", "test_roc_auc", "test_pr_auc"]].round(3)
t.columns = ["Model", "CV PR-AUC", "Test precision", "Test recall", "Test F1", "Test ROC-AUC", "Test PR-AUC"]
t = t.sort_values("CV PR-AUC", ascending=False)
f = FT[["label", "name", "positives_test", "precision", "recall", "f1"]].round(3)
f.columns = ["Label", "Failure mode", "Test positives", "Precision", "Recall", "F1"]
top = ", ".join(f"{k} ({v:.3f})" for k, v in IMP.head(5).items())

txt = f"""# MachineSense AI: Explainable Industrial Machine Failure Prediction

**Student:** Syed Usama Ali  |  **Trainee ID:** TRN-2026-002601

MachineSense AI predicts whether an industrial machine is likely to fail from a few sensor readings, tells you which kind of failure is probable, and explains why. It comes with a Streamlit app, four notebooks, a research-style report and a five-minute presentation.

![Overview page of the app](screenshots/01_overview.png)

## Problem statement

Predict whether a machine will fail on a given run, for the maintenance team of a factory, using the product type, air temperature, process temperature, rotational speed, torque and tool wear, so that the maintenance engineer can decide which machines to inspect before an unexpected breakdown.

## Objectives

1. Predict the probability that a machine fails.
2. Estimate which failure mode is likely (TWF, HDF, PWF, OSF, RNF).
3. Compare six algorithms against a dummy baseline.
4. Find which operating parameters matter most.
5. Explain the model with SHAP.
6. Provide an interactive app that uses the trained models.
7. Document everything so it can be reproduced.

## Dataset

- **Name:** AI4I 2020 Predictive Maintenance Dataset (S. Matzka), UCI Machine Learning Repository, DOI 10.24432/C5HS5C. It is also listed on Kaggle: https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification
- **Size:** {S['n_rows']:,} rows, 14 columns, no missing values, no duplicates.
- **Label:** `Machine failure` (0 or 1). {S['failures_total']} failures ({S['failures_total'] / S['n_rows']:.1%}).
- **Inputs:** Type (L/M/H), air temperature [K], process temperature [K], rotational speed [rpm], torque [Nm], tool wear [min].
- **Not used as inputs:** UDI and Product ID (identifiers), and the failure labels TWF, HDF, PWF, OSF, RNF (they are only known after a failure, so using them would be leakage).
- **Important:** the data is **synthetic**. Results show the method works on a controlled benchmark, not how it would do in a real plant.

The raw file is in `data/raw/`. I used the original UCI file because it contains the five failure-type columns.

## Methods

- One 80/20 split, stratified on the label, `random_state=42` ({S['n_train']:,} train / {S['n_test']:,} test rows).
- Everything (feature creation, scaling, one-hot encoding) is inside a scikit-learn `Pipeline`, fitted on training data only. There is no SMOTE: class imbalance is handled with class weights.
- Three extra features: temperature difference, mechanical power, wear x torque.
- Six models plus a dummy baseline, 5-fold stratified cross-validation on the training set.
- The three best were tuned with `RandomizedSearchCV`. The final model was picked **only from cross-validated PR-AUC**; the test set was used once, for reporting.
- The decision threshold ({S['decision_threshold']:.2f}) maximises F1 on out-of-fold training predictions.

## Results

Cross-validation columns come from the training set; test columns come from the untouched 2,000-row test set (threshold 0.5).

{md_table(t)}

![Model comparison](results/figures/fig11_model_comparison.png)

**Final model: {S['selected_model']}.** It had the best cross-validated PR-AUC. On the test set (threshold {S['decision_threshold']:.2f}) it reaches recall {M['recall']:.1%}, precision {M['precision']:.1%}, F1 {M['f1']:.3f}, ROC-AUC {M['roc_auc']:.3f} and PR-AUC {M['pr_auc']:.3f}: {M['tp']} of {S['failures_test']} failures found, {M['fp']} false alarms, {M['fn']} missed. The dummy baseline finds none.

Honest note: the top three tree models are close, the test set only has {S['failures_test']} failures, so small differences between them are not decisive.

### Failure type classification (secondary task)

One binary Random Forest per label, because modes can overlap.

{md_table(f)}

Heat dissipation, power and overstrain failures are predicted well. Tool wear and random failures have too few examples and low scores, so no reliable performance is claimed for them. Micro-F1 {S['failure_type_overall']['micro_f1']:.3f}, macro-F1 {S['failure_type_overall']['macro_f1']:.3f}, Hamming loss {S['failure_type_overall']['hamming_loss']:.3f}. These labels come from a synthetic dataset and are not verified diagnoses.

## EDA highlights

| | |
|---|---|
| ![Target](results/figures/fig01_target_distribution.png) | ![Torque vs speed](results/figures/fig07_torque_vs_speed.png) |
| Only 3.4% of rows are failures. | Failures sit at low speed with high torque. |
| ![Tool wear](results/figures/fig08_tool_wear.png) | ![Correlation](results/figures/fig05_correlation.png) |
| Failure rate jumps after 200 min of tool wear. | Linear correlations with failure are weak. |

More figures are in `results/figures/` (PNG at 300 DPI, many also as PDF).

## Explainable AI (SHAP)

Top features by mean |SHAP|: {top}. Higher tool wear and torque push the failure score up; low rotational speed does too. SHAP explains how the **model** behaves. It does not prove physical cause, and the data is synthetic.

![SHAP beeswarm](results/figures/fig16_shap_beeswarm.png)

## The app: project running

Run it with `streamlit run app.py`. The pages below are real screenshots of the app running on this machine (taken with `tests/take_screenshots.py`).

**Failure prediction** (example: 1300 rpm, 62 Nm, 215 min tool wear)

![Prediction](screenshots/02b_failure_prediction_high_risk.png)

**Failure type analysis**

![Failure types](screenshots/03_failure_types.png)

**Model comparison**

![Model comparison page](screenshots/04_model_comparison.png)

**Explainable AI**

![XAI page](screenshots/05_explainable_ai.png)

**Dataset analytics**

![Dataset analytics](screenshots/06_dataset_analytics.png)

## Installation

```bash
git clone https://github.com/usamalearner/MachineSense-AI.git
cd MachineSense-AI
python -m venv .venv
.venv\\Scripts\\activate        # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

## How to run

```bash
python -m src.train              # trains all models, writes results/metrics and models/
python -m src.figures            # EDA and model figures
python -m src.explainability     # SHAP figures
streamlit run app.py             # the app
python -m pytest -q              # automated tests
```

The notebooks in `notebooks/` are already executed. `notebooks/Syed_Usama_Ali_ML_Project.ipynb` is the standalone Module 3 submission notebook (it downloads the data itself if needed).

## Project structure

```
app.py                      Streamlit app
src/                        common.py, train.py, evaluate.py, predict.py, figures.py, explainability.py
notebooks/                  01 EDA, 02 preprocessing, 03 models, 04 SHAP, plus the submission notebook
models/                     final binary model and the five failure-type models
results/                    figures/, metrics/ (csv + json), experiment_results/
reports/                    research report (PDF and DOCX)
presentations/              slides (PPTX, PDF) and the speaking script
tests/                      pytest tests for data, models, predictions and the app
tools/                      scripts that build the notebooks, report, slides and this README
screenshots/                screenshots of the running app
data/                       raw/ processed/ external/
```

## Dependencies

Python 3.11+ (developed on 3.13), scikit-learn, XGBoost, LightGBM, SHAP, pandas, NumPy, Matplotlib, Seaborn, Plotly, Streamlit. See `requirements.txt`.

## Limitations

- The dataset is synthetic, so real-world performance is unknown.
- Only {S['failures_total']} failures ({S['failures_test']} in the test set), so metrics are uncertain.
- Tool-wear and random failure modes cannot be predicted reliably.
- Probabilities are not calibrated. The risk bands in the app are project choices, not safety standards.
- The app is not connected to any real machine, and no downtime savings were measured.

## Future improvements

Validate on real plant data, calibrate probabilities, set thresholds from real inspection and downtime costs, use time-series data for remaining useful life, and collect more examples of rare failure modes.

## Reference

S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications," 3rd Int. Conf. on Artificial Intelligence for Industries (AI4I), 2020, pp. 69-74.

Licence: MIT.
"""
(ROOT / "README.md").write_text(txt, encoding="utf-8")
print("README written")
