# MachineSense AI: Explainable Industrial Machine Failure Prediction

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
- **Size:** 10,000 rows, 14 columns, no missing values, no duplicates.
- **Label:** `Machine failure` (0 or 1). 339 failures (3.4%).
- **Inputs:** Type (L/M/H), air temperature [K], process temperature [K], rotational speed [rpm], torque [Nm], tool wear [min].
- **Not used as inputs:** UDI and Product ID (identifiers), and the failure labels TWF, HDF, PWF, OSF, RNF (they are only known after a failure, so using them would be leakage).
- **Important:** the data is **synthetic**. Results show the method works on a controlled benchmark, not how it would do in a real plant.

The raw file is in `data/raw/`. I used the original UCI file because it contains the five failure-type columns.

## Methods

- One 80/20 split, stratified on the label, `random_state=42` (8,000 train / 2,000 test rows).
- Everything (feature creation, scaling, one-hot encoding) is inside a scikit-learn `Pipeline`, fitted on training data only. There is no SMOTE: class imbalance is handled with class weights.
- Three extra features: temperature difference, mechanical power, wear x torque.
- Six models plus a dummy baseline, 5-fold stratified cross-validation on the training set.
- The three best were tuned with `RandomizedSearchCV`. The final model was picked **only from cross-validated PR-AUC**; the test set was used once, for reporting.
- The decision threshold (0.48) maximises F1 on out-of-fold training predictions.

## Results

Cross-validation columns come from the training set; test columns come from the untouched 2,000-row test set (threshold 0.5).

| Model | CV PR-AUC | Test precision | Test recall | Test F1 | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|---|---|
| Random Forest (tuned) | 0.9 | 0.949 | 0.824 | 0.882 | 0.983 | 0.886 |
| Random Forest | 0.891 | 0.963 | 0.765 | 0.852 | 0.972 | 0.878 |
| LightGBM (tuned) | 0.875 | 0.784 | 0.853 | 0.817 | 0.985 | 0.898 |
| LightGBM | 0.87 | 0.826 | 0.838 | 0.832 | 0.987 | 0.899 |
| XGBoost (tuned) | 0.87 | 0.709 | 0.824 | 0.762 | 0.984 | 0.881 |
| XGBoost | 0.863 | 0.718 | 0.824 | 0.767 | 0.986 | 0.888 |
| Decision Tree | 0.791 | 0.389 | 0.824 | 0.528 | 0.857 | 0.768 |
| SVM (RBF) | 0.682 | 0.702 | 0.485 | 0.574 | 0.972 | 0.635 |
| Logistic Regression | 0.459 | 0.179 | 0.882 | 0.298 | 0.939 | 0.43 |
| Dummy baseline | 0.034 | 0.0 | 0.0 | 0.0 | 0.5 | 0.034 |

![Model comparison](results/figures/fig11_model_comparison.png)

**Final model: Random Forest (tuned).** It had the best cross-validated PR-AUC. On the test set (threshold 0.48) it reaches recall 83.8%, precision 89.1%, F1 0.864, ROC-AUC 0.983 and PR-AUC 0.886: 57 of 68 failures found, 7 false alarms, 11 missed. The dummy baseline finds none.

Honest note: the top three tree models are close, the test set only has 68 failures, so small differences between them are not decisive.

### Failure type classification (secondary task)

One binary Random Forest per label, because modes can overlap.

| Label | Failure mode | Test positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| TWF | Tool wear failure | 10 | 0.062 | 0.5 | 0.11 |
| HDF | Heat dissipation failure | 29 | 0.906 | 1.0 | 0.951 |
| PWF | Power failure | 13 | 1.0 | 1.0 | 1.0 |
| OSF | Overstrain failure | 16 | 1.0 | 1.0 | 1.0 |
| RNF | Random failure | 4 | 0.125 | 0.5 | 0.2 |

Heat dissipation, power and overstrain failures are predicted well. Tool wear and random failures have too few examples and low scores, so no reliable performance is claimed for them. Micro-F1 0.565, macro-F1 0.652, Hamming loss 0.010. These labels come from a synthetic dataset and are not verified diagnoses.

## EDA highlights

| | |
|---|---|
| ![Target](results/figures/fig01_target_distribution.png) | ![Torque vs speed](results/figures/fig07_torque_vs_speed.png) |
| Only 3.4% of rows are failures. | Failures sit at low speed with high torque. |
| ![Tool wear](results/figures/fig08_tool_wear.png) | ![Correlation](results/figures/fig05_correlation.png) |
| Failure rate jumps after 200 min of tool wear. | Linear correlations with failure are weak. |

More figures are in `results/figures/` (PNG at 300 DPI, many also as PDF).

## Explainable AI (SHAP)

Top features by mean |SHAP|: Rotational speed [rpm] (0.111), Power [W] (0.108), Tool wear [min] (0.072), Wear x Torque (0.071), Torque [Nm] (0.070). Higher tool wear and torque push the failure score up; low rotational speed does too. SHAP explains how the **model** behaves. It does not prove physical cause, and the data is synthetic.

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
.venv\Scripts\activate        # Windows  (Linux/Mac: source .venv/bin/activate)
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
- Only 339 failures (68 in the test set), so metrics are uncertain.
- Tool-wear and random failure modes cannot be predicted reliably.
- Probabilities are not calibrated. The risk bands in the app are project choices, not safety standards.
- The app is not connected to any real machine, and no downtime savings were measured.

## Future improvements

Validate on real plant data, calibrate probabilities, set thresholds from real inspection and downtime costs, use time-series data for remaining useful life, and collect more examples of rare failure modes.

## Reference

S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications," 3rd Int. Conf. on Artificial Intelligence for Industries (AI4I), 2020, pp. 69-74.

Licence: MIT.
