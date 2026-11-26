"""Builds notebooks 01-04 for the full MachineSense AI project. Run from the repo root."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETUP = """
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "..")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display
from src.common import *
set_style()
pd.set_option("display.width", 160)
df = load_raw()
"""


def build(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(t.strip()) if k == "md" else nbf.v4.new_code_cell(t.strip()) for k, t in cells]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbf.write(nb, ROOT / "notebooks" / name)


def fig(name, caption):
    return ("code", f'display(Image(filename=str(FIG_DIR / "{name}.png"), width=760))\nprint("{caption}")')


# ---------------------------------------------------------------- 01 EDA
build("01_exploratory_data_analysis.ipynb", [
    ("md", "# 01. Exploratory data analysis\nSyed Usama Ali | MachineSense AI\n\nThis notebook looks at the AI4I 2020 data before any modelling. The figures are made by `src/figures.py` and saved to `results/figures/` at 300 DPI."),
    ("code", SETUP + "\nfrom src import figures as F\nF.set_style()"),
    ("md", "## 1. Dimensions, columns, types, first and last rows"),
    ("code", 'print("Shape:", df.shape)\nprint(df.dtypes)\ndisplay(df.head()); display(df.tail())'),
    ("md", "## 2. Missing values and duplicates\nThe file has no missing values and no duplicate rows, so no imputation is needed for this dataset (the pipeline still contains an imputer for safety)."),
    ("code", 'print(df.isna().sum()); print("Duplicates:", df.duplicated().sum(), "| Duplicate Product IDs:", df["Product ID"].duplicated().sum())'),
    ("md", "## 3. Statistical summary"),
    ("code", "df.describe().T.round(2)"),
    ("md", "## 4. Target and product type\nOnly 339 of 10,000 rows (3.39%) are failures. A model that always predicts 'no failure' is 96.6% accurate, so accuracy is not a useful score here. Low-quality (L) products fail most often (3.92%), then M (2.77%) and H (2.09%)."),
    ("code", "F.fig01_target(); plt.show(); F.fig02_type(); plt.show()"),
    ("md", "## 5. Feature distributions and outliers\nFailed machines tend to have higher torque and more tool wear. Rotational speed has 418 box-plot outliers and torque 69. These are real operating points, and many failures are among them, so I do **not** remove them."),
    ("code", "F.fig03_distributions(); plt.show(); F.fig04_outliers(); plt.show()"),
    ("md", "## 6. Correlations\nCorrelations with failure are weak: torque 0.19, tool wear 0.10, air temperature 0.08. Failure depends on combinations of variables, which suggests non-linear models and a few engineered features."),
    ("code", "F.fig05_corr(); plt.show()"),
    ("md", "## 7. Operating-condition plots\nFailures cluster at low speed with high torque and at very high torque. The jump in failure rate after 200 minutes of tool wear (about 15.5% against 2-3% before) is the strongest single-variable pattern."),
    ("code", "F.fig06_temp_speed(); plt.show(); F.fig07_torque_speed(); plt.show(); F.fig08_wear(); plt.show()"),
    ("code", 'd = df.copy(); d["band"] = pd.cut(d["Tool wear [min]"], [0,50,100,150,200,260], include_lowest=True)\nd.groupby("band", observed=True)["Machine failure"].agg(["count","sum","mean"]).round(3)'),
    ("md", "## 8. Failure modes\nThe five failure-mode labels can overlap (24 rows have two or more modes). Some labels are rare: RNF has 19 and TWF 46 positives. HDF 115, OSF 98 and PWF 95 are better represented. Also note 9 machine failures have no mode label at all."),
    ("code", 'F.fig09_failure_types(); plt.show()\nprint(df[FAIL_TYPES].sum())\nprint("Rows with 2+ modes:", int((df[FAIL_TYPES].sum(axis=1)>=2).sum()))'),
    ("md", "## 9. Pairwise relationships"),
    ("code", "F.fig10_pairplot(); plt.show()"),
    ("md", "## 10. What this means for modelling\n1. Heavy imbalance: use class weights, PR-AUC, recall and F1, and stratified splits.\n2. Weak linear correlation, clear interactions: try tree ensembles; add temperature difference, power and wear x torque.\n3. Keep the outliers.\n4. The failure-mode columns, the machine failure label and the identifiers must never be used as predictors of failure."),
])

# ---------------------------------------------------------------- 02 preprocessing
build("02_data_preprocessing.ipynb", [
    ("md", "# 02. Data preprocessing and feature engineering\nEvery choice below is also implemented in `src/common.py`, and the same code is used for training and in the app."),
    ("code", SETUP),
    ("md", "## Decisions\n1. **Identifiers removed:** UDI and Product ID carry no physical meaning.\n2. **Missing values:** none found. A median imputer is still part of the assignment notebook pipeline.\n3. **Duplicates:** none.\n4. **Encoding:** `Type` is one-hot encoded (H, L, M).\n5. **Scaling:** StandardScaler on numeric columns, fitted on training data only.\n6. **Outliers:** kept. Extreme torque/speed rows are often genuine failures.\n7. **Imbalance:** handled with class weights (`class_weight` / `scale_pos_weight`) inside each model. SMOTE is not used, so there is no synthetic data and no leakage risk.\n8. **Split:** 80/20, stratified on `Machine failure`, `random_state=42`."),
    ("code", 'X_tr, X_te, y_tr, y_te = split_data(df)\nprint("train", X_tr.shape, "test", X_te.shape)\nprint("failure rate train %.4f | test %.4f" % (y_tr.mean(), y_te.mean()))\nprint("Predictors:", list(X_tr.columns))\nassert not set(DROP + [TARGET] + FAIL_TYPES) & set(X_tr.columns), "leakage!"\nprint("No identifier, target or failure-mode column is used as a predictor.")'),
    ("md", "## Feature engineering\nThree features, all computed only from the five sensor readings:\n- **Temp difference [K]** = process - air temperature (heat dissipation)\n- **Power [W]** = torque x speed x 2 pi / 60 (mechanical power)\n- **Wear x Torque** = tool wear x torque (overstrain proxy)\n\nThese follow the failure descriptions published with the dataset. They help linear models most; trees can already learn such interactions."),
    ("code", "prep = make_preprocessor().fit(X_tr)\nXt = pd.DataFrame(prep.transform(X_tr), columns=feature_names(prep))\nprint('Processed shape:', Xt.shape)\ndisplay(Xt.describe().T.round(2))"),
    ("code", 'print("Scaler means come from training data only:")\nprint(dict(zip(BASE_NUM+ENG, prep.named_steps["columns"].named_transformers_["num"].mean_.round(2))))'),
    ("md", "The split is saved to `data/processed/train.csv` and `test.csv` by `src/train.py`. The raw file is never modified."),
])

# ---------------------------------------------------------------- 03 models
build("03_model_training_and_comparison.ipynb", [
    ("md", "# 03. Model training and comparison\nTraining code: `src/train.py` (run `python -m src.train`). This notebook reads the saved results, so every number here comes from that single run."),
    ("code", SETUP + '\nimport json\nfrom src import figures as F\nres = pd.read_csv(MET_DIR / "model_comparison.csv"); summ = json.load(open(MET_DIR / "summary.json"))'),
    ("md", "## Protocol\n- Same training split and same preprocessing pipeline for every model.\n- Dummy baseline (class prior) plus six algorithms: Logistic Regression, Decision Tree, Random Forest, SVM (RBF), XGBoost, LightGBM.\n- 5-fold stratified cross-validation on the training set only.\n- Class imbalance handled with class weights.\n- The three best models by CV PR-AUC were tuned with RandomizedSearchCV (15 settings each, scored by PR-AUC).\n- The **final model is selected on cross-validation scores only**. The test set is used just once, for reporting."),
    ("code", 'cols = ["model","cv_pr_auc","cv_recall","cv_f1","test_accuracy","test_precision","test_recall","test_f1","test_roc_auc","test_pr_auc","test_specificity","test_fpr","test_fnr","fit_seconds","predict_seconds"]\nres[cols].round(3)'),
    ("code", "F.fig11_model_comparison(); plt.show()"),
    ("md", "## How to read the comparison\n- The dummy baseline reaches 96.6% accuracy but recall 0. It is the floor every model must beat.\n- Logistic Regression catches many failures but with very low precision (many false alarms).\n- Random Forest, LightGBM and XGBoost are clearly stronger than the linear model, the single tree and the SVM.\n- The three boosted/bagged tree models are close. Differences between them are within the CV standard deviation, so the ranking among them should not be over-interpreted."),
    ("code", "F.fig12_roc_pr(); plt.show()"),
    ("code", "F.fig13_confusion(); plt.show()"),
    ("md", "## Final model"),
    ("code", 'print("Selected:", summ["selected_model"]); print("Rule:", summ["selection_rule"])\nprint("Threshold:", round(summ["decision_threshold"],2), "-", summ["threshold_rule"])\nprint(res[res.model==summ["selected_model"]].best_params.iloc[0])\npd.DataFrame({"threshold 0.5": summ["test_metrics_default_0.5"], "tuned threshold": summ["test_metrics_tuned_threshold"]}).round(3)'),
    ("md", "**False negatives vs false alarms.** Missing a real failure can mean unplanned downtime and damage. A false alarm means an unnecessary inspection. The F1-optimised threshold balances both. A plant with expensive downtime could lower the threshold to catch more failures at the price of more alarms."),
    ("md", "## Secondary task: failure-type classification\nOne binary Random Forest per label, because the labels can overlap. Thresholds come from out-of-fold training predictions."),
    ("code", 'ft = pd.read_csv(MET_DIR / "failure_type_metrics.csv")\ndisplay(ft.round(3))\nprint(summ["failure_type_overall"]); print(summ["label_facts"])'),
    ("code", "F.fig14_failure_types(); plt.show()"),
    ("md", "**Limits.** HDF, PWF and OSF are predicted well, which is expected because the data generator defines them with clear rules. TWF (10 test positives) and RNF (4) have too few examples and low scores, so no reliable performance is claimed for them. These are labels from a synthetic dataset, not verified diagnoses."),
])

# ---------------------------------------------------------------- 04 XAI
build("04_explainable_ai.ipynb", [
    ("md", "# 04. Explainable AI with SHAP\nSHAP explains how the **trained model** uses its inputs. It shows attribution, not physical causation. The dataset is synthetic, so the patterns reflect how it was generated."),
    ("code", SETUP + "\nfrom src import explainability as X\nimport json\nsumm = json.load(open(MET_DIR / 'summary.json')); print('Model explained:', summ['selected_model'])"),
    ("code", "X.make_all()"),
    ("md", "## Global importance"),
    fig("fig15_shap_importance", "Mean absolute SHAP value per feature (test set)."),
    ("code", 'pd.read_csv(MET_DIR / "shap_importance.csv", index_col=0).sort_values("mean_abs_shap", ascending=False).round(4)'),
    ("md", "## Beeswarm"),
    fig("fig16_shap_beeswarm", "Each dot is one test machine; red means a high feature value."),
    ("md", "## Dependence plots"),
    fig("fig17_shap_dependence", "SHAP value against the physical feature value."),
    ("code", 'pd.read_csv(MET_DIR / "shap_direction.csv").round(3)'),
    ("md", "## Answers\n- **Does tool wear raise failure probability?** Yes, in the model: high wear pushes the score up, with the sharpest effect past roughly 200 min, matching the EDA.\n- **Torque:** higher torque generally raises the failure score; combined with wear (Wear x Torque) the effect is stronger.\n- **Rotational speed:** low speed raises the score (part of heat-dissipation and power patterns); it is the top feature by mean |SHAP|.\n- **Air temperature:** a small positive effect. **Process temperature** has the least influence. The temperature *difference* matters more than either temperature.\n- **Which parameters matter most?** Speed, power, tool wear, wear x torque, torque and temperature difference.\n\nBecause the engineered features (power, wear x torque) are built from speed, torque and wear, their importance is shared between related columns, so single-feature numbers should be read together."),
    ("md", "## Individual explanations"),
    fig("fig18_shap_waterfall_failure", "A test machine predicted as failure."),
    fig("fig18_shap_waterfall_healthy", "A test machine predicted healthy."),
    ("md", "## Correlation, attribution and causation\nA correlation is a pattern in the data. A SHAP value is how much a feature moved this model's output. Neither shows that changing the feature would change real-world failure. Only controlled engineering tests can show that."),
])
print("notebooks built")
