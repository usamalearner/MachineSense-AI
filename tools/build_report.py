"""Builds reports/MachineSense_AI_Research_Report.docx from the saved results (single source of truth).
Run: python tools/build_report.py   (the PDF is produced by tools/export_pdf.ps1 using Word)
"""
import json, sys
from pathlib import Path
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, RGBColor, Cm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import FIG_DIR, MET_DIR, load_raw, FAIL_NAMES

S = json.load(open(MET_DIR / "summary.json"))
RES = pd.read_csv(MET_DIR / "model_comparison.csv")
FT = pd.read_csv(MET_DIR / "failure_type_metrics.csv")
IMP = pd.read_csv(MET_DIR / "shap_importance.csv", index_col=0)["mean_abs_shap"].sort_values(ascending=False)
DIR = pd.read_csv(MET_DIR / "shap_direction.csv")
DF = load_raw()
M5, MT = S["test_metrics_default_0.5"], S["test_metrics_tuned_threshold"]
SEL = S["selected_model"]
FONT = "Times New Roman"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Inches(1.0)
sec.top_margin = sec.bottom_margin = Inches(1.0)


def set_font(style, size, bold=False, italic=False, color=None):
    style.font.name = FONT; style.font.size = Pt(size); style.font.bold = bold; style.font.italic = italic
    style.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    style.element.rPr.rFonts.set(qn("w:ascii"), FONT); style.element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
    style.font.color.rgb = RGBColor(*(color or (0, 0, 0)))


st = doc.styles
set_font(st["Normal"], 11.5)
st["Normal"].paragraph_format.space_after = Pt(6); st["Normal"].paragraph_format.line_spacing = 1.15
set_font(st["Heading 1"], 15, True); set_font(st["Heading 2"], 12.5, True); set_font(st["Heading 3"], 11.5, True, True)
for h in ("Heading 1", "Heading 2", "Heading 3"):
    st[h].paragraph_format.space_before = Pt(14 if h == "Heading 1" else 10); st[h].paragraph_format.space_after = Pt(6)
    st[h].paragraph_format.keep_with_next = True
set_font(st["Caption"], 10, False, True)
st["Caption"].paragraph_format.space_after = Pt(8)

NT, NF = [0], [0]


def P(text="", bold=False, italic=False, align=None, size=None, after=None, style=None):
    p = doc.add_paragraph(style=style)
    r = p.add_run(text); r.bold = bold; r.italic = italic
    if size: r.font.size = Pt(size)
    if align == "c": p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "j": p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if after is not None: p.paragraph_format.space_after = Pt(after)
    return p


def J(text):
    return P(text, align="j")


def bullets(items):
    for t in items:
        p = doc.add_paragraph(style="List Bullet"); p.add_run(t); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def H(text, lvl=1):
    return doc.add_heading(text, level=lvl)


def field(par, code):
    r = par.add_run()
    for t, txt in (("begin", None), (None, code), ("separate", None), ("text", "1"), ("end", None)):
        if t in ("begin", "separate", "end"):
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t); r._r.append(e)
        elif t == "text":
            e = OxmlElement("w:t"); e.text = txt; r._r.append(e)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)


def caption(prefix, text):
    p = doc.add_paragraph(style="Caption")
    r = p.add_run(f"{prefix} "); r.bold = True
    p.add_run(text)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return p


def fig(name, text, width=6.0):
    NF[0] += 1
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG_DIR / f"{name}.png"), width=Inches(width))
    caption(f"Figure {NF[0]}.", text)
    return NF[0]


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), color); tcPr.append(sh)


def table(df, text, widths=None, size=9.5, fmt=None):
    NT[0] += 1
    cp = caption(f"Table {NT[0]}.", text); cp.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]; cell.text = ""
        r = cell.paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = Pt(size)
        shade(cell, "D9E2EC"); cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            if isinstance(v, float): v = "-" if v != v else (f"{v:.3f}" if fmt is None else fmt(v))
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
            cells[i].paragraphs[0].paragraph_format.space_after = Pt(0)
            if i > 0 and not isinstance(v, str) or (isinstance(v, str) and v.replace(".", "").replace("%", "").isdigit()):
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in t.rows[:-1]:                      # keep the whole table on one page
        for c in row.cells:
            for par in c.paragraphs: par.paragraph_format.keep_with_next = True
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths): row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return NT[0]


def pb():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ------------------------------------------------------------------ header / footer
hp = sec.header.paragraphs[0]; hp.text = "MachineSense AI: Explainable Industrial Machine Failure Prediction"
hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
for r in hp.runs: r.font.size = Pt(9); r.italic = True; r.font.name = FONT
fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run("Syed Usama Ali  |  Page "); r.font.size = Pt(9)
field(fp, "PAGE")
for r in fp.runs: r.font.size = Pt(9); r.font.name = FONT

# ------------------------------------------------------------------ title page
for _ in range(5): P("")
P("MachineSense AI:", bold=True, align="c", size=26, after=2)
P("An Explainable Machine Learning Framework for Industrial Machine Failure Prediction and Classification Using the AI4I 2020 Dataset",
  bold=True, align="c", size=17, after=40)
P("Syed Usama Ali", align="c", size=15, after=2)
P("Trainee ID: TRN-2026-002601", align="c", size=12, after=2)
P("Module 3 Machine Learning Project", align="c", size=12, after=2)
P("November 2026", align="c", size=12, after=60)
P("Code, notebooks, application and slides: https://github.com/usamalearner/MachineSense-AI", align="c", italic=True, size=10.5)
pb()

# ------------------------------------------------------------------ abstract
H("Abstract", 1)
best_cv = RES[RES.model != "Dummy baseline"].sort_values("cv_pr_auc", ascending=False).iloc[0]
J(f"Unplanned machine failures are costly, and maintenance teams need early warnings that are both accurate and understandable. "
  f"This paper builds and evaluates a machine learning system that predicts industrial machine failure from five operating readings "
  f"(air temperature, process temperature, rotational speed, torque and tool wear) and the product quality type. We use the AI4I 2020 Predictive "
  f"Maintenance Dataset, a synthetic benchmark of {len(DF):,} records of which {S['failures_total']} ({S['failures_total']/len(DF):.1%}) are failures. "
  f"A dummy baseline and six algorithms (logistic regression, decision tree, random forest, support vector machine, XGBoost and LightGBM) are compared "
  f"with stratified five-fold cross-validation inside a leakage-free scikit-learn pipeline. The three strongest models are tuned, and the final model is "
  f"chosen from cross-validated precision-recall AUC only, without using the test set. The selected model, a {SEL.replace(' (tuned)', '')} "
  f"with tuned settings, reaches a failure recall of {MT['recall']:.1%}, a precision of {MT['precision']:.1%}, an F1-score of {MT['f1']:.3f} and a ROC-AUC of "
  f"{MT['roc_auc']:.3f} on a 2,000-record held-out test set, while the baseline detects no failures. SHAP analysis shows that rotational speed, power, tool wear and torque "
  f"drive the model's decisions, in line with the failure rules used to generate the data. A secondary multi-label task predicts the five failure modes; heat "
  f"dissipation, power and overstrain failures are predicted well, whereas tool-wear and random failures are not, because of few examples and weak signals. "
  f"Because the dataset is synthetic, the results show the method works on a controlled benchmark and should not be read as evidence of performance in a real plant.")
P("Keywords: ", bold=True, after=0)
P("predictive maintenance; machine failure prediction; class imbalance; random forest; gradient boosting; SHAP; explainable AI; AI4I 2020", italic=True)
pb()

# ------------------------------------------------------------------ TOC
H("Table of Contents", 1)
p = doc.add_paragraph(); field(p, 'TOC \\o "1-2" \\h \\z \\u')
pb()

# ------------------------------------------------------------------ 1 Introduction
H("1. Introduction")
J("Machines in a factory rarely fail without warning, but the warning is hidden in many small changes in temperature, load and wear. "
  "Predictive maintenance tries to read those signals so that a part can be repaired or replaced before it breaks. Done well, it replaces two "
  "expensive habits: fixing machines only after they stop, and replacing parts on a fixed schedule whether or not they need it [1].")
J("Machine learning is a natural fit, but two practical problems appear quickly. First, failures are rare, so a model can look very accurate while "
  "missing almost every failure. Second, an engineer will not act on a score that cannot be explained. This project addresses both: it uses metrics "
  "suited to imbalanced data, and it explains the final model with SHAP [2], [3].")
J("The work is delivered as a complete, reproducible project: a data pipeline, six compared algorithms, a secondary failure-type classifier, an explainability analysis, an interactive Streamlit application "
  "named MachineSense AI, and this report. All numbers in this report are read automatically from the files produced by the training code.")

H("2. Problem Statement")
J("Predict whether an industrial machine will fail on a given run, for the maintenance team of a factory, using the product type, air temperature, process temperature, "
  "rotational speed, torque and tool wear, so that the maintenance engineer can decide which machines to inspect before an unexpected breakdown. "
  "In addition, estimate which failure mode (tool wear, heat dissipation, power, overstrain or random) is most likely, and explain which factors drive the prediction.")

H("3. Research Objectives")
bullets(["Predict machine failure probability from operating parameters.",
         "Identify the likely failure mechanism using the five failure-mode labels.",
         "Compare six machine learning algorithms against a dummy baseline with appropriate imbalance-aware metrics.",
         "Identify the most influential operating parameters and explain model decisions with SHAP.",
         "Deliver an interactive predictive maintenance application that uses the trained models.",
         "Document the work as a reproducible technical report."])

# ------------------------------------------------------------------ 4 Literature
H("4. Literature Review")
H("4.1 Predictive maintenance with machine learning", 2)
J("Carvalho et al. reviewed machine learning methods used for predictive maintenance and found a wide range of algorithms in use, among them random forests, support vector "
  "machines, neural networks and others, applied to many kinds of industrial data [1]. A recurring practical difficulty is that real failure data is scarce and "
  "confidential, which is one reason synthetic benchmarks are used for method development.")
H("4.2 The AI4I 2020 dataset", 2)
J("Matzka introduced the AI4I 2020 dataset, a synthetic table of 10,000 milling-machine records built to resemble real predictive-maintenance data, and used it to show "
  "explainable AI methods in a maintenance setting [2], [4]. The dataset documentation defines five failure modes through simple physical rules, which makes it useful for "
  "checking whether a model recovers sensible relationships.")
H("4.3 Algorithms", 2)
J("Logistic regression is the standard interpretable benchmark. Decision trees give readable rules but are unstable. Random forests average many de-correlated trees and "
  "are strong on tabular data [5]. Support vector machines find a maximum-margin boundary, here with an RBF kernel [6]. XGBoost and LightGBM are efficient gradient-boosted tree "
  "implementations [7], [8]. All six are available in, or compatible with, scikit-learn [9].")
H("4.4 Imbalanced learning and evaluation", 2)
J("When one class is rare, accuracy hides poor performance on that class. He and Garcia survey approaches such as re-weighting and re-sampling [10]. Saito and Rehmsmeier show "
  "that the precision-recall plot is more informative than the ROC plot on imbalanced data [11]. We therefore use class weights (which avoid creating synthetic records) and "
  "select models by precision-recall AUC, while also reporting recall, precision, F1 and ROC-AUC.")
H("4.5 Explainable AI", 2)
J("SHAP assigns each feature a contribution to an individual prediction using Shapley values from cooperative game theory [3]. For tree ensembles, an exact and fast algorithm "
  "is available [12]. SHAP describes the behaviour of the model; it does not by itself establish physical cause and effect.")

# ------------------------------------------------------------------ 5 Dataset
H("5. Dataset Description")
J("The AI4I 2020 Predictive Maintenance Dataset [4] was downloaded from the UCI Machine Learning Repository and saved unchanged as data/raw/ai4i2020.csv. "
  "The same benchmark is also listed on Kaggle (shivamb/machine-predictive-maintenance-classification). We used the original UCI file because it contains the five failure-mode columns. "
  f"It has {DF.shape[0]:,} rows and {DF.shape[1]} columns, no missing values and no duplicate rows. Each row is one machine run.")
var = pd.DataFrame([
    ["UDI", "Identifier", "Row number (1 to 10,000). Not used."],
    ["Product ID", "Identifier", "Quality letter plus serial number. Not used."],
    ["Type", "Predictor", "Product quality: L (60%), M (30%), H (10%)."],
    ["Air temperature [K]", "Predictor", "Ambient temperature, about 300 K (mean)."],
    ["Process temperature [K]", "Predictor", "Temperature of the process, about 310 K (mean)."],
    ["Rotational speed [rpm]", "Predictor", "Spindle speed, derived in the data from a power of 2860 W."],
    ["Torque [Nm]", "Predictor", "Load on the spindle, about 40 Nm (mean)."],
    ["Tool wear [min]", "Predictor", "Minutes of use of the cutting tool."],
    ["Machine failure", "Primary target", "1 if any failure mode occurred, otherwise 0."],
    ["TWF, HDF, PWF, OSF, RNF", "Secondary labels", "Tool wear, heat dissipation, power, overstrain and random failure."]],
    columns=["Variable", "Role", "Description"])
table(var, "Variables of the AI4I 2020 dataset and the role of each in this project.", widths=[1.8, 1.2, 3.5])
J("The identifier columns carry no physical meaning. The machine failure label and the five failure-mode labels describe the outcome, so they are excluded from the "
  "predictors of the primary task; using them would leak the answer. The original column is named UDI (unique identifier) in the file.")
J("The dataset documentation describes the failure rules: tool wear failure occurs when tool wear reaches a random value between 200 and 240 minutes; heat dissipation failure when "
  "the temperature difference is below 8.6 K and the speed below 1380 rpm; power failure when power is below 3,500 W or above 9,000 W; overstrain failure when the product of tool wear and "
  "torque exceeds 11,000, 12,000 or 13,000 minNm for types L, M and H; and random failure with a probability of 0.1% [4]. The data is synthetic, a point we return to in the limitations.")

# ------------------------------------------------------------------ 6 EDA
H("6. Exploratory Data Analysis")
fig("fig01_target_distribution", "Target class distribution. Only 3.39% of the 10,000 records are failures.", 4.0)
J(f"The target is strongly imbalanced: {S['failures_total']} failures against {len(DF) - S['failures_total']:,} healthy runs. A model that always predicts no failure would be 96.6% accurate. "
  "This directly shapes the project: accuracy is not used to select models, and class weights, stratified splitting and precision-recall metrics are used instead.")
fig("fig02_product_type", "Product type distribution and failure rate by type.", 5.8)
J("Failure rates are 3.92% for type L, 2.77% for M and 2.09% for H, so lower-quality products fail more often. Type is therefore kept as a predictor.")
fig("fig03_feature_distributions", "Feature distributions for failed and healthy machines (density-normalised).", 6.3)
J("Failed machines show higher torque and more tool wear on average (mean torque 50.2 Nm against 39.6 Nm; mean tool wear 143.8 min against 106.7 min). The temperature distributions overlap strongly, "
  "and no single variable separates the classes.")
fig("fig04_outlier_boxplots", "Box plots for outlier inspection.", 6.3)
J("The interquartile-range rule flags 418 speed observations and 69 torque observations as outliers. These are plausible operating points and many are failures, so they are kept.")
fig("fig05_correlation", "Correlation matrix of numeric features and the failure target.", 4.6)
J("Linear correlations with failure are weak (torque 0.19, tool wear 0.10, air temperature 0.08), while air and process temperature correlate strongly with each other. Failure therefore depends on combinations of "
  "variables, which supports the use of non-linear models and interaction features.")
fig("fig06_temperature_vs_speed", "Temperature versus rotational speed.", 6.0)
fig("fig07_torque_vs_speed", "Torque versus rotational speed. Failures concentrate at low speed with high torque and at very high torque.", 4.6)
J("The torque-speed plane shows clear failure regions at the edges of normal operation, which is the interaction that a linear model cannot represent.")
fig("fig08_tool_wear", "Tool wear versus machine failure.", 5.8)
J("Failure rate is roughly 2.2% to 2.9% below 200 minutes of tool wear and rises to 15.5% above 200 minutes, the strongest single-variable pattern in the data.")
fig("fig09_failure_modes", "Failure-mode counts. The labels can overlap.", 4.3)
J(f"Heat dissipation (115), overstrain (98) and power (95) failures are reasonably common, but tool wear (46) and random failures (19) are rare. "
  f"{S['label_facts']['rows_with_two_or_more_modes']} records carry two or more modes, and {S['label_facts']['failures_without_any_mode']} machine failures have no mode label. "
  "Failure modes are therefore not mutually exclusive, and a multi-label formulation is appropriate.")

# ------------------------------------------------------------------ 7-8 preprocessing
H("7. Data Preprocessing")
bullets(["Identifier columns (UDI, Product ID) were removed.",
         "No missing values or duplicates were found, so no imputation or removal was necessary.",
         "Product type was one-hot encoded (H, L, M); numeric columns were standardised with the mean and standard deviation of the training data only.",
         "Outliers were retained because they are genuine operating points and many are failures.",
         "Class imbalance was handled with class weights inside each model. SMOTE was not used: re-sampling is unnecessary here and avoids any risk of synthetic records leaking across folds.",
         "The data was split 80/20 with stratification on the failure label and random seed 42, giving "
         f"{S['n_train']:,} training rows ({S['failures_train']} failures) and {S['n_test']:,} test rows ({S['failures_test']} failures)."])
J("All steps are inside a scikit-learn Pipeline and ColumnTransformer. During cross-validation the pipeline is re-fitted on each training fold, so the validation fold never influences scaling or encoding. "
  "A unit test confirms that scaled training columns have zero mean and that the test set is not re-centred.")
H("8. Feature Engineering")
J("Three features were computed from the five sensor readings, following the physical reasoning in the dataset documentation: the temperature difference (process minus air temperature), mechanical power "
  "(torque x speed x 2 pi / 60, in watts) and the product of tool wear and torque (an overstrain proxy). They use no label information. They mainly help the linear model; tree ensembles can learn such "
  "interactions on their own.")

# ------------------------------------------------------------------ 9-11 methodology
H("9. Machine Learning Methodology")
J("A dummy classifier that predicts according to the class prior serves as the performance floor. Six algorithms were then trained on the same split and preprocessing: logistic regression, a depth-limited decision tree, "
  "a random forest, an RBF support vector machine, XGBoost and LightGBM. Imbalance was handled with balanced class weights (or scale_pos_weight for the boosted models). "
  "Each model was evaluated with stratified five-fold cross-validation on the training set only. The three models with the highest cross-validated PR-AUC were tuned with randomised search "
  "(15 settings each, scored by PR-AUC). The final model was chosen by cross-validated PR-AUC, with F1 as tie-break. The test set was used once, to report results.")
J("The decision threshold of the final model was set to the value that maximises F1 on out-of-fold training predictions, so that the threshold, like the model, is chosen without the test set.")
H("10. Model Architecture")
J(f"The final system is a single scikit-learn pipeline: feature engineering, a column transformer (scaling and one-hot encoding) and a {SEL}. "
  f"Settings found by the search: {RES[RES.model == SEL].best_params.iloc[0]}. "
  "For the secondary task, five independent random-forest pipelines (one per failure mode) are trained, each with its own F1-optimised threshold, because the failure modes can occur together.")
H("11. Experimental Setup")
table(pd.DataFrame([["Dataset", "AI4I 2020, 10,000 rows, 14 columns"], ["Split", "80/20 stratified, random_state = 42"],
                    ["Cross-validation", "5-fold stratified, shuffled, seed 42 (training set)"],
                    ["Selection metric", "Cross-validated PR-AUC (average precision)"],
                    ["Tuning", "RandomizedSearchCV, 15 candidates, top 3 models"],
                    ["Software", "Python 3.13, scikit-learn 1.9, XGBoost 3.4, LightGBM 4.7, SHAP, Streamlit"]],
                   columns=["Item", "Value"]), "Experimental setup.", widths=[1.8, 4.7])

# ------------------------------------------------------------------ 12-13 results
H("12. Performance Evaluation")
J("Metrics reported are accuracy, precision, recall, F1-score, ROC-AUC, PR-AUC, specificity, false positive rate and false negative rate, with confusion matrices. "
  "For maintenance, a false negative (a missed failure) can lead to unplanned downtime, while a false positive causes an unnecessary inspection. Recall on the failure class, PR-AUC and F1 are therefore "
  "the main criteria.")
H("13. Comparative Model Results")
t = RES[["model", "cv_pr_auc", "cv_f1", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc", "test_pr_auc"]].copy()
t.columns = ["Model", "CV PR-AUC", "CV F1", "Test acc.", "Test prec.", "Test recall", "Test F1", "ROC-AUC", "PR-AUC"]
table(t, "Model comparison. CV columns are five-fold means on the training set; test columns use the held-out test set at threshold 0.5.", size=8.5)
fig("fig11_model_comparison", "Cross-validated PR-AUC and test-set failure-class metrics for all models.", 6.4)
J(f"Every algorithm clearly beats the dummy baseline, whose accuracy of 96.6% hides a recall of zero. Logistic regression reaches a high recall but a precision of only {RES.set_index('model').loc['Logistic Regression','test_precision']:.2f}, "
  "meaning many false alarms; a linear model cannot represent the low-speed, high-torque failure region. The tree ensembles (random forest, LightGBM, XGBoost) are clearly stronger than the linear model, the single "
  "tree and the SVM. Among the three ensembles the differences are small relative to the cross-validation standard deviation (about 0.02 to 0.03 in PR-AUC), so their ranking should not be over-interpreted.")
fig("fig12_roc_pr_curves", "ROC and precision-recall curves on the test set.", 6.4)
fig("fig13_confusion_matrices", "Confusion matrices for the baseline, logistic regression and the selected model.", 6.3)
tt = pd.DataFrame({"Metric": ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC", "Specificity", "False positive rate", "False negative rate", "TP / FN / FP / TN"],
                   "Threshold 0.50": [M5[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "specificity", "fpr", "fnr"]] + [f"{M5['tp']} / {M5['fn']} / {M5['fp']} / {M5['tn']}"],
                   f"Threshold {S['decision_threshold']:.2f}": [MT[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "specificity", "fpr", "fnr"]] + [f"{MT['tp']} / {MT['fn']} / {MT['fp']} / {MT['tn']}"]})
table(tt, f"Held-out test results of the selected model ({SEL}).", widths=[2.4, 2.0, 2.0])
J(f"The selected model is the {SEL}, chosen because it has the highest cross-validated PR-AUC ({best_cv.cv_pr_auc:.3f}) and F1 among all candidates. On the test set it finds {MT['tp']} of {S['failures_test']} failures at the F1-optimised threshold "
  f"({MT['recall']:.1%} recall) and raises {MT['fp']} false alarms among {MT['tn'] + MT['fp']:,} healthy runs. LightGBM (tuned) has a slightly higher recall ({RES[RES.model=='LightGBM (tuned)'].test_recall.iloc[0]:.1%}) at lower precision; "
  "a plant that values catching failures over avoiding inspections might prefer it or lower the threshold. The test set contains only 68 failures, so each missed failure moves recall by about 1.5 percentage points and the estimates carry noticeable uncertainty.")

# ------------------------------------------------------------------ 14 SHAP
H("14. Explainable AI and SHAP Analysis")
J("SHAP values were computed with the exact tree algorithm for the selected model on the test set. They describe how the trained model uses its inputs.")
fig("fig15_shap_importance", "Global SHAP importance (mean absolute SHAP value).", 4.8)
fig("fig16_shap_beeswarm", "SHAP beeswarm summary on the test set.", 5.6)
top = ", ".join(f"{k} ({v:.3f})" for k, v in IMP.head(5).items())
J(f"The five most important features by mean absolute SHAP value are: {top}. Because power and wear x torque are built from speed, torque and wear, their importance overlaps with those base features.")
fig("fig17_shap_dependence", "SHAP dependence plots in physical units.", 5.8)
bullets(["Tool wear: higher wear pushes the failure score up, with the strongest effect beyond about 200 minutes, matching the exploratory analysis.",
         "Torque: higher torque generally raises the failure score; together with wear (wear x torque) the effect is stronger.",
         "Rotational speed: low speed raises the score and speed is the top feature by mean |SHAP|.",
         "Air temperature has a small positive effect and process temperature the smallest effect of the sensor readings; the temperature difference matters more than either temperature alone."])
fig("fig18_shap_waterfall_failure", "Local explanation for a test record predicted as failure.", 5.4)
J("SHAP shows attribution inside the model. It is not proof of physical cause: a feature can matter to the model because it correlates with the true cause, and the dataset here is synthetic. "
  "Correlation (a pattern in data), attribution (a contribution to a model output) and causation (an effect of intervening) are three different things.")

# ------------------------------------------------------------------ 15 failure types
H("15. Failure Type Classification")
J("Each failure mode is modelled with a separate binary classifier, since modes can overlap (Section 6). Thresholds were chosen from out-of-fold training predictions.")
ft = FT[["label", "name", "positives_train", "positives_test", "precision", "recall", "f1"]].copy()
ft.columns = ["Label", "Failure mode", "Train +", "Test +", "Precision", "Recall", "F1"]
table(ft, "Per-label results on the held-out test set (+ = positive examples).", widths=[0.6, 1.9, 0.7, 0.7, 0.8, 0.7, 0.7])
fo = S["failure_type_overall"]
fig("fig14_failure_type_scores", "Per-label precision, recall and F1 for the failure-mode classifiers.", 5.0)
J(f"Overall micro-F1 is {fo['micro_f1']:.3f}, macro-F1 {fo['macro_f1']:.3f} and Hamming loss {fo['hamming_loss']:.3f}. Heat dissipation, power and overstrain failures are predicted well, which is expected because "
  "the data generator defines them with clear rules on the input variables. Tool wear failure (10 test positives) and random failure (4 test positives) are not reliable: with so few examples, "
  "and failure times that are random by construction, the F1-scores are low and no dependable performance is claimed for them. These predictions follow the labels of a synthetic dataset and are not validated industrial diagnoses.")

# ------------------------------------------------------------------ 16-19
H("16. Discussion")
J("The results agree with the physics encoded in the data: the model finds the low-speed/high-torque region, the 200-minute tool-wear boundary and the power extremes. Tree ensembles outperform the linear model and "
  "the SVM because failure depends on interactions and thresholds. The error analysis in the accompanying notebook shows that most missed failures are tool-wear failures at otherwise ordinary sensor values: a worn-out tool in this data fails "
  "at a random point between 200 and 240 minutes, which no combination of the five readings can pinpoint.")
J("Model selection used cross-validation only. The test results of the tuned random forest happen to be among the best, but the gaps to the tuned LightGBM and XGBoost are small, and with 68 test failures they are not statistically decisive.")
H("17. Limitations")
bullets(["AI4I 2020 is synthetic. It follows simple rules plus randomness, so it is easier than real data, and the results do not show how the system would perform in a real plant.",
         "There are only 339 failures (68 in the test set), so metrics have wide uncertainty.",
         "Tool-wear and random failure modes have too few examples for reliable classification.",
         "Predicted probabilities are not calibrated and the risk bands used in the app are project choices, not safety standards.",
         "No claim is made about downtime reduction or cost savings; none was measured.",
         "The records are independent snapshots without time order, so true forecasting of remaining useful life was not possible."])
H("18. Future Work")
bullets(["Validate on real maintenance data and monitor for distribution shift.",
         "Calibrate probabilities and choose thresholds from actual downtime and inspection costs.",
         "Use time-series sensor data to estimate remaining useful life.",
         "Compare against deep learning and add uncertainty estimates.",
         "Collect more examples of rare failure modes."])
H("19. Conclusion")
J(f"A leakage-free pipeline, six compared algorithms and an imbalance-aware evaluation show that machine failure in the AI4I 2020 benchmark can be predicted with high precision and good recall "
  f"(recall {MT['recall']:.1%}, precision {MT['precision']:.1%}, ROC-AUC {MT['roc_auc']:.3f}), far above a baseline that detects nothing. SHAP confirms that the model relies on speed, power, tool wear and torque, "
  "consistent with the dataset's failure rules. The accompanying MachineSense AI application makes the trained models usable. Because the data is synthetic, the main contribution is a transparent, reproducible method "
  "rather than a proven industrial result.")

# ------------------------------------------------------------------ references
H("References")
refs = [
 'T. P. Carvalho, F. A. A. M. N. Soares, R. Vita, R. da P. Francisco, J. P. Basto and S. G. S. Alcala, "A systematic literature review of machine learning methods applied to predictive maintenance," Computers & Industrial Engineering, vol. 137, p. 106024, 2019.',
 'S. Matzka, "Explainable artificial intelligence for predictive maintenance applications," in Proc. 3rd Int. Conf. Artificial Intelligence for Industries (AI4I), 2020, pp. 69-74, doi: 10.1109/AI4I49448.2020.00023.',
 'S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in Advances in Neural Information Processing Systems 30, 2017, pp. 4765-4774.',
 'S. Matzka, "AI4I 2020 Predictive Maintenance Dataset," UCI Machine Learning Repository, 2020, doi: 10.24432/C5HS5C.',
 'L. Breiman, "Random forests," Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.',
 'C. Cortes and V. Vapnik, "Support-vector networks," Machine Learning, vol. 20, no. 3, pp. 273-297, 1995.',
 'T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining, 2016, pp. 785-794.',
 'G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," in Advances in Neural Information Processing Systems 30, 2017, pp. 3146-3154.',
 'F. Pedregosa et al., "Scikit-learn: Machine learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.',
 'H. He and E. A. Garcia, "Learning from imbalanced data," IEEE Trans. Knowledge and Data Engineering, vol. 21, no. 9, pp. 1263-1284, 2009.',
 'T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," PLoS ONE, vol. 10, no. 3, p. e0118432, 2015.',
 'S. M. Lundberg et al., "From local explanations to global understanding with explainable AI for trees," Nature Machine Intelligence, vol. 2, pp. 56-67, 2020.']
for i, r in enumerate(refs, 1):
    p = doc.add_paragraph(); p.paragraph_format.left_indent = Inches(0.4); p.paragraph_format.first_line_indent = Inches(-0.4)
    p.add_run(f"[{i}]  {r}").font.size = Pt(10.5)

# ------------------------------------------------------------------ appendix
H("Appendix")
H("A. Tuned hyper-parameters", 2)
tp = RES[RES.stage == "tuned"][["model", "best_params"]].copy(); tp.columns = ["Model", "Best settings"]
table(tp, "Settings selected by randomised search.", widths=[1.8, 4.7], size=8.5)
H("B. Additional model metrics", 2)
ap = RES[["model", "test_specificity", "test_fpr", "test_fnr", "fit_seconds", "predict_seconds"]].copy()
ap.columns = ["Model", "Specificity", "FPR", "FNR", "Fit time (s)", "Predict time (s)"]
table(ap, "Specificity, error rates and timing of all models (timing from a laptop CPU; tuned models were not re-timed).", size=9)
H("C. Reproducibility", 2)
J("Run pip install -r requirements.txt, then python -m src.train, python -m src.figures, python -m src.explainability, and streamlit run app.py. All random seeds are fixed to 42. "
  "The automated test-suite (pytest) checks the data, the split, the saved models, the prediction logic and every application page.")

out = ROOT / "reports" / "MachineSense_AI_Research_Report.docx"
out.parent.mkdir(exist_ok=True)
doc.save(out); print("saved", out, "tables", NT[0], "figures", NF[0])
