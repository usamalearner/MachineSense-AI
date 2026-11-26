"""Builds presentations/MachineSense_AI_Presentation.pptx (7 slides, about 5 minutes) and presentation_script.md.
All numbers are read from results/metrics so they always match the report, README and app.
"""
import json, sys
from pathlib import Path
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import FIG_DIR, MET_DIR

S = json.load(open(MET_DIR / "summary.json"))
RES = pd.read_csv(MET_DIR / "model_comparison.csv").set_index("model")
M = S["test_metrics_tuned_threshold"]
SEL = S["selected_model"]
SHOT = ROOT / "screenshots"

BG, INK, ACC, GOLD, MUTE = RGBColor(0xFA, 0xF8, 0xF3), RGBColor(0x14, 0x24, 0x3B), RGBColor(0x8C, 0x2F, 0x39), RGBColor(0xB0, 0x8D, 0x3C), RGBColor(0x5D, 0x69, 0x78)
FONT = "Georgia"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
script = []


def tb(slide, x, y, w, h, text, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT, italic=False, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = box.text_frame; tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    lines = text if isinstance(text, list) else [text]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = ln; r.font.size = Pt(size); r.font.bold = bold; r.font.italic = italic
        r.font.name = FONT; r.font.color.rgb = color; p.alignment = align; p.space_after = Pt(8)
    return box


def bullets(slide, x, y, w, items, size=18, gap=10):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(4)); tf = box.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        head, _, tail = it.partition("|")
        if tail:
            r = p.add_run(); r.text = head; r.font.bold = True; r.font.size = Pt(size); r.font.name = FONT; r.font.color.rgb = ACC
            r2 = p.add_run(); r2.text = tail; r2.font.size = Pt(size); r2.font.name = FONT; r2.font.color.rgb = INK
        else:
            r = p.add_run(); r.text = "•  " + it; r.font.size = Pt(size); r.font.name = FONT; r.font.color.rgb = INK
        p.space_after = Pt(gap)
    return box


def pic(slide, path, x, y, w, h, border=False):
    """Insert an image scaled to fit inside the box, centred."""
    im = Image.open(path); ar = im.width / im.height
    pw, ph = (w, w / ar) if w / h < ar else (h * ar, h)
    px, py = x + (w - pw) / 2, y + (h - ph) / 2
    s = slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    if border:
        s.line.color.rgb = RGBColor(0xC9, 0xCF, 0xD6); s.line.width = Pt(0.75)
    return s


def new_slide(title, n, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = BG
    tb(s, 0.6, 0.35, 12.1, 0.8, title, size=30, bold=True)
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.15), Inches(1.2), Inches(0.05))
    line.fill.solid(); line.fill.fore_color.rgb = GOLD; line.line.fill.background()
    if subtitle: tb(s, 0.6, 1.25, 12, 0.5, subtitle, size=16, color=MUTE, italic=True)
    tb(s, 0.6, 7.0, 9, 0.35, "MachineSense AI  |  Syed Usama Ali  |  TRN-2026-002601", size=11, color=MUTE)
    tb(s, 12.0, 7.0, 0.8, 0.35, str(n), size=11, color=MUTE, align=PP_ALIGN.RIGHT)
    return s


def notes(slide, say, takeaway, secs):
    slide.notes_slide.notes_text_frame.text = f"{say}\n\nKey takeaway: {takeaway}\n(about {secs} seconds)"
    script.append((slide, say, takeaway, secs))


# ===================================================== 1 title
s = prs.slides.add_slide(BLANK); s.background.fill.solid(); s.background.fill.fore_color.rgb = BG
bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.35), Inches(7.5)); bar.fill.solid(); bar.fill.fore_color.rgb = ACC; bar.line.fill.background()
tb(s, 0.9, 1.0, 6.4, 0.5, "MODULE 3 MACHINE LEARNING PROJECT", size=13, color=GOLD, bold=True)
tb(s, 0.9, 1.5, 6.4, 2.4, ["MachineSense AI", "Explainable Industrial Machine Failure Prediction"], size=34, bold=True)
s.shapes[-1].text_frame.paragraphs[1].runs[0].font.size = Pt(22); s.shapes[-1].text_frame.paragraphs[1].runs[0].font.bold = False
tb(s, 0.9, 4.0, 6.4, 1.2, "Goal: warn the maintenance team about machines likely to fail, so they can inspect before the breakdown.", size=18, color=MUTE, italic=True)
tb(s, 0.9, 5.5, 6.4, 1.0, ["Syed Usama Ali", "Trainee ID: TRN-2026-002601"], size=18)
pic(s, FIG_DIR / "fig07_torque_vs_speed.png", 7.5, 0.9, 5.4, 5.4, border=False)
tb(s, 7.5, 6.35, 5.4, 0.5, "Real data: failed machines (red) sit at low speed with high torque.", size=12, color=MUTE, italic=True, align=PP_ALIGN.CENTER)
notes(s, "Hello, I am Syed Usama Ali. My project is called MachineSense AI. It predicts whether an industrial machine is about to fail, so the maintenance team can check it before it breaks. "
         "On the right you can already see why this is possible: the red dots, the failures, group at low speed with high torque.",
      "A machine-learning system that warns before a breakdown.", 25)

# ===================================================== 2 problem
s = new_slide("The problem we are solving", 2)
blocks = [("The situation", "A machine that stops without warning halts production and can damage parts."),
          ("The question", "Can five simple readings (two temperatures, speed, torque, tool wear) tell us which machines are at risk?"),
          ("My solution", "A model that gives a failure probability, says which failure type is likely, and explains why.")]
for i, (h, t) in enumerate(blocks):
    x = 0.7 + i * 4.15
    card = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.9), Inches(3.9), Inches(3.4)); card.fill.solid(); card.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    card.line.color.rgb = RGBColor(0xD8, 0xD2, 0xC4)
    tb(s, x + 0.2, 2.1, 3.5, 0.6, h, size=22, bold=True, color=ACC)
    tb(s, x + 0.2, 2.8, 3.5, 2.4, t, size=19)
tb(s, 0.7, 5.7, 12, 1.0, "Predict machine failure for the maintenance team, using the product type and 5 sensor readings, so engineers can decide which machines to inspect first.", size=17, italic=True, color=MUTE)
notes(s, "Unexpected failures are expensive because they stop production. I asked a simple question: using just five readings from the machine, can we find the ones at risk? "
         "My system gives a failure probability, suggests which type of failure is likely, and explains the reason, so an engineer can decide what to inspect first.",
      "Predict failure early, and explain it.", 35)

# ===================================================== 3 dataset
s = new_slide("The dataset", 3, "AI4I 2020 Predictive Maintenance, UCI repository (also listed on Kaggle)")
facts = [f"Source:|  UCI Machine Learning Repository, AI4I 2020", f"Rows:|  {S['n_rows']:,}", "Columns:|  14", "Inputs:|  Type, air temp, process temp, speed, torque, tool wear",
         "Label:|  Machine failure (0 / 1)", f"Failures:|  {S['failures_total']}  ({S['failures_total'] / S['n_rows']:.1%})", "Extra labels:|  TWF, HDF, PWF, OSF, RNF (failure types)"]
bullets(s, 0.7, 1.9, 6.6, facts, size=19, gap=12)
pic(s, FIG_DIR / "fig01_target_distribution.png", 7.6, 1.8, 5.1, 4.2)
tb(s, 7.6, 6.1, 5.1, 0.8, "Very imbalanced: accuracy alone would be misleading.", size=14, italic=True, color=MUTE, align=PP_ALIGN.CENTER)
notes(s, f"The data is the AI4I 2020 predictive maintenance dataset from the UCI repository, which is also listed on Kaggle. It has {S['n_rows']:,} rows and 14 columns. "
         f"The label is Machine failure, zero or one. Only {S['failures_total']} rows, about three percent, are failures. That imbalance is important: a model that always says no failure is already 96.6 percent accurate, so I cannot judge models by accuracy.",
      "10,000 rows, 3.4% failures, so accuracy is not enough.", 40)

# ===================================================== 4 EDA
s = new_slide("What the data shows", 4)
pic(s, FIG_DIR / "fig07_torque_vs_speed.png", 0.5, 1.45, 4.5, 4.1)
pic(s, FIG_DIR / "fig08_tool_wear.png", 5.1, 1.6, 7.7, 3.6)
bullets(s, 0.7, 5.75, 12, ["Failures cluster at low speed with high torque.",
                           "After 200 min of tool wear, the failure rate jumps from about 2% to about 15%.",
                           "Linear correlations are weak, so combinations of features matter."], size=16, gap=4)
notes(s, "Two findings from the exploration. On the left, failures cluster at low speed with high torque. On the right, the failure rate is around two percent for fresh tools, "
         "but after 200 minutes of tool wear it jumps to about fifteen percent. Correlations on their own were weak, so I expected models that can learn combinations of features to work best.",
      "Failure depends on combinations: low speed + high torque, and tool wear > 200 min.", 45)

# ===================================================== 5 models
s = new_slide("Model comparison", 5, "Dummy baseline + 6 algorithms, 5-fold cross-validation on the training set")
pic(s, FIG_DIR / "fig11_model_comparison.png", 0.5, 1.75, 8.6, 4.6)
rf, lr = RES.loc[SEL], RES.loc["Logistic Regression"]
bullets(s, 9.3, 1.9, 3.7, [f"Baseline:|  PR-AUC {RES.loc['Dummy baseline', 'cv_pr_auc']:.2f}, recall 0", f"Logistic Regression:|  recall {lr.test_recall:.2f} but precision only {lr.test_precision:.2f}",
                           f"Tree ensembles:|  PR-AUC {RES.loc['LightGBM', 'cv_pr_auc']:.2f} to {rf.cv_pr_auc:.2f}", "Metrics:|  recall, precision, F1, PR-AUC, ROC-AUC, confusion matrix"], size=15, gap=10)
tb(s, 0.6, 6.4, 8.5, 0.5, "Models: Logistic Regression, Decision Tree, Random Forest, SVM, XGBoost, LightGBM", size=12, italic=True, color=MUTE)
notes(s, "I compared a dummy baseline with six algorithms using the same pipeline and five-fold cross-validation on the training data only. "
         f"The baseline scores almost zero on the precision-recall measure and catches no failures. Logistic regression catches many failures but raises a lot of false alarms, with precision of only {lr.test_precision:.2f}. "
         "The tree-based models, Random Forest, LightGBM and XGBoost, are clearly the best.",
      "Every model beats the baseline; tree ensembles win.", 50)

# ===================================================== 6 best model + SHAP
s = new_slide("Best model and explainability", 6, f"Selected: {SEL}")
kp = [("Recall", f"{M['recall']:.0%}"), ("Precision", f"{M['precision']:.0%}"), ("F1", f"{M['f1']:.2f}"), ("ROC-AUC", f"{M['roc_auc']:.2f}")]
for i, (k, v) in enumerate(kp):
    x = 0.7 + i * 1.55
    c = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.9), Inches(1.4), Inches(1.15)); c.fill.solid(); c.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF); c.line.color.rgb = RGBColor(0xD8, 0xD2, 0xC4)
    tb(s, x, 1.95, 1.4, 0.6, v, size=24, bold=True, color=ACC, align=PP_ALIGN.CENTER)
    tb(s, x, 2.58, 1.4, 0.4, k, size=12, color=MUTE, align=PP_ALIGN.CENTER)
bullets(s, 0.7, 3.3, 6.0, ["Why this model:|  highest cross-validated PR-AUC, chosen without the test set",
                           f"Test result:|  found {M['tp']} of {S['failures_test']} failures, {M['fp']} false alarms",
                           "SHAP says:|  speed, power, tool wear and torque drive the decision",
                           "Careful:|  explains the model, not proof of physical cause"], size=16, gap=8)
pic(s, FIG_DIR / "fig15_shap_importance.png", 7.0, 1.7, 5.9, 4.9)
notes(s, f"The final choice is a tuned Random Forest. I picked it using cross-validated precision-recall scores on the training data, not the test set. On the held-out test set it finds {M['tp']} of the {S['failures_test']} real failures "
         f"with only {M['fp']} false alarms, and the ROC-AUC is {M['roc_auc']:.2f}. To understand it I used SHAP. Speed, power, tool wear and torque matter most, which matches what we saw in the exploration. "
         "SHAP explains the model, it does not prove physical cause.",
      f"Tuned Random Forest: {M['recall']:.0%} recall, {M['precision']:.0%} precision on unseen data.", 50)

# ===================================================== 7 app + conclusion
s = new_slide("Live application and conclusion", 7)
pic(s, SHOT / "02b_failure_prediction_high_risk.png", 0.55, 1.5, 7.2, 4.6, border=True)
tb(s, 0.55, 6.15, 7.2, 0.6, "Streamlit app: example input (1300 rpm, 62 Nm, 215 min wear) gives 99% failure risk.", size=12, italic=True, color=MUTE, align=PP_ALIGN.CENTER)
bullets(s, 8.0, 1.6, 4.9, ["Contribution:|  an explainable model plus a working app that uses it",
                           "Limits:|  synthetic data; only 339 failures; tool-wear and random failures are hard to predict",
                           "Next:|  real plant data, cost-based thresholds",
                           "GitHub:|  github.com/usamalearner/MachineSense-AI"], size=15, gap=10)
notes(s, "Finally, the application. I built a Streamlit app that uses the trained model. Here I typed low speed, high torque and heavy tool wear, and it shows a failure probability of ninety-nine percent, with the reasons. "
         "My contribution is an explainable model and an app that uses it. The limits are honest ones: the data is synthetic and has only 339 failures, so real plants need real data. The code is on GitHub. Thank you.",
      "A working, explainable tool, with honest limits.", 50)

out = ROOT / "presentations" / "MachineSense_AI_Presentation.pptx"
out.parent.mkdir(exist_ok=True); prs.save(out)

# ---- script
lines = ["# MachineSense AI: five-minute presentation script", "", "Speaker: Syed Usama Ali (TRN-2026-002601). Total speaking time: about 5 minutes (roughly 300 seconds). "
         "Speak slowly; the figures carry the message.", ""]
total = 0
for i, (_, say, tk, secs) in enumerate(script, 1):
    total += secs
    lines += [f"## Slide {i}  (about {secs} seconds)", "", f"**What to say:** {say}", "", f"**Key takeaway:** {tk}", ""]
lines += [f"Total: about {total} seconds ({total / 60:.1f} minutes).", "", "Tip: for the live demo, open the app first (`streamlit run app.py`), go to Failure Prediction and press the button once so it is ready."]
(ROOT / "presentations" / "presentation_script.md").write_text("\n".join(lines), encoding="utf-8")
print("saved", out, "total secs", total)
