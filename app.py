"""MachineSense AI | Intelligent Predictive Maintenance  (run: streamlit run app.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from src.common import *
from src import predict as P
from src.explainability import shap_values

st.set_page_config(page_title="MachineSense AI | Intelligent Predictive Maintenance",
                   page_icon="⚙️", layout="wide")

NAVY, STEEL, AMBER, RED, GREEN = "#0E1A2B", "#1B2B42", "#F2A900", "#E0463A", "#3FB27F"
st.markdown(f"""
<style>
html, body, [class*="css"] {{ font-family: 'Georgia', 'Times New Roman', serif; }}
.stApp {{ background: {NAVY}; color: #E8EDF3; }}
section[data-testid="stSidebar"] {{ background: #0A121F; border-right: 1px solid #22344f; }}
h1, h2, h3 {{ color: #F4F7FB; letter-spacing: .2px; }}
.hero {{ padding: 18px 24px; border-radius: 10px; background: linear-gradient(90deg,#16263d,#0E1A2B);
        border-left: 5px solid {AMBER}; margin-bottom: 18px; }}
.hero h1 {{ margin: 0; font-size: 1.9rem; }} .hero p {{ margin: 4px 0 0; color: #AFC0D4; }}
.kpi {{ background: {STEEL}; border-radius: 10px; padding: 14px 18px; border-top: 3px solid {AMBER}; }}
.kpi .v {{ font-size: 1.8rem; font-weight: 700; color: #fff; }} .kpi .l {{ color: #9FB3CB; font-size: .85rem; }}
.badge {{ display:inline-block; padding: 6px 16px; border-radius: 20px; font-weight: 700; color: #0E1A2B; }}
header[data-testid="stHeader"] {{ background: {NAVY}; }}
.note {{ color:#9FB3CB; font-size:.85rem; }}
div[data-testid="stMetricValue"] {{ color: #fff; }}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return P.load_model()


@st.cache_resource
def get_fmodels():
    return P.load_failure_models()


@st.cache_data
def get_data():
    return load_raw()


@st.cache_data
def get_results():
    return (pd.read_csv(MET_DIR / "model_comparison.csv"), pd.read_csv(MET_DIR / "failure_type_metrics.csv"),
            pd.read_csv(MET_DIR / "test_probabilities.csv", index_col=0))


def kpi(col, value, label):
    col.markdown(f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div></div>', unsafe_allow_html=True)


def style(fig, h=380):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Georgia, serif"), height=h, margin=dict(l=10, r=10, t=40, b=10))
    return fig


summary, data = P.load_summary(), get_data()
comp, ftm, probs = get_results()
model, fmodels = get_model(), get_fmodels()
THR = summary["decision_threshold"]
SEL = summary["selected_model"]
M = summary["test_metrics_tuned_threshold"]

st.sidebar.markdown("## ⚙️ MachineSense AI")
st.sidebar.caption("Intelligent Predictive Maintenance")
page = st.sidebar.radio("Navigate", ["Overview", "Failure Prediction", "Failure Type Analysis",
                                     "Model Comparison", "Explainable AI", "Dataset Analytics"])
st.sidebar.markdown("---")
st.sidebar.caption("Trained on the AI4I 2020 synthetic benchmark. Not connected to real machines. "
                   "Outputs support learning and demonstration, not safety decisions.")

st.markdown('<div class="hero"><h1>MachineSense AI | Intelligent Predictive Maintenance</h1>'
            '<p>Explainable machine failure prediction and classification</p></div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ Overview
if page == "Overview":
    st.write("MachineSense AI predicts whether a machine is likely to fail from five operating readings "
             "(air temperature, process temperature, rotational speed, torque and tool wear) plus the product type. "
             "It compares six algorithms against a baseline, explains the winner with SHAP, and also estimates "
             "which failure mode is involved.")
    c = st.columns(4)
    kpi(c[0], f"{len(data):,}", "Records in dataset")
    kpi(c[1], f"{int(data[TARGET].sum())} ({data[TARGET].mean():.1%})", "Machine failures")
    kpi(c[2], SEL.replace(" (tuned)", ""), "Selected model (tuned)")
    kpi(c[3], f"{M['roc_auc']:.3f}", "Test ROC-AUC")
    c = st.columns(4)
    kpi(c[0], f"{M['recall']:.1%}", "Failure recall (test)")
    kpi(c[1], f"{M['precision']:.1%}", "Failure precision (test)")
    kpi(c[2], f"{M['f1']:.3f}", "F1-score (test)")
    kpi(c[3], f"{M['pr_auc']:.3f}", "PR-AUC (test)")
    st.write("")
    l, r = st.columns(2)
    vc = data[TARGET].map({0: "No failure", 1: "Failure"}).value_counts()
    f = px.pie(values=vc.values, names=vc.index, hole=.55, color=vc.index,
               color_discrete_map={"No failure": "#2F6DB5", "Failure": RED}, title="Failure vs non-failure")
    l.plotly_chart(style(f), width="stretch")
    rate = data.groupby("Type")[TARGET].mean().loc[["L", "M", "H"]] * 100
    f = px.bar(x=rate.index, y=rate.values, labels={"x": "Product type", "y": "Failure rate [%]"},
               title="Failure rate by product type", color_discrete_sequence=[AMBER])
    r.plotly_chart(style(f), width="stretch")
    st.info(f"Selection rule: {summary['selection_rule']}. The decision threshold ({THR:.2f}) maximises F1 on "
            "out-of-fold training predictions. The 2,000-row test set was used only for the final report.")

# ------------------------------------------------------------------ Prediction
elif page == "Failure Prediction":
    st.subheader("Machine failure prediction")
    with st.form("inp"):
        c = st.columns(3)
        ptype = c[0].selectbox("Product type", ["L", "M", "H"], help="L = low, M = medium, H = high quality variant")
        air = c[1].number_input("Air temperature [K]", 250.0, 400.0, 300.0, 0.1)
        proc = c[2].number_input("Process temperature [K]", 250.0, 420.0, 310.0, 0.1)
        c = st.columns(3)
        rpm = c[0].number_input("Rotational speed [rpm]", 0.0, 10000.0, 1500.0, 10.0)
        tq = c[1].number_input("Torque [Nm]", 0.0, 300.0, 40.0, 0.5)
        wear = c[2].number_input("Tool wear [min]", 0.0, 1000.0, 100.0, 1.0)
        go_ = st.form_submit_button("Predict failure risk", type="primary")
    if go_:
        try:
            row = P.make_row(ptype, air, proc, rpm, tq, wear)
        except ValueError as e:
            st.error(str(e)); st.stop()
        for w in P.input_warnings(row):
            st.warning(w)
        res = P.predict_failure(model, row, THR)
        st.session_state["last_row"] = row
        colr = {"Low": GREEN, "Moderate": AMBER, "High": "#F07B3F", "Very high": RED}[res["risk"]]
        a, b, c = st.columns([1.2, 1, 1])
        g = go.Figure(go.Indicator(mode="gauge+number", value=res["probability"] * 100, number={"suffix": "%"},
                                   title={"text": "Failure probability"},
                                   gauge={"axis": {"range": [0, 100]}, "bar": {"color": colr},
                                          "steps": [{"range": [0, 20], "color": "#1f3b2f"},
                                                    {"range": [20, THR * 100], "color": "#4a3d17"},
                                                    {"range": [THR * 100, 80], "color": "#4d2c1a"},
                                                    {"range": [80, 100], "color": "#4d1d1a"}]}))
        a.plotly_chart(style(g, 300), width="stretch")
        b.markdown("**Predicted class**")
        b.markdown(f'<span class="badge" style="background:{RED if res["predicted_class"] else GREEN}">'
                   f'{"FAILURE LIKELY" if res["predicted_class"] else "NO FAILURE"}</span>', unsafe_allow_html=True)
        b.markdown("<br>**Risk category**", unsafe_allow_html=True)
        b.markdown(f'<span class="badge" style="background:{colr}">{res["risk"]}</span>', unsafe_allow_html=True)
        c.metric("Decision threshold", f"{THR:.2f}")
        c.caption("Probabilities come from a class-weighted Random Forest and are model scores, not calibrated "
                  "real-world frequencies. Risk bands: Low < 0.20, Moderate < threshold, High < 0.80, Very high >= 0.80. "
                  "These are project bands, not safety standards.")
        st.markdown("#### Most influential variables for this input")
        Xt, sv, base = shap_values(model, row)
        contrib = pd.Series(sv[0], index=Xt.columns).sort_values(key=abs, ascending=True).tail(8)
        f = go.Figure(go.Bar(x=contrib.values, y=contrib.index, orientation="h",
                             marker_color=[RED if v > 0 else "#2F6DB5" for v in contrib.values]))
        f.update_layout(xaxis_title="SHAP contribution (red raises failure score, blue lowers it)")
        st.plotly_chart(style(f, 330), width="stretch")
        st.markdown("#### Inspection considerations")
        for t in P.recommendations(row, res):
            st.markdown(f"- {t}")

# ------------------------------------------------------------------ Failure types
elif page == "Failure Type Analysis":
    st.subheader("Failure type analysis")
    st.write("Each failure mode has its own binary model. The probabilities below are **independent** "
             "(they do not add up to 100%), because one machine can show more than one mode.")
    row = st.session_state.get("last_row")
    if row is None:
        row = P.make_row("L", 300.0, 310.0, 1400.0, 55.0, 215.0)
        st.caption("No prediction submitted yet, so this example input is shown (type L, 1400 rpm, 55 Nm, 215 min wear). "
                   "Submit values on the Failure Prediction page to analyse your own input.")
    st.dataframe(row, hide_index=True)
    ft = P.predict_failure_types(fmodels, row)
    cols = st.columns(5)
    for c, (lab, d) in zip(cols, ft.items()):
        n = int(ftm.loc[ftm.label == lab, "positives_test"].iloc[0])
        c.metric(f"{lab}: {FAIL_NAMES[lab]}", f"{d['probability']:.1%}", "flagged" if d["flag"] else "not flagged",
                 delta_color="inverse" if d["flag"] else "off")
        if n < 10:
            c.caption(f"Only {n} test positives: low reliability.")
    f = px.bar(x=list(ft), y=[d["probability"] for d in ft.values()], labels={"x": "Failure mode", "y": "Probability"},
               color_discrete_sequence=[AMBER])
    st.plotly_chart(style(f, 320), width="stretch")
    st.markdown("##### How trustworthy is each label?")
    show = ftm[["label", "positives_test", "precision", "recall", "f1"]].copy()
    show["reliability"] = np.where(ftm.positives_test < 10, "very limited", np.where(ftm.f1 < 0.5, "weak", "good"))
    st.dataframe(show.round(3), hide_index=True)
    st.caption("Failure types are learned from the dataset's labels. They are not independently validated industrial diagnoses. "
               "TWF and RNF in particular have very few examples and low scores.")

# ------------------------------------------------------------------ Model comparison
elif page == "Model Comparison":
    st.subheader("Model comparison")
    cols = ["model", "cv_pr_auc", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc", "test_pr_auc",
            "test_specificity", "fit_seconds"]
    t = comp[cols].copy().sort_values("cv_pr_auc", ascending=False)
    st.dataframe(t.round(3), hide_index=True, width="stretch")
    st.caption("Dummy baseline = predicts the majority class. cv_pr_auc is 5-fold CV on the training set (used for selection); "
               "the test_ columns come from the untouched 2,000-row test set at threshold 0.5.")
    names = [n for n in probs.columns if n != "y_true" and n != "Dummy baseline"]
    pick = st.multiselect("Models in curves", names, default=[SEL, "Logistic Regression", "LightGBM"])
    y = probs.y_true
    l, r = st.columns(2)
    f1, f2 = go.Figure(), go.Figure()
    for n in pick:
        fp, tp, _ = roc_curve(y, probs[n]); f1.add_trace(go.Scatter(x=fp, y=tp, name=n, mode="lines"))
        p, rc, _ = precision_recall_curve(y, probs[n]); f2.add_trace(go.Scatter(x=rc, y=p, name=n, mode="lines"))
    f1.update_layout(title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate")
    f2.update_layout(title="Precision-recall curves", xaxis_title="Recall", yaxis_title="Precision")
    l.plotly_chart(style(f1, 400), width="stretch"); r.plotly_chart(style(f2, 400), width="stretch")
    m = st.selectbox("Confusion matrix for", names, index=names.index(SEL))
    thr = THR if m == SEL else 0.5
    cm = confusion_matrix(y, (probs[m] >= thr).astype(int), labels=[0, 1])
    f = px.imshow(cm, text_auto=True, x=["Healthy", "Failure"], y=["Healthy", "Failure"], color_continuous_scale="Blues",
                  labels=dict(x="Predicted", y="Actual"), title=f"{m} (threshold {thr:.2f})")
    st.plotly_chart(style(f, 380), width="stretch")
    st.markdown("**Trade-off.** A missed failure (false negative) can mean unplanned downtime; a false alarm costs an unnecessary "
                "inspection. That is why failure recall, PR-AUC and F1 were used for selection instead of accuracy, "
                "which a do-nothing model already scores 96.6% on.")

# ------------------------------------------------------------------ XAI
elif page == "Explainable AI":
    st.subheader("Explainable AI (SHAP)")
    imp = pd.read_csv(MET_DIR / "shap_importance.csv", index_col=0)["mean_abs_shap"].sort_values()
    f = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=AMBER))
    f.update_layout(title="Global importance: mean |SHAP|")
    st.plotly_chart(style(f, 420), width="stretch")
    l, r = st.columns(2)
    l.image(str(FIG_DIR / "fig16_shap_beeswarm.png"), caption="SHAP beeswarm (test set)")
    r.image(str(FIG_DIR / "fig17_shap_dependence.png"), caption="SHAP dependence in physical units")
    st.markdown("##### Individual explanation")
    l, r = st.columns(2)
    l.image(str(FIG_DIR / "fig18_shap_waterfall_failure.png"), caption="A test record predicted as failure")
    r.image(str(FIG_DIR / "fig18_shap_waterfall_healthy.png"), caption="A test record predicted healthy")
    st.caption("SHAP shows how the trained model uses its inputs. It is attribution, not proof of physical cause. "
               "The dataset is synthetic, so these patterns reflect how it was generated.")

# ------------------------------------------------------------------ Dataset analytics
else:
    st.subheader("Dataset analytics")
    d = data.copy(); d["Status"] = d[TARGET].map({0: "No failure", 1: "Failure"})
    cmap = {"No failure": "#2F6DB5", "Failure": RED}
    x = st.selectbox("X axis", BASE_NUM, index=2); yv = st.selectbox("Y axis", BASE_NUM, index=3)
    d2 = pd.concat([d[d.Status == "No failure"].sample(3000, random_state=1), d[d.Status == "Failure"]])
    f = px.scatter(d2, x=x, y=yv, color="Status", color_discrete_map=cmap, opacity=.6, title=f"{yv} vs {x}")
    st.plotly_chart(style(f, 440), width="stretch")
    l, r = st.columns(2)
    cm = d[BASE_NUM + [TARGET]].corr()
    r.plotly_chart(style(px.imshow(cm, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation matrix"), 440), width="stretch")
    f = px.histogram(d, x=WEAR, color="Status", barmode="overlay", histnorm="probability density",
                     color_discrete_map=cmap, title="Tool wear distribution")
    l.plotly_chart(style(f, 440), width="stretch")
    n = d[FAIL_TYPES].sum().rename("positives").reset_index().rename(columns={"index": "mode"})
    f = px.bar(n, x="mode", y="positives", color_discrete_sequence=[AMBER], title="Failure-mode counts (labels may overlap)")
    st.plotly_chart(style(f, 320), width="stretch")
    st.dataframe(d[BASE_NUM].describe().round(2))
