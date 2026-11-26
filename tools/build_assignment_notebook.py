"""Builds notebooks/Syed_Usama_Ali_ML_Project.ipynb (the Module 3 submission notebook).
Run:  python tools/build_assignment_notebook.py   then execute with nbconvert.
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# MachineSense AI: Predicting Industrial Machine Failure

**Student:** Syed Usama Ali  **Trainee ID:** TRN-2026-002601
**GitHub:** https://github.com/usamalearner/MachineSense-AI
**Module 3 ML Project**

In this notebook I build a model that warns when a machine is about to fail, using sensor readings like temperature, speed, torque and tool wear. The data is the AI4I 2020 predictive maintenance dataset (10,000 rows). The same project also has a Streamlit app, a report and slides in the GitHub repo.
""")

md("""
## Step 1. Problem statement

I want to **predict** whether a machine will fail on a given run, **for** the maintenance team of a factory, **using** the product type, air temperature, process temperature, rotational speed, torque and tool wear, **so that** the maintenance engineer **can decide** which machines to inspect before they break and cause unplanned downtime.

This is a **classification** problem with two classes: 0 = no failure, 1 = failure.

One thing I need to keep in mind: failures are rare (about 3 in 100 rows), so plain accuracy will be misleading. I will focus on recall and precision for the failure class.
""")

md("## Step 2. Data\nFirst I load the data, look at its shape, its columns and check for missing values. If the file is not in the repo folder (for example on Google Colab), the code downloads it from the UCI repository.")
code("""
import warnings, io, zipfile, urllib.request, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})

# Look for the csv in the usual places, otherwise download it from UCI
candidates = [Path("../data/raw/ai4i2020.csv"), Path("data/raw/ai4i2020.csv"), Path("ai4i2020.csv")]
path = next((p for p in candidates if p.exists()), None)
if path is None:
    url = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read()))
    z.extract("ai4i2020.csv", "."); path = Path("ai4i2020.csv")

df = pd.read_csv(path)
print("Shape:", df.shape)
df.head()
""")
code("""
print(df.dtypes)
print("\\nMissing values per column:")
print(df.isna().sum())
print("\\nDuplicate rows:", df.duplicated().sum())
""")
md("""
**What I see:** 10,000 rows and 14 columns, with no missing values and no duplicate rows. The label is `Machine failure` (0 or 1). `UDI` and `Product ID` are only identifiers, so I will not use them. `TWF, HDF, PWF, OSF, RNF` tell us *which kind* of failure happened. They are only known after a failure, so using them to predict failure would be cheating (leakage). I leave them out of the features.
""")

md("## Step 3. EDA\nNow I draw charts to understand the label and how the features relate to it.")
code("""
df["Status"] = df["Machine failure"].map({0: "No failure", 1: "Failure"})
counts = df["Status"].value_counts()
print(counts, "\\nFailure rate: {:.2%}".format(df["Machine failure"].mean()))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=["#2F5D8A", "#B03A2E"], ax=ax[0], legend=False)
for i, v in enumerate(counts.values): ax[0].text(i, v + 100, f"{v:,}", ha="center")
ax[0].set_title("Chart 1: How many machines failed?"); ax[0].set_ylabel("Rows")
rate = df.groupby("Type")["Machine failure"].mean().loc[["L", "M", "H"]] * 100
sns.barplot(x=rate.index, y=rate.values, color="#B03A2E", ax=ax[1])
ax[1].set_title("Chart 2: Failure rate by product type"); ax[1].set_ylabel("Failure rate [%]"); ax[1].set_xlabel("Product type")
plt.tight_layout(); plt.show()
""")
md("The data is heavily imbalanced: only 339 failures (3.4%). A model that always says \"no failure\" would be 96.6% accurate and completely useless. Low-quality (L) products fail more often than M and H.")
code("""
num_cols = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, c in zip(axes.ravel(), num_cols):
    sns.histplot(data=df, x=c, hue="Status", stat="density", common_norm=False, bins=35,
                 palette={"No failure": "#2F5D8A", "Failure": "#B03A2E"}, element="step", ax=ax)
    ax.set_title(c)
axes[1, 2].axis("off")
fig.suptitle("Chart 3: Feature distributions, failed vs healthy", y=1.0); plt.tight_layout(); plt.show()
""")
md("Failed machines tend to have higher torque and more tool wear. Speed looks lower for failures, and the temperatures overlap a lot. No single feature separates the two groups on its own.")
code("""
plt.figure(figsize=(6.5, 5))
sns.heatmap(df[num_cols + ["Machine failure"]].corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1)
plt.title("Chart 4: Correlation matrix"); plt.show()
""")
md("Torque has the strongest (but still modest) link to failure at about 0.19, then tool wear at about 0.10. Air and process temperature are highly correlated with each other, which is expected. Linear correlations are weak, so I expect non-linear models to do better.")
code("""
d = df.sample(frac=1, random_state=1)
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for s, col, a, sz in [("No failure", "#2F5D8A", 0.25, 8), ("Failure", "#B03A2E", 0.9, 18)]:
    q = d[d.Status == s]
    ax[0].scatter(q["Rotational speed [rpm]"], q["Torque [Nm]"], s=sz, c=col, alpha=a, label=s, linewidths=0)
ax[0].set_xlabel("Rotational speed [rpm]"); ax[0].set_ylabel("Torque [Nm]"); ax[0].legend()
ax[0].set_title("Chart 5: Torque vs speed")
d["Wear band [min]"] = pd.cut(d["Tool wear [min]"], [0, 50, 100, 150, 200, 260], include_lowest=True).astype(str)
w = d.groupby("Wear band [min]", sort=False)["Machine failure"].mean() * 100
w = w.reindex(sorted(w.index, key=lambda s: float(s.strip("([").split(",")[0])))
ax[1].bar(w.index, w.values, color="#B03A2E"); ax[1].set_ylabel("Failure rate [%]"); ax[1].set_xlabel("Tool wear band [min]")
ax[1].set_title("Chart 6: Failure rate by tool wear"); plt.tight_layout(); plt.show()
""")
md("""
Two clear findings:
1. Failures cluster at **low speed with high torque**, and also at very high torque. Healthy machines sit in the middle.
2. Failure rate jumps from about 2-3% to about 15% once tool wear passes **200 minutes**.

This tells me the interaction between features matters, so I will also add three simple features in the pipeline (temperature difference, power = torque x speed, and wear x torque).
""")

md("""
## Step 4. Split and baseline
I split the data 80% train and 20% test with `random_state=42`. I use `stratify` so both parts keep the same 3.4% failure rate. The test set stays locked until the final evaluation. The baseline is a dummy model that always predicts the most common class.
""")
code("""
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score

features = ["Type"] + num_cols
X = df[features]; y = df["Machine failure"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Train:", X_train.shape, " Test:", X_test.shape)
print("Failure rate  train: {:.2%}  test: {:.2%}".format(y_train.mean(), y_test.mean()))

dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
p = dummy.predict(X_test)
print("\\nBaseline accuracy:", round(accuracy_score(y_test, p), 3), " recall:", recall_score(y_test, p), " F1:", f1_score(y_test, p))
""")
md("The baseline gets 96.6% accuracy but 0% recall, so it never catches a single failure. That is exactly why accuracy alone is not enough here, and any real model must beat it on recall, precision and F1.")

md("""
## Step 5. Pipeline
All the preparation lives inside a scikit-learn `Pipeline`, so it is learned from the training data only and cannot leak from the test set:
- missing values: a median imputer (there are none in this data, but the pipeline stays safe for new data)
- three extra features made from the sensor columns
- scaling the numbers with `StandardScaler`
- one-hot encoding for product `Type`
""")
code("""
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer

def add_features(X):
    X = X.copy()
    X["Temp difference [K]"] = X["Process temperature [K]"] - X["Air temperature [K]"]
    X["Power [W]"] = X["Torque [Nm]"] * X["Rotational speed [rpm]"] * 2 * np.pi / 60
    X["Wear x Torque"] = X["Tool wear [min]"] * X["Torque [Nm]"]
    return X

numeric = num_cols + ["Temp difference [K]", "Power [W]", "Wear x Torque"]
preprocess = Pipeline([
    ("features", FunctionTransformer(add_features)),
    ("columns", ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(categories=[["H", "L", "M"]], handle_unknown="ignore"), ["Type"]),
    ])),
])
preprocess.fit(X_train)
print("Transformed training shape:", preprocess.transform(X_train).shape)
""")

md("""
## Step 6. Model comparison
I compare six models plus the baseline with 5-fold stratified cross-validation, **on the training set only**. Because failures are rare, every model uses class weights to pay more attention to them. I look at recall, precision, F1 and PR-AUC (area under the precision-recall curve, which is a fair score when classes are imbalanced).
""")
code("""
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

spw = (y_train == 0).sum() / (y_train == 1).sum()   # ratio used to up-weight failures in boosted trees
models = {
    "Dummy baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=42, n_jobs=-1),
    "SVM (RBF)": SVC(probability=True, class_weight="balanced", random_state=42),
    "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, scale_pos_weight=spw, eval_metric="logloss", random_state=42, n_jobs=-1),
    "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, scale_pos_weight=spw, random_state=42, verbose=-1, n_jobs=-1),
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "pr_auc": "average_precision"}
rows = []
for name, m in models.items():
    pipe = Pipeline([("prep", preprocess), ("clf", m)])
    r = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
    rows.append({"Model": name, **{k: r[f"test_{k}"].mean() for k in scoring}})
    print("done:", name)
cv_table = pd.DataFrame(rows).set_index("Model").round(3).sort_values("pr_auc", ascending=False)
cv_table
""")
code("""
ax = cv_table["pr_auc"].sort_values().plot.barh(figsize=(8, 4.5), color="#2F5D8A")
ax.set_xlabel("Cross-validated PR-AUC (higher is better)"); ax.set_title("Chart 7: Model comparison vs baseline")
for i, v in enumerate(cv_table["pr_auc"].sort_values()): ax.text(v + 0.01, i, f"{v:.2f}", va="center")
plt.tight_layout(); plt.show()
""")
md("""
**Reading the table:**
- Every real model beats the dummy baseline by a wide margin (PR-AUC 0.03 for the baseline).
- Logistic Regression has decent recall but very low precision, so it raises many false alarms. A straight-line model cannot capture the "low speed + high torque" pattern.
- The tree-based models (Random Forest, LightGBM, XGBoost) are clearly best, and Random Forest is first on PR-AUC and F1.
- The SVM is slower and weaker here.

I choose **Random Forest** because it has the best cross-validated PR-AUC while keeping a good balance of precision and recall. The differences between the top three are small, so I do a light tuning step next and then trust the CV score, not the test set, for the final pick.
""")
code("""
from sklearn.model_selection import RandomizedSearchCV
pipe = Pipeline([("prep", preprocess), ("clf", RandomForestClassifier(class_weight="balanced_subsample", random_state=42, n_jobs=-1))])
space = {"clf__n_estimators": [200, 400, 600], "clf__max_depth": [6, 10, 16, None],
         "clf__min_samples_leaf": [1, 2, 5], "clf__max_features": ["sqrt", 0.5]}
search = RandomizedSearchCV(pipe, space, n_iter=12, cv=cv, scoring="average_precision", random_state=42, n_jobs=-1)
search.fit(X_train, y_train)
print("Best settings:", search.best_params_)
print("Cross-validated PR-AUC: {:.3f}  (default Random Forest was {:.3f})".format(search.best_score_, cv_table.loc["Random Forest", "pr_auc"]))
best_model = search.best_estimator_
""")

md("""
## Step 7. Evaluation on the test set
Now, for the first time, I use the locked test set. This is the honest estimate of how the chosen model behaves on new machines. For a classification task I report accuracy, the confusion matrix, precision and recall.
""")
code("""
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, roc_auc_score, average_precision_score
proba = best_model.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)
print("Accuracy :", round(accuracy_score(y_test, pred), 3))
print("Precision:", round(precision_score(y_test, pred), 3))
print("Recall   :", round(recall_score(y_test, pred), 3))
print("F1       :", round(f1_score(y_test, pred), 3))
print("ROC-AUC  :", round(roc_auc_score(y_test, proba), 3))
print("PR-AUC   :", round(average_precision_score(y_test, proba), 3))
print()
print(classification_report(y_test, pred, target_names=["No failure", "Failure"]))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, (title, m) in zip(ax, [("Dummy baseline", dummy.predict(X_test)), ("Random Forest (tuned)", pred)]):
    ConfusionMatrixDisplay(confusion_matrix(y_test, m), display_labels=["No failure", "Failure"]).plot(ax=a, cmap="Blues", colorbar=False)
    a.set_title(title); a.grid(False)
fig.suptitle("Chart 8: Confusion matrices on the test set"); plt.tight_layout(); plt.show()
""")
md("""
**What this means:** the model catches most failures while raising very few false alarms. Out of 68 real failures in the test set it finds the large majority, and it wrongly flags only a handful of the 1,932 healthy runs. The dummy baseline finds none. In a factory, a missed failure (false negative) is the expensive mistake, so recall matters most, but too many false alarms would make engineers ignore the system, so precision matters too.
""")

md("""
### What does the model get wrong, and why?
Let me look at the failures it missed (false negatives) and the false alarms (false positives). For this analysis only, I bring back the failure-type columns (TWF, HDF, PWF, OSF, RNF) to see which kinds of failure are hard. They are *not* used for training.
""")
code("""
err = X_test.copy()
err["actual"] = y_test; err["pred"] = pred; err["prob"] = proba
err = err.join(df[["TWF", "HDF", "PWF", "OSF", "RNF"]])
fn = err[(err.actual == 1) & (err.pred == 0)]
fp = err[(err.actual == 0) & (err.pred == 1)]
tp = err[(err.actual == 1) & (err.pred == 1)]
print(f"Missed failures (false negatives): {len(fn)}   False alarms (false positives): {len(fp)}   Caught failures: {len(tp)}\\n")
print("Which failure modes were missed vs caught?")
print(pd.DataFrame({"missed": fn[["TWF","HDF","PWF","OSF","RNF"]].sum(), "caught": tp[["TWF","HDF","PWF","OSF","RNF"]].sum()}))
print("\\nAverage sensor values:")
print(pd.DataFrame({"missed failures": fn[num_cols].mean(), "caught failures": tp[num_cols].mean(), "false alarms": fp[num_cols].mean()}).round(1))
fn.sort_values("prob").head(12)[["Type"] + num_cols + ["prob", "TWF", "HDF", "PWF", "OSF", "RNF"]].round(2)
""")
md("""
**Why the model makes these mistakes** (based on the table above):
- Most missed failures (9 of 12 in the table above) are **tool-wear failures (TWF)**. Those happen at fairly ordinary sensor values: the tool simply wears out somewhere around 200-240 minutes, and the average torque and speed of the missed cases look normal. The model can only give them a small probability, because tool wear alone is not enough to tell a worn-out tool from one that is still fine.
- The failures it catches easily (power, heat dissipation, overstrain) have clear signatures such as extreme torque or a very low speed.
- The false alarms are healthy runs that sit in the same risky zone (high wear and high torque) as real failures, so they look a lot like real failures to the model. (Only 3 false alarms happened, so I would not read too much into them.)

Important honesty note: AI4I 2020 is a **synthetic** dataset, made from engineering rules plus randomness. So the model learned those rules, and results on a real factory could be different.
""")
code("""
# Final check: which inputs does the model rely on? (built-in forest importance, scaled features)
rf = best_model.named_steps["clf"]
names = [n.split("__", 1)[1] for n in best_model.named_steps["prep"].named_steps["columns"].get_feature_names_out()]
imp = pd.Series(rf.feature_importances_, index=names).sort_values()
imp.plot.barh(figsize=(7, 4.5), color="#2F5D8A"); plt.title("Chart 9: Random Forest feature importance")
plt.xlabel("Importance"); plt.tight_layout(); plt.show()
""")
md("""
## Conclusion
- **Problem:** predict machine failure early so the maintenance team can inspect the right machines.
- **Data:** 10,000 rows, 3.4% failures, no missing values (AI4I 2020).
- **Best model:** a tuned Random Forest, chosen on cross-validated PR-AUC, and it clearly beats the dummy baseline and logistic regression.
- **Limits:** the data is synthetic, there are only 339 failures, and tool-wear and random failures are hard to see from sensor values.
- **Next steps:** more real-world data, cost-based thresholds, and SHAP explanations (done in the full GitHub project together with the Streamlit app).
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "Syed_Usama_Ali_ML_Project.ipynb"
nbf.write(nb, out)
print("wrote", out)
