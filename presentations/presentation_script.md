# MachineSense AI: five-minute presentation script

Speaker: Syed Usama Ali (TRN-2026-002601). Total speaking time: about 5 minutes (roughly 300 seconds). Speak slowly; the figures carry the message.

## Slide 1  (about 25 seconds)

**What to say:** Hello, I am Syed Usama Ali. My project is called MachineSense AI. It predicts whether an industrial machine is about to fail, so the maintenance team can check it before it breaks. On the right you can already see why this is possible: the red dots, the failures, group at low speed with high torque.

**Key takeaway:** A machine-learning system that warns before a breakdown.

## Slide 2  (about 35 seconds)

**What to say:** Unexpected failures are expensive because they stop production. I asked a simple question: using just five readings from the machine, can we find the ones at risk? My system gives a failure probability, suggests which type of failure is likely, and explains the reason, so an engineer can decide what to inspect first.

**Key takeaway:** Predict failure early, and explain it.

## Slide 3  (about 40 seconds)

**What to say:** The data is the AI4I 2020 predictive maintenance dataset from the UCI repository, which is also listed on Kaggle. It has 10,000 rows and 14 columns. The label is Machine failure, zero or one. Only 339 rows, about three percent, are failures. That imbalance is important: a model that always says no failure is already 96.6 percent accurate, so I cannot judge models by accuracy.

**Key takeaway:** 10,000 rows, 3.4% failures, so accuracy is not enough.

## Slide 4  (about 45 seconds)

**What to say:** Two findings from the exploration. On the left, failures cluster at low speed with high torque. On the right, the failure rate is around two percent for fresh tools, but after 200 minutes of tool wear it jumps to about fifteen percent. Correlations on their own were weak, so I expected models that can learn combinations of features to work best.

**Key takeaway:** Failure depends on combinations: low speed + high torque, and tool wear > 200 min.

## Slide 5  (about 50 seconds)

**What to say:** I compared a dummy baseline with six algorithms using the same pipeline and five-fold cross-validation on the training data only. The baseline scores almost zero on the precision-recall measure and catches no failures. Logistic regression catches many failures but raises a lot of false alarms, with precision of only 0.18. The tree-based models, Random Forest, LightGBM and XGBoost, are clearly the best.

**Key takeaway:** Every model beats the baseline; tree ensembles win.

## Slide 6  (about 50 seconds)

**What to say:** The final choice is a tuned Random Forest. I picked it using cross-validated precision-recall scores on the training data, not the test set. On the held-out test set it finds 57 of the 68 real failures with only 7 false alarms, and the ROC-AUC is 0.98. To understand it I used SHAP. Speed, power, tool wear and torque matter most, which matches what we saw in the exploration. SHAP explains the model, it does not prove physical cause.

**Key takeaway:** Tuned Random Forest: 84% recall, 89% precision on unseen data.

## Slide 7  (about 50 seconds)

**What to say:** Finally, the application. I built a Streamlit app that uses the trained model. Here I typed low speed, high torque and heavy tool wear, and it shows a failure probability of ninety-nine percent, with the reasons. My contribution is an explainable model and an app that uses it. The limits are honest ones: the data is synthetic and has only 339 failures, so real plants need real data. The code is on GitHub. Thank you.

**Key takeaway:** A working, explainable tool, with honest limits.

Total: about 295 seconds (4.9 minutes).

Tip: for the live demo, open the app first (`streamlit run app.py`), go to Failure Prediction and press the button once so it is ready.