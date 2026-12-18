"""Part B, Stage 2: cancellation-risk classifier (rare event), chunk 1 = tasks 9 to 11.
Run from the repository root (PowerShell):
    $env:PYTHONPATH = "."
    python scripts/partB_cancel.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (NUMERIC_FEATURES, CATEGORICAL_FEATURES, build_features,
                          get_freq_counts, make_pipeline)
from src.report_utils import df_to_markdown, upsert_section

np.random.seed(42)
REPORT = "reports/partB_cancel_risk.md"
if not os.path.exists(REPORT):
    os.makedirs("reports", exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("# Part B, Stage 2: Cancellation-risk classifier\n\n")

COST_FN, COST_FP = 120, 15          # INR: missed cancellation / unnecessary confirmation call
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
freq_counts = get_freq_counts(train)
y_train, y_test = train["cancelled"], test["cancelled"]
X_train = train.drop(columns=["cancelled"])
X_test = test.drop(columns=["cancelled"])


def metrics_at(y_true, proba, threshold=0.5):
    """Confusion matrix cells and precision / recall / F1 at a threshold."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": float(precision_score(y_true, pred, zero_division=0)),
            "recall": float(recall_score(y_true, pred, zero_division=0)),
            "f1": float(f1_score(y_true, pred, zero_division=0))}


def confusion_md(m):
    cm = pd.DataFrame([[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
                      index=["actual: not cancelled", "actual: cancelled"],
                      columns=["predicted: not cancelled", "predicted: cancelled"])
    cm.index.name = "actual vs predicted"
    return df_to_markdown(cm, "{:.0f}")


# =====================================================================
# Task 9: framing and imbalance diagnostics
# =====================================================================
n_pos_tr, n_pos_te = int(y_train.sum()), int(y_test.sum())
rate_tr, rate_te = y_train.mean(), y_test.mean()
dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
dummy_acc = float(accuracy_score(y_test, dummy.predict(X_test)))
no_skill_pr_auc = float(rate_te)                      # a no-skill classifier's PR-AUC equals the positive rate
print(f"Positive class = cancelled (1). Train: {n_pos_tr} of {len(y_train)} ({rate_tr:.4f}); "
      f"test: {n_pos_te} of {len(y_test)} ({rate_te:.4f})")
print(f"'Never cancelled' dummy accuracy on test = {dummy_acc:.4f}; no-skill PR-AUC = {no_skill_pr_auc:.4f}")

counts = pd.DataFrame({"set": ["train", "test"], "orders": [len(y_train), len(y_test)],
                       "cancelled (positive)": [n_pos_tr, n_pos_te],
                       "not cancelled": [len(y_train) - n_pos_tr, len(y_test) - n_pos_te],
                       "positive rate": [rate_tr, rate_te]})
task9 = f"""**Positive class:** `cancelled = 1` (the rare event we want to catch).

{df_to_markdown(counts, "{:.4f}", index=False)}

- Accuracy of a dummy classifier that always says "never cancelled" (test set): **{dummy_acc:.4f}**
- Precision-recall AUC of a no-skill classifier (equals the positive rate, test set): **{no_skill_pr_auc:.4f}**

Why accuracy and ROC-AUC are poor headline metrics here: with only about one order in fifteen cancelled, a model that never flags anything already scores about {dummy_acc * 100:.1f} percent accuracy while catching no cancellation at all, and ROC-AUC can look comfortable because the huge number of easy negatives keeps the false-positive rate tiny. Precision-recall AUC is preferred because it looks only at how well we find the rare positives (recall) without raising false alarms (precision), and its no-skill baseline ({no_skill_pr_auc:.3f}) is low enough that real skill shows clearly.
"""
upsert_section(REPORT, "Framing and imbalance diagnostics (task 9)", task9)

# =====================================================================
# Task 10: leakage audit with evidence
# =====================================================================
leak_cols = ["refund_issued", "delivery_time_min"]


def _leaky_matrix(df):
    f = build_features(df, freq_counts)
    return f.assign(**{c: df[c].to_numpy() for c in leak_cols})


leak_pre = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
     NUMERIC_FEATURES + leak_cols),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]),
     CATEGORICAL_FEATURES)])
leak_model = Pipeline([("prep", leak_pre), ("lr", LogisticRegression(max_iter=2000))])
leak_model.fit(_leaky_matrix(train), y_train)
auc_leaky = float(roc_auc_score(y_test, leak_model.predict_proba(_leaky_matrix(test))[:, 1]))

clean_lr = make_pipeline(LogisticRegression(max_iter=2000), freq_counts, linear=True).fit(X_train, y_train)
auc_clean = float(roc_auc_score(y_test, clean_lr.predict_proba(X_test)[:, 1]))
print(f"\nLeakage demo (test ROC-AUC, reporting figure): with refund_issued + delivery_time_min = {auc_leaky:.4f}; "
      f"leak-free = {auc_clean:.4f}")

register = pd.DataFrame([
    ["cancelled", "target", "the label we predict"],
    ["refund_issued", "EXCLUDED (leak)", "recorded after the order outcome; it equals 1 for every cancelled order, so it gives the answer away"],
    ["delivery_time_min", "EXCLUDED (leak)", "only known once the order is delivered; a cancelled order never gets a normal delivery time"],
    ["order_id, customer_id", "excluded", "identifiers with no predictive meaning"],
    ["restaurant_id, order_ts", "replaced", "frequency encoding, hour features (same as Stage 1)"],
    ["is_value_outlier", "excluded", "helper flag from Part A, not an order-time input"],
    ["prep_time_min", "KEPT", "same decision as Stage 1: the kitchen's quoted preparation time, known when the restaurant accepts the order (the moment the risk is scored)"],
    ["rider_load", "KEPT", "same decision as Stage 1: known at dispatch, before the order is delivered"],
], columns=["column", "decision", "reason"])

task10 = f"""**Evidence of leakage.** A plain logistic regression was trained twice and evaluated on the test set (reporting figures only):

| Feature set | Test ROC-AUC |
|---|---|
| Leak-free features + `refund_issued` + `delivery_time_min` | **{auc_leaky:.4f}** |
| Leak-free features only | {auc_clean:.4f} |

The near-perfect score of the first model is too good to be true: `refund_issued` is recorded after the outcome (it is 1 for every cancelled order) and `delivery_time_min` exists only after delivery, so neither is available when we need to decide whether to call the customer. Both are removed, and everything that follows uses the leak-free feature set (same `build_features` as Stage 1).

### Leakage register (Stage 2 additions)
{df_to_markdown(register, index=False)}
"""
upsert_section(REPORT, "Leakage audit (task 10)", task10)

# =====================================================================
# Task 11: logistic regression, default and class-weighted
# =====================================================================
lr_default = make_pipeline(LogisticRegression(max_iter=2000), freq_counts, linear=True).fit(X_train, y_train)
lr_weighted = make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), freq_counts, linear=True).fit(X_train, y_train)
proba_default = lr_default.predict_proba(X_test)[:, 1]
proba_weighted = lr_weighted.predict_proba(X_test)[:, 1]
m_def, m_wt = metrics_at(y_test, proba_default), metrics_at(y_test, proba_weighted)

# verify precision, recall and F1 BY HAND from the confusion-matrix cells
for m in (m_def, m_wt):
    tp, fp, fn = m["tp"], m["fp"], m["fn"]
    hand_p = tp / (tp + fp) if (tp + fp) else 0.0
    hand_r = tp / (tp + fn) if (tp + fn) else 0.0
    hand_f1 = 2 * hand_p * hand_r / (hand_p + hand_r) if (hand_p + hand_r) else 0.0
    assert abs(hand_p - m["precision"]) < 1e-12 and abs(hand_r - m["recall"]) < 1e-12 and abs(hand_f1 - m["f1"]) < 1e-12
print("\nHand-computed precision, recall and F1 equal the library values (assertions passed).")

five = np.argsort(np.abs(proba_default - 0.5))[:5]     # the five test orders whose probability is closest to the 0.5 cut-off
five_df = pd.DataFrame({"test row": five, "predicted probability": proba_default[five],
                        "predicted class at 0.5": (proba_default[five] >= 0.5).astype(int),
                        "actual": y_test.to_numpy()[five]})
cmp = pd.DataFrame({
    "model": ["logistic regression, default", "logistic regression, class weights"],
    "precision": [m_def["precision"], m_wt["precision"]],
    "recall": [m_def["recall"], m_wt["recall"]],
    "F1": [m_def["f1"], m_wt["f1"]],
})
print(cmp.round(4).to_string(index=False))
print(f"Default: tp={m_def['tp']} fp={m_def['fp']} fn={m_def['fn']} | weighted: tp={m_wt['tp']} fp={m_wt['fp']} fn={m_wt['fn']}")

task11 = f"""Logistic regression on the leak-free features (`build_features` -> preprocessing -> model), fitted on the training set. Reporting figures on the test set at the default threshold 0.5.

**Default settings**

{confusion_md(m_def)}

**With class weights inversely proportional to class frequency** (`class_weight="balanced"`)

{confusion_md(m_wt)}

{df_to_markdown(cmp, "{:.4f}", index=False)}

Class predictions versus probabilities. A class prediction is just "probability at or above 0.5". These are the five test orders whose predicted probability is closest to that cut-off, so you can see where the class flips:

{df_to_markdown(five_df, "{:.4f}", index=False)}

The default model flags only {m_def["tp"] + m_def["fp"]} of {len(y_test)} test orders at 0.5 and so catches just {m_def["tp"]} of the {n_pos_te} real cancellations (recall {m_def["recall"]:.3f}): many real cancellations have a probability well above average but still below 0.5, and the class prediction throws that information away. Class weights make the model more willing to flag orders: recall rises to {m_wt["recall"]:.3f}, but precision falls to {m_wt["precision"]:.3f} because of {m_wt["fp"]} false alarms. Precision, recall and F1 were also computed by hand from the confusion-matrix cells and match the library values exactly (assertions pass).
"""
upsert_section(REPORT, "Logistic regression (task 11)", task11)
print("\nTasks 9 to 11 written to", REPORT)