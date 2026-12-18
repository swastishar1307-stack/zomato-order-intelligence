"""Part B, Stage 2: cancellation-risk classifier (rare event), tasks 9 to 16.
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


# =====================================================================
# Task 12: five approaches compared with stratified 5-fold CV (resampling ONLY inside training folds)
# =====================================================================
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier
from src.features import make_preprocessor

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)       # the SAME folds for every approach
neg_pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())


def smote_pipeline():
    """build_features -> preprocessing -> SMOTE -> logistic regression.
    imblearn's Pipeline applies SMOTE only while fitting, so a validation fold or the test set is never oversampled."""
    return ImbPipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear=True)),
        ("smote", SMOTE(random_state=42)),
        ("model", LogisticRegression(max_iter=2000)),
    ])


approaches = {
    "(a) logistic regression, default": make_pipeline(LogisticRegression(max_iter=2000), freq_counts, linear=True),
    "(b) logistic regression, class weights": make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), freq_counts, linear=True),
    "(c) logistic regression + SMOTE in folds": smote_pipeline(),
    "(d) random forest, class weights": make_pipeline(RandomForestClassifier(n_estimators=200, min_samples_leaf=10, class_weight="balanced",
                                                                           random_state=42, n_jobs=-1), freq_counts, linear=False),
    "(e) XGBoost, scale_pos_weight": make_pipeline(XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                                                                 colsample_bytree=0.8, scale_pos_weight=neg_pos_ratio,
                                                                 random_state=42, n_jobs=-1), freq_counts, linear=False),
}
scoring = {"precision": "precision", "recall": "recall", "f1": "f1",
           "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cv_rows = []
for name, pipe in approaches.items():
    r = cross_validate(clone(pipe), X_train, y_train, cv=skf, scoring=scoring)
    cv_rows.append({"approach": name,
                    "precision": r["test_precision"].mean(), "recall": r["test_recall"].mean(), "F1": r["test_f1"].mean(),
                    "PR-AUC": r["test_pr_auc"].mean(), "PR-AUC fold sd": r["test_pr_auc"].std(),
                    "ROC-AUC": r["test_roc_auc"].mean()})
    print(f"{name}: PR-AUC = {r['test_pr_auc'].mean():.4f} (+/- {r['test_pr_auc'].std():.4f}), recall = {r['test_recall'].mean():.3f}")
cv_table = pd.DataFrame(cv_rows)
best_i = int(cv_table["PR-AUC"].idxmax())
best_name = cv_table.loc[best_i, "approach"]
sorted_pr = cv_table["PR-AUC"].sort_values(ascending=False).to_numpy()
near_tie = (sorted_pr[0] - sorted_pr[1]) < cv_table.loc[best_i, "PR-AUC fold sd"]
print("\nBest by mean cross-validated PR-AUC:", best_name, "| near-tie with runner-up:", bool(near_tie))

task12 = f"""Stratified 5-fold cross-validation on the training set (`shuffle=True`, `random_state=42`; the same folds for every approach). SMOTE runs only inside `imblearn.pipeline.Pipeline`, i.e. only on the training part of each fold; validation folds and the test set are never oversampled. Metrics are at the default 0.5 threshold, except the two AUCs. Class-weight and `scale_pos_weight` ({neg_pos_ratio:.1f} = negatives per positive) models are described in the approach names.

{df_to_markdown(cv_table, "{:.4f}", index=False)}

**Best approach by mean cross-validated PR-AUC: {best_name}** ({cv_table.loc[best_i, 'PR-AUC']:.4f}).
{"The top two means differ by less than one fold standard deviation, so this is a near-tie, not a clear win; the stated criterion still picks the highest mean." if near_tie else "The winner is ahead of the runner-up by more than one fold standard deviation."}
"""
upsert_section(REPORT, "Five approaches compared (task 12)", task12)

# =====================================================================
# Task 13: interpretable decision tree, pruning, Gini by hand
# =====================================================================
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier, export_text

full_pipe = make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=42), freq_counts, linear=False).fit(X_train, y_train)
gs_tree = GridSearchCV(make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=42), freq_counts, linear=False),
                       {"model__max_depth": [2, 3, 4, 5], "model__min_samples_leaf": [20, 50, 100]},
                       scoring="average_precision", cv=skf)
gs_tree.fit(X_train, y_train)
pruned_pipe = gs_tree.best_estimator_
tree_full, tree_pruned = full_pipe.named_steps["model"], pruned_pipe.named_steps["model"]


def ap(pipe, X, y):
    return float(average_precision_score(y, pipe.predict_proba(X)[:, 1]))


tree_table = pd.DataFrame([
    {"tree": "no depth limit", "depth": tree_full.get_depth(), "leaves": tree_full.get_n_leaves(),
     "train PR-AUC": ap(full_pipe, X_train, y_train), "test PR-AUC": ap(full_pipe, X_test, y_test)},
    {"tree": f"pruned {gs_tree.best_params_}".replace("model__", ""), "depth": tree_pruned.get_depth(), "leaves": tree_pruned.get_n_leaves(),
     "train PR-AUC": ap(pruned_pipe, X_train, y_train), "test PR-AUC": ap(pruned_pipe, X_test, y_test)},
])
tree_table["train - test gap"] = tree_table["train PR-AUC"] - tree_table["test PR-AUC"]

# Gini impurity of the root node BY HAND: 1 - sum of squared class proportions
p1 = float(y_train.mean())
gini_hand = 1.0 - (p1 ** 2 + (1 - p1) ** 2)
for t in (tree_full, tree_pruned):
    assert abs(gini_hand - t.tree_.impurity[0]) < 1e-9, "hand-computed Gini differs from the library's root impurity"
print(f"\nRoot Gini by hand = {gini_hand:.6f} equals the library value (assertion passed)")
print(tree_table.round(4).to_string(index=False))

names = [n.split("__", 1)[1] for n in pruned_pipe.named_steps["prep"].get_feature_names_out()]
rules = export_text(tree_pruned, feature_names=names, max_depth=4)

FENCE = chr(96) * 3          # three backticks, used to draw a code block in the report
task13 = f"""Decision trees (Gini criterion) on the leak-free features. The pruned tree's `max_depth` and `min_samples_leaf` were chosen by 5-fold cross-validated PR-AUC on the training set.

{df_to_markdown(tree_table, "{:.4f}", index=False)}

The unlimited tree memorises the training data (train PR-AUC near 1) and falls apart on the test set; pruning shrinks the train-test gap from {tree_table.loc[0, 'train - test gap']:.3f} to {tree_table.loc[1, 'train - test gap']:.3f}.

**Root-node Gini impurity by hand:** p(cancelled) = {p1:.6f}, so Gini = 1 - (p1^2 + (1 - p1)^2) = **{gini_hand:.6f}**. The library's root impurity matches to within 1e-9 (assertion passed).

Rules of the pruned tree (depth at most 4):

{FENCE}
{rules}
{FENCE}
"""
upsert_section(REPORT, "Decision tree and pruning (task 13)", task13)

# =====================================================================
# Task 14: choose the threshold by BUSINESS COST (training out-of-fold predictions only)
# =====================================================================
import json

chosen_pipe = approaches[best_name]
oof = cross_val_predict(clone(chosen_pipe), X_train, y_train, cv=skf, method="predict_proba")[:, 1]
thresholds = np.round(np.arange(5, 96) / 100, 2)                 # 0.05, 0.06, ..., 0.95


def cost_per_1000(y_true, proba, thr):
    pred = (proba >= thr).astype(int)
    fn = int(((pred == 0) & (np.asarray(y_true) == 1)).sum())
    fp = int(((pred == 1) & (np.asarray(y_true) == 0)).sum())
    return (COST_FN * fn + COST_FP * fp) / len(y_true) * 1000


sweep = pd.DataFrame({"threshold": thresholds, "cost per 1000 orders (INR)": [cost_per_1000(y_train, oof, t) for t in thresholds]})
best_thr = float(sweep.loc[sweep["cost per 1000 orders (INR)"].idxmin(), "threshold"])
best_oof_cost = float(sweep["cost per 1000 orders (INR)"].min())
print(f"\nCost sweep on out-of-fold training predictions: best threshold = {best_thr:.2f}, cost = {best_oof_cost:.0f} INR per 1000 orders")

# fit the chosen model on the whole training set, apply the FIXED threshold to the test set
final_cancel_pipe = clone(chosen_pipe).fit(X_train, y_train)
proba_test = final_cancel_pipe.predict_proba(X_test)[:, 1]
m_thr, m_half = metrics_at(y_test, proba_test, best_thr), metrics_at(y_test, proba_test, 0.5)
cost_thr, cost_half = cost_per_1000(y_test, proba_test, best_thr), cost_per_1000(y_test, proba_test, 0.5)
flag_none = COST_FN * n_pos_te / len(y_test) * 1000
flag_all = COST_FP * (len(y_test) - n_pos_te) / len(y_test) * 1000
print(f"TEST at threshold {best_thr:.2f}: cost = {cost_thr:.0f}, recall = {m_thr['recall']:.3f}, precision = {m_thr['precision']:.3f} | at 0.5: cost = {cost_half:.0f}")

os.makedirs("models", exist_ok=True)
with open("models/cancel_threshold.json", "w", encoding="utf-8") as f:
    json.dump({"threshold": best_thr, "model": best_name, "cost_false_negative_inr": COST_FN, "cost_false_positive_inr": COST_FP,
               "oof_cost_per_1000_orders_inr": round(best_oof_cost, 2)}, f, indent=2)

near = sweep.iloc[::10].copy()           # every 10th threshold, to keep the report table short
cmp_test = pd.DataFrame([
    {"threshold": f"{best_thr:.2f} (chosen by cost)", "cost per 1000 (INR)": cost_thr, "recall": m_thr["recall"], "precision": m_thr["precision"]},
    {"threshold": "0.50 (default)", "cost per 1000 (INR)": cost_half, "recall": m_half["recall"], "precision": m_half["precision"]},
    {"threshold": "flag nobody", "cost per 1000 (INR)": flag_none, "recall": 0.0, "precision": float("nan")},
    {"threshold": "flag everybody", "cost per 1000 (INR)": flag_all, "recall": 1.0, "precision": n_pos_te / len(y_test)},
])
task14 = f"""**Costs:** a missed cancellation (false negative) costs INR {COST_FN}; an unnecessary confirmation call (false positive) costs INR {COST_FP}.
Expected cost per 1000 orders = (120 x false negatives + 15 x false positives) / number of orders x 1000.

The chosen model ({best_name}) produced out-of-fold probabilities on the training set (the same 5 stratified folds); thresholds from 0.05 to 0.95 in steps of 0.01 were swept on those predictions only. Every 10th threshold is shown:

{df_to_markdown(near, "{:.2f}", index=False)}

**Chosen threshold: {best_thr:.2f}** (lowest out-of-fold cost, INR {best_oof_cost:.0f} per 1000 orders). Saved in `models/cancel_threshold.json`.

**Test set, with the threshold fixed in advance** (INR per 1000 orders):

{df_to_markdown(cmp_test, "{:.3f}", index=False)}

Confusion matrix on the test set at the chosen threshold {best_thr:.2f}:

{confusion_md(m_thr)}

Confusion matrix on the test set at 0.5:

{confusion_md(m_half)}
"""
upsert_section(REPORT, "Threshold chosen by business cost (task 14)", task14)
print("\nTasks 12 to 14 written to", REPORT)


# =====================================================================
# Task 15: explain predictions with SHAP (tree model = XGBoost, approach (e))
# =====================================================================
import shap
from scipy.stats import spearmanr

xgb_name = "(e) XGBoost, scale_pos_weight"
xgb_pipe = clone(approaches[xgb_name]).fit(X_train, y_train)      # fitted on the training set only
xgb_model = xgb_pipe.named_steps["model"]
feat_test = xgb_pipe.named_steps["features"].transform(X_test)     # the 19 model features of each test order
Xt = xgb_pipe[:-1].transform(X_test)                               # after preprocessing (what the trees see)
enc_cols = [n.split("__", 1)[1] for n in xgb_pipe.named_steps["prep"].get_feature_names_out()]


def parent_feature(col):
    """'weather_rain' -> 'weather'; numeric columns map to themselves."""
    return col if col in NUMERIC_FEATURES else next(f for f in CATEGORICAL_FEATURES if col.startswith(f + "_"))


explainer = shap.TreeExplainer(xgb_model)
sv = np.asarray(explainer.shap_values(Xt))                         # one SHAP value per encoded column
base_value = float(np.ravel(explainer.expected_value)[0])
margin = xgb_model.predict(Xt, output_margin=True)                 # raw model output = log-odds
proba_xgb = 1 / (1 + np.exp(-margin))

# group the dummy columns of one feature back into that feature (sums keep additivity)
parents = [parent_feature(c) for c in enc_cols]
sv_feat = pd.DataFrame(sv, columns=enc_cols).T.groupby(parents).sum().T
global_top5 = sv_feat.abs().mean().sort_values(ascending=False).head(5)
global_table = pd.DataFrame({"rank": range(1, 6), "feature": global_top5.index, "mean |SHAP| (log-odds)": global_top5.values})
print("\nGlobal top 5 features by mean absolute SHAP value:")
print(global_table.round(4).to_string(index=False))

order = np.argsort(proba_xgb)
picks = {"highest predicted risk": int(order[-1]),
         "near the median": int(order[len(order) // 2]),
         "lowest predicted risk": int(order[0])}
avg_risk = float(y_train.mean())
local_rows, sentences = [], []
for label, i in picks.items():
    total = base_value + sv[i].sum()
    assert abs(total - margin[i]) < 1e-4, f"SHAP additivity failed for test row {i}: {total} vs {margin[i]}"
    contrib = sv_feat.iloc[i].sort_values(key=np.abs, ascending=False).head(3)
    parts = []
    for f, v in contrib.items():
        val = feat_test.iloc[i][f]
        val = f"{val:.2f}" if isinstance(val, (int, float, np.floating, np.integer)) else str(val)
        parts.append(f"{f} = {val} ({'raises' if v > 0 else 'lowers'} the risk, {v:+.3f})")
        local_rows.append({"order": label, "test row": i, "feature": f, "value": val, "SHAP (log-odds)": float(v)})
    sentences.append(f"- **{label}** (test row {i}, model risk score {proba_xgb[i]:.1%}, base value {base_value:.3f}): "
                     f"the score is driven mostly by " + "; ".join(parts) + ".")
    print(f"{label}: row {i}, base {base_value:.4f} + sum SHAP {sv[i].sum():.4f} = {total:.4f} vs raw margin {margin[i]:.4f} (OK)")
local_table = pd.DataFrame(local_rows)

rho = float(spearmanr(proba_test, proba_xgb).correlation)
task15 = f"""SHAP (`shap.TreeExplainer`) explains the XGBoost model of approach (e), refitted on the training set, for every test order. SHAP values of the one-hot columns of a feature are added together, so the table below speaks about the original features. Values are in log-odds (the model's raw output); positive pushes the cancellation score up.

**Global importance: five features with the highest mean absolute SHAP value (test set)**

{df_to_markdown(global_table, "{:.4f}", index=False)}

**Three individual test orders.** For each order the additivity identity holds: base value + sum of all SHAP values = the model's raw output (the log-odds margin, `predict(X, output_margin=True)`), checked with an assertion to within 1e-4.

{df_to_markdown(local_table, "{:.4f}", index=False)}

In plain words, as an operations manager would read it:

{chr(10).join(sentences)}

Note: this XGBoost model is used for explanation because it is the tree-based candidate. The model that is served is the one chosen in task 12 ({best_name}); the two models rank test orders similarly (Spearman correlation {rho:.2f}), so the drivers shown here are a fair guide to what the served model reacts to.
"""
upsert_section(REPORT, "SHAP explanations (task 15)", task15)

# =====================================================================
# Task 16: save the final pipeline (build_features is its first step)
# =====================================================================
import joblib
from src.experiments import sha256_of_file

assert final_cancel_pipe.steps[0][1].func is build_features, "build_features must be the first pipeline step"
CANCEL_PATH = "models/cancel_pipeline.joblib"
joblib.dump(final_cancel_pipe, CANCEL_PATH, compress=3)
size_mb = os.path.getsize(CANCEL_PATH) / 1e6
assert size_mb < 25, f"model file is {size_mb:.1f} MB, must be under 25 MB"
reloaded = joblib.load(CANCEL_PATH)                                   # only ever load files you trust
assert np.allclose(reloaded.predict_proba(X_test.head(5)), final_cancel_pipe.predict_proba(X_test.head(5)), atol=1e-12)
assert os.path.exists("models/cancel_threshold.json")
cancel_hash = sha256_of_file(CANCEL_PATH)
print(f"\nSaved {CANCEL_PATH}: {size_mb:.3f} MB, SHA-256 {cancel_hash}")

task16 = f"""The final cancellation pipeline (`build_features` -> preprocessing -> {best_name}) was refitted on the whole training set and saved as `models/cancel_pipeline.joblib`; the cost-optimal threshold is in `models/cancel_threshold.json`.

| Item | Value |
|---|---|
| File size | {size_mb:.3f} MB (limit 25 MB) |
| SHA-256 | `{cancel_hash}` |
| First pipeline step | `build_features` (same function as the ETA model and the API) |
| Reload check | probabilities of five test rows identical after loading |
| Threshold | {best_thr:.2f} (see task 14) |

A joblib file can run code when loaded, so it must never be loaded from an untrusted source.
"""
upsert_section(REPORT, "Saved model artefact (task 16)", task16)
print("Tasks 15 and 16 written to", REPORT)