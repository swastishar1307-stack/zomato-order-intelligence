"""Release gates: a data gate, a model gate and an output gate.
Each gate returns pass/fail with reasons; the script exits with status 1 if any gate fails.
Run from the repository root (PowerShell):
    $env:PYTHONPATH = "."
    python mlops/pipeline_gates.py
    python mlops/pipeline_gates.py --train-path some_other_train.csv
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.features import MODEL_FEATURES

# Configurable on purpose: cancellation is a NATURALLY RARE event (about 6.5 percent here), so a rule such as
# "at least 20 percent minority class" would block a healthy dataset; 5 percent is a floor against broken data.
MIN_MINORITY_SHARE = 0.05
EXPECTED_FEATURE_COUNT = len(MODEL_FEATURES)         # 19 model features after build_features


def data_gate(train_path, min_minority=MIN_MINORITY_SHARE):
    reasons, ok = [], True
    train = pd.read_csv(train_path)
    pipe = joblib.load("models/cancel_pipeline.joblib")
    feats = pipe.named_steps["features"].transform(train.drop(columns=["cancelled"]))
    if feats.shape[1] != EXPECTED_FEATURE_COUNT:
        ok = False; reasons.append(f"feature count is {feats.shape[1]}, expected {EXPECTED_FEATURE_COUNT}")
    else:
        reasons.append(f"feature count is {EXPECTED_FEATURE_COUNT} as expected")
    matrix = np.asarray(pipe[:-1].transform(train.drop(columns=["cancelled"])), dtype=float)
    n_missing = int(np.isnan(matrix).sum())
    if n_missing:
        ok = False; reasons.append(f"{n_missing} missing values remain after the pipeline's imputation")
    else:
        reasons.append("no missing values after the pipeline's imputation")
    if set(train["cancelled"].unique()) != {0, 1}:
        ok = False; reasons.append(f"target is not binary: values {sorted(train['cancelled'].unique())}")
    else:
        reasons.append("target `cancelled` is binary")
    constant = [c for c in feats.columns if feats[c].nunique(dropna=True) <= 1]
    if constant:
        ok = False; reasons.append(f"constant feature(s): {', '.join(constant)}")
    else:
        reasons.append("no constant feature")
    share = float(train["cancelled"].mean())
    if share < min_minority:
        ok = False; reasons.append(f"minority-class share {share:.3f} is below the minimum {min_minority}")
    else:
        reasons.append(f"minority-class share {share:.3f} is at least {min_minority}")
    return ok, reasons


def model_gate(train_path):
    reasons, ok = [], True
    train, test = pd.read_csv(train_path), pd.read_csv("data/test.csv")
    eta = joblib.load("models/eta_pipeline.joblib")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    baseline = float(np.sqrt(np.mean((test["delivery_time_min"] - train["delivery_time_min"].mean()) ** 2)))
    pred = eta.predict(test.drop(columns=["delivery_time_min"]))
    rmse = float(np.sqrt(np.mean((test["delivery_time_min"].to_numpy() - pred) ** 2)))
    gain = 1 - rmse / baseline
    if gain < 0.30:
        ok = False; reasons.append(f"ETA RMSE {rmse:.2f} is only {gain * 100:.1f}% below baseline {baseline:.2f} (needs 30%)")
    else:
        reasons.append(f"ETA RMSE {rmse:.2f} is {gain * 100:.1f}% below baseline {baseline:.2f} (needs 30%)")
    proba = cancel.predict_proba(test.drop(columns=["cancelled"]))[:, 1]
    if np.isnan(proba).any():
        ok = False; reasons.append("predicted cancellation probabilities contain NaN")
    else:
        reasons.append("predicted probabilities contain no NaN")
    pr_auc = float(average_precision_score(test["cancelled"], proba))
    rate = float(test["cancelled"].mean())
    if pr_auc < 2 * rate:
        ok = False; reasons.append(f"cancel-risk PR-AUC {pr_auc:.3f} is below twice the positive rate ({2 * rate:.3f})")
    else:
        reasons.append(f"cancel-risk PR-AUC {pr_auc:.3f} is at least twice the positive rate ({2 * rate:.3f})")
    return ok, reasons


def output_gate():
    reasons, ok = [], True
    test = pd.read_csv("data/test.csv")
    eta = joblib.load("models/eta_pipeline.joblib")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    threshold = json.load(open("models/cancel_threshold.json"))["threshold"]
    labels = (cancel.predict_proba(test.drop(columns=["cancelled"]))[:, 1] >= threshold).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        ok = False; reasons.append("cancel-risk labels contain values other than 0 and 1")
    else:
        reasons.append("cancel-risk labels are only 0 or 1")
    eta_pred = eta.predict(test.drop(columns=["delivery_time_min"]))
    if not (eta_pred > 0).all():
        ok = False; reasons.append(f"{int((eta_pred <= 0).sum())} ETA predictions are not positive")
    else:
        reasons.append("all ETA predictions are positive")
    return ok, reasons


def run_all(train_path="data/train.csv", min_minority=MIN_MINORITY_SHARE):
    results = {"data gate": data_gate(train_path, min_minority), "model gate": model_gate(train_path), "output gate": output_gate()}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-path", default="data/train.csv")
    parser.add_argument("--min-minority", type=float, default=MIN_MINORITY_SHARE)
    args = parser.parse_args()
    results = run_all(args.train_path, args.min_minority)
    all_ok = True
    for name, (ok, reasons) in results.items():
        print(f"{name}: {'PASS' if ok else 'FAIL'}")
        for r in reasons:
            print("   -", r)
        all_ok &= ok
    print("RELEASE GATES:", "PASSED" if all_ok else "FAILED")
    sys.exit(0 if all_ok else 1)