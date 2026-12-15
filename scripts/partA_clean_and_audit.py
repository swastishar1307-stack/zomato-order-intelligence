"""Part A (so far): clean orders, split, flag outliers, impute, write the audit log.
Run from the repository root (PowerShell):
    $env:PYTHONPATH = "."
    python scripts/partA_clean_and_audit.py
"""
import os
import numpy as np
import pandas as pd
from src.cleaning import (load_raw_orders, clean_orders, count_missing,
                          split_train_test, flag_outliers, impute_train_test)

np.random.seed(42)

raw = load_raw_orders("data/orders.csv")
log = []
clean = clean_orders(raw, log)

# ---------- Task 3: assertions (they fail loudly if something is wrong) ----------
assert not clean.duplicated().any(), "duplicate rows remain"
assert set(clean["city"].unique()) == {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}, "unexpected city values"
assert (clean["items"] >= 1).all(), "an order has fewer than 1 item"
assert (clean["distance_km"].dropna() > 0).all(), "a distance is zero or negative"
assert clean["order_ts"].notna().all(), "an order_ts failed to parse"
assert clean["order_ts"].min() >= pd.Timestamp("2026-01-01 00:00"), "timestamp before the window"
assert clean["order_ts"].max() <= pd.Timestamp("2026-04-30 23:59"), "timestamp after the window"
assert pd.api.types.is_numeric_dtype(clean["order_value_inr"]), "order_value_inr is not numeric"
print("All Part A cleaning assertions passed.")
print("Cleaned row count:", len(clean))

# ---------- Task 4: split first, then outliers and imputation (training-set statistics only) ----------
train, test = split_train_test(clean, seed=42)
print(f"\nSplit: train = {len(train):,} rows, test = {len(test):,} rows")
print(f"Cancellation rate: train = {train['cancelled'].mean():.4f}, test = {test['cancelled'].mean():.4f}")

train, test, fences = flag_outliers(train, test)
n_tr, n_te = int(train["is_value_outlier"].sum()), int(test["is_value_outlier"].sum())
print(f"IQR fences from TRAIN only: low = {fences['low']:.1f}, high = {fences['high']:.1f}")
print(f"Outliers flagged: train = {n_tr}, test = {n_te} (rows kept)")

# train.csv / test.csv keep their missing values (Part B pipelines impute inside cross-validation)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

train_imp, test_imp, stats = impute_train_test(train, test)
train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)
print("Imputation values (from TRAIN only):", {k: round(float(v), 3) for k, v in stats["medians"].items()},
      "| weather mode =", stats["weather_mode"])
print("Missing cells after imputation: train =", count_missing(train_imp), ", test =", count_missing(test_imp))

# ---------- Cleaning-step log table -> reports/partA_data_audit.md ----------
log.append({"step": "task 4: split, training set (80%)", "rows": len(train), "missing_cells": count_missing(train)})
log.append({"step": "task 4: split, test set (20%)", "rows": len(test), "missing_cells": count_missing(test)})
log.append({"step": f"task 4: outlier flag, training set ({n_tr} flagged, rows kept)", "rows": len(train), "missing_cells": count_missing(train)})
log.append({"step": f"task 4: outlier flag, test set ({n_te} flagged, rows kept)", "rows": len(test), "missing_cells": count_missing(test)})
log.append({"step": "task 4: imputation, training set", "rows": len(train_imp), "missing_cells": count_missing(train_imp)})
log.append({"step": "task 4: imputation, test set", "rows": len(test_imp), "missing_cells": count_missing(test_imp)})

os.makedirs("reports", exist_ok=True)
lines = [
    "# Part A: Data audit",
    "",
    "## Cleaning-step log",
    "",
    "| Step | Rows | Missing cells (distance_km, prep_time_min, rider_load, weather) |",
    "|---|---|---|",
]
for r in log:
    lines.append(f"| {r['step']} | {r['rows']:,} | {r['missing_cells']:,} |")
with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print()
print("\n".join(lines[4:]))