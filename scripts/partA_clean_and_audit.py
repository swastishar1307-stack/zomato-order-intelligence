"""Part A (so far): clean orders, check the data, write the cleaning log.
Run from the repository root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
"""
import os
import numpy as np
import pandas as pd
from src.cleaning import load_raw_orders, clean_orders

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

# ---------- Cleaning-step log table -> reports/partA_data_audit.md ----------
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