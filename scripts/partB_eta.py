"""Part B, Stage 1 (ETA model), tasks 1 and 2 so far: baseline and features.
Run from the repository root (PowerShell):
    $env:PYTHONPATH = "."
    python scripts/partB_eta.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import (get_freq_counts, build_features, make_preprocessor, MODEL_FEATURES)
from src.report_utils import df_to_markdown, upsert_section

np.random.seed(42)
REPORT = "reports/partB_eta_model.md"
if not os.path.exists(REPORT):
    os.makedirs("reports", exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("# Part B, Stage 1: Delivery-time (ETA) model\n\n")

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train, y_test = train["delivery_time_min"], test["delivery_time_min"]
freq_counts = get_freq_counts(train)

# =====================================================================
# Task 1: problem framing and baseline
# =====================================================================
baseline_value = float(y_train.mean())                       # the mean of the TRAINING targets
baseline_rmse = float(np.sqrt(np.mean((y_test - baseline_value) ** 2)))   # reporting figure only
target_rmse = 0.70 * baseline_rmse
print(f"Baseline (predict training mean = {baseline_value:.2f} min): test RMSE = {baseline_rmse:.3f} min")
print(f"Success criterion: final test RMSE must be at most {target_rmse:.3f} min (30% below baseline)")

task1 = f"""**Business brief:** show customers a delivery time they can trust.

**ML problem:** supervised regression. Target: `delivery_time_min`. Inputs: information known when the estimate is shown (distance, weather, kitchen prep time, rider load, hour, ...).

**Success metric:** RMSE in minutes (typical size of an estimate error; it punishes big misses).

**Baseline:** predict the training-set mean ({baseline_value:.2f} min) for every order.
Baseline RMSE on the test set (a reporting figure, not used for any choice): **{baseline_rmse:.3f} min**.

**Success criterion:** the final model must cut test RMSE by at least 30 percent, i.e. reach a test RMSE of at most **{target_rmse:.3f} min**.
"""
upsert_section(REPORT, "Problem framing and baseline (task 1)", task1)

# =====================================================================
# Task 2: features, leakage register, full-rank check
# =====================================================================
register = pd.DataFrame([
    ["order_id", "excluded", "identifier with no predictive meaning; a model could only memorise it"],
    ["customer_id", "excluded", "identifier; customer behaviour is studied in Part C, not needed for an ETA"],
    ["restaurant_id", "replaced", "not used raw; replaced by training-set order frequency plus the restaurant attributes joined from restaurants.csv"],
    ["order_ts", "replaced", "replaced by hour, peak-hour flag and sine/cosine of the hour"],
    ["cancelled", "excluded", "outcome of the order, not known when the estimate is shown"],
    ["refund_issued", "excluded", "recorded after the order outcome (leaks the cancellation)"],
    ["delivery_time_min", "excluded", "this is the target itself"],
    ["is_value_outlier", "excluded", "helper flag created in Part A from training-set fences; not an order-time input"],
    ["prep_time_min", "KEPT", "treated as the kitchen's quoted preparation time, recorded when the restaurant accepts the order; the estimate is shown after acceptance, so it is available. (If it were the actual measured time, it would be leakage.)"],
    ["rider_load", "KEPT", "number of orders already assigned to the rider; known at dispatch, before the estimate is shown"],
    ["items, order_value_inr, distance_km, promo_used, weather, payment_mode, city", "KEPT", "all known when the order is placed (weather from the forecast)"],
], columns=["column", "decision", "reason"])

# build the same steps as every saved pipeline: build_features, then preprocessing (linear style: drop='first')
steps = Pipeline([
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
    ("prep", make_preprocessor(linear=True)),
])
X = steps.fit_transform(train)                       # fitted on TRAINING data only
X = np.asarray(X)
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X])))
print(f"\nLinear-family design matrix: {X.shape[1]} columns + intercept = {X.shape[1] + 1}; matrix rank = {rank}")
assert rank == X.shape[1] + 1, "design matrix is rank-deficient"

task2 = f"""`build_features(df, freq_counts)` in `src/features.py` is the first step of every saved pipeline
(`FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}})`). It:
(a) joins `restaurants.csv`; (b) extracts the hour and a peak-hour flag (19 to 21 inclusive);
(c) encodes the hour as sine and cosine; (d) frequency-encodes `restaurant_id` using the training-set order counts stored inside the pipeline;
(e) adds an interaction feature (`dist_x_rain` = distance times a rain indicator) and a binned feature (`distance_band`: short up to 3 km, medium up to 6 km, long above).
The restaurant counts use no target, so computing them once on the whole training set is acceptable.

Preprocessing (inside the pipeline, fitted on training data only): median imputation and scaling for numbers; most-frequent imputation and one-hot encoding for categories (unknown categories ignored).
Linear-family models use `drop="first"`; tree models keep the full one-hot encoding.

**Rank check (linear-family design matrix with intercept column):** {X.shape[1]} feature columns + 1 intercept = {X.shape[1] + 1} columns; `np.linalg.matrix_rank` = {rank}. Full rank, so individual coefficients are identifiable.

### Leakage register
{df_to_markdown(register, index=False)}
"""
upsert_section(REPORT, "Features and leakage register (task 2)", task2)
print("\nModel features used:", len(MODEL_FEATURES))
print("Report written to", REPORT)