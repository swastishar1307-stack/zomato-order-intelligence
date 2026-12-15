"""Part A tasks 5 and 6: merge with restaurants and customers, then redo the
per-city / per-weather numbers with NumPy and check they match pandas.
Run from the repository root (PowerShell), AFTER partA_clean_and_audit.py:
    $env:PYTHONPATH = "."
    python scripts/partA_merge_numpy.py
"""
import numpy as np
import pandas as pd
from src.report_utils import df_to_markdown, upsert_section

np.random.seed(42)
REPORT = "reports/partA_data_audit.md"

# ---------- Task 5: merge (training set only) ----------
train = pd.read_csv("data/train_imputed.csv")
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv").drop(columns=["city"])   # avoid a duplicate city column

merged = train.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
merged = merged.merge(customers, on="customer_id", how="left", indicator="_merge_customer")

assert (merged["_merge_restaurant"] != "left_only").all(), "some orders have no matching restaurant"
assert (merged["_merge_customer"] != "left_only").all(), "some orders have no matching customer"
assert len(merged) == len(train), "a merge changed the number of rows"
print("Merge OK:", len(merged), "rows; no unmatched restaurants or customers")
print(merged["_merge_restaurant"].value_counts().to_dict(), merged["_merge_customer"].value_counts().to_dict())

# (a) mean delivery time, order count and cancellation rate by city and weather
table_a = (merged.groupby(["city", "weather"])
           .agg(mean_delivery_min=("delivery_time_min", "mean"),
                orders=("order_id", "count"),
                cancel_rate=("cancelled", "mean")))

# (b) per-city percentage of orders with delivery time above 60 minutes
merged["over_60"] = merged["delivery_time_min"] > 60
table_b = (merged.groupby("city")["over_60"].mean() * 100).rename("pct_over_60_min")
print("\nPer-city % of orders above 60 minutes (pandas):")
print(table_b.round(3))

# ---------- Task 6: the same numbers with NumPy (no loops over rows) ----------
y = train["delivery_time_min"].to_numpy(dtype=float)
city_arr = train["city"].to_numpy()
weather_arr = train["weather"].to_numpy()

cities = np.unique(city_arr)                                   # 5 cities, sorted
weathers = np.array(["clear", "rain", "heavy_rain"])           # 3 weather values

city_mask = (city_arr[:, None] == cities[None, :])             # n x 5 True/False
weather_mask = (weather_arr[:, None] == weathers[None, :])     # n x 3 True/False

# (a) % of orders above 60 minutes, per city
np_pct = (city_mask & (y > 60)[:, None]).sum(axis=0) / city_mask.sum(axis=0) * 100

# (b) 5 x 3 matrix of mean delivery time by city and weather
sums = city_mask.astype(float).T @ (weather_mask * y[:, None])   # total minutes per city-weather cell
counts = city_mask.astype(float).T @ weather_mask.astype(float)  # orders per city-weather cell
np_matrix = sums / counts

# compare with pandas
pd_pct = table_b.reindex(cities).to_numpy()
pd_matrix = (table_a["mean_delivery_min"].unstack("weather")
             .reindex(index=cities, columns=weathers).to_numpy())

diff_pct = float(np.max(np.abs(np_pct - pd_pct)))
diff_matrix = float(np.max(np.abs(np_matrix - pd_matrix)))
assert diff_pct < 1e-6, f"percent table differs: {diff_pct}"
assert diff_matrix < 1e-6, f"matrix differs: {diff_matrix}"
print(f"\nNumPy vs pandas, max absolute difference: percent table = {diff_pct:.2e}, 5x3 matrix = {diff_matrix:.2e}")

# ---------- write the report section ----------
matrix_df = pd.DataFrame(np_matrix, index=cities, columns=weathers).rename_axis("city")
body = f"""All statistics in this section use the imputed **training** set only ({len(train):,} rows).

### Merge check
Left joins with `indicator`: `_merge_restaurant` = {merged['_merge_restaurant'].value_counts().to_dict()},
`_merge_customer` = {merged['_merge_customer'].value_counts().to_dict()}. No row is `left_only`, and the row count stays {len(merged):,}.
`customers.city` was dropped before merging to avoid a duplicate city column.

### (a) Delivery time, orders and cancellation rate by city and weather
{df_to_markdown(table_a, "{:.3f}")}

### (b) Share of orders with delivery time above 60 minutes, by city
{df_to_markdown(table_b.to_frame().round(3), "{:.3f}")}

### NumPy check (masks and matrix products, no loops over rows)
Mean delivery time in minutes, city by weather:

{df_to_markdown(matrix_df, "{:.3f}")}

Maximum absolute difference between NumPy and pandas: percent table = {diff_pct:.2e}, 5x3 matrix = {diff_matrix:.2e} (both below 1e-6).
"""
upsert_section(REPORT, "Merge and NumPy check (tasks 5 and 6)", body)
print("Report section written to", REPORT)