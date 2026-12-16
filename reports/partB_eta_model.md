# Part B, Stage 1: Delivery-time (ETA) model

## Problem framing and baseline (task 1)

**Business brief:** show customers a delivery time they can trust.

**ML problem:** supervised regression. Target: `delivery_time_min`. Inputs: information known when the estimate is shown (distance, weather, kitchen prep time, rider load, hour, ...).

**Success metric:** RMSE in minutes (typical size of an estimate error; it punishes big misses).

**Baseline:** predict the training-set mean (53.92 min) for every order.
Baseline RMSE on the test set (a reporting figure, not used for any choice): **14.750 min**.

**Success criterion:** the final model must cut test RMSE by at least 30 percent, i.e. reach a test RMSE of at most **10.325 min**.

## Features and leakage register (task 2)

`build_features(df, freq_counts)` in `src/features.py` is the first step of every saved pipeline
(`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`). It:
(a) joins `restaurants.csv`; (b) extracts the hour and a peak-hour flag (19 to 21 inclusive);
(c) encodes the hour as sine and cosine; (d) frequency-encodes `restaurant_id` using the training-set order counts stored inside the pipeline;
(e) adds an interaction feature (`dist_x_rain` = distance times a rain indicator) and a binned feature (`distance_band`: short up to 3 km, medium up to 6 km, long above).
The restaurant counts use no target, so computing them once on the whole training set is acceptable.

Preprocessing (inside the pipeline, fitted on training data only): median imputation and scaling for numbers; most-frequent imputation and one-hot encoding for categories (unknown categories ignored).
Linear-family models use `drop="first"`; tree models keep the full one-hot encoding.

**Rank check (linear-family design matrix with intercept column):** 30 feature columns + 1 intercept = 31 columns; `np.linalg.matrix_rank` = 31. Full rank, so individual coefficients are identifiable.

### Leakage register
| column | decision | reason |
|---|---|---|
| order_id | excluded | identifier with no predictive meaning; a model could only memorise it |
| customer_id | excluded | identifier; customer behaviour is studied in Part C, not needed for an ETA |
| restaurant_id | replaced | not used raw; replaced by training-set order frequency plus the restaurant attributes joined from restaurants.csv |
| order_ts | replaced | replaced by hour, peak-hour flag and sine/cosine of the hour |
| cancelled | excluded | outcome of the order, not known when the estimate is shown |
| refund_issued | excluded | recorded after the order outcome (leaks the cancellation) |
| delivery_time_min | excluded | this is the target itself |
| is_value_outlier | excluded | helper flag created in Part A from training-set fences; not an order-time input |
| prep_time_min | KEPT | treated as the kitchen's quoted preparation time, recorded when the restaurant accepts the order; the estimate is shown after acceptance, so it is available. (If it were the actual measured time, it would be leakage.) |
| rider_load | KEPT | number of orders already assigned to the rider; known at dispatch, before the estimate is shown |
| items, order_value_inr, distance_km, promo_used, weather, payment_mode, city | KEPT | all known when the order is placed (weather from the forecast) |
