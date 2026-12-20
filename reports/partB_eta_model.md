# Part B, Stage 1: Delivery-time (ETA) model

## My summary I built and compared different models to predict food delivery time. The baseline error was 14.75 minutes, while the final Lasso model reduced it to around 4.9 minutes, which is approximately a 67% improvement. I found it interesting that simpler linear models performed better than more complex models like Random Forest and XGBoost on this dataset. However, predictions were less reliable when distance information was missing, where the error was around 13.8 minutes.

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

## Linear and distance-based models (task 3)

**Linear regression** (`build_features` + preprocessing with `drop="first"` + `LinearRegression`), fitted on the training set.

Three largest coefficients by absolute value (numeric features are standardised, so these are minutes per one standard deviation; a dummy coefficient is the difference from its baseline category):

| feature | coefficient (min) | meaning |
|---|---|---|
| weather_heavy_rain | 14.077 | weather = heavy_rain compared with the baseline category 'clear': +14.08 min |
| distance_km | 11.318 | +1 standard deviation of distance_km (2.71 units) changes the ETA by +11.32 min (+4.17 min per unit) |
| weather_rain | 6.026 | weather = rain compared with the baseline category 'clear': +6.03 min |

**k-nearest neighbours** (features scaled; k chosen by 5-fold cross-validation, shuffled, seed 42, on the training set only):

| k | mean CV RMSE | std across folds |
|---|---|---|
| 3.000 | 7.721 | 0.182 |
| 5.000 | 7.275 | 0.227 |
| 7.000 | 7.119 | 0.241 |
| 9.000 | 7.045 | 0.248 |
| 11.000 | 6.995 | 0.254 |
| 13.000 | 6.983 | 0.273 |
| 15.000 | 6.976 | 0.264 |
| 17.000 | 6.974 | 0.262 |
| 19.000 | 6.985 | 0.251 |
| 21.000 | 6.995 | 0.253 |
| 23.000 | 7.008 | 0.248 |
| 25.000 | 7.027 | 0.254 |
| 27.000 | 7.045 | 0.255 |
| 29.000 | 7.060 | 0.253 |
| 31.000 | 7.072 | 0.252 |

Best k = **17** (lowest mean cross-validated RMSE).

## Regularisation (task 4)

Penalty strength (alpha) chosen by 5-fold cross-validation (shuffled, seed 42) on the training set, over a logarithmic grid of 13 values from 0.0001 to 100. ElasticNet uses l1_ratio = 0.5. Features are standardised and `drop="first"` one-hot encoding is used.

Mean cross-validated RMSE (minutes) by alpha:

| alpha | Ridge CV RMSE | Lasso CV RMSE | ElasticNet CV RMSE |
|---|---|---|---|
| 0.0001 | 4.7961 | 4.7961 | 4.7961 |
| 0.0003162 | 4.7961 | 4.7960 | 4.7960 |
| 0.001 | 4.7961 | 4.7957 | 4.7960 |
| 0.003162 | 4.7961 | 4.7947 | 4.7974 |
| 0.01 | 4.7961 | 4.7937 | 4.8126 |
| 0.03162 | 4.7961 | 4.7967 | 4.9013 |
| 0.1 | 4.7961 | 4.8444 | 5.1728 |
| 0.3162 | 4.7961 | 5.2042 | 5.7106 |
| 1 | 4.7961 | 5.9899 | 7.1386 |
| 3.162 | 4.7962 | 8.3220 | 10.3185 |
| 10 | 4.7972 | 13.5031 | 13.6224 |
| 31.62 | 4.8071 | 14.5551 | 14.5551 |
| 100 | 4.8688 | 14.5551 | 14.5551 |

Chosen alpha: Ridge = 1, Lasso = 0.01, ElasticNet = 0.001.

**Coefficients set exactly to zero at the chosen strengths**
- Lasso: 8 (items, hour_sin, price_tier, city_Mumbai, payment_mode_cod, payment_mode_wallet, cuisine_Pizza, distance_band_short)
- ElasticNet: 1 (cuisine_Chinese)
- Ridge: 0 (none)

A zeroed dummy means "no different from its baseline category".

For illustration, how Lasso's zeros grow as the penalty gets stronger (fitted on the training set only):

| alpha | Lasso coefficients exactly zero |
|---|---|
| 0.0001 | 0 |
| 0.0003162 | 1 |
| 0.001 | 1 |
| 0.003162 | 4 |
| 0.01 | 8 |
| 0.03162 | 18 |
| 0.1 | 22 |
| 0.3162 | 23 |
| 1 | 24 |
| 3.162 | 27 |
| 10 | 29 |
| 31.62 | 30 |
| 100 | 30 |

**Why Lasso can zero a coefficient and Ridge cannot.** Lasso adds a penalty on the absolute size of each coefficient (L1). That penalty has a sharp corner at zero, so the cheapest solution for a weak feature is to sit exactly at zero. Ridge penalises the squared size (L2), which is smooth: its pull toward zero fades as a coefficient gets small, so it shrinks coefficients but never makes them exactly zero.

## Tree ensembles (task 5)

**Random forest** (200 trees, `min_samples_leaf=10`, `oob_score=True`), fitted on the 80 percent part of the training set:

| Measure | Value |
|---|---|
| Out-of-bag R-squared | 0.8657 |
| R-squared on the 20 percent ETA validation split | 0.8624 |
| RMSE on the ETA validation split (min) | 5.308 |
| Test R-squared (reporting figure only, not used for any choice) | 0.8615 |

The out-of-bag score is an honest estimate made from the rows each tree did not see, so it should be close to the validation score. They are close, which means the forest is not overfitting.

**XGBoost** (learning rate 0.05, depth 4, up to 1000 trees) with early stopping (50 rounds) evaluated on the same ETA validation split: best iteration = **210**, validation RMSE = 4.913 min.
Early stopping was used only for this validation-split fit; the logged and cross-validated copy has no `early_stopping_rounds`.

**Five most important features of the random forest** (impurity importances of one-hot columns are summed back to their feature; permutation importance is measured on the validation split):

| rank | impurity-based feature | impurity importance | permutation feature | RMSE increase when shuffled (min) |
|---|---|---|---|---|
| 1 | distance_km | 0.6777 | distance_km | 10.1712 |
| 2 | prep_time_min | 0.1502 | prep_time_min | 3.3625 |
| 3 | dist_x_rain | 0.0594 | dist_x_rain | 1.5759 |
| 4 | weather | 0.0333 | weather | 0.8121 |
| 5 | rider_load | 0.0246 | is_peak | 0.7145 |

Why the two rankings can disagree: impurity-based importance counts how much a feature reduced error inside the training trees, so it can favour features with many distinct values and shares credit between correlated features; permutation importance measures how much held-out accuracy actually drops when a feature is shuffled.

## Tuning, model choice and final result (task 6)

**Protocol.** The test set was never used to choose anything. Models were compared by 5-fold cross-validation (shuffled, seed 42) on the training set and by one validation split (80/20 of the training set, seed 42). Tuning: an exhaustive grid search for XGBoost (18 configurations) and a randomised search for the random forest (20 sampled configurations). Every configuration was recorded in `experiments/experiment_log.csv` (45 runs plus one FINAL row; `data_version` is the SHA-256 hash of `data/train.csv`).

Best run of each model family (by mean cross-validated RMSE, minutes):

| model | run_id | cv_rmse_mean | cv_rmse_std | val_rmse |
|---|---|---|---|---|
| Lasso | LAS-01 | 4.7937 | 0.1468 | 4.7841 |
| ElasticNet | ENE-01 | 4.7960 | 0.1461 | 4.7886 |
| LinearRegression | LIN-01 | 4.7961 | 0.1453 | 4.7902 |
| Ridge | RID-01 | 4.7961 | 0.1455 | 4.7899 |
| XGBRegressor | XGB-GS-12 | 4.8899 | 0.1358 | 4.8791 |
| RandomForestRegressor | RF-RS-05 | 5.2679 | 0.1430 | 5.1931 |
| KNeighborsRegressor | KNN-01 | 6.9737 | 0.2619 | 6.8329 |

Top 5 of the XGBoost grid search:

| run_id | params_json | cv_rmse_mean | val_rmse |
|---|---|---|---|
| XGB-GS-12 | {"learning_rate": 0.1, "max_depth": 2, "n_estimators": 300} | 4.8899 | 4.8791 |
| XGB-GS-03 | {"learning_rate": 0.05, "max_depth": 2, "n_estimators": 300} | 4.8985 | 4.8924 |
| XGB-GS-11 | {"learning_rate": 0.1, "max_depth": 2, "n_estimators": 200} | 4.9016 | 4.8751 |
| XGB-GS-06 | {"learning_rate": 0.05, "max_depth": 3, "n_estimators": 300} | 4.9037 | 4.9034 |
| XGB-GS-09 | {"learning_rate": 0.05, "max_depth": 4, "n_estimators": 300} | 4.9206 | 4.9188 |

Top 5 of the random-forest randomised search:

| run_id | params_json | cv_rmse_mean | val_rmse |
|---|---|---|---|
| RF-RS-05 | {"max_depth": 16, "max_features": 0.6, "min_samples_leaf": 5, "n_estimators": 200} | 5.2679 | 5.1931 |
| RF-RS-12 | {"max_depth": 16, "max_features": 0.6, "min_samples_leaf": 5, "n_estimators": 150} | 5.2690 | 5.1920 |
| RF-RS-14 | {"max_depth": 12, "max_features": 0.6, "min_samples_leaf": 5, "n_estimators": 200} | 5.2700 | 5.2114 |
| RF-RS-03 | {"max_depth": 12, "max_features": 0.8, "min_samples_leaf": 5, "n_estimators": 150} | 5.2740 | 5.2266 |
| RF-RS-19 | {"max_depth": 16, "max_features": 0.6, "min_samples_leaf": 5, "n_estimators": 100} | 5.2750 | 5.1971 |

**Chosen model:** `LAS-01` (Lasso, parameters {'alpha': 0.01}), selected by the lowest mean cross-validated RMSE (4.7937 min).
The two best runs differ by less than one cross-validation standard deviation, so they are practically tied; the stated criterion still picks the lowest mean.

**Final test result (the test set was evaluated once, after the model was chosen and refitted on the whole training set):**

| Measure | Value |
|---|---|
| Test RMSE (min) | 4.914 |
| Test MAE (min) | 3.527 |
| Test R-squared | 0.8890 |
| Baseline test RMSE (min) | 14.750 |
| Improvement over baseline | 66.7 percent |
| Target (at least 30 percent) met? | YES |

These numbers come from the `FINAL` row of the experiment log.

## Residual and segment analysis (task 7)

Final model: `LAS-01` (Lasso). All numbers below are on the test set (2,392 orders), using the one set of predictions made after the model was chosen. Residual = actual minus predicted.

**Residuals overall:** mean = -0.047 min, standard deviation = 4.915 min. A mean near zero means the model is not biased too high or too low on average.

**RMSE by city**

| city | orders | RMSE (min) | residual sd (min) |
|---|---|---|---|
| Bengaluru | 518 | 4.616 | 4.620 |
| Delhi | 450 | 4.740 | 4.745 |
| Hyderabad | 426 | 4.921 | 4.927 |
| Mumbai | 525 | 4.819 | 4.823 |
| Pune | 473 | 5.463 | 5.456 |

**RMSE by distance band** (cut points 3 km and 6 km). Orders with a missing distance fall in no band, so they are shown in their own row:

| distance band | orders | RMSE (min) | residual sd (min) |
|---|---|---|---|
| short (up to 3 km) | 950 | 3.591 | 3.588 |
| medium (above 3 up to 6 km) | 866 | 4.153 | 4.155 |
| long (above 6 km) | 485 | 5.228 | 5.234 |
| distance missing | 91 | 13.799 | 13.838 |

**Does the spread of errors grow with distance?** Yes: the residual standard deviation rises from 3.59 (short) to 4.15 (medium) to 5.23 (long) minutes. So the app should show a range for long trips (for example 50 to 62 minutes) instead of a single exact number.

**In business language:** a typical estimate is off by about 3.5 minutes, and 9 out of 10 estimates are within 7.2 minutes of the real delivery time.

**Limitations.** The model is least reliable for the segment "distance missing" (highest RMSE in the tables above), and it cannot see events that are not in the data, such as a rider's flat tyre or a sudden road closure. It was also trained on synthetic data from one four-month window, so real-world accuracy would need to be re-checked after launch.

## Saved model artefact (task 8)

The final pipeline (`build_features` -> preprocessing -> Lasso) was saved with `joblib.dump(..., compress=3)` as `models/eta_pipeline.joblib`.

| Item | Value |
|---|---|
| File size | 0.004 MB (limit 25 MB) |
| SHA-256 | `621d45a3f6d6dce4f8558cf40ef6b74e3ee9ae56da0682f20b932fd6b25dd5ea` |
| Reload check | loaded the file and predicted five rows of `data/test.csv`; predictions equal the original pipeline's |

Predictions for the first five test rows (minutes): 49.4, 57.2, 58.7, 35.4, 58.6; actual: 44.0, 60.5, 57.0, 38.6, 58.0.

**Security note:** a joblib/pickle file can run code when it is loaded, so a model file must never be loaded from an untrusted source.
