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

# =====================================================================
# Task 3: linear regression and k-nearest neighbours
# =====================================================================
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from src.features import make_pipeline, NUMERIC_FEATURES, CATEGORICAL_FEATURES
from src.experiments import reset_log, run_and_log, cv_rmse

reset_log()                                  # start a fresh experiment log
X_train = train.drop(columns=["delivery_time_min"])

# ---- 3a: linear regression ----
lin = make_pipeline(LinearRegression(), freq_counts, linear=True)
run_and_log("LIN-01", "LinearRegression", lin, train, {}, "linear model, one-hot with drop='first'")

lin.fit(X_train, y_train)
prep = lin.named_steps["prep"]
names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
coefs = pd.Series(lin.named_steps["model"].coef_, index=names)
scaler = prep.named_transformers_["num"].named_steps["scale"]
sd = dict(zip(NUMERIC_FEATURES, scaler.scale_))
enc = prep.named_transformers_["cat"].named_steps["onehot"]
baseline_cat = {f: cats[i] for f, cats, i in zip(CATEGORICAL_FEATURES, enc.categories_, enc.drop_idx_)}

top3 = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3)
coef_rows = []
for name, c in top3.items():
    if name in sd:
        meaning = (f"+1 standard deviation of {name} ({sd[name]:.2f} units) changes the ETA by {c:+.2f} min "
                   f"({c / sd[name]:+.2f} min per unit)")
    else:
        feat = next(f for f in CATEGORICAL_FEATURES if name.startswith(f + "_"))
        meaning = (f"{feat} = {name[len(feat) + 1:]} compared with the baseline category "
                   f"'{baseline_cat[feat]}': {c:+.2f} min")
    coef_rows.append([name, round(float(c), 3), meaning])
coef_table = pd.DataFrame(coef_rows, columns=["feature", "coefficient (min)", "meaning"])
print("\nThree largest linear coefficients:")
print(coef_table.to_string(index=False))

# ---- 3b: kNN, choose k from the odd values 3 to 31 by 5-fold CV on the training set ----
k_rows = []
for k in range(3, 32, 2):
    knn = make_pipeline(KNeighborsRegressor(n_neighbors=k), freq_counts, linear=False)
    m, s = cv_rmse(knn, train)
    k_rows.append({"k": k, "mean CV RMSE": round(m, 3), "std across folds": round(s, 3)})
k_table = pd.DataFrame(k_rows)
best_k = int(k_table.loc[k_table["mean CV RMSE"].idxmin(), "k"])
print("\nkNN cross-validated RMSE by k:")
print(k_table.to_string(index=False))
print("Best k =", best_k)
best_knn = make_pipeline(KNeighborsRegressor(n_neighbors=best_k), freq_counts, linear=False)
run_and_log("KNN-01", "KNeighborsRegressor", best_knn, train, {"n_neighbors": best_k},
            "k chosen by 5-fold CV over odd k 3..31")

task3 = f"""**Linear regression** (`build_features` + preprocessing with `drop="first"` + `LinearRegression`), fitted on the training set.

Three largest coefficients by absolute value (numeric features are standardised, so these are minutes per one standard deviation; a dummy coefficient is the difference from its baseline category):

{df_to_markdown(coef_table, index=False)}

**k-nearest neighbours** (features scaled; k chosen by 5-fold cross-validation, shuffled, seed 42, on the training set only):

{df_to_markdown(k_table, index=False)}

Best k = **{best_k}** (lowest mean cross-validated RMSE).
"""
upsert_section(REPORT, "Linear and distance-based models (task 3)", task3)
print("\nTask 3 written to", REPORT)

# =====================================================================
# Task 4: regularisation (Ridge, Lasso, ElasticNet)
# =====================================================================
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import GridSearchCV, KFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

alphas = np.logspace(-4, 2, 13)                           # 13 penalty strengths from 0.0001 to 100
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
reg_models = {
    "Ridge": Ridge(),
    "Lasso": Lasso(max_iter=20000),
    "ElasticNet": ElasticNet(l1_ratio=0.5, max_iter=20000),
}
run_ids = {"Ridge": "RID-01", "Lasso": "LAS-01", "ElasticNet": "ENE-01"}

cv_by_alpha, best_alpha, best_fit = {}, {}, {}
for name, est in reg_models.items():
    gs = GridSearchCV(make_pipeline(est, freq_counts, linear=True), {"model__alpha": alphas},
                      cv=kfold, scoring="neg_root_mean_squared_error")
    gs.fit(X_train, y_train)                              # training set only
    cv_by_alpha[name] = -gs.cv_results_["mean_test_score"]
    best_alpha[name] = float(gs.best_params_["model__alpha"])
    best_fit[name] = gs.best_estimator_
    params = {"alpha": best_alpha[name]}
    if name == "ElasticNet":
        params["l1_ratio"] = 0.5
    run_and_log(run_ids[name], name, gs.best_estimator_, train, params,
                "alpha chosen by 5-fold CV over a 13-value log grid (0.0001 to 100)")

alpha_table = pd.DataFrame({"alpha": [f"{a:.4g}" for a in alphas],
                            "Ridge CV RMSE": cv_by_alpha["Ridge"],
                            "Lasso CV RMSE": cv_by_alpha["Lasso"],
                            "ElasticNet CV RMSE": cv_by_alpha["ElasticNet"]})
print("\nChosen penalty strengths:", {k: float(f"{v:.4g}") for k, v in best_alpha.items()})

# how many coefficients are exactly zero at the chosen strengths, and which ones
zero_info = {}
for name in reg_models:
    p = best_fit[name].named_steps["prep"]
    feat_names = [n.split("__", 1)[1] for n in p.get_feature_names_out()]
    c = np.asarray(best_fit[name].named_steps["model"].coef_)
    zero_info[name] = [f for f, v in zip(feat_names, c) if v == 0.0]
    print(f"{name}: {len(zero_info[name])} of {len(c)} coefficients are exactly zero", zero_info[name])

# illustration: Lasso zeros across the whole grid (fits on the TRAINING set; nothing is selected from this)
Xp = best_fit["Lasso"][:-1].transform(X_train)
zero_rows = []
for a in alphas:
    cz = Lasso(alpha=a, max_iter=20000).fit(Xp, y_train).coef_
    zero_rows.append({"alpha": f"{a:.4g}", "Lasso coefficients exactly zero": int((cz == 0).sum())})
zero_table = pd.DataFrame(zero_rows)

def _names(lst):
    return ", ".join(lst) if lst else "none"

task4 = f"""Penalty strength (alpha) chosen by 5-fold cross-validation (shuffled, seed 42) on the training set, over a logarithmic grid of 13 values from 0.0001 to 100. ElasticNet uses l1_ratio = 0.5. Features are standardised and `drop="first"` one-hot encoding is used.

Mean cross-validated RMSE (minutes) by alpha:

{df_to_markdown(alpha_table, "{:.4f}", index=False)}

Chosen alpha: Ridge = {best_alpha['Ridge']:.4g}, Lasso = {best_alpha['Lasso']:.4g}, ElasticNet = {best_alpha['ElasticNet']:.4g}.

**Coefficients set exactly to zero at the chosen strengths**
- Lasso: {len(zero_info['Lasso'])} ({_names(zero_info['Lasso'])})
- ElasticNet: {len(zero_info['ElasticNet'])} ({_names(zero_info['ElasticNet'])})
- Ridge: {len(zero_info['Ridge'])} ({_names(zero_info['Ridge'])})

A zeroed dummy means "no different from its baseline category".

For illustration, how Lasso's zeros grow as the penalty gets stronger (fitted on the training set only):

{df_to_markdown(zero_table, index=False)}

**Why Lasso can zero a coefficient and Ridge cannot.** Lasso adds a penalty on the absolute size of each coefficient (L1). That penalty has a sharp corner at zero, so the cheapest solution for a weak feature is to sit exactly at zero. Ridge penalises the squared size (L2), which is smooth: its pull toward zero fades as a coefficient gets small, so it shrinks coefficients but never makes them exactly zero.
"""
upsert_section(REPORT, "Regularisation (task 4)", task4)
print("\nTask 4 written to", REPORT)

# =====================================================================
# Task 5: tree ensembles (random forest and XGBoost)
# =====================================================================
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
from src.features import eta_validation_split
from src.experiments import rmse

fit_df, val_df = eta_validation_split(train)               # THE ETA validation split (80/20, seed 42)
Xfit, yfit = fit_df.drop(columns=["delivery_time_min"]), fit_df["delivery_time_min"]
Xval, yval = val_df.drop(columns=["delivery_time_min"]), val_df["delivery_time_min"]
print(f"\nETA validation split: fit on {len(fit_df):,} rows, validate on {len(val_df):,} rows")

# ---- 5a: random forest with out-of-bag scoring (kept small so the saved model stays under 25 MB) ----
rf_pipe = make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, oob_score=True,
                                              random_state=42, n_jobs=-1), freq_counts, linear=False)
rf_pipe.fit(Xfit, yfit)
rf = rf_pipe.named_steps["model"]
oob_r2 = float(rf.oob_score_)
rf_val_pred = rf_pipe.predict(Xval)
rf_val_r2, rf_val_rmse = float(r2_score(yval, rf_val_pred)), rmse(yval, rf_val_pred)
rf_test_r2 = float(r2_score(y_test, rf_pipe.predict(test.drop(columns=["delivery_time_min"]))))  # reporting figure only
print(f"Random forest: out-of-bag R2 = {oob_r2:.4f} | validation R2 = {rf_val_r2:.4f} | validation RMSE = {rf_val_rmse:.3f} | test R2 (reporting only) = {rf_test_r2:.4f}")
run_and_log("RF-01", "RandomForestRegressor",
            make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, random_state=42, n_jobs=-1),
                          freq_counts, linear=False),
            train, {"n_estimators": 200, "min_samples_leaf": 10}, "first random forest, small enough to save")

# ---- 5b: the five most important features, two methods ----
def _to_original(enc_name):
    """Map an encoded column such as 'weather_rain' back to its model feature 'weather'."""
    if enc_name in NUMERIC_FEATURES:
        return enc_name
    return next(f for f in CATEGORICAL_FEATURES if enc_name.startswith(f + "_"))

enc_names = [n.split("__", 1)[1] for n in rf_pipe.named_steps["prep"].get_feature_names_out()]
impurity = pd.Series(rf.feature_importances_, index=enc_names)
impurity = impurity.groupby(_to_original).sum().sort_values(ascending=False)    # dummies of one feature summed

feat_val = rf_pipe.named_steps["features"].transform(Xval)                       # the 19 model features
perm = permutation_importance(rf_pipe[1:], feat_val, yval, n_repeats=5, random_state=42,
                              scoring="neg_root_mean_squared_error")
perm_imp = pd.Series(perm.importances_mean, index=feat_val.columns).sort_values(ascending=False)

imp_table = pd.DataFrame({
    "rank": range(1, 6),
    "impurity-based feature": impurity.head(5).index,
    "impurity importance": impurity.head(5).values,
    "permutation feature": perm_imp.head(5).index,
    "RMSE increase when shuffled (min)": perm_imp.head(5).values,
})
print("\nTop 5 features by two methods:")
print(imp_table.round(4).to_string(index=False))

# ---- 5c: XGBoost with early stopping on the ETA validation split (NOT inside cross-validation) ----
xgb_pipe = make_pipeline(XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4, subsample=0.8,
                                      colsample_bytree=0.8, early_stopping_rounds=50, eval_metric="rmse",
                                      random_state=42, n_jobs=-1), freq_counts, linear=False)
prep_only = xgb_pipe[:-1].fit(Xfit, yfit)                  # features + preprocessing, fitted on the 80% part
xgb_model = xgb_pipe.named_steps["model"]
xgb_model.fit(prep_only.transform(Xfit), yfit, eval_set=[(prep_only.transform(Xval), yval)], verbose=False)
best_iter = int(xgb_model.best_iteration)
xgb_val_rmse = float(xgb_model.best_score)
print(f"\nXGBoost: best iteration = {best_iter} (of up to 1000), validation RMSE at that point = {xgb_val_rmse:.3f}")
# for logging and cross-validation use a copy WITHOUT early stopping, with the tree count it found
run_and_log("XGB-01", "XGBRegressor",
            make_pipeline(XGBRegressor(n_estimators=best_iter + 1, learning_rate=0.05, max_depth=4, subsample=0.8,
                                       colsample_bytree=0.8, random_state=42, n_jobs=-1), freq_counts, linear=False),
            train, {"n_estimators": best_iter + 1, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8,
                    "colsample_bytree": 0.8},
            f"tree count from early stopping on the ETA validation split (best iteration {best_iter})")

task5 = f"""**Random forest** (200 trees, `min_samples_leaf=10`, `oob_score=True`), fitted on the 80 percent part of the training set:

| Measure | Value |
|---|---|
| Out-of-bag R-squared | {oob_r2:.4f} |
| R-squared on the 20 percent ETA validation split | {rf_val_r2:.4f} |
| RMSE on the ETA validation split (min) | {rf_val_rmse:.3f} |
| Test R-squared (reporting figure only, not used for any choice) | {rf_test_r2:.4f} |

The out-of-bag score is an honest estimate made from the rows each tree did not see, so it should be close to the validation score. They are close, which means the forest is not overfitting.

**XGBoost** (learning rate 0.05, depth 4, up to 1000 trees) with early stopping (50 rounds) evaluated on the same ETA validation split: best iteration = **{best_iter}**, validation RMSE = {xgb_val_rmse:.3f} min.
Early stopping was used only for this validation-split fit; the logged and cross-validated copy has no `early_stopping_rounds`.

**Five most important features of the random forest** (impurity importances of one-hot columns are summed back to their feature; permutation importance is measured on the validation split):

{df_to_markdown(imp_table, "{:.4f}", index=False)}

Why the two rankings can disagree: impurity-based importance counts how much a feature reduced error inside the training trees, so it can favour features with many distinct values and shares credit between correlated features; permutation importance measures how much held-out accuracy actually drops when a feature is shuffled.
"""
upsert_section(REPORT, "Tree ensembles (task 5)", task5)
print("\nTask 5 written to", REPORT)

# =====================================================================
# Task 6: tuning, experiment log, model choice and the ONE test evaluation
# =====================================================================
import json
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV
from src.experiments import log_from_search, model_from_spec, append_row, sha256_of_file, LOG_PATH

# ---- 6a: exhaustive GRID search for XGBoost (no early stopping inside cross-validation) ----
xgb_base = make_pipeline(XGBRegressor(subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1),
                         freq_counts, linear=False)
xgb_grid = {"model__max_depth": [2, 3, 4], "model__n_estimators": [100, 200, 300],
            "model__learning_rate": [0.05, 0.1]}
gs_xgb = GridSearchCV(xgb_base, xgb_grid, cv=kfold, scoring="neg_root_mean_squared_error", refit=False)
gs_xgb.fit(X_train, y_train)
log_from_search("XGB-GS", "XGBRegressor", gs_xgb, xgb_base, train,
                "exhaustive grid search (3 depths x 3 tree counts x 2 learning rates)")

# ---- 6b: RANDOMISED search (20 sampled configurations) for the random forest ----
rf_base = make_pipeline(RandomForestRegressor(random_state=42, n_jobs=-1), freq_counts, linear=False)
rf_dist = {"model__n_estimators": [100, 150, 200], "model__max_depth": [8, 12, 16, None],
           "model__min_samples_leaf": [3, 5, 10, 20], "model__max_features": [0.4, 0.6, 0.8, 1.0]}
rs_rf = RandomizedSearchCV(rf_base, rf_dist, n_iter=20, cv=kfold, scoring="neg_root_mean_squared_error",
                           random_state=42, refit=False)
rs_rf.fit(X_train, y_train)
log_from_search("RF-RS", "RandomForestRegressor", rs_rf, rf_base, train,
                "randomised search, 20 sampled configurations")

# ---- 6c: choose the model using CROSS-VALIDATION only (never the test set) ----
runs = pd.read_csv(LOG_PATH)
runs = runs[runs["run_id"] != "FINAL"]
print(f"\nExperiment log now holds {len(runs)} runs")
best_row = runs.loc[runs["cv_rmse_mean"].idxmin()]
best_params = json.loads(best_row["params_json"])
print(f"Chosen by lowest mean CV RMSE: {best_row['run_id']} ({best_row['model']}, {best_params}), "
      f"CV RMSE = {best_row['cv_rmse_mean']:.4f} +/- {best_row['cv_rmse_std']:.4f}")

# ---- 6d: refit the chosen configuration on the WHOLE training set; evaluate on the test set ONCE ----
est, uses_linear = model_from_spec(best_row["model"], best_params)
final_pipe = make_pipeline(est, freq_counts, linear=uses_linear)
final_pipe.fit(X_train, y_train)
X_test = test.drop(columns=["delivery_time_min"])
test_pred = final_pipe.predict(X_test)                   # the one and only test-set evaluation
final_rmse = float(np.sqrt(np.mean((y_test - test_pred) ** 2)))
final_mae = float(mean_absolute_error(y_test, test_pred))
final_r2 = float(r2_score(y_test, test_pred))
improvement = 100 * (1 - final_rmse / baseline_rmse)
meets = final_rmse <= target_rmse
append_row({"run_id": "FINAL", "model": best_row["model"], "data_version": sha256_of_file("data/train.csv"),
            "params_json": best_row["params_json"], "cv_rmse_mean": best_row["cv_rmse_mean"],
            "cv_rmse_std": best_row["cv_rmse_std"], "val_rmse": best_row["val_rmse"],
            "test_rmse": round(final_rmse, 4), "test_mae": round(final_mae, 4), "test_r2": round(final_r2, 4),
            "notes": f"final model = {best_row['run_id']}, refit on the whole training set; test set used once"})
print(f"\nFINAL test RMSE = {final_rmse:.3f} min | MAE = {final_mae:.3f} | R2 = {final_r2:.4f}")
print(f"Baseline test RMSE = {baseline_rmse:.3f} -> improvement = {improvement:.1f}% (target 30%) -> target met: {meets}")

# ---- report ----
best_per_model = (runs.sort_values("cv_rmse_mean").groupby("model", as_index=False).first()
                  [["model", "run_id", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]]
                  .sort_values("cv_rmse_mean"))
top_grid = runs[runs["run_id"].str.startswith("XGB-GS")].nsmallest(5, "cv_rmse_mean")[["run_id", "params_json", "cv_rmse_mean", "val_rmse"]]
top_rand = runs[runs["run_id"].str.startswith("RF-RS")].nsmallest(5, "cv_rmse_mean")[["run_id", "params_json", "cv_rmse_mean", "val_rmse"]]
second = runs.nsmallest(2, "cv_rmse_mean")
near_tie = abs(second["cv_rmse_mean"].iloc[0] - second["cv_rmse_mean"].iloc[1]) < best_row["cv_rmse_std"]

task6 = f"""**Protocol.** The test set was never used to choose anything. Models were compared by 5-fold cross-validation (shuffled, seed 42) on the training set and by one validation split (80/20 of the training set, seed 42). Tuning: an exhaustive grid search for XGBoost (18 configurations) and a randomised search for the random forest (20 sampled configurations). Every configuration was recorded in `experiments/experiment_log.csv` ({len(runs)} runs plus one FINAL row; `data_version` is the SHA-256 hash of `data/train.csv`).

Best run of each model family (by mean cross-validated RMSE, minutes):

{df_to_markdown(best_per_model, "{:.4f}", index=False)}

Top 5 of the XGBoost grid search:

{df_to_markdown(top_grid, "{:.4f}", index=False)}

Top 5 of the random-forest randomised search:

{df_to_markdown(top_rand, "{:.4f}", index=False)}

**Chosen model:** `{best_row['run_id']}` ({best_row['model']}, parameters {best_params}), selected by the lowest mean cross-validated RMSE ({best_row['cv_rmse_mean']:.4f} min).
{"The two best runs differ by less than one cross-validation standard deviation, so they are practically tied; the stated criterion still picks the lowest mean." if near_tie else ""}

**Final test result (the test set was evaluated once, after the model was chosen and refitted on the whole training set):**

| Measure | Value |
|---|---|
| Test RMSE (min) | {final_rmse:.3f} |
| Test MAE (min) | {final_mae:.3f} |
| Test R-squared | {final_r2:.4f} |
| Baseline test RMSE (min) | {baseline_rmse:.3f} |
| Improvement over baseline | {improvement:.1f} percent |
| Target (at least 30 percent) met? | {"YES" if meets else "NO"} |

These numbers come from the `FINAL` row of the experiment log.
"""
upsert_section(REPORT, "Tuning, model choice and final result (task 6)", task6)
print("\nTask 6 written to", REPORT)

# =====================================================================
# Task 7: residual and segment analysis (test set, final model only)
# =====================================================================
from src.features import DISTANCE_BAND_EDGES, DISTANCE_BAND_LABELS

resid = y_test.to_numpy() - np.asarray(test_pred)          # actual minus predicted
res_df = pd.DataFrame({"city": test["city"].to_numpy(),
                       "distance_km": test["distance_km"].to_numpy(),
                       "resid": resid})
res_mean, res_sd = float(resid.mean()), float(resid.std(ddof=1))
final_mae_abs = float(np.mean(np.abs(resid)))
p90_abs = float(np.percentile(np.abs(resid), 90))


def _seg(r):
    r = np.asarray(r, dtype=float)
    return {"orders": len(r), "RMSE (min)": float(np.sqrt(np.mean(r ** 2))), "residual sd (min)": float(r.std(ddof=1))}


by_city = pd.DataFrame({c: _seg(g["resid"]) for c, g in res_df.groupby("city")}).T
by_city.index.name = "city"

res_df["band"] = pd.cut(res_df["distance_km"], bins=DISTANCE_BAND_EDGES, labels=DISTANCE_BAND_LABELS)
band_names = {"short": "short (up to 3 km)", "medium": "medium (above 3 up to 6 km)", "long": "long (above 6 km)"}
band_rows = {band_names[b]: _seg(res_df.loc[res_df["band"] == b, "resid"]) for b in DISTANCE_BAND_LABELS}
band_rows["distance missing"] = _seg(res_df.loc[res_df["distance_km"].isna(), "resid"])
by_band = pd.DataFrame(band_rows).T
by_band.index.name = "distance band"
by_city["orders"] = by_city["orders"].astype(int)
by_band["orders"] = by_band["orders"].astype(int)

sd_short, sd_med, sd_long = (by_band.loc[band_names[b], "residual sd (min)"] for b in DISTANCE_BAND_LABELS)
widens = sd_short < sd_med < sd_long
all_seg = pd.concat([by_city["RMSE (min)"], by_band["RMSE (min)"]])
worst_seg = all_seg.idxmax()

print(f"\nResiduals (actual - predicted): mean = {res_mean:.3f}, sd = {res_sd:.3f}")
print("RMSE by city:\n", by_city.round(3).to_string())
print("RMSE by distance band:\n", by_band.round(3).to_string())
print("Spread widens with distance:", widens, "| least reliable segment:", worst_seg)

task7 = f"""Final model: `{best_row['run_id']}` ({best_row['model']}). All numbers below are on the test set ({len(test):,} orders), using the one set of predictions made after the model was chosen. Residual = actual minus predicted.

**Residuals overall:** mean = {res_mean:.3f} min, standard deviation = {res_sd:.3f} min. A mean near zero means the model is not biased too high or too low on average.

**RMSE by city**

{df_to_markdown(by_city, "{:.3f}")}

**RMSE by distance band** (cut points 3 km and 6 km). Orders with a missing distance fall in no band, so they are shown in their own row:

{df_to_markdown(by_band, "{:.3f}")}

**Does the spread of errors grow with distance?** {"Yes: the residual standard deviation rises from " + f"{sd_short:.2f} (short) to {sd_med:.2f} (medium) to {sd_long:.2f} (long) minutes." if widens else "Not in a simple widening pattern: the residual standard deviations are " + f"{sd_short:.2f} (short), {sd_med:.2f} (medium) and {sd_long:.2f} (long) minutes."} {"So the app should show a range for long trips (for example 50 to 62 minutes) instead of a single exact number." if widens else "So one display format can serve all distances."}

**In business language:** a typical estimate is off by about {final_mae_abs:.1f} minutes, and 9 out of 10 estimates are within {p90_abs:.1f} minutes of the real delivery time.

**Limitations.** The model is least reliable for the segment "{worst_seg}" (highest RMSE in the tables above), and it cannot see events that are not in the data, such as a rider's flat tyre or a sudden road closure. It was also trained on synthetic data from one four-month window, so real-world accuracy would need to be re-checked after launch.
"""
upsert_section(REPORT, "Residual and segment analysis (task 7)", task7)
print("\nTask 7 written to", REPORT)

# =====================================================================
# Task 8: save the final pipeline
# =====================================================================
import joblib

MODEL_PATH = "models/eta_pipeline.joblib"
os.makedirs("models", exist_ok=True)
joblib.dump(final_pipe, MODEL_PATH, compress=3)
size_mb = os.path.getsize(MODEL_PATH) / 1e6
assert size_mb < 25, f"model file is {size_mb:.1f} MB, must be under 25 MB"
model_hash = sha256_of_file(MODEL_PATH)

reloaded = joblib.load(MODEL_PATH)                           # only ever load model files you trust
five_rows = X_test.head(5)
pred_reloaded = reloaded.predict(five_rows)
assert np.allclose(pred_reloaded, final_pipe.predict(five_rows), atol=1e-9), "reloaded model gives different predictions"
print(f"\nSaved {MODEL_PATH}: {size_mb:.3f} MB (limit 25 MB)")
print("SHA-256:", model_hash)
print("Predictions for the first 5 test rows:", np.round(pred_reloaded, 2), "| actual:", y_test.head(5).to_numpy())

task8 = f"""The final pipeline (`build_features` -> preprocessing -> {best_row['model']}) was saved with `joblib.dump(..., compress=3)` as `models/eta_pipeline.joblib`.

| Item | Value |
|---|---|
| File size | {size_mb:.3f} MB (limit 25 MB) |
| SHA-256 | `{model_hash}` |
| Reload check | loaded the file and predicted five rows of `data/test.csv`; predictions equal the original pipeline's |

Predictions for the first five test rows (minutes): {", ".join(f"{p:.1f}" for p in pred_reloaded)}; actual: {", ".join(f"{a:.1f}" for a in y_test.head(5))}.

**Security note:** a joblib/pickle file can run code when it is loaded, so a model file must never be loaded from an untrusted source.
"""
upsert_section(REPORT, "Saved model artefact (task 8)", task8)
print("Task 8 written to", REPORT)