"""Experiment tracking helpers: every model run is logged to experiments/experiment_log.csv.

Rules from the brief: the test set is never used to choose anything. Test columns stay EMPTY
in every row except the single FINAL row."""
import csv
import hashlib
import json
import os

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_score

from src.features import eta_validation_split

LOG_PATH = "experiments/experiment_log.csv"
TARGET = "delivery_time_min"
COLUMNS = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std",
           "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]


def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def reset_log(path=LOG_PATH):
    """Start a fresh log with just the header (so re-running the script never duplicates rows)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=COLUMNS).writeheader()


def append_row(row, path=LOG_PATH):
    full = {c: row.get(c, "") for c in COLUMNS}
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=COLUMNS).writerow(full)


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def cv_rmse(pipe, train_df, seed=42):
    """5-fold cross-validated RMSE on the TRAINING set (shuffled, seed 42). Returns (mean, std)."""
    X, y = train_df.drop(columns=[TARGET]), train_df[TARGET]
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    scores = cross_val_score(clone(pipe), X, y, cv=kf, scoring="neg_root_mean_squared_error")
    return float(-scores.mean()), float(scores.std())


def val_rmse(pipe, train_df):
    """Fit on the 80% part of the training set, score on the 20% ETA validation split."""
    fit_df, val_df = eta_validation_split(train_df)
    m = clone(pipe).fit(fit_df.drop(columns=[TARGET]), fit_df[TARGET])
    return rmse(val_df[TARGET], m.predict(val_df.drop(columns=[TARGET])))


def run_and_log(run_id, model_name, pipe, train_df, params, notes=""):
    """Evaluate one configuration (cross-validation + validation split) and log it. No test data used."""
    cv_mean, cv_std = cv_rmse(pipe, train_df)
    v = val_rmse(pipe, train_df)
    row = {"run_id": run_id, "model": model_name,
           "data_version": sha256_of_file("data/train.csv"),
           "params_json": json.dumps(params, sort_keys=True, default=str),
           "cv_rmse_mean": round(cv_mean, 4), "cv_rmse_std": round(cv_std, 4),
           "val_rmse": round(v, 4), "notes": notes}
    append_row(row)
    print(f"[{run_id}] {model_name}: CV RMSE = {cv_mean:.3f} (+/- {cv_std:.3f}), validation RMSE = {v:.3f}")
    return row

def _plain(v):
    """Turn numpy numbers into normal Python numbers so they print cleanly in the log."""
    return v.item() if hasattr(v, "item") else v


def log_from_search(prefix, model_name, search, base_pipe, train_df, notes=""):
    """Log EVERY configuration a grid/random search tried (CV numbers come from the search itself;
    the validation RMSE comes from a fit on the 80% part). The test set is not touched."""
    res = search.cv_results_
    fit_df, val_df = eta_validation_split(train_df)
    version = sha256_of_file("data/train.csv")
    for i, params in enumerate(res["params"], start=1):
        pipe = clone(base_pipe).set_params(**params)
        pipe.fit(fit_df.drop(columns=[TARGET]), fit_df[TARGET])
        v = rmse(val_df[TARGET], pipe.predict(val_df.drop(columns=[TARGET])))
        clean = {k.split("__", 1)[1]: _plain(val) for k, val in params.items()}
        append_row({"run_id": f"{prefix}-{i:02d}", "model": model_name, "data_version": version,
                    "params_json": json.dumps(clean, sort_keys=True),
                    "cv_rmse_mean": round(float(-res["mean_test_score"][i - 1]), 4),
                    "cv_rmse_std": round(float(res["std_test_score"][i - 1]), 4),
                    "val_rmse": round(v, 4), "notes": notes})
    print(f"Logged {len(res['params'])} runs with prefix {prefix}")


def model_from_spec(name, params):
    """Rebuild an (unfitted) estimator from a log row. Returns (estimator, uses_linear_encoding)."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from xgboost import XGBRegressor
    if name == "LinearRegression":
        return LinearRegression(), True
    if name == "Ridge":
        return Ridge(**params), True
    if name == "Lasso":
        return Lasso(max_iter=20000, **params), True
    if name == "ElasticNet":
        return ElasticNet(max_iter=20000, **params), True
    if name == "KNeighborsRegressor":
        return KNeighborsRegressor(**params), False
    if name == "RandomForestRegressor":
        return RandomForestRegressor(random_state=42, n_jobs=-1, **params), False
    if name == "XGBRegressor":
        merged = {"subsample": 0.8, "colsample_bytree": 0.8, **params}
        return XGBRegressor(random_state=42, n_jobs=-1, **merged), False
    raise ValueError(f"unknown model {name}")