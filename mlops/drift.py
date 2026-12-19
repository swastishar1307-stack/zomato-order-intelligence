"""Drift detection: two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI)."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def flag_for(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def _psi_from_shares(expected, actual):
    e = np.where(expected == 0, expected + 1e-4, expected)          # 1e-4 added to empty bins
    a = np.where(actual == 0, actual + 1e-4, actual)
    return float(np.sum((a - e) * np.log(a / e)))


def _shares(x, edges):
    inner = edges[1:-1]
    idx = np.searchsorted(inner, x, side="left")                    # bins are (lower, upper]
    return np.bincount(idx, minlength=len(edges) - 1) / len(x)


def numeric_psi(reference, actual, n_bins=10):
    """PSI with n_bins bins whose edges are the REFERENCE quantiles; duplicate edges are dropped.
    Returns (psi, number of bins actually used)."""
    ref = reference.dropna().to_numpy(dtype=float)
    act = actual.dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        edges = np.array([ref.min(), ref.max()])
    return _psi_from_shares(_shares(ref, edges), _shares(act, edges)), len(edges) - 1


def weather_psi(reference, actual):
    def shares(s):
        s = s.fillna("missing")
        return np.array([(s == c).mean() for c in WEATHER_CATEGORIES])
    return _psi_from_shares(shares(reference), shares(actual))


def drift_table(reference_df, actual_df):
    rows = []
    for col in NUMERIC_INPUTS:
        ks = ks_2samp(reference_df[col].dropna(), actual_df[col].dropna())
        psi, bins = numeric_psi(reference_df[col], actual_df[col])
        rows.append({"feature": col, "bins used": bins, "KS statistic": float(ks.statistic), "KS p-value": float(ks.pvalue),
                     "PSI": psi, "flag": flag_for(psi)})
    wpsi = weather_psi(reference_df["weather"], actual_df["weather"])
    rows.append({"feature": "weather (4 categories incl. missing)", "bins used": 4, "KS statistic": float("nan"),
                 "KS p-value": float("nan"), "PSI": wpsi, "flag": flag_for(wpsi)})
    return pd.DataFrame(rows)


def shifted_copy(test, seed=42):
    """distance_km + 4, and rows of every other weather value (missing included) relabelled heavy_rain
    at random until heavy_rain is exactly 25 percent of the rows (rounded to a whole row)."""
    d = test.copy()
    d["distance_km"] = d["distance_km"] + 4
    w = d["weather"].fillna("missing")
    target = int(round(0.25 * len(d)))
    need = target - int((w == "heavy_rain").sum())
    candidates = np.where(w != "heavy_rain")[0]
    chosen = np.random.default_rng(seed).choice(candidates, size=need, replace=False)
    d.iloc[chosen, d.columns.get_loc("weather")] = "heavy_rain"
    return d