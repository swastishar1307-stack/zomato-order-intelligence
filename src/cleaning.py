"""Cleaning code for the Zomato orders data (Part A)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# columns whose missing values we track in the audit log
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def load_raw_orders(path="data/orders.csv"):
    """Load the raw file. keep_default_na=False keeps the text 'NA' as text
    (cleaning step 2 turns it into a real missing value);
    genuinely empty cells still load as missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def count_missing(df):
    """Total missing cells across the four tracked columns."""
    return int(df[MISSING_COLS].isna().sum().sum())


def _log(log, step, df):
    if log is not None:
        log.append({"step": step, "rows": len(df), "missing_cells": count_missing(df)})


def clean_orders(df, log=None):
    """Apply the four cleaning steps in order.
    If `log` is a list, one row (step, rows, missing cells) is appended after each step."""
    df = df.copy()
    _log(log, "raw file", df)

    # Cleaning step 1: remove exact duplicate rows (keep the first one)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    _log(log, "step 1: remove duplicates", df)

    # Cleaning step 2: standardise strings
    df["city"] = df["city"].str.strip().str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace("NA", np.nan)   # text NA -> real missing
    _log(log, "step 2: standardise strings", df)

    # Cleaning step 3: correct types
    # (a) "INR 1,240" -> 1240.0
    df["order_value_inr"] = (
        df["order_value_inr"].astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )
    # (b) dates: each format gets its OWN explicit format string
    s = df["order_ts"].str.strip()
    is_day_first = s.str.contains("/", regex=False)
    year_first = pd.to_datetime(s.where(~is_day_first), format="%Y-%m-%d %H:%M")
    day_first = pd.to_datetime(s.where(is_day_first), format="%d/%m/%Y %H:%M")
    df["order_ts"] = year_first.fillna(day_first)
    _log(log, "step 3: correct types", df)

    # Cleaning step 4: remove impossible values
    # (a NaN distance is NOT removed here, so the comparison below keeps it)
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df[~bad].reset_index(drop=True)
    _log(log, "step 4: remove impossible values", df)

    return df


# ---------------------------------------------------------------------------
# Task 4: split FIRST, then learn everything (fences, medians, mode) from the
# training set only, so the test set stays a fair, unseen exam.
# ---------------------------------------------------------------------------

def split_train_test(clean, seed=42):
    """80/20 split, stratified on `cancelled`, so both sets keep ~6.5% cancellations."""
    train, test = train_test_split(
        clean, test_size=0.2, random_state=seed, stratify=clean["cancelled"]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def flag_outliers(train, test):
    """Add is_value_outlier (1 = order_value_inr outside the IQR fences).
    The fences come from the TRAINING set only and are applied to both sets.
    Flagged rows are kept, not removed."""
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train = train.copy()
    test = test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < low) | (d["order_value_inr"] > high)).astype(int)
    return train, test, {"q1": q1, "q3": q3, "iqr": iqr, "low": low, "high": high}


def impute_train_test(train, test):
    """Fill missing values: medians (numeric columns) and the mode (weather)
    are computed on the TRAINING set only and applied to both sets."""
    train = train.copy()
    test = test.copy()
    numeric_cols = ["distance_km", "prep_time_min", "rider_load"]
    medians = {c: train[c].median() for c in numeric_cols}
    weather_mode = train["weather"].mode()[0]
    for d in (train, test):
        for c in numeric_cols:
            d[c] = d[c].fillna(medians[c])
        d["weather"] = d["weather"].fillna(weather_mode)
        assert d.isna().sum().sum() == 0, "missing values remain after imputation"
    return train, test, {"medians": medians, "weather_mode": weather_mode}