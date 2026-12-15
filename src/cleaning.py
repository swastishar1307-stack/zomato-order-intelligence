"""Cleaning code for the Zomato orders data (Part A)."""
import numpy as np
import pandas as pd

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