"""Feature engineering and pipeline building (Part B).

build_features is the FIRST step of every saved pipeline, so training and serving
use exactly the same code and can never drift apart."""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RESTAURANTS_PATH = "data/restaurants.csv"

# distance bands (km): short up to 3, medium above 3 up to 6, long above 6
DISTANCE_BAND_EDGES = [0, 3, 6, np.inf]
DISTANCE_BAND_LABELS = ["short", "medium", "long"]

NUMERIC_FEATURES = [
    "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used",
    "hour_sin", "hour_cos", "is_peak", "restaurant_freq", "dist_x_rain",
    "rating", "avg_prep_min", "price_tier",
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@lru_cache(maxsize=1)
def _load_restaurants(path=RESTAURANTS_PATH):
    return pd.read_csv(path)


def get_freq_counts(train):
    """{restaurant_id: number of TRAINING orders}. Uses no target, computed once on the training set."""
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().items()}


def build_features(df, freq_counts):
    """Turn raw order columns into model features.
    (a) join restaurants.csv, (b) hour + peak flag, (c) sine/cosine of hour,
    (d) frequency-encode restaurant_id from freq_counts, (e) an interaction and a binned feature."""
    out = df.merge(_load_restaurants(RESTAURANTS_PATH), on="restaurant_id", how="left")
    out.index = df.index

    ts = pd.to_datetime(out["order_ts"], format="ISO8601")
    out["hour"] = ts.dt.hour
    out["is_peak"] = ((out["hour"] >= 19) & (out["hour"] <= 21)).astype(int)     # 19:00 to 21:59
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)                        # cyclical hour
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)

    out["restaurant_freq"] = out["restaurant_id"].map(freq_counts).fillna(0).astype(float)

    out["is_rain"] = out["weather"].isin(["rain", "heavy_rain"]).astype(int)
    out["dist_x_rain"] = out["distance_km"] * out["is_rain"]                      # interaction feature
    out["distance_band"] = pd.cut(out["distance_km"], bins=DISTANCE_BAND_EDGES,
                                  labels=DISTANCE_BAND_LABELS).astype(object)     # binned feature
    return out[MODEL_FEATURES]


def make_preprocessor(linear=False):
    """Impute + scale numbers, impute + one-hot encode categories; all fitted on training data only.
    linear=True uses drop='first' (needed for linear-family models so the design matrix has full rank)."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(drop="first" if linear else None,
                                                     handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES),
                              ("cat", categorical, CATEGORICAL_FEATURES)])


def make_pipeline(model, freq_counts, linear=False):
    """build_features -> preprocessing -> model, as ONE pipeline object."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear=linear)),
        ("model", model),
    ])


def eta_validation_split(train, seed=42):
    """The ONE ETA validation split used everywhere: 80/20 random split of the training set."""
    return train_test_split(train, test_size=0.2, random_state=seed)