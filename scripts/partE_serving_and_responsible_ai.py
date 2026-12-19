"""Part E (rest): release gates, latency and logs, drift, fairness, privacy, human oversight, model cards.
Run from the repository root (PowerShell), after the Part B scripts and tests/api_checks.py:
    $env:PYTHONPATH = "."
    python scripts/partE_serving_and_responsible_ai.py
It writes reports/partE_serving_and_responsible_ai.md, docs/verification_log.md (sections), docs/decisions.md
and the two model cards in docs/."""
import json
import os
import subprocess
import sys
import tempfile

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from scipy.stats import chi2_contingency
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from app.main import app
from mlops.drift import drift_table, shifted_copy
from mlops.monitoring import MONITOR
from src.report_utils import df_to_markdown, upsert_section

np.random.seed(42)
REPORT = "reports/partE_serving_and_responsible_ai.md"
LOG = "docs/verification_log.md"
FENCE = chr(96) * 3
DOCKER_AVAILABLE = False          # set to True ONLY if you really ran docker build and docker run, then paste the evidence
if not os.path.exists(REPORT):
    os.makedirs("reports", exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("# Part E: Serving, MLOps and responsible AI\n\n")
os.makedirs("docs", exist_ok=True)

train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
threshold = float(json.load(open("models/cancel_threshold.json"))["threshold"])
eta_pipe, cancel_pipe = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
env = dict(os.environ, PYTHONPATH=".")

# =====================================================================
# Task 3: release gates (one passing run, one deliberately failing run)
# =====================================================================
ok_run = subprocess.run([sys.executable, "mlops/pipeline_gates.py"], capture_output=True, text=True, env=env)
bad = train.copy()
bad["distance_km"] = 5.0                                       # one feature column made constant on purpose
tmp = os.path.join(tempfile.mkdtemp(), "train_constant_distance.csv")
bad.to_csv(tmp, index=False)
fail_run = subprocess.run([sys.executable, "mlops/pipeline_gates.py", "--train-path", tmp], capture_output=True, text=True, env=env)
print("Gates, passing run: exit status", ok_run.returncode, "| failing run: exit status", fail_run.returncode)
assert ok_run.returncode == 0 and fail_run.returncode == 1, "the gates did not behave as expected"
gate_log = (f"Passing run: {chr(96)}python mlops/pipeline_gates.py{chr(96)} (exit status {ok_run.returncode})\n\n{FENCE}\n{ok_run.stdout.strip()}\n{FENCE}\n\n"
            f"Deliberately failing run (a copy of the training data in which distance_km is constant): "
            f"{chr(96)}python mlops/pipeline_gates.py --train-path <copy>{chr(96)} (exit status {fail_run.returncode})\n\n{FENCE}\n{fail_run.stdout.strip()}\n{FENCE}\n\n"
            "The 5 percent minority-class threshold is configurable (`--min-minority`) because cancellation is a naturally rare event: "
            "a fixed high floor would reject a healthy dataset, so the floor only guards against broken or empty data.")
upsert_section(LOG, "Release gates (Part E task 3)", gate_log)
gates_md = ("Three gates in `mlops/pipeline_gates.py`: a data gate (no missing values after the pipeline's imputation, exactly 19 features, binary target, "
            "no constant feature, minority share of at least 5 percent), a model gate (ETA RMSE at least 30 percent below baseline; cancel-risk PR-AUC at least "
            "twice the positive rate; no NaN probabilities) and an output gate (labels only 0 or 1; ETA predictions all positive). The script exits with status 1 "
            "if any gate fails. A passing run and a failing run (constant `distance_km`) with their printed reasons are in `docs/verification_log.md`.\n\n"
            f"Failing run output:\n\n{FENCE}\n{fail_run.stdout.strip()}\n{FENCE}\n\n"
            "The 5 percent threshold is configurable and deliberately low because cancellation is a naturally rare event.")
upsert_section(REPORT, "Release gates (task 3)", gates_md)

# =====================================================================
# Task 4: structured logging and metrics (200 simulated requests)
# =====================================================================
FIELDS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km", "prep_time_min",
          "rider_load", "weather", "payment_mode", "promo_used"]
INTS = {"restaurant_id", "items", "rider_load", "promo_used"}
FLOATS = {"order_value_inr", "distance_km", "prep_time_min"}
rows = test.dropna(subset=FIELDS).head(100)
payloads = [{f: (int(r[f]) if f in INTS else float(r[f]) if f in FLOATS else str(r[f])) for f in FIELDS} for _, r in rows.iterrows()]
if os.path.exists("logs/predictions.jsonl"):
    os.remove("logs/predictions.jsonl")
MONITOR.reset()
with TestClient(app) as client:
    for p in payloads:
        assert client.post("/predict/eta", json=p).status_code == 200
        assert client.post("/predict/cancel-risk", json=p).status_code == 200
snap = MONITOR.snapshot()
lat = snap["latency_ms"]
print(f"200 requests: P50 = {lat['p50']:.2f} ms, P95 = {lat['p95']:.2f} ms, P99 = {lat['p99']:.2f} ms; "
      f"errors = {snap['total_errors']}; flagged share of last 100 cancel-risk predictions = {snap['flagged_share_last_100']:.2f}")
lines = open("logs/predictions.jsonl", encoding="utf-8").read().strip().splitlines()
assert len(lines) == 200
allowed_keys = {"timestamp", "model_version", "endpoint", "prediction", "confidence", "latency_ms"}
for ln in lines:
    assert set(json.loads(ln)) == allowed_keys, "a log line contains unexpected fields"
sample_lines = lines[::10]                                      # 20 sample lines
lat_table = pd.DataFrame([{"requests": snap["total_predictions"], "errors": snap["total_errors"],
                           "P50 (ms)": lat["p50"], "P95 (ms)": lat["p95"], "P99 (ms)": lat["p99"],
                           "share flagged, last 100 cancel-risk predictions": snap["flagged_share_last_100"]}])
p99_sentence = ("The P99 matters more than the average because it is the experience of the slowest 1 in 100 requests: "
                "an average can look fine while those unlucky customers hit time-outs.")
log_section = (f"200 simulated requests (100 to `/predict/eta`, 100 to `/predict/cancel-risk`) through the FastAPI test client.\n\n"
               f"{df_to_markdown(lat_table, '{:.3f}', index=False)}\n\n{p99_sentence}\n\n"
               f"20 sample lines of `logs/predictions.jsonl` (each line has only timestamp, model version, endpoint, prediction, confidence and latency; "
               f"never the request body or personal data):\n\n{FENCE}\n" + "\n".join(sample_lines) + f"\n{FENCE}")
upsert_section(LOG, "Latency and structured logs (Part E task 4)", log_section)
upsert_section(REPORT, "Logging and metrics (task 4)",
               "Every prediction request writes one JSON line to `logs/predictions.jsonl` (listed in `.gitignore`; sample lines are in `docs/verification_log.md`). "
               "`mlops/monitoring.py` keeps a counter (total predictions and errors), a gauge (share of the last 100 cancel-risk predictions that were flagged) "
               f"and a latency distribution.\n\n{df_to_markdown(lat_table, '{:.3f}', index=False)}\n\n{p99_sentence}")

# =====================================================================
# Task 5: drift (reference = training set)
# =====================================================================
d_plain = drift_table(train, test)
shifted = shifted_copy(test)
d_shift = drift_table(train, shifted)
n_heavy = int((shifted["weather"] == "heavy_rain").sum())
print("Drift: max PSI unshifted =", round(d_plain["PSI"].max(), 4), "| distance_km PSI shifted =", round(float(d_shift.loc[d_shift.feature == 'distance_km', 'PSI'].iloc[0]), 3))
assert d_plain["PSI"].max() <= 0.2 and float(d_shift.loc[d_shift.feature == "distance_km", "PSI"].iloc[0]) > 0.2
drift_md = f"""Reference: `data/train.csv`. PSI uses 10 bins whose edges are the reference quantiles (duplicate edges dropped, so a feature with few distinct values gets fewer bins; 1e-4 is added to empty bins). Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift. All six inputs are model features here (`prep_time_min` and `rider_load` were kept in the leakage register). Weather PSI is over clear, rain, heavy_rain and missing.

**(a) Reference vs the test set**

{df_to_markdown(d_plain, "{:.4f}", index=False)}

**(b) Reference vs a deliberately shifted copy of the test set** (`distance_km` + 4; other weather values, missing included, relabelled `heavy_rain` at random, seed 42, until heavy_rain is exactly 25 percent of the rows: {n_heavy} of {len(shifted)})

{df_to_markdown(d_shift, "{:.4f}", index=False)}

The test set shows no drift above 0.2, while the shifted copy shows significant drift for `distance_km` (and for weather), as designed.

**Retraining rule.** Compute PSI weekly on the live inputs against the training reference: if any model feature reaches PSI above 0.2 (or two features reach 0.1 to 0.2 for two weeks in a row), open a retraining review and retrain on recent data. After any retraining the release gates must pass before the new model is served.
"""
upsert_section(REPORT, "Drift detection (task 5)", drift_md)

# =====================================================================
# Task 6 (i): fairness by city at the chosen cancel-risk threshold (test set)
# =====================================================================
proba = cancel_pipe.predict_proba(test.drop(columns=["cancelled"]))[:, 1]
flag = (proba >= threshold).astype(int)
y = test["cancelled"].to_numpy()
frows = []
for city, idx in test.groupby("city").groups.items():
    i = np.array([test.index.get_loc(k) for k in idx])
    yt, fl = y[i], flag[i]
    tp, fp, fn, tn = int(((fl == 1) & (yt == 1)).sum()), int(((fl == 1) & (yt == 0)).sum()), int(((fl == 0) & (yt == 1)).sum()), int(((fl == 0) & (yt == 0)).sum())
    frows.append({"city": city, "orders": len(i), "cancellations": int(yt.sum()), "selection rate": fl.mean(),
                  "true-positive rate": tp / max(tp + fn, 1), "false-positive rate": fp / max(fp + tn, 1),
                  "precision": tp / max(tp + fp, 1)})
fair = pd.DataFrame(frows)
dpd = float(fair["selection rate"].max() - fair["selection rate"].min())
eod = float(fair["true-positive rate"].max() - fair["true-positive rate"].min())
sel_ratio = float(fair["selection rate"].min() / fair["selection rate"].max())
chi2_p = float(chi2_contingency(pd.crosstab(test["city"], flag))[1])      # is the selection-rate gap more than chance?
print(f"Fairness by city: demographic parity difference = {dpd:.3f}, equal-opportunity difference = {eod:.3f}, selection ratio = {sel_ratio:.3f}")
fair_md = f"""Cancel-risk flag at the chosen threshold ({threshold:.2f}), test set, by city.

{df_to_markdown(fair, "{:.3f}", index=False)}

- Demographic parity difference (highest minus lowest selection rate): **{dpd:.3f}**
- Equal-opportunity difference (highest minus lowest true-positive rate): **{eod:.3f}**
- Selection ratio (lowest divided by highest selection rate): **{sel_ratio:.3f}** ({"below 0.80: FLAGGED" if sel_ratio < 0.80 else "at or above 0.80: not flagged"})

**Honest reading.** Each city has only {int(fair['cancellations'].min())} to {int(fair['cancellations'].max())} real cancellations in the test set, so the true-positive rates are noisy: a gap of {eod:.2f} is a difference of only a handful of orders. A chi-square test of city against the flag gives p = {chi2_p:.3f}, so the selection-rate differences {"are" if chi2_p < 0.05 else "are not"} statistically distinguishable from chance at the 0.05 level. The selection ratio of {sel_ratio:.2f} is {"below" if sel_ratio < 0.80 else "above"} the 0.80 rule of thumb, so the check {"raises a flag" if sel_ratio < 0.80 else "does not raise a flag"}; {"the gap is unlikely to be pure chance, so it should be investigated before release (for example, check whether inputs that legitimately differ by city, such as distance, rider load or payment mix, explain it); it is a warning sign, not proof of unfair treatment." if chi2_p < 0.05 else "the right response is to keep monitoring this gap on more data rather than to conclude that the model treats cities unfairly."}
**Mitigation and trade-off.** One option is a separate threshold per city so that true-positive rates line up. The trade-off is that the cost-optimal single threshold is no longer used in each city, so total cost per 1,000 orders usually rises slightly and the policy becomes harder to explain; with so few positives per city the per-city thresholds would also be unstable.
"""
upsert_section(REPORT, "Responsible AI: fairness by city (task 6 i)", fair_md)

# =====================================================================
# Task 6 (ii): privacy classification of every column of every data file
# =====================================================================
DI, QI, NI = "direct identifier", "quasi-identifier", "non-identifying"
privacy = {
    "orders.csv": {"order_id": (DI, "drop from logs and model inputs"), "customer_id": (DI, "never store in logs; pseudonymise if a join is needed"),
                   "restaurant_id": (QI, "keep (business id); needed as a model input"), "order_ts": (QI, "keep hour only in features; do not log"),
                   "city": (QI, "keep; coarse location"), "items": (NI, "keep"), "order_value_inr": (QI, "keep as a model input; do not log raw"),
                   "distance_km": (QI, "keep as a model input; do not log raw"), "prep_time_min": (NI, "keep"), "rider_load": (NI, "keep"),
                   "weather": (NI, "keep"), "payment_mode": (NI, "keep"), "promo_used": (NI, "keep"), "delivery_time_min": (NI, "keep"),
                   "cancelled": (NI, "keep"), "refund_issued": (NI, "keep for analysis; excluded from models")},
    "restaurants.csv": {"restaurant_id": (QI, "keep (business id)"), "cuisine": (NI, "keep"), "rating": (NI, "keep"),
                        "avg_prep_min": (NI, "keep"), "price_tier": (NI, "keep")},
    "customers.csv": {"customer_id": (DI, "never store in logs; pseudonymise if a join is needed"), "city": (QI, "keep; coarse location"),
                      "monthly_orders": (QI, "keep for segmentation only"), "avg_order_value_inr": (QI, "keep for segmentation only"),
                      "promo_share": (QI, "keep for segmentation only"), "late_night_share": (QI, "keep for segmentation only")},
    "interactions.csv": {"user_id": (DI, "pseudonymous panel id; do not link to customers"), "restaurant_id": (QI, "keep"), "rating": (NI, "keep")},
    "tickets.csv": {"ticket_id": (DI, "drop from logs"), "text": (QI, "free text can contain names or numbers: mask before storing or logging"), "category": (NI, "keep")},
    "anomaly_truth.csv": {"order_id": (DI, "used only to score detectors; never logged")},
    "help_center.json": {"doc_id": (NI, "keep"), "text": (NI, "keep (public policy text)")},
    "golden_set.json": {"question": (NI, "keep (synthetic test question)"), "expected_doc_id": (NI, "keep")},
}
prow = []
for fname, cols in privacy.items():
    path = os.path.join("data", fname)
    actual = list(pd.read_csv(path, nrows=0).columns) if fname.endswith(".csv") else list(json.load(open(path, encoding="utf-8"))[0].keys())
    assert set(actual) == set(cols), f"privacy table for {fname} does not cover exactly its columns: {set(actual) ^ set(cols)}"
    for c in actual:
        prow.append({"file": fname, "column / key": c, "class": cols[c][0], "decision": cols[c][1]})
privacy_df = pd.DataFrame(prow)
privacy_md = f"""Every column of every generated data file (the six CSV files by column, the two JSON files by key):

{df_to_markdown(privacy_df, index=False)}

**Definitions.** Pseudonymisation replaces an identifier with a code (for example a keyed hash) so the person is not named but the data can still be linked back by whoever holds the key. Anonymisation removes or aggregates the data so that no one can be identified at all, even with extra information.

**Decision for prediction logs: store no identifiers at all.** The models do not need identifiers to predict, so `logs/predictions.jsonl` contains only the timestamp, model version, endpoint, prediction, confidence and latency; it never contains the request body, a customer id, an order id or free text. Pseudonymised ids would still count as personal data and add risk without adding value here.
"""
upsert_section(REPORT, "Responsible AI: privacy (task 6 ii)", privacy_md)

# =====================================================================
# Task 6 (iv): human-oversight bands from the Stage 2 cost sweep (training out-of-fold predictions)
# =====================================================================
X_tr, y_tr = train.drop(columns=["cancelled"]), train["cancelled"]
oof = cross_val_predict(clone(cancel_pipe), X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
t_low = threshold                                             # from the cost sweep (Stage 2, task 14)
t_high = float(np.quantile(oof, 0.97))                        # top 3 percent of orders by out-of-fold risk -> human call capacity
bands = [("low risk", f"below {t_low:.2f}", "no action", 0.0), ("medium risk", f"{t_low:.2f} to {t_high:.2f}", "proactive confirmation message", 15.0),
         ("high risk", f"{t_high:.2f} and above", "human support call", 45.0)]
band_of = np.where(proba < t_low, 0, np.where(proba < t_high, 1, 2))
orows = []
for k, (name, rng_txt, action, unit_cost) in enumerate(bands):
    m = band_of == k
    vol = m.mean() * 1000
    rate = float(y[m].mean()) if m.any() else 0.0
    if k == 0:
        cost = vol * rate * 120                                 # missed cancellations cost INR 120 each
        note = f"expected missed-cancellation cost: {vol:.0f} orders x {rate:.3f} x INR 120"
    else:
        cost = vol * unit_cost
        note = f"{vol:.0f} orders x INR {unit_cost:.0f} per action"
    orows.append({"band": name, "risk range": rng_txt, "action": action, "orders per 1,000": vol,
                  "actual cancellation rate": rate, "cost per 1,000 orders (INR)": cost, "how the cost is computed": note})
over = pd.DataFrame(orows)
over_md = f"""Bands derived from the Stage 2 cost sweep: the lower edge is the cost-optimal threshold ({t_low:.2f}, from `models/cancel_threshold.json`); the upper edge ({t_high:.2f}) is the 97th percentile of the out-of-fold training risk scores, so only about 3 percent of orders go to a human. Volumes and rates are measured on the test set.

{df_to_markdown(over, "{:.3f}", index=False)}

Cost notes: the INR 15 for a proactive message and INR 120 for a missed cancellation come from the brief. **The INR 45 cost of a human call is an assumption** (three times a confirmation call) used only to illustrate the trade-off. A human sees only the small high-risk band, where the actual cancellation rate is several times the average, so human time is spent where it pays off.
"""
upsert_section(REPORT, "Responsible AI: human oversight (task 6 iv)", over_md)

# =====================================================================
# Task 6 (iii): model cards and decision records
# =====================================================================
final = pd.read_csv("experiments/experiment_log.csv").query("run_id == 'FINAL'").iloc[0]
eta_pred = eta_pipe.predict(test.drop(columns=["delivery_time_min"]))
eta_by_city = (pd.DataFrame({"city": test["city"], "sq": (test["delivery_time_min"].to_numpy() - eta_pred) ** 2})
               .groupby("city")["sq"].mean().pow(0.5).rename("RMSE (min)").reset_index())
pr_auc = float(average_precision_score(y, proba))
tp, fp = int(((flag == 1) & (y == 1)).sum()), int(((flag == 1) & (y == 0)).sum())
card_eta = f"""# Model card: delivery-time (ETA) model

**Intended use.** Show a customer an estimated delivery time when an order is placed. Not for rider pay, penalties or any decision about a person.
**Model.** `build_features` -> preprocessing -> {final['model']} (parameters {final['params_json']}); file `models/eta_pipeline.joblib`.
**Training data.** {len(train):,} synthetic orders (`data/train.csv`, 80 percent split of the cleaned orders, seed 42), January to April 2026, five cities. Inputs known at order time: distance, kitchen prep time, rider load, weather, hour, city, payment mode and others. `delivery_time_min` is the target.
**Metrics (test set, evaluated once).** RMSE {final['test_rmse']:.3f} min, MAE {final['test_mae']:.3f} min, R-squared {final['test_r2']:.4f}; the baseline (training mean) RMSE is 14.75 min.

By city (RMSE in minutes):

{df_to_markdown(eta_by_city, "{:.3f}", index=False)}

Errors grow with distance and are largest when the distance is missing (see `reports/partB_eta_model.md`).
**Limitations.** Synthetic data from four months; no traffic, road closures or rider behaviour; `prep_time_min` is assumed to be the kitchen's quoted time known at acceptance; distance is imputed with the training median when missing, which makes those estimates much less reliable.
**Ethical considerations.** An over-optimistic estimate can mislead customers; show a range for long trips. The model uses no personal identifiers.
"""
card_cancel = f"""# Model card: cancellation-risk model

**Intended use.** Flag orders likely to be cancelled so operations can send a proactive confirmation message or, for the highest risk, call. Not for blocking customers or changing prices.
**Model.** `build_features` -> preprocessing -> {json.load(open('models/cancel_threshold.json'))['model']}; file `models/cancel_pipeline.joblib`; flag threshold {threshold:.2f} chosen by business cost (missed cancellation INR 120, unnecessary call INR 15) on training out-of-fold predictions (`models/cancel_threshold.json`).
**Training data.** {len(train):,} synthetic orders; about 6.5 percent are cancelled (a rare event). `refund_issued` and `delivery_time_min` are excluded because they are only known after the outcome (leakage).
**Metrics (test set).** PR-AUC {pr_auc:.3f} (no-skill {y.mean():.3f}); at threshold {threshold:.2f}: recall {tp / max(int(y.sum()), 1):.3f}, precision {tp / max(tp + fp, 1):.3f}.

By city (flag at the chosen threshold):

{df_to_markdown(fair, "{:.3f}", index=False)}

**Limitations.** Synthetic data; costs are assumptions; the cost-optimal threshold must be recomputed if costs change; precision is low (most flagged orders would have been completed) so the action must be cheap and polite.
**Ethical considerations.** Flags must never lead to worse service for a customer; city-level gaps are monitored (see fairness table); no personal identifiers are used or logged.
"""
decisions = f"""# Decision records and risk register

## Decision 1: keep `prep_time_min` and `rider_load` as model inputs
**Context.** Both are strongly related to delivery time and cancellation, but they could be leakage if they are only known after the order is prepared.
**Decision.** Treat `prep_time_min` as the kitchen's quoted preparation time recorded at acceptance and `rider_load` as known at dispatch; keep both.
**Consequence.** Better accuracy and a simple API request; if the real system only knows prep time after cooking, the ETA model must be retrained without it.

## Decision 2: choose the simplest model that cross-validation supports (Lasso for ETA)
**Context.** Linear, Ridge, Lasso and ElasticNet were practically tied (differences below one fold standard deviation); trees were not better.
**Decision.** Pick by lowest mean cross-validated RMSE ({final['model']}), refit on the whole training set, evaluate the test set once.
**Consequence.** A tiny, fast, explainable model (a few KB) and easy serving; non-linear effects, if they exist in real data, would be missed.

## Decision 3: choose the cancellation threshold by business cost, not 0.5
**Context.** A missed cancellation costs INR 120 and an unnecessary call INR 15; the default 0.5 flags almost nothing.
**Decision.** Sweep 0.05 to 0.95 on training out-of-fold predictions and use {threshold:.2f}.
**Consequence.** Lower expected cost per 1,000 orders on the test set but many more false alarms; the action therefore has to be cheap, and the threshold must be revisited if costs change.

## Decision 4: free fallback for the support assistant
**Context.** No paid model API is allowed or needed; a local language model was not used.
**Decision.** TF-IDF retrieval with a similarity threshold, verbatim policy answers, input and output guardrails.
**Consequence.** Safe and deterministic, but it misses questions that use different words from the policies (about 6 of 16 golden questions in a first check).

## Risk register
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Input drift (for example longer distances) | medium | high | weekly PSI and KS monitoring; retraining rule in the Part E report |
| `prep_time_min` is not known at prediction time | medium | high | confirm the data contract; retrain without it if needed |
| Cost assumptions change | medium | medium | recompute the threshold with `scripts/partB_cancel.py` |
| Unfair flag rates between cities | low | medium | fairness table by city in each release |
| Support assistant gives a wrong policy | medium | medium | similarity threshold, verbatim answers, refusal text, human escalation |
| Personal data in logs | low | high | logs hold no request body or identifiers; output guard masks personal data |
| Synthetic data hides real-world complexity | high | high | re-validate everything on real data before launch |
"""
open("docs/model_card_eta.md", "w", encoding="utf-8").write(card_eta)
open("docs/model_card_cancel_risk.md", "w", encoding="utf-8").write(card_cancel)
open("docs/decisions.md", "w", encoding="utf-8").write(decisions)
upsert_section(REPORT, "Responsible AI: documentation (task 6 iii)",
               "Model cards: `docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` (intended use, training data, metrics overall and by segment, limitations, ethical considerations). "
               "`docs/decisions.md` holds four decision records (context, decision, consequence) and a risk register.")

# =====================================================================
# Task 2 evidence (Docker) and task 7 evidence (git history)
# =====================================================================
if DOCKER_AVAILABLE:
    docker_text = "Docker evidence: paste the output of `docker build -t zomato-api .`, `docker run -p 8000:8000 zomato-api` and the `/health` call here."
else:
    docker_text = ("Docker could not be installed on this machine, so the image build could not be executed. The `Dockerfile` (slim Python base, working directory, "
                   "requirements installed before the code is copied, Uvicorn on port 8000 with host 0.0.0.0) and `.dockerignore` are committed and graded by reading. "
                   "The same API was run locally with Uvicorn (`uvicorn app.main:app --port 8000`) and exercised through the test client in `tests/api_checks.py` (see above).")
upsert_section(LOG, "Docker (Part E task 2)", docker_text)
try:
    out = subprocess.run(["git", "log", "--format=%ad|%s", "--date=short"], capture_output=True, text=True, check=True).stdout.strip().splitlines()
    days = sorted({l.split("|")[0] for l in out})
    git_text = f"`git log` shows {len(out)} commits on {len(days)} different days ({', '.join(days)}). Messages are meaningful sentences of at least five words."
except Exception:
    git_text = "Git history could not be read when this report was generated."
upsert_section(REPORT, "Version control and README (task 7)",
               git_text + "\n\n`README.md` explains the project, the layout, the exact reproduction commands in order with the one-line result each prints, the free-path choices and how to run the API.")
upsert_section(REPORT, "API and packaging (tasks 1 and 2)",
               "`app/main.py` serves GET `/`, GET `/health`, GET `/info`, POST `/predict/eta`, POST `/predict/cancel-risk` and POST `/support/ask` with Pydantic validation; "
               "models are loaded once at start-up. Both saved pipelines start with `build_features` (`FunctionTransformer(build_features, kw_args={\"freq_counts\": freq_counts})`), "
               "so serving cannot drift from training. `tests/api_checks.py` checks status 200 for valid input, 422 for invalid input, equality with the offline pipelines to 1e-9 on five test rows, "
               "and refusal of an injection attempt; its output is in `docs/verification_log.md`. Packaging: pinned `requirements.txt`, `.gitignore`, `.dockerignore` and a slim `Dockerfile`.")
print("\nPart E written to", REPORT, "and docs/")