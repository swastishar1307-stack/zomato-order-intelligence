# Part E: Serving, MLOps and responsible AI

## My summary I checked whether the API produced the same predictions as the offline model, and both outputs matched exactly. However, the distance drift score was around 4.9, which was much higher than the limit of 0.2, so this needs attention. The city fairness ratio was 0.67 with a p-value of 0.029, which means the result was flagged for further investigation but does not by itself prove discrimination. The Docker build was not run, so that part of the deployment process remains unverified.

## Release gates (task 3)

Three gates in `mlops/pipeline_gates.py`: a data gate (no missing values after the pipeline's imputation, exactly 19 features, binary target, no constant feature, minority share of at least 5 percent), a model gate (ETA RMSE at least 30 percent below baseline; cancel-risk PR-AUC at least twice the positive rate; no NaN probabilities) and an output gate (labels only 0 or 1; ETA predictions all positive). The script exits with status 1 if any gate fails. A passing run and a failing run (constant `distance_km`) with their printed reasons are in `docs/verification_log.md`.

Failing run output:

```
data gate: FAIL
   - feature count is 19 as expected
   - no missing values after the pipeline's imputation
   - target `cancelled` is binary
   - constant feature(s): distance_km, distance_band
   - minority-class share 0.065 is at least 0.05
model gate: PASS
   - ETA RMSE 4.91 is 66.7% below baseline 14.75 (needs 30%)
   - predicted probabilities contain no NaN
   - cancel-risk PR-AUC 0.331 is at least twice the positive rate (0.131)
output gate: PASS
   - cancel-risk labels are only 0 or 1
   - all ETA predictions are positive
RELEASE GATES: FAILED
```

The 5 percent threshold is configurable and deliberately low because cancellation is a naturally rare event.

## Logging and metrics (task 4)

Every prediction request writes one JSON line to `logs/predictions.jsonl` (listed in `.gitignore`; sample lines are in `docs/verification_log.md`). `mlops/monitoring.py` keeps a counter (total predictions and errors), a gauge (share of the last 100 cancel-risk predictions that were flagged) and a latency distribution.

| requests | errors | P50 (ms) | P95 (ms) | P99 (ms) | share flagged, last 100 cancel-risk predictions |
|---|---|---|---|---|---|
| 200 | 0 | 8.685 | 17.545 | 35.207 | 0.240 |

The P99 matters more than the average because it is the experience of the slowest 1 in 100 requests: an average can look fine while those unlucky customers hit time-outs.

## Drift detection (task 5)

Reference: `data/train.csv`. PSI uses 10 bins whose edges are the reference quantiles (duplicate edges dropped, so a feature with few distinct values gets fewer bins; 1e-4 is added to empty bins). Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift. All six inputs are model features here (`prep_time_min` and `rider_load` were kept in the leakage register). Weather PSI is over clear, rain, heavy_rain and missing.

**(a) Reference vs the test set**

| feature | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|
| items | 6 | 0.0080 | 0.9996 | 0.0009 | no drift |
| order_value_inr | 10 | 0.0133 | 0.8861 | 0.0018 | no drift |
| distance_km | 10 | 0.0142 | 0.8471 | 0.0025 | no drift |
| prep_time_min | 10 | 0.0144 | 0.8324 | 0.0025 | no drift |
| rider_load | 5 | 0.0048 | 1.0000 | 0.0007 | no drift |
| promo_used | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (4 categories incl. missing) | 4 | nan | nan | 0.0007 | no drift |

**(b) Reference vs a deliberately shifted copy of the test set** (`distance_km` + 4; other weather values, missing included, relabelled `heavy_rain` at random, seed 42, until heavy_rain is exactly 25 percent of the rows: 598 of 2392)

| feature | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|
| items | 6 | 0.0080 | 0.9996 | 0.0009 | no drift |
| order_value_inr | 10 | 0.0133 | 0.8861 | 0.0018 | no drift |
| distance_km | 10 | 0.6178 | 0.0000 | 4.9036 | significant drift |
| prep_time_min | 10 | 0.0144 | 0.8324 | 0.0025 | no drift |
| rider_load | 5 | 0.0048 | 1.0000 | 0.0007 | no drift |
| promo_used | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (4 categories incl. missing) | 4 | nan | nan | 0.2326 | significant drift |

The test set shows no drift above 0.2, while the shifted copy shows significant drift for `distance_km` (and for weather), as designed.

**Retraining rule.** Compute PSI weekly on the live inputs against the training reference: if any model feature reaches PSI above 0.2 (or two features reach 0.1 to 0.2 for two weeks in a row), open a retraining review and retrain on recent data. After any retraining the release gates must pass before the new model is served.

## Responsible AI: fairness by city (task 6 i)

Cancel-risk flag at the chosen threshold (0.11), test set, by city.

| city | orders | cancellations | selection rate | true-positive rate | false-positive rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.164 | 0.515 | 0.140 | 0.200 |
| Delhi | 450 | 25 | 0.136 | 0.480 | 0.115 | 0.197 |
| Hyderabad | 426 | 29 | 0.155 | 0.655 | 0.118 | 0.288 |
| Mumbai | 525 | 29 | 0.202 | 0.621 | 0.177 | 0.170 |
| Pune | 473 | 41 | 0.137 | 0.512 | 0.102 | 0.323 |

- Demographic parity difference (highest minus lowest selection rate): **0.066**
- Equal-opportunity difference (highest minus lowest true-positive rate): **0.175**
- Selection ratio (lowest divided by highest selection rate): **0.671** (below 0.80: FLAGGED)

**Honest reading.** Each city has only 25 to 41 real cancellations in the test set, so the true-positive rates are noisy: a gap of 0.18 is a difference of only a handful of orders. A chi-square test of city against the flag gives p = 0.029, so the selection-rate differences are statistically distinguishable from chance at the 0.05 level. The selection ratio of 0.67 is below the 0.80 rule of thumb, so the check raises a flag; the gap is unlikely to be pure chance, so it should be investigated before release (for example, check whether inputs that legitimately differ by city, such as distance, rider load or payment mix, explain it); it is a warning sign, not proof of unfair treatment.
**Mitigation and trade-off.** One option is a separate threshold per city so that true-positive rates line up. The trade-off is that the cost-optimal single threshold is no longer used in each city, so total cost per 1,000 orders usually rises slightly and the policy becomes harder to explain; with so few positives per city the per-city thresholds would also be unstable.

## Responsible AI: privacy (task 6 ii)

Every column of every generated data file (the six CSV files by column, the two JSON files by key):

| file | column / key | class | decision |
|---|---|---|---|
| orders.csv | order_id | direct identifier | drop from logs and model inputs |
| orders.csv | customer_id | direct identifier | never store in logs; pseudonymise if a join is needed |
| orders.csv | restaurant_id | quasi-identifier | keep (business id); needed as a model input |
| orders.csv | order_ts | quasi-identifier | keep hour only in features; do not log |
| orders.csv | city | quasi-identifier | keep; coarse location |
| orders.csv | items | non-identifying | keep |
| orders.csv | order_value_inr | quasi-identifier | keep as a model input; do not log raw |
| orders.csv | distance_km | quasi-identifier | keep as a model input; do not log raw |
| orders.csv | prep_time_min | non-identifying | keep |
| orders.csv | rider_load | non-identifying | keep |
| orders.csv | weather | non-identifying | keep |
| orders.csv | payment_mode | non-identifying | keep |
| orders.csv | promo_used | non-identifying | keep |
| orders.csv | delivery_time_min | non-identifying | keep |
| orders.csv | cancelled | non-identifying | keep |
| orders.csv | refund_issued | non-identifying | keep for analysis; excluded from models |
| restaurants.csv | restaurant_id | quasi-identifier | keep (business id) |
| restaurants.csv | cuisine | non-identifying | keep |
| restaurants.csv | rating | non-identifying | keep |
| restaurants.csv | avg_prep_min | non-identifying | keep |
| restaurants.csv | price_tier | non-identifying | keep |
| customers.csv | customer_id | direct identifier | never store in logs; pseudonymise if a join is needed |
| customers.csv | city | quasi-identifier | keep; coarse location |
| customers.csv | monthly_orders | quasi-identifier | keep for segmentation only |
| customers.csv | avg_order_value_inr | quasi-identifier | keep for segmentation only |
| customers.csv | promo_share | quasi-identifier | keep for segmentation only |
| customers.csv | late_night_share | quasi-identifier | keep for segmentation only |
| interactions.csv | user_id | direct identifier | pseudonymous panel id; do not link to customers |
| interactions.csv | restaurant_id | quasi-identifier | keep |
| interactions.csv | rating | non-identifying | keep |
| tickets.csv | ticket_id | direct identifier | drop from logs |
| tickets.csv | text | quasi-identifier | free text can contain names or numbers: mask before storing or logging |
| tickets.csv | category | non-identifying | keep |
| anomaly_truth.csv | order_id | direct identifier | used only to score detectors; never logged |
| help_center.json | doc_id | non-identifying | keep |
| help_center.json | text | non-identifying | keep (public policy text) |
| golden_set.json | question | non-identifying | keep (synthetic test question) |
| golden_set.json | expected_doc_id | non-identifying | keep |

**Definitions.** Pseudonymisation replaces an identifier with a code (for example a keyed hash) so the person is not named but the data can still be linked back by whoever holds the key. Anonymisation removes or aggregates the data so that no one can be identified at all, even with extra information.

**Decision for prediction logs: store no identifiers at all.** The models do not need identifiers to predict, so `logs/predictions.jsonl` contains only the timestamp, model version, endpoint, prediction, confidence and latency; it never contains the request body, a customer id, an order id or free text. Pseudonymised ids would still count as personal data and add risk without adding value here.

## Responsible AI: human oversight (task 6 iv)

Bands derived from the Stage 2 cost sweep: the lower edge is the cost-optimal threshold (0.11, from `models/cancel_threshold.json`); the upper edge (0.29) is the 97th percentile of the out-of-fold training risk scores, so only about 3 percent of orders go to a human. Volumes and rates are measured on the test set.

| band | risk range | action | orders per 1,000 | actual cancellation rate | cost per 1,000 orders (INR) | how the cost is computed |
|---|---|---|---|---|---|---|
| low risk | below 0.11 | no action | 839.883 | 0.035 | 3511.706 | expected missed-cancellation cost: 840 orders x 0.035 x INR 120 |
| medium risk | 0.11 to 0.29 | proactive confirmation message | 124.164 | 0.158 | 1862.458 | 124 orders x INR 15 per action |
| high risk | 0.29 and above | human support call | 35.953 | 0.465 | 1617.893 | 36 orders x INR 45 per action |

Cost notes: the INR 15 for a proactive message and INR 120 for a missed cancellation come from the brief. **The INR 45 cost of a human call is an assumption** (three times a confirmation call) used only to illustrate the trade-off. A human sees only the small high-risk band, where the actual cancellation rate is several times the average, so human time is spent where it pays off.

## Responsible AI: documentation (task 6 iii)

Model cards: `docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` (intended use, training data, metrics overall and by segment, limitations, ethical considerations). `docs/decisions.md` holds four decision records (context, decision, consequence) and a risk register.

## Version control and README (task 7)

`git log` shows 18 commits on 6 different days (2026-12-14, 2026-12-15, 2026-12-16, 2026-12-17, 2026-12-18, 2026-12-19). Messages are meaningful sentences of at least five words.

`README.md` explains the project, the layout, the exact reproduction commands in order with the one-line result each prints, the free-path choices and how to run the API.

## API and packaging (tasks 1 and 2)

`app/main.py` serves GET `/`, GET `/health`, GET `/info`, POST `/predict/eta`, POST `/predict/cancel-risk` and POST `/support/ask` with Pydantic validation; models are loaded once at start-up. Both saved pipelines start with `build_features` (`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`), so serving cannot drift from training. `tests/api_checks.py` checks status 200 for valid input, 422 for invalid input, equality with the offline pipelines to 1e-9 on five test rows, and refusal of an injection attempt; its output is in `docs/verification_log.md`. Packaging: pinned `requirements.txt`, `.gitignore`, `.dockerignore` and a slim `Dockerfile`.
