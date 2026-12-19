# Model card: cancellation-risk model

**Intended use.** Flag orders likely to be cancelled so operations can send a proactive confirmation message or, for the highest risk, call. Not for blocking customers or changing prices.
**Model.** `build_features` -> preprocessing -> (a) logistic regression, default; file `models/cancel_pipeline.joblib`; flag threshold 0.11 chosen by business cost (missed cancellation INR 120, unnecessary call INR 15) on training out-of-fold predictions (`models/cancel_threshold.json`).
**Training data.** 9,568 synthetic orders; about 6.5 percent are cancelled (a rare event). `refund_issued` and `delivery_time_min` are excluded because they are only known after the outcome (leakage).
**Metrics (test set).** PR-AUC 0.331 (no-skill 0.066); at threshold 0.11: recall 0.554, precision 0.227.

By city (flag at the chosen threshold):

| city | orders | cancellations | selection rate | true-positive rate | false-positive rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.164 | 0.515 | 0.140 | 0.200 |
| Delhi | 450 | 25 | 0.136 | 0.480 | 0.115 | 0.197 |
| Hyderabad | 426 | 29 | 0.155 | 0.655 | 0.118 | 0.288 |
| Mumbai | 525 | 29 | 0.202 | 0.621 | 0.177 | 0.170 |
| Pune | 473 | 41 | 0.137 | 0.512 | 0.102 | 0.323 |

**Limitations.** Synthetic data; costs are assumptions; the cost-optimal threshold must be recomputed if costs change; precision is low (most flagged orders would have been completed) so the action must be cheap and polite.
**Ethical considerations.** Flags must never lead to worse service for a customer; city-level gaps are monitored (see fairness table); no personal identifiers are used or logged.
