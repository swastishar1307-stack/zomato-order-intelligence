# Decision records and risk register

## Decision 1: keep `prep_time_min` and `rider_load` as model inputs
**Context.** Both are strongly related to delivery time and cancellation, but they could be leakage if they are only known after the order is prepared.
**Decision.** Treat `prep_time_min` as the kitchen's quoted preparation time recorded at acceptance and `rider_load` as known at dispatch; keep both.
**Consequence.** Better accuracy and a simple API request; if the real system only knows prep time after cooking, the ETA model must be retrained without it.

## Decision 2: choose the simplest model that cross-validation supports (Lasso for ETA)
**Context.** Linear, Ridge, Lasso and ElasticNet were practically tied (differences below one fold standard deviation); trees were not better.
**Decision.** Pick by lowest mean cross-validated RMSE (Lasso), refit on the whole training set, evaluate the test set once.
**Consequence.** A tiny, fast, explainable model (a few KB) and easy serving; non-linear effects, if they exist in real data, would be missed.

## Decision 3: choose the cancellation threshold by business cost, not 0.5
**Context.** A missed cancellation costs INR 120 and an unnecessary call INR 15; the default 0.5 flags almost nothing.
**Decision.** Sweep 0.05 to 0.95 on training out-of-fold predictions and use 0.11.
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
