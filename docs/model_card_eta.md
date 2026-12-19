# Model card: delivery-time (ETA) model

**Intended use.** Show a customer an estimated delivery time when an order is placed. Not for rider pay, penalties or any decision about a person.
**Model.** `build_features` -> preprocessing -> Lasso (parameters {"alpha": 0.01}); file `models/eta_pipeline.joblib`.
**Training data.** 9,568 synthetic orders (`data/train.csv`, 80 percent split of the cleaned orders, seed 42), January to April 2026, five cities. Inputs known at order time: distance, kitchen prep time, rider load, weather, hour, city, payment mode and others. `delivery_time_min` is the target.
**Metrics (test set, evaluated once).** RMSE 4.914 min, MAE 3.527 min, R-squared 0.8890; the baseline (training mean) RMSE is 14.75 min.

By city (RMSE in minutes):

| city | RMSE (min) |
|---|---|
| Bengaluru | 4.616 |
| Delhi | 4.740 |
| Hyderabad | 4.921 |
| Mumbai | 4.819 |
| Pune | 5.463 |

Errors grow with distance and are largest when the distance is missing (see `reports/partB_eta_model.md`).
**Limitations.** Synthetic data from four months; no traffic, road closures or rider behaviour; `prep_time_min` is assumed to be the kitchen's quoted time known at acceptance; distance is imputed with the training median when missing, which makes those estimates much less reliable.
**Ethical considerations.** An over-optimistic estimate can mislead customers; show a range for long trips. The model uses no personal identifiers.
