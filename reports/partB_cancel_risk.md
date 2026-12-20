# Part B, Stage 2: Cancellation-risk classifier

## My summary I developed a model to identify orders that might get cancelled. Since only 6.5% of orders were cancelled, accuracy alone was misleading because a model predicting that no order would be cancelled could still achieve 93.4% accuracy. I also found that data leakage increased the AUC to 0.998, while the more realistic result was 0.808. The best threshold was 0.11 instead of the usual 0.5, and it reduced the estimated cost from ₹7,318 to ₹5,368 per 1,000 orders.

## Framing and imbalance diagnostics (task 9)

**Positive class:** `cancelled = 1` (the rare event we want to catch).

| set | orders | cancelled (positive) | not cancelled | positive rate |
|---|---|---|---|---|
| train | 9568 | 626 | 8942 | 0.0654 |
| test | 2392 | 157 | 2235 | 0.0656 |

- Accuracy of a dummy classifier that always says "never cancelled" (test set): **0.9344**
- Precision-recall AUC of a no-skill classifier (equals the positive rate, test set): **0.0656**

Why accuracy and ROC-AUC are poor headline metrics here: with only about one order in fifteen cancelled, a model that never flags anything already scores about 93.4 percent accuracy while catching no cancellation at all, and ROC-AUC can look comfortable because the huge number of easy negatives keeps the false-positive rate tiny. Precision-recall AUC is preferred because it looks only at how well we find the rare positives (recall) without raising false alarms (precision), and its no-skill baseline (0.066) is low enough that real skill shows clearly.

## Leakage audit (task 10)

**Evidence of leakage.** A plain logistic regression was trained twice and evaluated on the test set (reporting figures only):

| Feature set | Test ROC-AUC |
|---|---|
| Leak-free features + `refund_issued` + `delivery_time_min` | **0.9978** |
| Leak-free features only | 0.8076 |

The near-perfect score of the first model is too good to be true: `refund_issued` is recorded after the outcome (it is 1 for every cancelled order) and `delivery_time_min` exists only after delivery, so neither is available when we need to decide whether to call the customer. Both are removed, and everything that follows uses the leak-free feature set (same `build_features` as Stage 1).

### Leakage register (Stage 2 additions)
| column | decision | reason |
|---|---|---|
| cancelled | target | the label we predict |
| refund_issued | EXCLUDED (leak) | recorded after the order outcome; it equals 1 for every cancelled order, so it gives the answer away |
| delivery_time_min | EXCLUDED (leak) | only known once the order is delivered; a cancelled order never gets a normal delivery time |
| order_id, customer_id | excluded | identifiers with no predictive meaning |
| restaurant_id, order_ts | replaced | frequency encoding, hour features (same as Stage 1) |
| is_value_outlier | excluded | helper flag from Part A, not an order-time input |
| prep_time_min | KEPT | same decision as Stage 1: the kitchen's quoted preparation time, known when the restaurant accepts the order (the moment the risk is scored) |
| rider_load | KEPT | same decision as Stage 1: known at dispatch, before the order is delivered |

## Logistic regression (task 11)

Logistic regression on the leak-free features (`build_features` -> preprocessing -> model), fitted on the training set. Reporting figures on the test set at the default threshold 0.5.

**Default settings**

| actual vs predicted | predicted: not cancelled | predicted: cancelled |
|---|---|---|
| actual: not cancelled | 2228 | 7 |
| actual: cancelled | 145 | 12 |

**With class weights inversely proportional to class frequency** (`class_weight="balanced"`)

| actual vs predicted | predicted: not cancelled | predicted: cancelled |
|---|---|---|
| actual: not cancelled | 1651 | 584 |
| actual: cancelled | 41 | 116 |

| model | precision | recall | F1 |
|---|---|---|---|
| logistic regression, default | 0.6316 | 0.0764 | 0.1364 |
| logistic regression, class weights | 0.1657 | 0.7389 | 0.2707 |

Class predictions versus probabilities. A class prediction is just "probability at or above 0.5". These are the five test orders whose predicted probability is closest to that cut-off, so you can see where the class flips:

| test row | predicted probability | predicted class at 0.5 | actual |
|---|---|---|---|
| 92 | 0.4983 | 0 | 1 |
| 1816 | 0.4972 | 0 | 0 |
| 745 | 0.5090 | 1 | 0 |
| 271 | 0.4884 | 0 | 1 |
| 2097 | 0.4846 | 0 | 0 |

The default model flags only 19 of 2392 test orders at 0.5 and so catches just 12 of the 157 real cancellations (recall 0.076): many real cancellations have a probability well above average but still below 0.5, and the class prediction throws that information away. Class weights make the model more willing to flag orders: recall rises to 0.739, but precision falls to 0.166 because of 584 false alarms. Precision, recall and F1 were also computed by hand from the confusion-matrix cells and match the library values exactly (assertions pass).

## Five approaches compared (task 12)

Stratified 5-fold cross-validation on the training set (`shuffle=True`, `random_state=42`; the same folds for every approach). SMOTE runs only inside `imblearn.pipeline.Pipeline`, i.e. only on the training part of each fold; validation folds and the test set are never oversampled. Metrics are at the default 0.5 threshold, except the two AUCs. Class-weight and `scale_pos_weight` (14.3 = negatives per positive) models are described in the approach names.

| approach | precision | recall | F1 | PR-AUC | PR-AUC fold sd | ROC-AUC |
|---|---|---|---|---|---|---|
| (a) logistic regression, default | 0.5103 | 0.0527 | 0.0949 | 0.2596 | 0.0342 | 0.7781 |
| (b) logistic regression, class weights | 0.1490 | 0.6742 | 0.2440 | 0.2491 | 0.0304 | 0.7761 |
| (c) logistic regression + SMOTE in folds | 0.1507 | 0.6822 | 0.2468 | 0.2507 | 0.0298 | 0.7747 |
| (d) random forest, class weights | 0.2025 | 0.5239 | 0.2917 | 0.2466 | 0.0356 | 0.7697 |
| (e) XGBoost, scale_pos_weight | 0.1719 | 0.5959 | 0.2667 | 0.2510 | 0.0251 | 0.7703 |

**Best approach by mean cross-validated PR-AUC: (a) logistic regression, default** (0.2596).
The top two means differ by less than one fold standard deviation, so this is a near-tie, not a clear win; the stated criterion still picks the highest mean.

## Decision tree and pruning (task 13)

Decision trees (Gini criterion) on the leak-free features. The pruned tree's `max_depth` and `min_samples_leaf` were chosen by 5-fold cross-validated PR-AUC on the training set.

| tree | depth | leaves | train PR-AUC | test PR-AUC | train - test gap |
|---|---|---|---|---|---|
| no depth limit | 22 | 742 | 1.0000 | 0.0747 | 0.9253 |
| pruned {'max_depth': 5, 'min_samples_leaf': 50} | 5 | 23 | 0.2317 | 0.2151 | 0.0166 |

The unlimited tree memorises the training data (train PR-AUC near 1) and falls apart on the test set; pruning shrinks the train-test gap from 0.925 to 0.017.

**Root-node Gini impurity by hand:** p(cancelled) = 0.065426, so Gini = 1 - (p1^2 + (1 - p1)^2) = **0.122292**. The library's root impurity matches to within 1e-9 (assertion passed).

Rules of the pruned tree (depth at most 4):

```
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- dist_x_rain <= 1.33
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- dist_x_rain >  1.33
|   |   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- distance_km <= 1.02
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- distance_km >  1.02
|   |   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- promo_used <= 0.44
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- promo_used >  0.44
|   |   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- distance_km <= 0.05
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- distance_km >  0.05
|   |   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- rider_load <= -0.35
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- rider_load >  -0.35
|   |   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- rider_load <= 0.36
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- rider_load >  0.36
|   |   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- class: 0
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- price_tier <= -0.56
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- price_tier >  -0.56
|   |   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- hour_sin <= -0.47
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- hour_sin >  -0.47
|   |   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.16
|   |   |   |--- distance_km <= 2.19
|   |   |   |   |--- class: 0
|   |   |   |--- distance_km >  2.19
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.16
|   |   |   |--- hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- hour_cos >  -1.08
|   |   |   |   |--- items <= 0.22
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- items >  0.22
|   |   |   |   |   |--- class: 0

```

## Threshold chosen by business cost (task 14)

**Costs:** a missed cancellation (false negative) costs INR 120; an unnecessary confirmation call (false positive) costs INR 15.
Expected cost per 1000 orders = (120 x false negatives + 15 x false positives) / number of orders x 1000.

The chosen model ((a) logistic regression, default) produced out-of-fold probabilities on the training set (the same 5 stratified folds); thresholds from 0.05 to 0.95 in steps of 0.01 were swept on those predictions only. Every 10th threshold is shown:

| threshold | cost per 1000 orders (INR) |
|---|---|
| 0.05 | 6866.64 |
| 0.15 | 5933.84 |
| 0.25 | 6416.70 |
| 0.35 | 6976.38 |
| 0.45 | 7324.41 |
| 0.55 | 7661.48 |
| 0.65 | 7774.35 |
| 0.75 | 7805.71 |
| 0.85 | 7813.55 |
| 0.95 | 7851.17 |

**Chosen threshold: 0.11** (lowest out-of-fold cost, INR 5697 per 1000 orders). Saved in `models/cancel_threshold.json`.

**Test set, with the threshold fixed in advance** (INR per 1000 orders):

| threshold | cost per 1000 (INR) | recall | precision |
|---|---|---|---|
| 0.11 (chosen by cost) | 5367.893 | 0.554 | 0.227 |
| 0.50 (default) | 7318.144 | 0.076 | 0.632 |
| flag nobody | 7876.254 | 0.000 | nan |
| flag everybody | 14015.468 | 1.000 | 0.066 |

Confusion matrix on the test set at the chosen threshold 0.11:

| actual vs predicted | predicted: not cancelled | predicted: cancelled |
|---|---|---|
| actual: not cancelled | 1939 | 296 |
| actual: cancelled | 70 | 87 |

Confusion matrix on the test set at 0.5:

| actual vs predicted | predicted: not cancelled | predicted: cancelled |
|---|---|---|
| actual: not cancelled | 2228 | 7 |
| actual: cancelled | 145 | 12 |

## SHAP explanations (task 15)

SHAP (`shap.TreeExplainer`) explains the XGBoost model of approach (e), refitted on the training set, for every test order. SHAP values of the one-hot columns of a feature are added together, so the table below speaks about the original features. Values are in log-odds (the model's raw output); positive pushes the cancellation score up.

**Global importance: five features with the highest mean absolute SHAP value (test set)**

| rank | feature | mean |SHAP| (log-odds) |
|---|---|---|
| 1 | rider_load | 0.5065 |
| 2 | order_value_inr | 0.4706 |
| 3 | distance_km | 0.4649 |
| 4 | payment_mode | 0.4571 |
| 5 | promo_used | 0.2395 |

**Three individual test orders.** For each order the additivity identity holds: base value + sum of all SHAP values = the model's raw output (the log-odds margin, `predict(X, output_margin=True)`), checked with an assertion to within 1e-4.

| order | test row | feature | value | SHAP (log-odds) |
|---|---|---|---|---|
| highest predicted risk | 2138 | distance_km | 10.77 | 1.0414 |
| highest predicted risk | 2138 | payment_mode | cod | 0.6987 |
| highest predicted risk | 2138 | rider_load | 4.00 | 0.4907 |
| near the median | 627 | rider_load | 5.00 | 0.9626 |
| near the median | 627 | distance_km | 2.80 | -0.5438 |
| near the median | 627 | promo_used | 1.00 | -0.4583 |
| lowest predicted risk | 412 | order_value_inr | 124.00 | -1.6353 |
| lowest predicted risk | 412 | rider_load | 0.00 | -0.9209 |
| lowest predicted risk | 412 | distance_km | 1.93 | -0.8344 |

In plain words, as an operations manager would read it:

- **highest predicted risk** (test row 2138, model risk score 95.0%, base value 0.119): the score is driven mostly by distance_km = 10.77 (raises the risk, +1.041); payment_mode = cod (raises the risk, +0.699); rider_load = 4.00 (raises the risk, +0.491).
- **near the median** (test row 627, model risk score 26.1%, base value 0.119): the score is driven mostly by rider_load = 5.00 (raises the risk, +0.963); distance_km = 2.80 (lowers the risk, -0.544); promo_used = 1.00 (lowers the risk, -0.458).
- **lowest predicted risk** (test row 412, model risk score 1.1%, base value 0.119): the score is driven mostly by order_value_inr = 124.00 (lowers the risk, -1.635); rider_load = 0.00 (lowers the risk, -0.921); distance_km = 1.93 (lowers the risk, -0.834).

Note: this XGBoost model is used for explanation because it is the tree-based candidate. The model that is served is the one chosen in task 12 ((a) logistic regression, default); the two models rank test orders similarly (Spearman correlation 0.86), so the drivers shown here are a fair guide to what the served model reacts to.

## Saved model artefact (task 16)

The final cancellation pipeline (`build_features` -> preprocessing -> (a) logistic regression, default) was refitted on the whole training set and saved as `models/cancel_pipeline.joblib`; the cost-optimal threshold is in `models/cancel_threshold.json`.

| Item | Value |
|---|---|
| File size | 0.004 MB (limit 25 MB) |
| SHA-256 | `6cf0e682a2aea020372429b8f7c0a9ae89cf4c042ffa4b7e106fd38eeb8daeed` |
| First pipeline step | `build_features` (same function as the ETA model and the API) |
| Reload check | probabilities of five test rows identical after loading |
| Threshold | 0.11 (see task 14) |

A joblib file can run code when loaded, so it must never be loaded from an untrusted source.
