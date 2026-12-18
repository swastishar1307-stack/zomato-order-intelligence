# Part B, Stage 2: Cancellation-risk classifier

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
