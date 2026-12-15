# Part A: Data audit

## Cleaning-step log

| Step | Rows | Missing cells (distance_km, prep_time_min, rider_load, weather) |
|---|---|---|
| raw file | 12,400 | 1,245 |
| step 1: remove duplicates | 12,000 | 1,200 |
| step 2: standardise strings | 12,000 | 1,440 |
| step 3: correct types | 12,000 | 1,440 |
| step 4: remove impossible values | 11,960 | 1,437 |
| task 4: split, training set (80%) | 9,568 | 1,148 |
| task 4: split, test set (20%) | 2,392 | 289 |
| task 4: outlier flag, training set (124 flagged, rows kept) | 9,568 | 1,148 |
| task 4: outlier flag, test set (30 flagged, rows kept) | 2,392 | 289 |
| task 4: imputation, training set | 9,568 | 0 |
| task 4: imputation, test set | 2,392 | 0 |

## Merge and NumPy check (tasks 5 and 6)

All statistics in this section use the imputed **training** set only (9,568 rows).

### Merge check
Left joins with `indicator`: `_merge_restaurant` = {'both': 9568, 'left_only': 0, 'right_only': 0},
`_merge_customer` = {'both': 9568, 'left_only': 0, 'right_only': 0}. No row is `left_only`, and the row count stays 9,568.
`customers.city` was dropped before merging to avoid a duplicate city column.

### (a) Delivery time, orders and cancellation rate by city and weather
| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683 | 1332 | 0.059 |
| Bengaluru | heavy_rain | 65.616 | 140 | 0.164 |
| Bengaluru | rain | 57.988 | 420 | 0.052 |
| Delhi | clear | 51.388 | 1304 | 0.052 |
| Delhi | heavy_rain | 64.714 | 149 | 0.134 |
| Delhi | rain | 57.213 | 409 | 0.046 |
| Hyderabad | clear | 51.418 | 1249 | 0.057 |
| Hyderabad | heavy_rain | 65.839 | 119 | 0.118 |
| Hyderabad | rain | 56.650 | 365 | 0.063 |
| Mumbai | clear | 51.495 | 1502 | 0.073 |
| Mumbai | heavy_rain | 64.611 | 186 | 0.134 |
| Mumbai | rain | 58.150 | 431 | 0.074 |
| Pune | clear | 51.621 | 1372 | 0.051 |
| Pune | heavy_rain | 67.694 | 162 | 0.160 |
| Pune | rain | 57.215 | 428 | 0.056 |

### (b) Share of orders with delivery time above 60 minutes, by city
| city | pct_over_60_min |
|---|---|
| Bengaluru | 30.285 |
| Delhi | 30.720 |
| Hyderabad | 29.198 |
| Mumbai | 30.109 |
| Pune | 30.020 |

### NumPy check (masks and matrix products, no loops over rows)
Mean delivery time in minutes, city by weather:

| city | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.683 | 57.988 | 65.616 |
| Delhi | 51.388 | 57.213 | 64.714 |
| Hyderabad | 51.418 | 56.650 | 65.839 |
| Mumbai | 51.495 | 58.150 | 64.611 |
| Pune | 51.621 | 57.215 | 67.694 |

Maximum absolute difference between NumPy and pandas: percent table = 0.00e+00, 5x3 matrix = 2.84e-14 (both below 1e-6).
