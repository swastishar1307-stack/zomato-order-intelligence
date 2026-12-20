# Part A: Data audit

## My summary I cleaned the original dataset by removing duplicate and impossible records, reducing it from 12,400 rows to 11,960 rows. I found that distance had the strongest relationship with delivery time, with a correlation of 0.78. I also found that delivery times did not differ significantly between cities, while payment mode was relevant to cancellations. Splitting the data before calculating statistics helps prevent information from the test data from influencing the training process.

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

## Exploratory analysis (task 7)

Computed on the imputed **training** set (9,568 rows).

### Skewness before and after a natural-log transform
| variable | skew_before | skew_after_log |
|---|---|---|
| delivery_time_min | 0.717 | -0.089 |
| order_value_inr | 10.578 | 0.667 |

### Three features most correlated with delivery_time_min (Pearson r)
Candidates: items, order_value_inr, distance_km, prep_time_min, rider_load, promo_used.

| feature | pearson_r |
|---|---|
| distance_km | 0.782 |
| prep_time_min | 0.370 |
| rider_load | 0.191 |

### Data-quality table
| dimension | defect found | affected (count) | fixed by |
|---|---|---|---|
| accuracy | impossible values: 25 orders with 0 items and 15 with negative distance | 40 | cleaning step 4 |
| completeness | missing numeric cells (1200) plus weather stored as text NA or empty (240) | 1440 | step 2 (text NA to missing), then imputation in task 4 |
| consistency | 2400 dates in day-first format; 1438 city names with wrong case, spaces or 'Bangalore'; 1200 order values stored as text like INR 1,240 | 5038 | steps 2 and 3 |
| timeliness | timestamps outside 1 Jan to 30 Apr 2026 or in the future: none found | 0 | no fix needed |

The raw file also had 400 exact duplicate rows (removed in cleaning step 1). Counts above are on the 12,000 rows left after that.

## Hypothesis tests (task 8)

All tests use the imputed **training** set, significance level 0.05.

### Test 1: does weather change delivery time? (clear vs rain)
- Normality check (Shapiro-Wilk on a random sample of 500 rows per group, seed 42): clear W = 0.9658, p = < 0.001; rain W = 0.9823, p = < 0.001.
- Choice: at least one sample is clearly not normal (p below 0.05), so the Mann-Whitney U test is used instead of the t-test. The comparison uses all 6,759 clear and 2,053 rain orders.
- Test: Mann-Whitney U test
- H0: delivery times in clear and rain weather come from the same distribution
- H1: delivery times in clear and rain weather come from different distributions
- Test statistic: 5216525.000; p-value: < 0.001; level 0.05
- Decision: Reject H0: rainy-day orders take a different time than clear-day orders, so weather should be a model input.
- A Type I error here would mean concluding that rain changes delivery time when it really does not; a Type II error would mean missing a real effect of rain on delivery time.

### Test 2: does delivery time differ across the five cities?
- Test: Kruskal-Wallis test (normality in test 1 argues against ANOVA)
- H0: delivery times come from the same distribution in all five cities
- H1: at least one city has a different delivery-time distribution
- Test statistic: 2.994; p-value: 0.5589; level 0.05
- Decision: Fail to reject H0: no evidence that delivery time differs by city, so one national delivery-time model is reasonable and no city-specific ETA rules are needed.

### Test 3: are payment mode and cancellation independent? (chi-square)
- H0: payment mode and cancellation are independent
- H1: cancellation rate depends on payment mode
- Test statistic: chi-square = 182.225 with 3 degrees of freedom; p-value: < 0.001; level 0.05
- Decision: Reject H0: cancellation rates differ by payment mode (cash on delivery stands out), so payment mode is a useful risk signal.
- A significant association does not prove causation: for example, cash-on-delivery orders may differ in other ways (distance, rider load, order value) that really drive cancellation.

Observed frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

### Test 4: 95% confidence interval for mean delivery time
- n = 9,568, mean = 53.917 min, standard deviation s = 14.557 min
- Interval = x-bar plus or minus 1.96 * s / sqrt(n) = **53.625 to 54.208 minutes**
- Interpretation: if we repeated the sampling many times, about 95 percent of intervals built this way would contain the true mean delivery time; it does not mean there is a 95 percent chance that this one interval contains it.
