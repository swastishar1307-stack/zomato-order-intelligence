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
