# Part A: Data audit

## Cleaning-step log

| Step | Rows | Missing cells (distance_km, prep_time_min, rider_load, weather) |
|---|---|---|
| raw file | 12,400 | 1,245 |
| step 1: remove duplicates | 12,000 | 1,200 |
| step 2: standardise strings | 12,000 | 1,440 |
| step 3: correct types | 12,000 | 1,440 |
| step 4: remove impossible values | 11,960 | 1,437 |
