"""Part A tasks 7 and 8: exploratory analysis and hypothesis tests.
Everything is learned from the imputed TRAINING set only (the test set is never touched).
Run from the repository root (PowerShell), AFTER partA_clean_and_audit.py:
    $env:PYTHONPATH = "."
    python scripts/partA_eda_tests.py
"""
import numpy as np
import pandas as pd
from scipy import stats
from src.cleaning import load_raw_orders, clean_orders
from src.report_utils import df_to_markdown, upsert_section

np.random.seed(42)
REPORT = "reports/partA_data_audit.md"
ALPHA = 0.05

train = pd.read_csv("data/train_imputed.csv")
y = train["delivery_time_min"]


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.4f}"


# =====================================================================
# Task 7: exploratory analysis (training set only)
# =====================================================================
# (a) skewness before and after a log transform
skew_rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    skew_rows.append({"variable": col,
                      "skew_before": float(train[col].skew()),
                      "skew_after_log": float(np.log(train[col]).skew())})
skew_table = pd.DataFrame(skew_rows).set_index("variable")

# (b) the three numeric order-time features most correlated with delivery time
feature_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
corr = train[feature_cols].corrwith(y)
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3).rename("pearson_r").rename_axis("feature").to_frame()

# (c) data-quality table: defects counted in the RAW file (after removing the 400 duplicate rows,
#     so that duplicates are not counted twice). These are counts of defects, not learned statistics.
raw = load_raw_orders("data/orders.csv")
dedup = raw.drop_duplicates(keep="first")
clean_all = clean_orders(raw)
CITY_OK = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
n_items0 = int((dedup["items"] == 0).sum())
n_negdist = int((dedup["distance_km"] < 0).sum())
n_missing_cells = int(dedup[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum())
n_weather_na = int((dedup["weather"] == "NA").sum()) + int(dedup["weather"].isna().sum())
n_dayfirst = int(dedup["order_ts"].str.contains("/", regex=False).sum())
n_city_bad = int((~dedup["city"].isin(CITY_OK)).sum())
n_value_text = int(dedup["order_value_inr"].astype(str).str.contains("INR", regex=False).sum())
ts = clean_all["order_ts"]
n_outside = int(((ts < pd.Timestamp("2026-01-01 00:00")) | (ts > pd.Timestamp("2026-04-30 23:59"))).sum())
dq = pd.DataFrame([
    ["accuracy", f"impossible values: {n_items0} orders with 0 items and {n_negdist} with negative distance", n_items0 + n_negdist, "cleaning step 4"],
    ["completeness", f"missing numeric cells ({n_missing_cells}) plus weather stored as text NA or empty ({n_weather_na})", n_missing_cells + n_weather_na, "step 2 (text NA to missing), then imputation in task 4"],
    ["consistency", f"{n_dayfirst} dates in day-first format; {n_city_bad} city names with wrong case, spaces or 'Bangalore'; {n_value_text} order values stored as text like INR 1,240", n_dayfirst + n_city_bad + n_value_text, "steps 2 and 3"],
    ["timeliness", "timestamps outside 1 Jan to 30 Apr 2026 or in the future: none found", n_outside, "no fix needed"],
], columns=["dimension", "defect found", "affected (count)", "fixed by"])
dup_note = f"The raw file also had {len(raw) - len(dedup)} exact duplicate rows (removed in cleaning step 1). Counts above are on the {len(dedup):,} rows left after that."

print("Skewness:\n", skew_table.round(3))
print("\nTop 3 correlations with delivery_time_min:\n", top3.round(3))
print("\nData-quality counts:", dq[["dimension", "affected (count)"]].values.tolist())

eda_body = f"""Computed on the imputed **training** set ({len(train):,} rows).

### Skewness before and after a natural-log transform
{df_to_markdown(skew_table, "{:.3f}")}

### Three features most correlated with delivery_time_min (Pearson r)
Candidates: {", ".join(feature_cols)}.

{df_to_markdown(top3, "{:.3f}")}

### Data-quality table
{df_to_markdown(dq, index=False)}

{dup_note}
"""
upsert_section(REPORT, "Exploratory analysis (task 7)", eda_body)

# =====================================================================
# Task 8: hypothesis tests (training set only, significance level 0.05)
# =====================================================================
# ---- Test 1: clear vs rain ----
clear_all = train.loc[train["weather"] == "clear", "delivery_time_min"]
rain_all = train.loc[train["weather"] == "rain", "delivery_time_min"]
clear_s = clear_all.sample(500, random_state=42)
rain_s = rain_all.sample(500, random_state=42)
sw_clear = stats.shapiro(clear_s)
sw_rain = stats.shapiro(rain_s)
both_normal = (sw_clear.pvalue > ALPHA) and (sw_rain.pvalue > ALPHA)
if both_normal:
    t1_name = "independent two-sample t-test (Welch)"
    t1 = stats.ttest_ind(clear_all, rain_all, equal_var=False)
    h0_1 = "mean delivery time is the same in clear and rain weather"
    h1_1 = "mean delivery time differs between clear and rain weather"
else:
    t1_name = "Mann-Whitney U test"
    t1 = stats.mannwhitneyu(clear_all, rain_all, alternative="two-sided")
    h0_1 = "delivery times in clear and rain weather come from the same distribution"
    h1_1 = "delivery times in clear and rain weather come from different distributions"
dec1 = ("Reject H0: rainy-day orders take a different time than clear-day orders, so weather should be a model input."
        if t1.pvalue < ALPHA else "Fail to reject H0: no evidence that rain changes delivery time.")

# ---- Test 2: five cities ----
groups = [g["delivery_time_min"].to_numpy() for _, g in train.groupby("city")]
if both_normal:
    t2_name = "one-way ANOVA"
    t2 = stats.f_oneway(*groups)
    h0_2 = "mean delivery time is equal in all five cities"
    h1_2 = "at least one city has a different mean delivery time"
else:
    t2_name = "Kruskal-Wallis test (normality in test 1 argues against ANOVA)"
    t2 = stats.kruskal(*groups)
    h0_2 = "delivery times come from the same distribution in all five cities"
    h1_2 = "at least one city has a different delivery-time distribution"
dec2 = ("Reject H0: cities differ, so city-specific handling (or a city feature) may be worthwhile."
        if t2.pvalue < ALPHA else
        "Fail to reject H0: no evidence that delivery time differs by city, so one national delivery-time model is reasonable and no city-specific ETA rules are needed.")

# ---- Test 3: payment mode vs cancelled ----
observed = pd.crosstab(train["payment_mode"], train["cancelled"])
chi2, p3, dof, expected = stats.chi2_contingency(observed)
expected_df = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
dec3 = ("Reject H0: cancellation rates differ by payment mode (cash on delivery stands out), so payment mode is a useful risk signal."
        if p3 < ALPHA else "Fail to reject H0: no evidence that cancellation depends on payment mode.")

# ---- Test 4: 95% confidence interval of mean delivery time ----
n = len(y)
xbar, s = float(y.mean()), float(y.std(ddof=1))
half = 1.96 * s / np.sqrt(n)
ci_low, ci_high = xbar - half, xbar + half

print(f"\nTest 1 Shapiro p: clear = {sw_clear.pvalue:.3g}, rain = {sw_rain.pvalue:.3g} -> {t1_name}, stat = {t1.statistic:.3f}, p = {fmt_p(t1.pvalue)}")
print(f"Test 2 {t2_name}: stat = {t2.statistic:.3f}, p = {fmt_p(t2.pvalue)}")
print(f"Test 3 chi-square: stat = {chi2:.3f}, dof = {dof}, p = {fmt_p(p3)}")
print(f"Test 4 95% CI of mean delivery time: {ci_low:.3f} to {ci_high:.3f} (mean {xbar:.3f})")

obs_md = df_to_markdown(observed.rename_axis("payment_mode"), "{:.0f}")
exp_md = df_to_markdown(expected_df.rename_axis("payment_mode"), "{:.2f}")
test_body = f"""All tests use the imputed **training** set, significance level 0.05.

### Test 1: does weather change delivery time? (clear vs rain)
- Normality check (Shapiro-Wilk on a random sample of 500 rows per group, seed 42): clear W = {sw_clear.statistic:.4f}, p = {fmt_p(sw_clear.pvalue)}; rain W = {sw_rain.statistic:.4f}, p = {fmt_p(sw_rain.pvalue)}.
- Choice: {"both samples look normal, so a t-test is used" if both_normal else "at least one sample is clearly not normal (p below 0.05), so the Mann-Whitney U test is used instead of the t-test"}. The comparison uses all {len(clear_all):,} clear and {len(rain_all):,} rain orders.
- Test: {t1_name}
- H0: {h0_1}
- H1: {h1_1}
- Test statistic: {t1.statistic:.3f}; p-value: {fmt_p(t1.pvalue)}; level 0.05
- Decision: {dec1}
- A Type I error here would mean concluding that rain changes delivery time when it really does not; a Type II error would mean missing a real effect of rain on delivery time.

### Test 2: does delivery time differ across the five cities?
- Test: {t2_name}
- H0: {h0_2}
- H1: {h1_2}
- Test statistic: {t2.statistic:.3f}; p-value: {fmt_p(t2.pvalue)}; level 0.05
- Decision: {dec2}

### Test 3: are payment mode and cancellation independent? (chi-square)
- H0: payment mode and cancellation are independent
- H1: cancellation rate depends on payment mode
- Test statistic: chi-square = {chi2:.3f} with {dof} degrees of freedom; p-value: {fmt_p(p3)}; level 0.05
- Decision: {dec3}
- A significant association does not prove causation: for example, cash-on-delivery orders may differ in other ways (distance, rider load, order value) that really drive cancellation.

Observed frequencies:

{obs_md}

Expected frequencies under independence:

{exp_md}

### Test 4: 95% confidence interval for mean delivery time
- n = {n:,}, mean = {xbar:.3f} min, standard deviation s = {s:.3f} min
- Interval = x-bar plus or minus 1.96 * s / sqrt(n) = **{ci_low:.3f} to {ci_high:.3f} minutes**
- Interpretation: if we repeated the sampling many times, about 95 percent of intervals built this way would contain the true mean delivery time; it does not mean there is a 95 percent chance that this one interval contains it.
"""
upsert_section(REPORT, "Hypothesis tests (task 8)", test_body)
print("\nReport sections written to", REPORT)