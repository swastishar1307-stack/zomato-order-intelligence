"""Part C: customer segmentation, anomaly detection and an item-based recommender.
Run from the repository root (PowerShell):
    $env:PYTHONPATH = "."
    python scripts/partC_customer_intelligence.py
"""
import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.report_utils import df_to_markdown, upsert_section

np.random.seed(42)
REPORT = "reports/partC_customer_intelligence.md"
if not os.path.exists(REPORT):
    os.makedirs("reports", exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("# Part C: Customer segmentation, anomaly detection and recommendation\n\n")

# =====================================================================
# Task 1: K-Means segmentation, K = 2 to 7, within-cluster SS and Dunn index
# =====================================================================
customers = pd.read_csv("data/customers.csv")
FEATS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
Z = StandardScaler().fit_transform(customers[FEATS])
D = squareform(pdist(Z))                                   # distance between every pair of customers


def dunn_index(labels):
    """Dunn index from its definition: smallest distance between points of DIFFERENT clusters
    divided by the largest distance between two points of the SAME cluster."""
    same = labels[:, None] == labels[None, :]
    return float(D[~same].min() / D[same].max())


rows, models = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    models[k] = km
    rows.append({"K": k, "within-cluster SS": float(km.inertia_), "Dunn index": dunn_index(km.labels_)})
k_table = pd.DataFrame(rows)
wcss = k_table["within-cluster SS"].to_numpy()
drops = -np.diff(wcss)                                     # improvement from adding one more cluster
k_table["SS drop vs K-1"] = [np.nan] + list(drops)
# elbow: the K after which the extra improvement suddenly becomes small (largest ratio of consecutive drops)
ratios = drops[:-1] / drops[1:]                            # ratios[j] compares drop into K=j+3 with drop out of it
elbow_k = int(np.argmax(ratios)) + 3
best_dunn_k = int(k_table.loc[k_table["Dunn index"].idxmax(), "K"])
chosen_k = elbow_k
print("K table:\n", k_table.round(4).to_string(index=False))
print(f"Elbow at K = {elbow_k}; highest Dunn index at K = {best_dunn_k}; chosen K = {chosen_k}")

task1 = f"""Customers ({len(customers):,}) described by {", ".join(FEATS)}, standardised (mean 0, standard deviation 1). K-Means with 10 initialisations and seed 42. The Dunn index is computed from its definition (smallest between-cluster point distance divided by the largest within-cluster point distance); higher is better.

{df_to_markdown(k_table, "{:.4f}", index=False)}

**Reading the elbow:** the within-cluster sum of squares falls steeply up to K = {elbow_k} and much more slowly afterwards, so the elbow is at K = {elbow_k}. The Dunn index is highest at K = {best_dunn_k}.
**Chosen K = {chosen_k}.** {"Both columns agree: the elbow sits at this K and the Dunn index is also highest here, so the clusters are compact and well separated." if best_dunn_k == chosen_k else "The elbow points to this K; the Dunn index (which tends to favour the smallest K because one stray pair of points can dominate it) is highest at K = " + str(best_dunn_k) + ", so the choice rests mainly on the elbow."}
"""
upsert_section(REPORT, "Segmentation (task 1)", task1)

# =====================================================================
# Task 2: segment profiles and PCA
# =====================================================================
km = models[chosen_k]
customers["segment"] = km.labels_
profile = customers.groupby("segment")[FEATS].mean()
profile.insert(0, "customers", customers.groupby("segment").size())


def name_and_action(row, all_rows):
    if row["promo_share"] == all_rows["promo_share"].max():
        return ("Promo-driven regulars", "Send targeted coupons and bundle offers; they order often when there is a deal, so protect margin with minimum-basket rules.")
    if row["late_night_share"] == all_rows["late_night_share"].max():
        return ("Late-night big spenders", "Promote late-night restaurants and premium dishes, and make sure riders and kitchens are available after 11 pm.")
    return ("Occasional light users", "Run reactivation campaigns (free-delivery nudges, first-order-back offers) to raise how often they order.")


if chosen_k == 3:
    pairs = [name_and_action(profile.loc[s], profile) for s in profile.index]
else:
    pairs = [(f"Segment {s}", "Review this segment's profile and choose an action.") for s in profile.index]
profile.insert(1, "segment name", [p[0] for p in pairs])
profile["action"] = [p[1] for p in pairs]
print("\nSegment profiles:\n", profile.drop(columns=["action"]).round(2).to_string())

pca = PCA(random_state=42).fit(Z)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1.0) < 1e-6, "explained-variance ratios must sum to 1"
n95 = int(np.argmax(np.cumsum(evr) >= 0.95)) + 1
pca_table = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))], "explained variance ratio": evr,
                          "cumulative": np.cumsum(evr)})
centroid_xy = pca.transform(km.cluster_centers_)[:, :2]
centroid_table = pd.DataFrame({"segment": profile["segment name"].to_numpy(), "PC1": centroid_xy[:, 0], "PC2": centroid_xy[:, 1]})
print(f"\nPCA explained variance: {np.round(evr, 4)} (sum = {evr.sum():.6f}); components for 95%: {n95}")

task2 = f"""**Segment profiles for K = {chosen_k}** (means of the original, unscaled features):

{df_to_markdown(profile.drop(columns=["action"]), "{:.2f}", index=True)}

**One action per segment**

{chr(10).join(f"- **{n}**: {a}" for n, a in zip(profile["segment name"], profile["action"]))}

**PCA on the four standardised features**

{df_to_markdown(pca_table, "{:.4f}", index=False)}

Sum of the explained-variance ratios = {evr.sum():.6f}. Components needed to keep 95 percent of the variance: **{n95}**.

**Segment centroids in the first two principal components**

{df_to_markdown(centroid_table, "{:.3f}", index=False)}

Limitation of PCA here: it keeps only straight-line (linear) directions of largest variance, so it cannot show curved or non-linear structure, and the components are mixtures of the original features, which makes them harder to explain to the business than the original columns. With only four features, a two-dimensional picture also hides the variance carried by the other components.
"""
upsert_section(REPORT, "Segment profiles and PCA (task 2)", task2)

# =====================================================================
# Task 3 and 4: anomaly detection three ways, and sensitivity
# =====================================================================
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
for c in ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]:
    orders[c] = orders[c].fillna(orders[c].median())
truth = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
truth_in_data = int(orders["order_id"].isin(truth).sum())
is_truth = orders["order_id"].isin(truth).to_numpy()


def score(name, flagged):
    flagged = np.asarray(flagged, dtype=bool)
    tp = int((flagged & is_truth).sum())
    prec = tp / flagged.sum() if flagged.sum() else 0.0
    rec = tp / truth_in_data
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"method": name, "flagged": int(flagged.sum()), "true positives": tp, "precision": prec, "recall": rec, "F1": f1}


v = orders["order_value_inr"]
z = (v - v.mean()) / v.std(ddof=0)
q1, q3 = v.quantile(0.25), v.quantile(0.75)
iqr = q3 - q1
flag_z = (z.abs() > 3).to_numpy()
flag_iqr = ((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).to_numpy()
IF_FEATS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]


def iforest_flags(contamination):
    model = IsolationForest(contamination=contamination, random_state=42).fit(orders[IF_FEATS])
    return model.predict(orders[IF_FEATS]) == -1


rows3 = [score("z-score rule (abs z above 3)", flag_z),
         score("IQR rule (1.5 x IQR fences)", flag_iqr),
         score("isolation forest (contamination 0.01)", iforest_flags(0.01))]
anom_table = pd.DataFrame(rows3)
sens_table = pd.DataFrame([score(f"isolation forest, contamination {c}", iforest_flags(c)) for c in (0.005, 0.01, 0.02)])
print(f"\nAnomalies: {len(orders):,} orders, {truth_in_data} injected anomalies present")
print(anom_table.round(3).to_string(index=False))
print(sens_table.round(3).to_string(index=False))

skew_value = float(pd.read_csv("data/train.csv")["order_value_inr"].skew())
all_scores = pd.concat([anom_table, sens_table], ignore_index=True).drop_duplicates(subset="method").reset_index(drop=True)
best = all_scores.loc[all_scores["F1"].idxmax()]
z_row, iqr_row, if_row = anom_table.iloc[0], anom_table.iloc[1], anom_table.iloc[2]
if z_row["F1"] >= best["F1"] - 1e-9:
    verdict = (f"From my table I would deploy the z-score rule on order value: it flagged {int(z_row['flagged'])} orders and caught "
               f"{int(z_row['true positives'])} of {truth_in_data} injected anomalies (F1 {z_row['F1']:.2f}), ahead of the isolation forest "
               f"({if_row['F1']:.2f}) and the IQR rule ({iqr_row['F1']:.2f}). Z-scores fail when data are strongly skewed or when many extreme values "
               f"inflate the mean and standard deviation and hide each other. Skewness here is {skew_value:.1f}, so skew is present, but the injected baskets "
               f"are far above normal orders, so masking does not hide them. For milder anomalies I would use median-based limits or the isolation forest.")
else:
    verdict = (f"From my tables I would deploy the {best['method']}: it has the highest F1 ({best['F1']:.2f}), finding "
               f"{int(best['true positives'])} of {truth_in_data} injected anomalies. The z-score rule reached F1 {z_row['F1']:.2f}. "
               f"Z-scores fail when data are strongly skewed or when many extreme values inflate the mean and standard deviation and hide each other; "
               f"order value is strongly skewed here (skewness {skew_value:.1f}), so those conditions are present.")
print("Verdict words:", len(verdict.split()))
assert len(verdict.split()) <= 120, "verdict paragraph is longer than 120 words"

task34 = f"""All {len(orders):,} cleaned orders (training and test together; missing numeric values filled with the median). {truth_in_data} orders in this data carry an injected abnormal basket (`anomaly_truth.csv`); that file was used only to score the methods.

**Three methods**

{df_to_markdown(anom_table, "{:.3f}", index=False)}

**Isolation forest sensitivity (three contamination levels)**

{df_to_markdown(sens_table, "{:.3f}", index=False)}

**Which method to deploy and when z-scores fail:** {verdict}
"""
upsert_section(REPORT, "Anomaly detection and sensitivity (tasks 3 and 4)", task34)

# =====================================================================
# Task 5: item-based collaborative filtering
# =====================================================================
inter = pd.read_csv("data/interactions.csv")
N_USERS, N_ITEMS = 3000, 80
sparsity = 1 - len(inter) / (N_USERS * N_ITEMS)
rng = np.random.default_rng(42)
perm = rng.permutation(len(inter))
n_test = int(round(0.2 * len(inter)))
test_idx, train_idx = perm[:n_test], perm[n_test:]
tr_df, te_df = inter.iloc[train_idx], inter.iloc[test_idx]


def fit_cf(ratings):
    """Build the user-restaurant matrix, per-user means, mean-centred matrix and item-item cosine similarity."""
    M = np.zeros((N_USERS, N_ITEMS))
    mask = np.zeros((N_USERS, N_ITEMS), dtype=bool)
    M[ratings["user_id"].to_numpy() - 1, ratings["restaurant_id"].to_numpy() - 1] = ratings["rating"].to_numpy()
    mask[ratings["user_id"].to_numpy() - 1, ratings["restaurant_id"].to_numpy() - 1] = True
    counts = mask.sum(axis=1)
    user_mean = np.where(counts > 0, M.sum(axis=1) / np.maximum(counts, 1), np.nan)
    C = np.where(mask, M - np.nan_to_num(user_mean)[:, None], 0.0)       # unrated entries count as 0
    norms = np.linalg.norm(C, axis=0)
    S = (C.T @ C) / np.outer(norms, norms).clip(min=1e-12)
    S[norms == 0, :] = 0
    S[:, norms == 0] = 0
    np.fill_diagonal(S, 0)
    return {"mask": mask, "user_mean": user_mean, "C": C, "S": S, "global_mean": float(ratings["rating"].mean())}


def predict(model, u, i):
    """u, i are 0-based indices. Rule: at most 10 most similar rated restaurants with positive similarity."""
    mu = model["user_mean"][u]
    if np.isnan(mu):
        return model["global_mean"]                      # user has no training rating
    rated = np.where(model["mask"][u])[0]
    sims = model["S"][i, rated]
    keep = sims > 0
    cand, cs = rated[keep], sims[keep]
    if len(cand) == 0:
        return float(mu)                                 # no neighbour with positive similarity
    top = np.lexsort((cand, -cs))[:10]                   # highest similarity first, ties -> smaller restaurant id
    cand, cs = cand[top], cs[top]
    return float(mu + (cs * model["C"][u, cand]).sum() / np.abs(cs).sum())


model_tr = fit_cf(tr_df)
y_te = te_df["rating"].to_numpy()
pred_global = np.full(len(te_df), model_tr["global_mean"])
pred_item = np.array([predict(model_tr, u - 1, i - 1) for u, i in zip(te_df["user_id"], te_df["restaurant_id"])])
rmse_global = float(np.sqrt(np.mean((y_te - pred_global) ** 2)))
rmse_item = float(np.sqrt(np.mean((y_te - pred_item) ** 2)))
print(f"\nSparsity = {sparsity:.4f}; test RMSE: global mean = {rmse_global:.4f}, item-based = {rmse_item:.4f}")

model_all = fit_cf(inter)                                # refit on ALL ratings for the final lists
top_lists = {}
for user in (1, 2, 3):
    u = user - 1
    unrated = np.where(~model_all["mask"][u])[0]
    preds = [(round(predict(model_all, u, i), 6), i + 1) for i in unrated]
    preds.sort(key=lambda t: (-t[0], t[1]))              # highest rating first, ties -> smaller restaurant id
    top_lists[user] = preds[:5]
    print(f"User {user}: ", [(int(r), p) for p, r in preds[:5]])
top_rows = [{"user": u, "rank": r + 1, "restaurant_id": rid, "predicted rating": p}
            for u, lst in top_lists.items() for r, (p, rid) in enumerate(lst)]
top_table = pd.DataFrame(top_rows)

task5 = f"""**Matrix sparsity:** {len(inter):,} ratings from 3,000 users on 80 restaurants, so {sparsity:.4f} of the user-restaurant matrix is empty.

**Method.** 20 percent of the ratings ({n_test:,}) were held out at random (seed 42). From the other 80 percent: each user's ratings were mean-centred (that user's mean over the training ratings); item-item cosine similarity was computed between the mean-centred restaurant columns (an unrated entry counts as 0). **Neighbour rule:** to predict user u's rating for restaurant i, take the restaurants u rated in the training data that have positive similarity to i, keep the (at most) 10 with the highest similarity (ties broken by smaller restaurant_id), and predict u's mean plus the sum of (similarity x u's centred rating) divided by the sum of the absolute similarities of those neighbours. If u has no such neighbour, predict u's mean; if u has no training rating, predict the global training mean ({model_tr['global_mean']:.3f}).

| Predictor | Test RMSE |
|---|---|
| (i) global mean | {rmse_global:.4f} |
| (ii) item-based collaborative filtering | {rmse_item:.4f} |

The item-based predictor is {"lower" if rmse_item < rmse_global else "NOT lower"}. With {sparsity * 100:.1f} percent of the matrix empty, a user has rated only about {len(inter) / N_USERS:.1f} restaurants on average, but the restaurants fall into a few taste groups, so even a few ratings point to similar restaurants that the global mean cannot see; sparsity is also why the improvement is modest.

**Top-5 recommendations** (restaurants the user has not rated anywhere in `interactions.csv`; the similarities and user means were refitted on all ratings; ties broken by smaller restaurant_id):

{df_to_markdown(top_table, "{:.4f}", index=False)}
"""
upsert_section(REPORT, "Item-based recommender (task 5)", task5)
print("\nPart C written to", REPORT)