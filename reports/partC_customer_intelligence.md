# Part C: Customer segmentation, anomaly detection and recommendation

## My summary I analysed customer behaviour and divided customers into three groups. For unusual orders, a simple z-score method successfully identified all 120 injected odd orders. The recommendation system also performed better than simply predicting the average rating, with an error of 0.996 compared to 1.176. However, these results may change when the system is tested with a larger or more varied dataset.

## Segmentation (task 1)

Customers (1,800) described by monthly_orders, avg_order_value_inr, promo_share, late_night_share, standardised (mean 0, standard deviation 1). K-Means with 10 initialisations and seed 42. The Dunn index is computed from its definition (smallest between-cluster point distance divided by the largest within-cluster point distance); higher is better.

| K | within-cluster SS | Dunn index | SS drop vs K-1 |
|---|---|---|---|
| 2 | 3587.0425 | 0.1740 | nan |
| 3 | 900.6426 | 0.3342 | 2686.3999 |
| 4 | 811.7905 | 0.0108 | 88.8521 |
| 5 | 741.7513 | 0.0138 | 70.0392 |
| 6 | 702.1487 | 0.0282 | 39.6027 |
| 7 | 667.2131 | 0.0282 | 34.9356 |

**Reading the elbow:** the within-cluster sum of squares falls steeply up to K = 3 and much more slowly afterwards, so the elbow is at K = 3. The Dunn index is highest at K = 3.
**Chosen K = 3.** Both columns agree: the elbow sits at this K and the Dunn index is also highest here, so the clusters are compact and well separated.

## Segment profiles and PCA (task 2)

**Segment profiles for K = 3** (means of the original, unscaled features):

| segment | customers | segment name | monthly_orders | avg_order_value_inr | promo_share | late_night_share |
|---|---|---|---|---|---|---|
| 0 | 338 | Late-night big spenders | 5.08 | 647.27 | 0.15 | 0.40 |
| 1 | 842 | Occasional light users | 3.06 | 280.62 | 0.10 | 0.05 |
| 2 | 620 | Promo-driven regulars | 9.01 | 421.31 | 0.45 | 0.10 |

**One action per segment**

- **Late-night big spenders**: Promote late-night restaurants and premium dishes, and make sure riders and kitchens are available after 11 pm.
- **Occasional light users**: Run reactivation campaigns (free-delivery nudges, first-order-back offers) to raise how often they order.
- **Promo-driven regulars**: Send targeted coupons and bundle offers; they order often when there is a deal, so protect margin with minimum-basket rules.

**PCA on the four standardised features**

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Sum of the explained-variance ratios = 1.000000. Components needed to keep 95 percent of the variance: **3**.

**Segment centroids in the first two principal components**

| segment | PC1 | PC2 |
|---|---|---|
| Late-night big spenders | 1.434 | 2.230 |
| Occasional light users | -1.511 | 0.040 |
| Promo-driven regulars | 1.270 | -1.270 |

Limitation of PCA here: it keeps only straight-line (linear) directions of largest variance, so it cannot show curved or non-linear structure, and the components are mixtures of the original features, which makes them harder to explain to the business than the original columns. With only four features, a two-dimensional picture also hides the variance carried by the other components.

## Anomaly detection and sensitivity (tasks 3 and 4)

All 11,960 cleaned orders (training and test together; missing numeric values filled with the median). 120 orders in this data carry an injected abnormal basket (`anomaly_truth.csv`); that file was used only to score the methods.

**Three methods**

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| z-score rule (abs z above 3) | 120 | 120 | 1.000 | 1.000 | 1.000 |
| IQR rule (1.5 x IQR fences) | 156 | 120 | 0.769 | 1.000 | 0.870 |
| isolation forest (contamination 0.01) | 120 | 117 | 0.975 | 0.975 | 0.975 |

**Isolation forest sensitivity (three contamination levels)**

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| isolation forest, contamination 0.005 | 60 | 60 | 1.000 | 0.500 | 0.667 |
| isolation forest, contamination 0.01 | 120 | 117 | 0.975 | 0.975 | 0.975 |
| isolation forest, contamination 0.02 | 240 | 120 | 0.500 | 1.000 | 0.667 |

**Which method to deploy and when z-scores fail:** From my table I would deploy the z-score rule on order value: it flagged 120 orders and caught 120 of 120 injected anomalies (F1 1.00), ahead of the isolation forest (0.97) and the IQR rule (0.87). Z-scores fail when data are strongly skewed or when many extreme values inflate the mean and standard deviation and hide each other. Skewness here is 10.6, so skew is present, but the injected baskets are far above normal orders, so masking does not hide them. For milder anomalies I would use median-based limits or the isolation forest.

## Item-based recommender (task 5)

**Matrix sparsity:** 19,694 ratings from 3,000 users on 80 restaurants, so 0.9179 of the user-restaurant matrix is empty.

**Method.** 20 percent of the ratings (3,939) were held out at random (seed 42). From the other 80 percent: each user's ratings were mean-centred (that user's mean over the training ratings); item-item cosine similarity was computed between the mean-centred restaurant columns (an unrated entry counts as 0). **Neighbour rule:** to predict user u's rating for restaurant i, take the restaurants u rated in the training data that have positive similarity to i, keep the (at most) 10 with the highest similarity (ties broken by smaller restaurant_id), and predict u's mean plus the sum of (similarity x u's centred rating) divided by the sum of the absolute similarities of those neighbours. If u has no such neighbour, predict u's mean; if u has no training rating, predict the global training mean (2.932).

| Predictor | Test RMSE |
|---|---|
| (i) global mean | 1.1759 |
| (ii) item-based collaborative filtering | 0.9958 |

The item-based predictor is lower. With 91.8 percent of the matrix empty, a user has rated only about 6.6 restaurants on average, but the restaurants fall into a few taste groups, so even a few ratings point to similar restaurants that the global mean cannot see; sparsity is also why the improvement is modest.

**Top-5 recommendations** (restaurants the user has not rated anywhere in `interactions.csv`; the similarities and user means were refitted on all ratings; ties broken by smaller restaurant_id):

| user | rank | restaurant_id | predicted rating |
|---|---|---|---|
| 1 | 1 | 71 | 2.4691 |
| 1 | 2 | 58 | 2.3439 |
| 1 | 3 | 56 | 2.2886 |
| 1 | 4 | 46 | 2.2824 |
| 1 | 5 | 6 | 2.2787 |
| 2 | 1 | 42 | 4.7815 |
| 2 | 2 | 68 | 4.7236 |
| 2 | 3 | 10 | 4.6988 |
| 2 | 4 | 8 | 4.6801 |
| 2 | 5 | 59 | 4.6446 |
| 3 | 1 | 1 | 4.0000 |
| 3 | 2 | 11 | 4.0000 |
| 3 | 3 | 12 | 4.0000 |
| 3 | 4 | 13 | 4.0000 |
| 3 | 5 | 14 | 4.0000 |
