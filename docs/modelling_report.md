# Part B - Refund Risk Modelling

## 1. Customer segmentation

### Objective

Group customers by ordering frequency, average spending and customer tenure using K-Means.

- Total orders: 4000
- Unique customers: 1048
- Random seed: 42
- K-Means initialization runs: 20

### Customer-level aggregation

One row was created per customer using the mean of the three required customer attributes across their available orders.

### Standardization

StandardScaler transforms each feature to approximately zero mean and unit variance. This prevents spending and tenure from dominating distance calculations.

### K-Means comparison

| K | Inertia | Silhouette |
| --- | --- | --- |
| 2 | 1473.6338 | 0.5337 |
| 3 | 465.9061 | 0.7000 |
| 4 | 362.4480 | 0.5825 |
| 5 | 305.2331 | 0.5777 |
| 6 | 260.3505 | 0.4919 |

Inertia measures within-cluster squared distances. Lower inertia indicates tighter clusters, but normally decreases as K increases.

Silhouette score measures cluster cohesion and separation. Higher values indicate better separation.

### Selected number of clusters

Selected K: **3**

Silhouette score: **0.7000**

The model with the highest silhouette score among K=2 through K=6 was selected.

### Customer segment profiles

| segment | customer_count | orders_last_90d | avg_order_value_inr | customer_tenure_days | segment_name | order_count | refund_count | refund_rate_percent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 366 | 2.2213 | 325.9481 | 60.9863 | S0: Newer Occasional budget-conscious | 675 | 77 | 11.4074 |
| 1 | 412 | 14.0049 | 278.5850 | 704.5728 | S1: Established Frequent budget-conscious | 2605 | 258 | 9.9040 |
| 2 | 270 | 5.1222 | 740.0037 | 510.9926 | S2: Established Occasional high-value | 720 | 92 | 12.7778 |

Segment names describe relative ordering frequency, spending and tenure compared with overall customer averages.

Refund rates are calculated at order level after assigning clusters. The refund target was not used to fit K-Means.

### Segment interpretation

- **S0: Newer Occasional budget-conscious**: 366 customers, mean order frequency 2.22, mean spending INR 325.95, mean tenure 60.99 days, order refund rate 11.41%.
- **S1: Established Frequent budget-conscious**: 412 customers, mean order frequency 14.00, mean spending INR 278.58, mean tenure 704.57 days, order refund rate 9.90%.
- **S2: Established Occasional high-value**: 270 customers, mean order frequency 5.12, mean spending INR 740.00, mean tenure 510.99 days, order refund rate 12.78%.

### Saved artifacts

- data/processed/customer_segments.csv
- data/processed/orders_model.csv
- models/segmenter.pkl

### Limitations

- Customer aggregation, scaling and clustering use the complete dataset before the supervised train-test split as an assessment simplification.
- In production, customer attributes must be available at prediction time, and preprocessing should be fitted on training data only.
- Clusters describe behaviour and do not establish causal relationships with refunds.
- Segment names are descriptive, not verified customer characteristics.

All reported numerical results were calculated from the generated dataset.
