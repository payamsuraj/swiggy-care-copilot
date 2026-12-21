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

<!-- BASELINE_START -->

## 2. Baseline refund-risk modelling

### Dataset and split

- Training orders: 3200
- Testing orders: 800
- Training refund requests: 342
- Testing refund requests: 85
- Training refund rate: 10.6875%
- Testing refund rate: 10.6250%
- Number of model features: 40
- Stratified 80/20 split with random seed 42.
- Five-fold stratified training cross-validation.
- Classification threshold: 0.50.

Identifiers, the target and redundant raw categorical columns were excluded.

Customer segments and remaining categorical features were one-hot encoded.

Logistic Regression uses a StandardScaler inside its pipeline so scaling is fitted independently within each training fold.

Random Forest and XGBoost use unscaled features.

### Majority-class baseline

The dummy classifier always predicts the most frequent class. High accuracy alone can be misleading because refund requests are uncommon.

### Test-set metrics

| Model | Accuracy | Precision | Recall | F1 | ROC_AUC |
| --- | --- | --- | --- | --- | --- |
| Majority baseline | 0.8938 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logistic Regression | 0.9137 | 0.9000 | 0.2118 | 0.3429 | 0.7912 |
| Random Forest | 0.9137 | 0.9444 | 0.2000 | 0.3301 | 0.7507 |
| XGBoost | 0.9075 | 0.7200 | 0.2118 | 0.3273 | 0.7066 |

### Confusion matrices

| Model | TN | FP | FN | TP |
| --- | --- | --- | --- | --- |
| Majority baseline | 715 | 0 | 85 | 0 |
| Logistic Regression | 713 | 2 | 67 | 18 |
| Random Forest | 714 | 1 | 68 | 17 |
| XGBoost | 708 | 7 | 67 | 18 |

Confusion matrix layout: [[TN, FP], [FN, TP]].

### Cross-validation results

| Model | Fold_1 | Fold_2 | Fold_3 | Fold_4 | Fold_5 |
| --- | --- | --- | --- | --- | --- |
| Majority baseline | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 |
| Logistic Regression | 0.7820 | 0.7677 | 0.7139 | 0.7784 | 0.7698 |
| Random Forest | 0.7623 | 0.7445 | 0.7086 | 0.7490 | 0.7292 |
| XGBoost | 0.7250 | 0.6762 | 0.7371 | 0.7282 | 0.7215 |

| Model | Train_ROC_AUC | CV_Mean_ROC_AUC | CV_Std_ROC_AUC | Train_CV_Gap |
| --- | --- | --- | --- | --- |
| Majority baseline | 0.5000 | 0.5000 | 0.0000 | 0.0000 |
| Logistic Regression | 0.7892 | 0.7624 | 0.0248 | 0.0269 |
| Random Forest | 1.0000 | 0.7387 | 0.0184 | 0.2613 |
| XGBoost | 1.0000 | 0.7176 | 0.0213 | 0.2824 |

A large positive train-CV gap may indicate overfitting. A small gap is not proof that the model generalizes to production data.

### Random Forest out-of-bag evaluation

Out-of-bag accuracy: 0.9031

Out-of-bag predictions use trees whose bootstrap training samples excluded the corresponding observation.

### Best untuned model

Selected model: **Logistic Regression**

Mean CV ROC-AUC: 0.7624
Test ROC-AUC: 0.7912
Test F1: 0.3429

Selection uses mean training cross-validation ROC-AUC rather than test performance.

ROC-AUC measures ranking performance across thresholds and is useful when the positive class is relatively uncommon.

### Limitations

- Cleaning, customer segmentation and category discovery used the complete dataset before splitting, as a project simplification.
- Repeated customers can occur across the training and test partitions.
- A production evaluation should use temporal or customer-grouped splits and train-only preprocessing.
- Actual delivery time is available only after delivery, so this model is intended for post-delivery support risk assessment.
- Test results describe synthetic data, not real Swiggy customer performance.

### Saved artifact

- models/model_v1.pkl

<!-- BASELINE_END -->
