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

<!-- TUNING_START -->
## 3. Hyperparameter tuning

Both searches use five-fold stratified cross-validation with seed 42 and ROC-AUC.

ROC-AUC evaluates ranking across thresholds and is suitable for the imbalanced target.

### Random Forest GridSearchCV

- n_estimators: 100, 200, 300
- max_depth: 5, 10, None
- Nine combinations and 45 CV fits.
- Best parameters: {'max_depth': 5, 'n_estimators': 300}
- Best CV ROC-AUC: 0.7609
- Tuned OOB accuracy: 0.9034

### XGBoost RandomizedSearchCV

- Fifteen sampled combinations.
- Seventy-five CV fits.
- Random seed: 42.
- Best parameters: {'subsample': 0.7, 'n_estimators': 150, 'min_child_weight': 3, 'max_depth': 4, 'learning_rate': 0.01, 'colsample_bytree': 0.7}
- Best CV ROC-AUC: 0.7663

### Model comparison

| Model | Train_AUC | CV_AUC | CV_Std | Accuracy | Precision | Recall | F1 | ROC_AUC | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression (untuned) | 0.7892 | 0.7624 | 0.0248 | 0.9137 | 0.9000 | 0.2118 | 0.3429 | 0.7912 | 713 | 2 | 67 | 18 |
| Random Forest (tuned) | 0.8589 | 0.7609 | 0.0286 | 0.9125 | 1.0000 | 0.1765 | 0.3000 | 0.7848 | 715 | 0 | 70 | 15 |
| XGBoost (tuned) | 0.8463 | 0.7663 | 0.0294 | 0.9125 | 1.0000 | 0.1765 | 0.3000 | 0.7879 | 715 | 0 | 70 | 15 |

Champion: **XGBoost (tuned)**

The champion is selected using mean training CV ROC-AUC. The untuned baseline is retained as a candidate because tuning does not guarantee improvement.

## 4. Cost-sensitive threshold optimization

- False positive cost: INR 15.
- False negative cost: INR 120.
- Total cost = 15 x FP + 120 x FN.

| Threshold | Precision | Recall | F1 | TN | FP | FN | TP | Cost_INR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2000 | 0.4500 | 0.4235 | 0.4364 | 671 | 44 | 49 | 36 | 6540 |
| 0.3000 | 0.7097 | 0.2588 | 0.3793 | 706 | 9 | 63 | 22 | 7695 |
| 0.4000 | 1.0000 | 0.2118 | 0.3495 | 715 | 0 | 67 | 18 | 8040 |
| 0.5000 | 1.0000 | 0.1765 | 0.3000 | 715 | 0 | 70 | 15 | 8400 |

Selected RISK_THRESHOLD: **0.2**

- Baseline cost: INR 8070
- Champion cost: INR 6540
- Difference in cost: INR 1530

The lowest-cost threshold is selected from the four required candidates. Ties favour the lower threshold.

The test set was used for threshold selection as required by the assessment. Therefore the selected-threshold test metrics are not an unbiased final evaluation. Production thresholds should be selected on validation data and tested on an untouched holdout.

## 5. L1 versus L2 regularization

Both models use standardized features, the liblinear solver and C=1.0.

| Penalty | C | Zero_coefficients | Nonzero_coefficients | Accuracy | Precision | Recall | F1 | ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | 1.0000 | 10 | 30 | 0.9137 | 0.9000 | 0.2118 | 0.3429 | 0.7928 |
| L2 | 1.0000 | 0 | 40 | 0.9137 | 0.9000 | 0.2118 | 0.3429 | 0.7911 |

L1 zero-coefficient features: ['delivery_distance_km', 'promised_eta_min', 'actual_delivery_min', 'delay_ratio', 'value_per_item', 'cuisine_category_North Indian', 'payment_mode_Wallet', 'distance_band_Medium', 'segment_1', 'segment_2']

L2 zero-coefficient features: []

L1 can shrink coefficients to zero and therefore perform feature selection. L2 generally shrinks coefficients without removing them completely.

## 6. Feature importance

### Random Forest impurity importance

| Feature | Impurity_importance |
| --- | --- |
| delay_min | 0.2378 |
| delay_ratio | 0.2168 |
| actual_delivery_min | 0.1891 |
| restaurant_rating | 0.0479 |
| delivery_distance_km | 0.0323 |
| promised_eta_min | 0.0271 |
| value_per_item | 0.0267 |
| order_hour | 0.0247 |
| avg_order_value_inr | 0.0229 |
| order_value_inr | 0.0228 |

### Permutation importance using ROC-AUC

| Feature | Permutation_mean | Permutation_std |
| --- | --- | --- |
| delay_ratio | 0.0451 | 0.0166 |
| delay_min | 0.0343 | 0.0145 |
| restaurant_rating | 0.0287 | 0.0102 |
| actual_delivery_min | 0.0164 | 0.0061 |
| customer_tenure_days | 0.0030 | 0.0006 |
| value_per_item | 0.0021 | 0.0034 |
| orders_last_90d | 0.0011 | 0.0015 |
| membership_level_code | 0.0008 | 0.0004 |
| segment_1 | 0.0006 | 0.0009 |
| order_month | 0.0005 | 0.0006 |

### Comparison on the same ten features

| Feature | Impurity_importance | Permutation_mean | Permutation_std |
| --- | --- | --- | --- |
| delay_min | 0.2378 | 0.0343 | 0.0145 |
| delay_ratio | 0.2168 | 0.0451 | 0.0166 |
| actual_delivery_min | 0.1891 | 0.0164 | 0.0061 |
| restaurant_rating | 0.0479 | 0.0287 | 0.0102 |
| delivery_distance_km | 0.0323 | -0.0016 | 0.0035 |
| promised_eta_min | 0.0271 | -0.0014 | 0.0031 |
| value_per_item | 0.0267 | 0.0021 | 0.0034 |
| order_hour | 0.0247 | -0.0039 | 0.0037 |
| avg_order_value_inr | 0.0229 | -0.0005 | 0.0031 |
| order_value_inr | 0.0228 | -0.0001 | 0.0033 |

Impurity importance measures reductions in tree-node impurity. It can favour continuous or high-cardinality variables.

Permutation importance measures the change in test ROC-AUC after shuffling a feature. Near-zero or negative values may indicate noise, redundancy or sampling variability.

Correlated features may share importance. Neither method establishes causality.

## 7. Fairness evaluation

Threshold used: 0.2

| Group | Orders | Actual_positives | Predicted_risky | True_positives | Risky_share | Recall | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Metro | 634 | 67 | 57 | 27 | 0.0899 | 0.4030 | 0.4737 |
| Tier-2 | 166 | 18 | 23 | 9 | 0.1386 | 0.5000 | 0.3913 |

### Absolute Metro versus Tier-2 gaps

- Risky_share: 4.86 percentage points
- Recall: 9.70 percentage points
- Precision: 8.24 percentage points

Different predicted-risk rates can reflect differences in actual refund prevalence, model error or both. These metrics do not establish that the model is fair.

Mitigation: examine group-specific errors, collect representative data, evaluate models with and without location-related features, and validate any mitigation on fresh data.

High-risk predictions must be reviewed by human support staff and must not automatically deny legitimate refunds.

Only city-tier groups were evaluated here. Other fairness dimensions remain unverified.

## 8. Champion model artifact

- models/model_v2.pkl
- Model: XGBoost (tuned)
- Threshold: 0.2
- Test ROC-AUC: 0.7879
- Test F1: 0.4364
- Test recall: 0.4235
- Test precision: 0.4500

All metrics were calculated from the actual synthetic dataset and fitted models.

<!-- TUNING_END -->
