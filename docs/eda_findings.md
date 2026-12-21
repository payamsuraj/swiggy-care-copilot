# Part A - Exploratory Data Analysis

## 1. Analysis methodology

- Raw rows: 4080
- Exact duplicates removed: 80
- Orders analysed: 4000
- Missing values are excluded from individual statistics.
- Raw datasets are not modified.
- EDA is descriptive and uses the full deduplicated dataset.

## 2. Five-number summaries

| Variable | Minimum | Q1 | Median | Q3 | Maximum |
| --- | --- | --- | --- | --- | --- |
| order_value_inr | 95.0000 | 245.0000 | 311.0000 | 429.0000 | 8874.0000 |
| delivery_distance_km | 0.4000 | 2.4000 | 3.7000 | 5.4000 | 14.0000 |
| actual_delivery_min | 13.0000 | 39.0000 | 49.0000 | 59.0000 | 290.0000 |
| restaurant_rating | 2.5000 | 3.7000 | 4.1000 | 4.4000 | 5.0000 |

The median represents the central observation, while Q1 and Q3 describe the middle 50 percent of observations.

## 3. Skewness analysis

| Variable | Skewness | Interpretation |
| --- | --- | --- |
| order_value_inr | 12.5939 | Highly right-skewed |
| delivery_distance_km | 1.0649 | Highly right-skewed |
| actual_delivery_min | 2.5992 | Highly right-skewed |
| restaurant_rating | -0.1368 | Approximately symmetric |

Positive skewness indicates a longer right tail. Negative skewness indicates a longer left tail.

## 4. IQR outlier detection

IQR = Q3 - Q1.

Lower bound = Q1 - 1.5 x IQR.

Upper bound = Q3 + 1.5 x IQR.

| Variable | IQR | Lower bound | Upper bound | Lower outliers | Upper outliers | Total outliers | Outlier percent |
| --- | --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 184.0000 | -31.0000 | 705.0000 | 0 | 410 | 410 | 10.2500 |
| delivery_distance_km | 3.0000 | -2.1000 | 9.9000 | 0 | 105 | 105 | 2.6250 |
| actual_delivery_min | 20.0000 | 9.0000 | 89.0000 | 0 | 105 | 105 | 2.6250 |
| restaurant_rating | 0.7000 | 2.6500 | 5.4500 | 12 | 0 | 12 | 0.3129 |

High order values will be flagged rather than deleted, because unusual orders may contain useful risk information.

## 5. Correlation with refund requests

| Variable | Correlation | Absolute correlation |
| --- | --- | --- |
| actual_delivery_min | 0.3323 | 0.3323 |
| restaurant_rating | -0.1226 | 0.1226 |
| order_hour | 0.0784 | 0.0784 |
| items_count | 0.0503 | 0.0503 |
| avg_order_value_inr | 0.0366 | 0.0366 |
| orders_last_90d | -0.0364 | 0.0364 |
| customer_tenure_days | -0.0175 | 0.0175 |
| delivery_distance_km | 0.0161 | 0.0161 |
| promised_eta_min | 0.0143 | 0.0143 |
| customer_age | -0.0074 | 0.0074 |
| order_value_inr | 0.0032 | 0.0032 |

Pearson correlation measures linear association. Correlation does not establish causation.

## 6. Group-wise refund rates

### Refund rates by city_tier

| city_tier | Orders | Refund requests | Refund rate percent |
| --- | --- | --- | --- |
| Tier-2 | 817 | 107 | 13.0967 |
| Metro | 3183 | 320 | 10.0534 |

The highest observed refund rate is for Tier-2 (13.10%).

The lowest observed refund rate is for Metro (10.05%).

These are descriptive comparisons and do not prove that the category causes refunds.

### Refund rates by payment_mode

| payment_mode | Orders | Refund requests | Refund rate percent |
| --- | --- | --- | --- |
| Cash on Delivery | 694 | 84 | 12.1037 |
| Wallet | 406 | 46 | 11.3300 |
| Card | 743 | 80 | 10.7672 |
| UPI | 2157 | 217 | 10.0603 |

The highest observed refund rate is for Cash on Delivery (12.10%).

The lowest observed refund rate is for UPI (10.06%).

These are descriptive comparisons and do not prove that the category causes refunds.

### Refund rates by weather

| weather | Orders | Refund requests | Refund rate percent |
| --- | --- | --- | --- |
| Rain | 770 | 113 | 14.6753 |
| Clear | 3230 | 314 | 9.7214 |

The highest observed refund rate is for Rain (14.68%).

The lowest observed refund rate is for Clear (9.72%).

These are descriptive comparisons and do not prove that the category causes refunds.

## 7. Key findings

- Refund requests: 427 out of 4000 orders.
- Overall refund rate: 10.675%.
- Strongest absolute numerical correlation: actual_delivery_min (0.3323).
- Order value IQR outliers: 410.
- Class imbalance requires metrics beyond accuracy.
- Missing ratings and ages require documented imputation.
- Delivery delays should be investigated through engineered features.

## 8. Limitations

- The dataset is synthetic and may not represent real users.
- IQR flags statistical extremes, not confirmed errors.
- Group comparisons do not control for confounding factors.
- Full-dataset EDA is an assessment simplification.

All numerical findings were calculated from the generated dataset.
