# Part A - Data Audit

## 1. Dataset overview

| Metric | Actual value |
|---|---:|
| Raw order rows | 4080 |
| Order columns | 21 |
| Duplicate rows | 80 |
| Unique orders | 4000 |
| Unique customers | 1048 |
| Ticket rows | 900 |
| Ticket columns | 4 |
| Missing ticket values | 0 |
| Policy sections | 12 |

## 2. Column types and missing values

| Column | Data type | Missing | Missing % |
|---|---|---:|---:|
| order_id | str | 0 | 0.00% |
| customer_id | str | 0 | 0.00% |
| order_date | str | 0 | 0.00% |
| order_hour | int64 | 0 | 0.00% |
| city | str | 0 | 0.00% |
| city_tier | str | 0 | 0.00% |
| cuisine_category | str | 0 | 0.00% |
| membership_level | str | 0 | 0.00% |
| payment_mode | str | 0 | 0.00% |
| weather | str | 0 | 0.00% |
| items_count | int64 | 0 | 0.00% |
| order_value_inr | int64 | 0 | 0.00% |
| delivery_distance_km | float64 | 0 | 0.00% |
| promised_eta_min | int64 | 0 | 0.00% |
| actual_delivery_min | int64 | 0 | 0.00% |
| restaurant_rating | float64 | 169 | 4.14% |
| customer_age | float64 | 195 | 4.78% |
| customer_tenure_days | int64 | 0 | 0.00% |
| orders_last_90d | int64 | 0 | 0.00% |
| avg_order_value_inr | int64 | 0 | 0.00% |
| refund_requested | int64 | 0 | 0.00% |

## 3. Descriptive statistics

```text
                       count unique           top  freq        mean         std    min     25%    50%    75%     max
order_id                4080   4000     ORD003968     2         NaN         NaN    NaN     NaN    NaN    NaN     NaN
customer_id             4080   1048         C0056    17         NaN         NaN    NaN     NaN    NaN    NaN     NaN
order_date              4080    181    01-06-2026    38         NaN         NaN    NaN     NaN    NaN    NaN     NaN
order_hour            4080.0    NaN           NaN   NaN   17.283333    3.780392   10.0    14.0   18.0   20.0    23.0
city                    4080     10     Bengaluru   800         NaN         NaN    NaN     NaN    NaN    NaN     NaN
city_tier               4080      2         Metro  3242         NaN         NaN    NaN     NaN    NaN    NaN     NaN
cuisine_category        4080      6  North Indian   950         NaN         NaN    NaN     NaN    NaN    NaN     NaN
membership_level        4080      3          Gold  2261         NaN         NaN    NaN     NaN    NaN    NaN     NaN
payment_mode            4080      4           UPI  2208         NaN         NaN    NaN     NaN    NaN    NaN     NaN
weather                 4080      2         Clear  3299         NaN         NaN    NaN     NaN    NaN    NaN     NaN
items_count           4080.0    NaN           NaN   NaN    3.589216     1.58362    1.0     2.0    3.0    5.0     9.0
order_value_inr       4080.0    NaN           NaN   NaN  397.343873  370.399715   95.0  244.75  312.0  430.0  8874.0
delivery_distance_km  4080.0    NaN           NaN   NaN    4.132034    2.368741    0.4     2.4    3.7    5.4    14.0
promised_eta_min      4080.0    NaN           NaN   NaN   36.512255    9.917178   15.0    29.0   35.0   42.0    80.0
actual_delivery_min   4080.0    NaN           NaN   NaN   50.958333    18.83966   13.0    39.0   49.0   59.0   290.0
restaurant_rating     3911.0    NaN           NaN   NaN    4.084045    0.491884    2.5     3.7    4.1    4.4     5.0
customer_age          3885.0    NaN           NaN   NaN   40.797683    13.88869   18.0    28.0   41.0   53.0    65.0
customer_tenure_days  4080.0    NaN           NaN   NaN  557.573529  293.421539    3.0  417.75  588.0  755.0  1309.0
orders_last_90d       4080.0    NaN           NaN   NaN    10.91299    5.775062    1.0     5.0   13.0   15.0    22.0
avg_order_value_inr   4080.0    NaN           NaN   NaN  370.720343  184.174252  156.0   262.0  298.5  355.0   963.0
refund_requested      4080.0    NaN           NaN   NaN    0.106863    0.308977    0.0     0.0    0.0    0.0     1.0
```

## 4. Missing values after removing duplicates

```text
order_id                  0
customer_id               0
order_date                0
order_hour                0
city                      0
city_tier                 0
cuisine_category          0
membership_level          0
payment_mode              0
weather                   0
items_count               0
order_value_inr           0
delivery_distance_km      0
promised_eta_min          0
actual_delivery_min       0
restaurant_rating       165
customer_age            189
customer_tenure_days      0
orders_last_90d           0
avg_order_value_inr       0
refund_requested          0
```

## 5. Ticket category distribution

| Category | Count |
|---|---:|
| refund_status | 150 |
| wrong_or_missing_item | 150 |
| payment_failure | 150 |
| late_delivery | 150 |
| app_or_account | 150 |
| food_quality | 150 |

## 6. Refund target distribution

- Unique orders: 4000
- Refund requests: 427
- Refund rate: 10.675%

## 7. Data quality observations

- Duplicate records must be removed before modelling.
- Missing restaurant ratings and customer ages require imputation.
- Order dates require explicit format conversion.
- High order values require investigation and outlier flags.
- Refund class imbalance must be considered during evaluation.
- Raw source files are preserved without modification.

All numerical results were calculated from the generated datasets.

## 8. Data cleaning and validation

| Metric | Actual result |
|---|---:|
| Original rows | 4080 |
| Duplicates removed | 80 |
| Cleaned rows | 4000 |
| Cleaned columns | 22 |
| Missing ratings imputed | 165 |
| Missing ages imputed | 189 |
| Rating median | 4.1000 |
| Age median | 41.0000 |
| Order value Q1 | 245.0000 |
| Order value Q3 | 429.0000 |
| High-value IQR threshold | 705.0000 |
| High-value outliers flagged | 410 |
| Remaining missing values | 0 |
| Unique order IDs | 4000 |
| Refund requests retained | 427 |

### Cleaning decisions

- Exact duplicate rows were removed to avoid double counting.
- Dates were parsed explicitly using DD-MM-YYYY.
- Restaurant ratings and customer ages were imputed using their respective medians.
- Median imputation is less sensitive to extreme values than mean imputation.
- High order values were identified using Q3 + 1.5 x IQR.
- High-value orders were retained and flagged instead of being deleted.
- The refund target was not modified.
- All raw source files remain unchanged.
- Cleaned data is saved in data/processed/orders_clean.csv.

### Methodological limitation

Cleaning statistics were calculated using the complete deduplicated dataset before the train-test split, as an assessment simplification. In production, imputation and outlier thresholds should be fitted using training data only and reused for validation and inference.

### Validation result

All cleaning assertions passed.

