
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DOCS_DIR = ROOT_DIR / "docs"

CATEGORICAL_COLUMNS = [
    "city_tier",
    "cuisine_category",
    "payment_mode",
    "weather",
]

MEMBERSHIP_MAP = {
    "Basic": 0,
    "Silver": 1,
    "Gold": 2,
}

DISTANCE_BINS = [
    -np.inf,
    3,
    6,
    10,
    np.inf,
]

DISTANCE_LABELS = [
    "Short",
    "Medium",
    "Long",
    "Very Long",
]


def build_features(df):
    """Create model features from cleaned order data."""

    features = df.copy()

    # 1. Date-based features.
    dates = pd.to_datetime(
        features["order_date"],
        format="%Y-%m-%d",
        errors="raise",
    )

    features["order_month"] = dates.dt.month

    features["order_dayofweek"] = dates.dt.dayofweek

    features["is_weekend"] = (
        dates.dt.dayofweek >= 5
    ).astype(int)

    # 2. Delivery delay features.
    if (features["promised_eta_min"] <= 0).any():
        raise ValueError("Promised ETA must be positive.")

    features["delay_min"] = (
        features["actual_delivery_min"]
        - features["promised_eta_min"]
    )

    features["delay_ratio"] = (
        features["delay_min"]
        / features["promised_eta_min"]
    )

    # 3. Order value per item.
    if (features["items_count"] <= 0).any():
        raise ValueError("Items count must be positive.")

    features["value_per_item"] = (
        features["order_value_inr"]
        / features["items_count"]
    )

    # 4. Distance bands.
    if (features["delivery_distance_km"] < 0).any():
        raise ValueError("Distance cannot be negative.")

    features["distance_band"] = pd.cut(
        features["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
        right=True,
    )

    # 5. Ordinal membership encoding.
    features["membership_level_code"] = (
        features["membership_level"]
        .map(MEMBERSHIP_MAP)
    )

    if features["membership_level_code"].isna().any():
        raise ValueError("Unknown membership level found.")

    features["membership_level_code"] = (
        features["membership_level_code"].astype(int)
    )

    # 6. One-hot encoding.
    features = pd.get_dummies(
        features,
        columns=CATEGORICAL_COLUMNS,
        dtype=int,
        drop_first=False,
    )

    # 7. Validate engineered features.
    assert len(features) == len(df)
    assert features["order_id"].is_unique
    assert features.isna().sum().sum() == 0

    assert features["order_month"].between(1, 12).all()
    assert features["order_dayofweek"].between(0, 6).all()
    assert features["is_weekend"].isin([0, 1]).all()

    assert features["membership_level_code"].isin(
        [0, 1, 2]
    ).all()

    assert features["distance_band"].notna().all()

    numeric = features.select_dtypes(include="number")

    assert np.isfinite(numeric.to_numpy()).all()

    # Ensure exactly one category per one-hot group.
    for column in CATEGORICAL_COLUMNS:
        encoded = [
            c for c in features.columns
            if c.startswith(column + "_")
        ]

        assert encoded, f"No encoded columns for {column}"

        assert (
            features[encoded].sum(axis=1) == 1
        ).all()

    # Preserve the target when present.
    if "refund_requested" in df.columns:
        assert features["refund_requested"].equals(
            df["refund_requested"]
        )

    return features


def run_feature_engineering():

    input_path = PROCESSED_DIR / "orders_clean.csv"

    cleaned = pd.read_csv(input_path)

    features = build_features(cleaned)

    output_path = PROCESSED_DIR / "orders_features.csv"

    features.to_csv(output_path, index=False)

    new_columns = [
        col for col in features.columns
        if col not in cleaned.columns
    ]

    encoded_columns = [
        col for col in features.columns
        if any(
            col.startswith(c + "_")
            for c in CATEGORICAL_COLUMNS
        )
    ]

    distance_counts = (
        features["distance_band"]
        .value_counts(sort=False)
    )

    lines = [
        "## 9. Feature engineering",
        "",
        "### Dataset validation",
        "",
        f"- Input shape: {cleaned.shape}",
        f"- Output shape: {features.shape}",
        f"- Unique orders: {features['order_id'].nunique()}",
        f"- Missing values: {features.isna().sum().sum()}",
        f"- Refund requests: {features['refund_requested'].sum()}",
        f"- New columns: {len(new_columns)}",
        "",
        "### Feature definitions",
        "",
        "| Feature | Definition | Purpose |",
        "|---|---|---|",
        "| order_month | Month from order date | Seasonality |",
        "| order_dayofweek | Monday 0 to Sunday 6 | Weekly patterns |",
        "| is_weekend | Saturday or Sunday | Weekend demand |",
        "| delay_min | Actual minus promised time | Delivery delay |",
        "| delay_ratio | Delay divided by promised time | Relative delay |",
        "| value_per_item | Order value divided by items | Spending pattern |",
        "| distance_band | Manually defined distance ranges | Distance grouping |",
        "| membership_level_code | Basic 0, Silver 1, Gold 2 | Membership order |",
        "",
        "Negative delivery delays are retained because they "
        "represent deliveries completed before the promised time.",
        "",
        "### Distance bands",
        "",
        "| Band | Range in km | Orders |",
        "|---|---|---:|",
        f"| Short | 0 to 3 | {distance_counts.get('Short', 0)} |",
        f"| Medium | Above 3 to 6 | {distance_counts.get('Medium', 0)} |",
        f"| Long | Above 6 to 10 | {distance_counts.get('Long', 0)} |",
        f"| Very Long | Above 10 | {distance_counts.get('Very Long', 0)} |",
        "",
        "The manually selected boundaries cover every valid "
        "non-negative delivery distance.",
        "",
        "### One-hot encoded columns",
        "",
    ]

    lines.extend(
        f"- `{col}`" for col in encoded_columns
    )

    lines.extend([
        "",
        "All categories are retained using binary indicators.",
        "Every order has exactly one active indicator per group.",
        "",
        "### Modelling considerations",
        "",
        "- Order ID and customer ID are retained for lookup "
        "but will not be used directly as predictive features.",
        "- The refund target remains unchanged.",
        "- No feature scaling is performed in this stage.",
        "- Scaling will be fitted on training data only.",
        "- Delivery delay features are available after delivery; "
        "the model is intended for post-delivery refund-risk scoring.",
        "- Full-dataset category discovery is an assessment "
        "simplification. Production encoding should be fitted "
        "on training data with unknown-category handling.",
        "",
        "### Output",
        "",
        "Saved to `data/processed/orders_features.csv`.",
        "",
        "All feature validation assertions passed.",
        "",
    ])

    report_path = DOCS_DIR / "eda_findings.md"

    existing = report_path.read_text(encoding="utf-8")

    existing = existing.split(
        "\n## 9. Feature engineering"
    )[0].rstrip()

    report_path.write_text(
        existing + "\n\n" + "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nFEATURE ENGINEERING COMPLETED")
    print("=" * 50)

    print("Input shape:", cleaned.shape)
    print("Output shape:", features.shape)
    print("Missing values:", features.isna().sum().sum())
    print("Unique orders:", features["order_id"].nunique())
    print("Refund requests:", features["refund_requested"].sum())

    print("\nNEW FEATURES:")
    for col in new_columns:
        print("-", col)

    print("\nDISTANCE BAND COUNTS:")
    print(distance_counts.to_string())

    print("\nMEMBERSHIP ENCODING:")
    print(
        features.groupby("membership_level")[
            "membership_level_code"
        ].first().to_string()
    )

    print("\nFEATURE PREVIEW:")

    preview = [
        "order_id",
        "order_month",
        "order_dayofweek",
        "is_weekend",
        "delay_min",
        "delay_ratio",
        "value_per_item",
        "distance_band",
        "membership_level_code",
    ]

    print(features[preview].head(5).to_string(index=False))

    print("\nAll validation checks passed.")
    print("Feature dataset saved:", output_path)
    print("EDA report updated:", report_path)

    return features


if __name__ == "__main__":
    run_feature_engineering()
