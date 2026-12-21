
from pathlib import Path

import joblib
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


ROOT_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"

RANDOM_STATE = 42

SEGMENT_FEATURES = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days",
]


def markdown_table(df):
    """Convert a DataFrame into a Markdown table."""

    headers = [str(c) for c in df.columns]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in df.itertuples(index=False, name=None):

        values = [
            f"{v:.4f}" if isinstance(v, float) else str(v)
            for v in row
        ]

        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def build_customer_table(orders):
    """Create one row per unique customer."""

    customers = (
        orders.groupby("customer_id", as_index=False)
        [SEGMENT_FEATURES]
        .mean()
    )

    assert customers["customer_id"].is_unique
    assert customers.isna().sum().sum() == 0

    return customers


def evaluate_clusters(scaled_features):
    """Compare K-Means models for K=2 through K=6."""

    results = []
    fitted_models = {}

    for k in range(2, 7):

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20,
        )

        labels = model.fit_predict(scaled_features)

        score = silhouette_score(
            scaled_features,
            labels,
        )

        results.append({
            "K": k,
            "Inertia": model.inertia_,
            "Silhouette": score,
        })

        fitted_models[k] = model

        print(
            f"K={k} | "
            f"Inertia={model.inertia_:.4f} | "
            f"Silhouette={score:.4f}"
        )

    results = pd.DataFrame(results)

    best_k = int(
        results.loc[
            results["Silhouette"].idxmax(),
            "K"
        ]
    )

    return results, best_k, fitted_models[best_k]


def name_segments(profiles, customers):
    """Assign descriptive names using customer behaviour."""

    global_frequency = customers["orders_last_90d"].mean()

    global_spending = customers[
        "avg_order_value_inr"
    ].mean()

    global_tenure = customers[
        "customer_tenure_days"
    ].mean()

    names = {}

    for _, row in profiles.iterrows():

        segment = int(row["segment"])

        frequent = (
            row["orders_last_90d"] >= global_frequency
        )

        high_spending = (
            row["avg_order_value_inr"] >= global_spending
        )

        established = (
            row["customer_tenure_days"] >= global_tenure
        )

        if frequent and high_spending:
            behaviour = "Frequent high-value"

        elif frequent:
            behaviour = "Frequent budget-conscious"

        elif high_spending:
            behaviour = "Occasional high-value"

        else:
            behaviour = "Occasional budget-conscious"

        tenure = (
            "Established" if established else "Newer"
        )

        names[segment] = (
            f"S{segment}: {tenure} {behaviour}"
        )

    return names


def run_segmentation():

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(
        PROCESSED_DIR / "orders_features.csv"
    )

    customers = build_customer_table(orders)

    print("\nCUSTOMER SEGMENTATION")
    print("=" * 60)

    print("Orders:", len(orders))
    print("Unique customers:", len(customers))

    # Standardization prevents large-scale variables
    # from dominating Euclidean distances.

    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(
        customers[SEGMENT_FEATURES]
    )

    print("\nK-MEANS MODEL COMPARISON")

    results, best_k, model = evaluate_clusters(
        scaled_features
    )

    customers["segment"] = model.labels_.astype(int)

    profiles = (
        customers.groupby("segment")
        .agg(
            customer_count=("customer_id", "count"),
            orders_last_90d=("orders_last_90d", "mean"),
            avg_order_value_inr=(
                "avg_order_value_inr", "mean"
            ),
            customer_tenure_days=(
                "customer_tenure_days", "mean"
            ),
        )
        .reset_index()
    )

    segment_names = name_segments(
        profiles,
        customers,
    )

    customers["segment_name"] = (
        customers["segment"].map(segment_names)
    )

    profiles["segment_name"] = (
        profiles["segment"].map(segment_names)
    )

    # Attach customer segments to every order.

    orders_model = orders.merge(
        customers[
            [
                "customer_id",
                "segment",
                "segment_name",
            ]
        ],
        on="customer_id",
        how="left",
        validate="many_to_one",
    )

    # Calculate order-level refund rates per segment.

    refund_profiles = (
        orders_model.groupby("segment")
        .agg(
            order_count=("order_id", "count"),
            refund_count=("refund_requested", "sum"),
            refund_rate=("refund_requested", "mean"),
        )
        .reset_index()
    )

    refund_profiles["refund_rate_percent"] = (
        refund_profiles.pop("refund_rate") * 100
    )

    profiles = profiles.merge(
        refund_profiles,
        on="segment",
        validate="one_to_one",
    )

    # Validate all outputs.

    assert len(orders_model) == len(orders)
    assert len(customers) == orders["customer_id"].nunique()
    assert orders_model["order_id"].is_unique
    assert orders_model.isna().sum().sum() == 0
    assert customers.isna().sum().sum() == 0
    assert customers["segment"].nunique() == best_k

    assert (
        orders_model["refund_requested"].sum()
        == orders["refund_requested"].sum()
    )

    assert profiles["customer_count"].sum() == len(customers)

    # Save datasets.

    customer_path = (
        PROCESSED_DIR / "customer_segments.csv"
    )

    model_data_path = (
        PROCESSED_DIR / "orders_model.csv"
    )

    customers.to_csv(
        customer_path,
        index=False,
    )

    orders_model.to_csv(
        model_data_path,
        index=False,
    )

    # Save fitted scaler, K-Means model and lookup.

    segmenter = {
        "scaler": scaler,
        "model": model,
        "features": SEGMENT_FEATURES,
        "best_k": best_k,
        "segment_names": segment_names,
        "customer_lookup": dict(
            zip(
                customers["customer_id"],
                customers["segment"],
            )
        ),
        "random_state": RANDOM_STATE,
    }

    segmenter_path = MODELS_DIR / "segmenter.pkl"

    joblib.dump(
        segmenter,
        segmenter_path,
    )

    best_score = float(
        results.loc[
            results["K"] == best_k,
            "Silhouette"
        ].iloc[0]
    )

    # Generate actual modelling report.

    lines = [
        "# Part B - Refund Risk Modelling",
        "",
        "## 1. Customer segmentation",
        "",
        "### Objective",
        "",
        "Group customers by ordering frequency, average "
        "spending and customer tenure using K-Means.",
        "",
        f"- Total orders: {len(orders)}",
        f"- Unique customers: {len(customers)}",
        "- Random seed: 42",
        "- K-Means initialization runs: 20",
        "",
        "### Customer-level aggregation",
        "",
        "One row was created per customer using the mean "
        "of the three required customer attributes across "
        "their available orders.",
        "",
        "### Standardization",
        "",
        "StandardScaler transforms each feature to "
        "approximately zero mean and unit variance. "
        "This prevents spending and tenure from "
        "dominating distance calculations.",
        "",
        "### K-Means comparison",
        "",
        markdown_table(results),
        "",
        "Inertia measures within-cluster squared distances. "
        "Lower inertia indicates tighter clusters, but "
        "normally decreases as K increases.",
        "",
        "Silhouette score measures cluster cohesion and "
        "separation. Higher values indicate better "
        "separation.",
        "",
        "### Selected number of clusters",
        "",
        f"Selected K: **{best_k}**",
        "",
        f"Silhouette score: **{best_score:.4f}**",
        "",
        "The model with the highest silhouette score "
        "among K=2 through K=6 was selected.",
        "",
        "### Customer segment profiles",
        "",
        markdown_table(profiles),
        "",
        "Segment names describe relative ordering frequency, "
        "spending and tenure compared with overall customer "
        "averages.",
        "",
        "Refund rates are calculated at order level after "
        "assigning clusters. The refund target was not "
        "used to fit K-Means.",
        "",
        "### Segment interpretation",
        "",
    ]

    for _, row in profiles.iterrows():

        lines.append(
            f"- **{row['segment_name']}**: "
            f"{int(row['customer_count'])} customers, "
            f"mean order frequency "
            f"{row['orders_last_90d']:.2f}, "
            f"mean spending INR "
            f"{row['avg_order_value_inr']:.2f}, "
            f"mean tenure "
            f"{row['customer_tenure_days']:.2f} days, "
            f"order refund rate "
            f"{row['refund_rate_percent']:.2f}%."
        )

    lines.extend([
        "",
        "### Saved artifacts",
        "",
        "- data/processed/customer_segments.csv",
        "- data/processed/orders_model.csv",
        "- models/segmenter.pkl",
        "",
        "### Limitations",
        "",
        "- Customer aggregation, scaling and clustering "
        "use the complete dataset before the supervised "
        "train-test split as an assessment simplification.",
        "- In production, customer attributes must be "
        "available at prediction time, and preprocessing "
        "should be fitted on training data only.",
        "- Clusters describe behaviour and do not "
        "establish causal relationships with refunds.",
        "- Segment names are descriptive, not verified "
        "customer characteristics.",
        "",
        "All reported numerical results were calculated "
        "from the generated dataset.",
        "",
    ])

    report_path = DOCS_DIR / "modelling_report.md"

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\nSELECTED K:", best_k)
    print("BEST SILHOUETTE:", round(best_score, 4))

    print("\nCUSTOMER SEGMENT PROFILES")
    print(profiles.to_string(index=False))

    print("\nVALIDATION")
    print("Customer rows:", len(customers))
    print("Model dataset shape:", orders_model.shape)
    print("Missing values:", orders_model.isna().sum().sum())
    print("Unique orders:", orders_model["order_id"].nunique())
    print("Refund requests:", orders_model["refund_requested"].sum())

    print("\nSAVED FILES")
    print(customer_path)
    print(model_data_path)
    print(segmenter_path)
    print(report_path)

    print("\nAll segmentation validation checks passed.")

    return customers, orders_model, profiles


if __name__ == "__main__":
    run_segmentation()
