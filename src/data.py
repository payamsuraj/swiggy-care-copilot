
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
DOCS_DIR = ROOT / "docs"


def read_orders(path=None):
    """Load the original orders dataset without modifying it."""
    path = RAW_DIR / "orders.csv" if path is None else Path(path)
    return pd.read_csv(path)


def read_tickets(path=None):
    """Load the original customer support tickets."""
    path = RAW_DIR / "tickets.csv" if path is None else Path(path)
    return pd.read_csv(path)


def audit_orders(df=None):
    """Calculate the required raw order data quality statistics."""
    if df is None:
        df = read_orders()

    audit = {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing_values": df.isna().sum(),
        "missing_percent": df.isna().mean() * 100,
        "duplicate_rows": int(df.duplicated().sum()),
        "unique_orders": int(df["order_id"].nunique()),
        "unique_customers": int(df["customer_id"].nunique()),
        "describe": df.describe(include="all").T,
    }

    print("DATA AUDIT")
    print("=" * 60)
    print("Shape:", audit["shape"])
    print("Duplicate rows:", audit["duplicate_rows"])
    print("Unique orders:", audit["unique_orders"])
    print("Unique customers:", audit["unique_customers"])

    print("\nData types:")
    print(audit["dtypes"])

    print("\nMissing values:")
    print(audit["missing_values"])

    print("\nDescriptive statistics:")
    print(audit["describe"].to_string())

    return audit


def write_audit_report():
    """Generate a Markdown report using actual dataset results."""
    orders = read_orders()
    tickets = read_tickets()
    audit = audit_orders(orders)

    unique_orders = orders.drop_duplicates()
    policy_text = (RAW_DIR / "policies.md").read_text(
        encoding="utf-8"
    )

    import re

    policy_count = len(
        re.findall(r"^## P\d{2}\b", policy_text, re.MULTILINE)
    )

    lines = [
        "# Part A - Data Audit",
        "",
        "## 1. Dataset overview",
        "",
        "| Metric | Actual value |",
        "|---|---:|",
        f"| Raw order rows | {orders.shape[0]} |",
        f"| Order columns | {orders.shape[1]} |",
        f"| Duplicate rows | {audit['duplicate_rows']} |",
        f"| Unique orders | {audit['unique_orders']} |",
        f"| Unique customers | {audit['unique_customers']} |",
        f"| Ticket rows | {tickets.shape[0]} |",
        f"| Ticket columns | {tickets.shape[1]} |",
        f"| Missing ticket values | {tickets.isna().sum().sum()} |",
        f"| Policy sections | {policy_count} |",
        "",
        "## 2. Column types and missing values",
        "",
        "| Column | Data type | Missing | Missing % |",
        "|---|---|---:|---:|",
    ]

    for col in orders.columns:
        lines.append(
            f"| {col} | {orders[col].dtype} | "
            f"{orders[col].isna().sum()} | "
            f"{orders[col].isna().mean() * 100:.2f}% |"
        )

    lines.extend([
        "",
        "## 3. Descriptive statistics",
        "",
        "```text",
        audit["describe"].to_string(),
        "```",
        "",
        "## 4. Missing values after removing duplicates",
        "",
        "```text",
        unique_orders.isna().sum().to_string(),
        "```",
        "",
        "## 5. Ticket category distribution",
        "",
        "| Category | Count |",
        "|---|---:|",
    ])

    for category, count in tickets["category"].value_counts().items():
        lines.append(f"| {category} | {count} |")

    lines.extend([
        "",
        "## 6. Refund target distribution",
        "",
        f"- Unique orders: {len(unique_orders)}",
        f"- Refund requests: {unique_orders['refund_requested'].sum()}",
        f"- Refund rate: "
        f"{unique_orders['refund_requested'].mean() * 100:.3f}%",
        "",
        "## 7. Data quality observations",
        "",
        "- Duplicate records must be removed before modelling.",
        "- Missing restaurant ratings and customer ages require imputation.",
        "- Order dates require explicit format conversion.",
        "- High order values require investigation and outlier flags.",
        "- Refund class imbalance must be considered during evaluation.",
        "- Raw source files are preserved without modification.",
        "",
        "All numerical results were calculated from the generated datasets.",
    ])

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = DOCS_DIR / "data_audit.md"

    report_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print("\nAudit report saved:", report_path)


if __name__ == "__main__":
    write_audit_report()


def clean_orders(df=None):
    """Clean orders without modifying the original raw dataset."""

    if df is None:
        df = read_orders()

    cleaned = df.copy()

    # 1. Remove exact duplicate rows.
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    if not cleaned["order_id"].is_unique:
        raise ValueError("Conflicting duplicate order IDs found.")

    # 2. Convert dates using the explicit source format.
    cleaned["order_date"] = pd.to_datetime(
        cleaned["order_date"],
        format="%d-%m-%Y",
        errors="raise"
    )

    # 3. Impute missing numerical values using medians.
    rating_median = cleaned["restaurant_rating"].median()
    age_median = cleaned["customer_age"].median()

    cleaned["restaurant_rating"] = (
        cleaned["restaurant_rating"].fillna(rating_median)
    )

    cleaned["customer_age"] = (
        cleaned["customer_age"].fillna(age_median)
    )

    # 4. Detect unusually high order values using IQR.
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)

    iqr = q3 - q1
    upper_bound = q3 + 1.5 * iqr

    cleaned["high_value_outlier"] = (
        cleaned["order_value_inr"] > upper_bound
    ).astype(int)

    # 5. Validate the cleaned dataset.
    assert len(cleaned) == 4000, "Unexpected cleaned row count."
    assert cleaned["order_id"].is_unique, "Duplicate order IDs remain."
    assert cleaned.isna().sum().sum() == 0, "Missing values remain."
    assert cleaned["refund_requested"].isin([0, 1]).all()
    assert (cleaned["items_count"] > 0).all()
    assert (cleaned["promised_eta_min"] > 0).all()
    assert (cleaned["order_value_inr"] > 0).all()

    return cleaned


def run_cleaning():
    """Clean the raw data and save the processed dataset."""

    raw = read_orders()
    deduplicated = raw.drop_duplicates()

    cleaned = clean_orders(raw)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    output_path = PROCESSED_DIR / "orders_clean.csv"

    cleaned.to_csv(
        output_path,
        index=False,
        date_format="%Y-%m-%d"
    )

    q1 = deduplicated["order_value_inr"].quantile(0.25)
    q3 = deduplicated["order_value_inr"].quantile(0.75)
    upper_bound = q3 + 1.5 * (q3 - q1)

    rating_median = deduplicated["restaurant_rating"].median()
    age_median = deduplicated["customer_age"].median()

    rating_missing = int(
        deduplicated["restaurant_rating"].isna().sum()
    )

    age_missing = int(
        deduplicated["customer_age"].isna().sum()
    )

    outlier_count = int(
        cleaned["high_value_outlier"].sum()
    )

    refund_count = int(
        cleaned["refund_requested"].sum()
    )

    lines = [
        "## 8. Data cleaning and validation",
        "",
        "| Metric | Actual result |",
        "|---|---:|",
        f"| Original rows | {len(raw)} |",
        f"| Duplicates removed | {len(raw) - len(deduplicated)} |",
        f"| Cleaned rows | {len(cleaned)} |",
        f"| Cleaned columns | {cleaned.shape[1]} |",
        f"| Missing ratings imputed | {rating_missing} |",
        f"| Missing ages imputed | {age_missing} |",
        f"| Rating median | {rating_median:.4f} |",
        f"| Age median | {age_median:.4f} |",
        f"| Order value Q1 | {q1:.4f} |",
        f"| Order value Q3 | {q3:.4f} |",
        f"| High-value IQR threshold | {upper_bound:.4f} |",
        f"| High-value outliers flagged | {outlier_count} |",
        f"| Remaining missing values | {cleaned.isna().sum().sum()} |",
        f"| Unique order IDs | {cleaned['order_id'].nunique()} |",
        f"| Refund requests retained | {refund_count} |",
        "",
        "### Cleaning decisions",
        "",
        "- Exact duplicate rows were removed to avoid double counting.",
        "- Dates were parsed explicitly using DD-MM-YYYY.",
        "- Restaurant ratings and customer ages were imputed "
        "using their respective medians.",
        "- Median imputation is less sensitive to extreme values "
        "than mean imputation.",
        "- High order values were identified using Q3 + 1.5 x IQR.",
        "- High-value orders were retained and flagged instead "
        "of being deleted.",
        "- The refund target was not modified.",
        "- All raw source files remain unchanged.",
        "- Cleaned data is saved in data/processed/orders_clean.csv.",
        "",
        "### Methodological limitation",
        "",
        "Cleaning statistics were calculated using the complete "
        "deduplicated dataset before the train-test split, as an "
        "assessment simplification. In production, imputation "
        "and outlier thresholds should be fitted using training "
        "data only and reused for validation and inference.",
        "",
        "### Validation result",
        "",
        "All cleaning assertions passed.",
        "",
    ]

    report_path = DOCS_DIR / "data_audit.md"

    existing = report_path.read_text(encoding="utf-8")

    # Prevent duplicate cleaning sections on repeated runs.
    existing = existing.split(
        "\n## 8. Data cleaning and validation"
    )[0].rstrip()

    report_path.write_text(
        existing + "\n\n" + "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print("\nDATA CLEANING COMPLETED")
    print("=" * 50)
    print("Original shape:", raw.shape)
    print("Cleaned shape:", cleaned.shape)
    print("Duplicates removed:", len(raw) - len(deduplicated))
    print("Rating values imputed:", rating_missing)
    print("Age values imputed:", age_missing)
    print("Rating median:", rating_median)
    print("Age median:", age_median)
    print("IQR upper threshold:", upper_bound)
    print("High-value outliers flagged:", outlier_count)
    print("Remaining missing values:", cleaned.isna().sum().sum())
    print("Unique order IDs:", cleaned["order_id"].nunique())
    print("Refund requests retained:", refund_count)
    print("All validation checks passed.")
    print("Cleaned dataset saved:", output_path)
    print("Audit report updated:", report_path)

    return cleaned
