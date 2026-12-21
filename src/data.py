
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
