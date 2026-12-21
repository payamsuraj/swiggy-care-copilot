
import pandas as pd

from src.data import read_orders, DOCS_DIR


EDA_COLUMNS = [
    "order_value_inr",
    "delivery_distance_km",
    "actual_delivery_min",
    "restaurant_rating",
]


def markdown_table(df):
    """Convert a DataFrame to Markdown without extra dependencies."""
    headers = [str(col) for col in df.columns]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in df.itertuples(index=False, name=None):
        values = []

        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))

        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def five_number_summary(df):
    """Calculate minimum, Q1, median, Q3 and maximum."""
    records = []

    for col in EDA_COLUMNS:
        values = df[col].dropna()

        records.append({
            "Variable": col,
            "Minimum": values.min(),
            "Q1": values.quantile(0.25),
            "Median": values.median(),
            "Q3": values.quantile(0.75),
            "Maximum": values.max(),
        })

    return pd.DataFrame(records)


def skewness_analysis(df):
    """Measure distribution asymmetry."""
    records = []

    for col in EDA_COLUMNS:
        skew = df[col].skew()

        if skew > 1:
            interpretation = "Highly right-skewed"
        elif skew > 0.5:
            interpretation = "Moderately right-skewed"
        elif skew < -1:
            interpretation = "Highly left-skewed"
        elif skew < -0.5:
            interpretation = "Moderately left-skewed"
        else:
            interpretation = "Approximately symmetric"

        records.append({
            "Variable": col,
            "Skewness": skew,
            "Interpretation": interpretation,
        })

    return pd.DataFrame(records)


def iqr_analysis(df):
    """Identify outliers using the 1.5 x IQR rule."""
    records = []

    for col in EDA_COLUMNS:
        values = df[col].dropna()

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        low_count = int((values < lower).sum())
        high_count = int((values > upper).sum())
        total = low_count + high_count

        records.append({
            "Variable": col,
            "IQR": iqr,
            "Lower bound": lower,
            "Upper bound": upper,
            "Lower outliers": low_count,
            "Upper outliers": high_count,
            "Total outliers": total,
            "Outlier percent": total / len(values) * 100,
        })

    return pd.DataFrame(records)


def refund_correlations(df):
    """Calculate Pearson correlations with the target."""
    numeric = df.select_dtypes(include="number")

    correlations = (
        numeric.corr()["refund_requested"]
        .drop("refund_requested")
        .dropna()
    )

    result = correlations.rename(
        "Correlation"
    ).reset_index()

    result.columns = ["Variable", "Correlation"]

    result["Absolute correlation"] = (
        result["Correlation"].abs()
    )

    return result.sort_values(
        "Absolute correlation",
        ascending=False
    ).reset_index(drop=True)


def group_refund_rates(df, column):
    """Calculate order counts and refund rates by category."""
    result = (
        df.groupby(column, observed=True)
        ["refund_requested"]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )

    result.columns = [
        column,
        "Orders",
        "Refund requests",
        "Refund rate",
    ]

    result["Refund rate percent"] = (
        result.pop("Refund rate") * 100
    )

    return result.sort_values(
        "Refund rate percent",
        ascending=False
    ).reset_index(drop=True)


def run_eda():
    raw = read_orders()

    # Remove exact duplicates for unbiased order-level analysis.
    df = raw.drop_duplicates().copy()

    summary = five_number_summary(df)
    skewness = skewness_analysis(df)
    outliers = iqr_analysis(df)
    correlations = refund_correlations(df)

    lines = [
        "# Part A - Exploratory Data Analysis",
        "",
        "## 1. Analysis methodology",
        "",
        f"- Raw rows: {len(raw)}",
        f"- Exact duplicates removed: {len(raw) - len(df)}",
        f"- Orders analysed: {len(df)}",
        "- Missing values are excluded from individual statistics.",
        "- Raw datasets are not modified.",
        "- EDA is descriptive and uses the full deduplicated dataset.",
        "",
        "## 2. Five-number summaries",
        "",
        markdown_table(summary),
        "",
        "The median represents the central observation, while Q1 "
        "and Q3 describe the middle 50 percent of observations.",
        "",
        "## 3. Skewness analysis",
        "",
        markdown_table(skewness),
        "",
        "Positive skewness indicates a longer right tail. "
        "Negative skewness indicates a longer left tail.",
        "",
        "## 4. IQR outlier detection",
        "",
        "IQR = Q3 - Q1.",
        "",
        "Lower bound = Q1 - 1.5 x IQR.",
        "",
        "Upper bound = Q3 + 1.5 x IQR.",
        "",
        markdown_table(outliers),
        "",
        "High order values will be flagged rather than deleted, "
        "because unusual orders may contain useful risk information.",
        "",
        "## 5. Correlation with refund requests",
        "",
        markdown_table(correlations),
        "",
        "Pearson correlation measures linear association. "
        "Correlation does not establish causation.",
        "",
        "## 6. Group-wise refund rates",
        "",
    ]

    for column in ["city_tier", "payment_mode", "weather"]:
        rates = group_refund_rates(df, column)

        lines.extend([
            f"### Refund rates by {column}",
            "",
            markdown_table(rates),
            "",
        ])

        highest = rates.iloc[0]
        lowest = rates.iloc[-1]

        lines.extend([
            f"The highest observed refund rate is for "
            f"{highest[column]} "
            f"({highest['Refund rate percent']:.2f}%).",
            "",
            f"The lowest observed refund rate is for "
            f"{lowest[column]} "
            f"({lowest['Refund rate percent']:.2f}%).",
            "",
            "These are descriptive comparisons and do not "
            "prove that the category causes refunds.",
            "",
        ])

    refund_count = int(df["refund_requested"].sum())
    refund_rate = df["refund_requested"].mean() * 100

    strongest = correlations.iloc[0]
    value_outliers = outliers.loc[
        outliers["Variable"] == "order_value_inr"
    ].iloc[0]

    lines.extend([
        "## 7. Key findings",
        "",
        f"- Refund requests: {refund_count} out of {len(df)} orders.",
        f"- Overall refund rate: {refund_rate:.3f}%.",
        f"- Strongest absolute numerical correlation: "
        f"{strongest['Variable']} "
        f"({strongest['Correlation']:.4f}).",
        f"- Order value IQR outliers: "
        f"{int(value_outliers['Total outliers'])}.",
        "- Class imbalance requires metrics beyond accuracy.",
        "- Missing ratings and ages require documented imputation.",
        "- Delivery delays should be investigated through "
        "engineered features.",
        "",
        "## 8. Limitations",
        "",
        "- The dataset is synthetic and may not represent real users.",
        "- IQR flags statistical extremes, not confirmed errors.",
        "- Group comparisons do not control for confounding factors.",
        "- Full-dataset EDA is an assessment simplification.",
        "",
        "All numerical findings were calculated from the "
        "generated dataset.",
    ])

    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    report = DOCS_DIR / "eda_findings.md"

    report.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print("\nFIVE-NUMBER SUMMARY")
    print(summary.to_string(index=False))

    print("\nSKEWNESS")
    print(skewness.to_string(index=False))

    print("\nIQR OUTLIERS")
    print(outliers.to_string(index=False))

    print("\nREFUND CORRELATIONS")
    print(correlations.to_string(index=False))

    for column in ["city_tier", "payment_mode", "weather"]:
        print(f"\nREFUND RATES BY {column.upper()}")
        print(
            group_refund_rates(df, column)
            .to_string(index=False)
        )

    print("\nRefund requests:", refund_count)
    print(f"Overall refund rate: {refund_rate:.3f}%")
    print("\nEDA report saved:", report)


if __name__ == "__main__":
    run_eda()
