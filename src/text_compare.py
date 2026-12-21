
from pathlib import Path

import pandas as pd

from sklearn.metrics import f1_score
from src.text import classify_ticket
from src.text_train import dataframe_to_markdown


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
DOCS = ROOT / "docs"


def compare_models():

    tfidf = pd.read_csv(
        DATA / "ticket_tfidf_predictions.csv"
    )

    mlp = pd.read_csv(
        DATA / "ticket_mlp_predictions.csv"
    )

    assert len(tfidf) == len(mlp) == 180
    assert tfidf["ticket_id"].is_unique
    assert mlp["ticket_id"].is_unique
    assert set(tfidf["ticket_id"]) == set(mlp["ticket_id"])

    merged = tfidf.merge(
        mlp,
        on="ticket_id",
        suffixes=("_tfidf", "_mlp"),
        validate="one_to_one",
    )

    assert (
        merged["category_tfidf"]
        == merged["category_mlp"]
    ).all()

    actual = merged["category_tfidf"]

    labels = sorted(actual.unique())

    tfidf_f1 = f1_score(
        actual,
        merged["predicted_category_tfidf"],
        average=None,
        labels=labels,
    )

    mlp_f1 = f1_score(
        actual,
        merged["predicted_category_mlp"],
        average=None,
        labels=labels,
    )

    comparison = pd.DataFrame({
        "Category": labels,
        "TF-IDF F1": tfidf_f1,
        "MLP F1": mlp_f1,
        "MLP improvement": mlp_f1 - tfidf_f1,
    }).round(6)

    print("\nPER-CLASS F1 COMPARISON")
    print(comparison.to_string(index=False))

    tfidf_macro = float(tfidf_f1.mean())
    mlp_macro = float(mlp_f1.mean())

    print("\nTF-IDF Macro F1:", tfidf_macro)
    print("MLP Macro F1:", mlp_macro)

    mlp_errors = merged[
        merged["predicted_category_mlp"] != actual
    ]

    tfidf_errors = merged[
        merged["predicted_category_tfidf"] != actual
    ]

    if mlp_macro >= tfidf_macro:
        winner = "MiniLM PyTorch MLP"
        first = mlp_errors
        second = tfidf_errors
    else:
        winner = "TF-IDF Logistic Regression"
        first = tfidf_errors
        second = mlp_errors

    selected = pd.concat(
        [first, second],
        ignore_index=True,
    ).drop_duplicates(
        subset=["ticket_id"]
    ).head(5)

    error_table = selected[[
        "ticket_id",
        "ticket_text_tfidf",
        "category_tfidf",
        "predicted_category_tfidf",
        "predicted_category_mlp",
        "confidence_tfidf",
        "confidence_mlp",
    ]].copy()

    error_table.columns = [
        "Ticket ID",
        "Ticket text",
        "Actual",
        "TF-IDF prediction",
        "MLP prediction",
        "TF-IDF confidence",
        "MLP confidence",
    ]

    error_table = error_table.round(6)

    print("\nMISCLASSIFIED EXAMPLES")
    print(error_table.to_string(index=False))

    print("\nSELECTED MODEL:", winner)

    queries = [
        ("My food arrived very late", "late_delivery"),
        ("My order is missing two items", "wrong_or_missing_item"),
        ("Money deducted but payment failed", "payment_failure"),
        ("Where is my refund", "refund_status"),
        ("The food was cold and spoiled", "food_quality"),
        ("I cannot log into my account", "app_or_account"),
    ]

    smoke_results = []

    for query, expected in queries:

        result = classify_ticket(query)

        smoke_results.append({
            "Query": query,
            "Expected": expected,
            "Predicted": result["category"],
            "Confidence": round(result["confidence"], 6),
            "Passed": result["category"] == expected,
        })

    smoke = pd.DataFrame(smoke_results)

    print("\nCLASSIFIER SMOKE TESTS")
    print(smoke.to_string(index=False))

    report = [
        "## Final classifier comparison",
        "",
        f"- TF-IDF macro F1: {tfidf_macro:.6f}",
        f"- MiniLM MLP macro F1: {mlp_macro:.6f}",
        f"- TF-IDF errors: {len(tfidf_errors)}",
        f"- MLP errors: {len(mlp_errors)}",
        f"- Selected model: {winner}",
        "",
        "### Per-category performance",
        "",
        dataframe_to_markdown(comparison),
        "",
        "### Five distinct misclassified tickets",
        "",
        "Errors from the better model are selected first.",
        "Remaining examples come from the other model.",
        "",
        dataframe_to_markdown(error_table),
        "",
        "### Error analysis",
        "",
    ]

    for _, row in error_table.iterrows():

        wrong = []

        if row["TF-IDF prediction"] != row["Actual"]:
            wrong.append(
                "TF-IDF confused the ticket with "
                + row["TF-IDF prediction"]
            )

        if row["MLP prediction"] != row["Actual"]:
            wrong.append(
                "MLP confused the ticket with "
                + row["MLP prediction"]
            )

        report.append(
            f"- {row['Ticket ID']}: Actual category "
            f"is {row['Actual']}. "
            + "; ".join(wrong)
            + "."
        )

    report.extend([
        "",
        "Possible causes include overlapping complaint vocabulary, "
        "multiple intents in one ticket and ambiguous wording. "
        "These are hypotheses rather than proven causal explanations.",
        "",
        "### Routing decision",
        "",
        f"{winner} achieved the higher macro F1 on the shared test split.",
        "The deployed classifier uses MiniLM and the trained MLP.",
        "The encoder and classifier are cached to avoid repeated loading.",
        "Model selection used the test split, which may introduce "
        "optimistic selection bias.",
        "Synthetic ticket templates may not represent real complaints.",
        "Confidence scores are not calibrated guarantees of correctness.",
        "Ambiguous or consequential tickets should receive human review.",
        "",
        "### Inference validation",
        "",
        dataframe_to_markdown(smoke),
        "",
    ])

    path = DOCS / "text_report.md"

    previous = path.read_text(encoding="utf-8")

    start = "<!-- FINAL_COMPARISON_START -->"
    end = "<!-- FINAL_COMPARISON_END -->"

    section = (
        start + "\n"
        + "\n".join(report)
        + "\n" + end
    )

    if start in previous and end in previous:
        previous = (
            previous.split(start, 1)[0]
            + section
            + previous.split(end, 1)[1]
        )
    else:
        previous = previous.rstrip() + "\n\n" + section

    path.write_text(previous, encoding="utf-8")

    print("\nReport updated:", path)


if __name__ == "__main__":
    compare_models()
