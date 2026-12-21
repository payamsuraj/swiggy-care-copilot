
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.text import preprocess_text


ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"

RANDOM_STATE = 42


def load_ticket_split():
    """Return a reproducible stratified ticket split."""

    tickets = pd.read_csv(
        PROCESSED_DIR / "tickets_clean.csv"
    )

    train, test = train_test_split(
        tickets,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=tickets["category"],
    )

    return (
        train.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def dataframe_to_markdown(df):
    """Convert a DataFrame into a Markdown table."""

    columns = [str(c) for c in df.columns]

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(
            ["---"] * len(columns)
        ) + " |",
    ]

    for row in df.itertuples(
        index=False, name=None
    ):
        values = [
            str(value).replace("|", "/")
            for value in row
        ]

        lines.append(
            "| " + " | ".join(values) + " |"
        )

    return "\n".join(lines)


def train_tfidf_classifier():

    print("\nPART C: TF-IDF CLASSIFIER")

    train, test = load_ticket_split()

    X_train = train["cleaned_text"]
    y_train = train["category"]

    X_test = test["cleaned_text"]
    y_test = test["category"]

    print("Training tickets:", len(train))
    print("Testing tickets:", len(test))

    print("\nTraining class distribution:")
    print(y_train.value_counts())

    print("\nTesting class distribution:")
    print(y_test.value_counts())

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    # Fit vocabulary and classifier on training data only.
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)

    labels = sorted(y_test.unique())

    accuracy = accuracy_score(
        y_test, predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
    )

    print("\nTEST RESULTS")

    print(f"Accuracy: {accuracy:.6f}")
    print(f"Macro F1: {macro_f1:.6f}")

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=labels,
            zero_division=0,
        )
    )

    report_dict = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    class_metrics = pd.DataFrame(
        report_dict
    ).T.loc[labels].reset_index()

    class_metrics = class_metrics.rename(
        columns={"index": "category"}
    ).round(6)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    )

    print("\nConfusion matrix:")
    print(matrix_df.to_string())

    results = test[
        ["ticket_id", "ticket_text", "category"]
    ].copy()

    results["predicted_category"] = predictions

    results["confidence"] = probabilities.max(
        axis=1
    )

    results["correct"] = (
        results["category"]
        == results["predicted_category"]
    )

    mistakes = results[
        ~results["correct"]
    ]

    print("\nMisclassified tickets:", len(mistakes))

    if not mistakes.empty:
        print(
            mistakes.head(5).to_string(
                index=False
            )
        )

    bundle = {
        "version": "v1",
        "model_name": "TF-IDF Logistic Regression",
        "model": model,
        "classes": list(model.classes_),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "random_state": RANDOM_STATE,
        "training_tickets": len(train),
        "testing_tickets": len(test),
        "test_ticket_ids": test[
            "ticket_id"
        ].tolist(),
    }

    MODELS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    model_path = (
        MODELS_DIR / "ticket_tfidf_v1.pkl"
    )

    joblib.dump(bundle, model_path)

    results.to_csv(
        PROCESSED_DIR / "ticket_tfidf_predictions.csv",
        index=False,
    )

    split_manifest = pd.concat([
        train[["ticket_id"]].assign(split="train"),
        test[["ticket_id"]].assign(split="test"),
    ])

    split_manifest.to_csv(
        PROCESSED_DIR / "ticket_split.csv",
        index=False,
    )

    vocabulary_size = len(
        model.named_steps["tfidf"].vocabulary_
    )

    report = [
        "## TF-IDF logistic regression classifier",
        "",
        "### Experimental setup",
        "",
        "- Stratified 80/20 train-test split.",
        "- Random seed: 42.",
        f"- Training tickets: {len(train)}.",
        f"- Testing tickets: {len(test)}.",
        "- TF-IDF uses unigrams and bigrams.",
        "- Vocabulary fitted on training data only.",
        "- Logistic regression with C=1.0.",
        f"- Training vocabulary: {vocabulary_size}.",
        "",
        "### Test performance",
        "",
        f"- Accuracy: {accuracy:.6f}",
        f"- Macro F1: {macro_f1:.6f}",
        "- Required macro F1: 0.85",
        f"- Target achieved: {macro_f1 >= 0.85}",
        "",
        "### Per-class metrics",
        "",
        dataframe_to_markdown(class_metrics),
        "",
        "### Confusion matrix",
        "",
        "Rows represent actual categories. "
        "Columns represent predicted categories.",
        "",
        dataframe_to_markdown(
            matrix_df.rename_axis(
                "actual_category"
            ).reset_index()
        ),
        "",
        "### Misclassified examples",
        "",
        f"Total incorrect predictions: {len(mistakes)}.",
        "",
    ]

    if mistakes.empty:
        report.append(
            "No misclassifications were observed "
            "on this test split."
        )
    else:
        report.append(
            dataframe_to_markdown(
                mistakes.head(5).round(6)
            )
        )

    report.extend([
        "",
        "The dataset contains synthetic complaints. "
        "Repeated templates may make classification "
        "easier than real customer support messages.",
        "",
        "The same ticket split will be used for "
        "the MiniLM and PyTorch classifier.",
        "",
        "Classifier confidence is a model probability "
        "and is not guaranteed to be calibrated.",
        "",
    ])

    report_path = DOCS_DIR / "text_report.md"

    previous = report_path.read_text(
        encoding="utf-8"
    )

    start = "<!-- TFIDF_START -->"
    end = "<!-- TFIDF_END -->"

    section = (
        start + "\n"
        + "\n".join(report)
        + "\n" + end
    )

    if start in previous and end in previous:
        before = previous.split(start, 1)[0]
        after = previous.split(end, 1)[1]

        updated = before + section + after
    else:
        updated = (
            previous.rstrip()
            + "\n\n"
            + section
            + "\n"
        )

    report_path.write_text(
        updated,
        encoding="utf-8",
    )

    sample = "My food arrived very late"

    sample_prediction = model.predict([
        preprocess_text(sample)
    ])[0]

    sample_confidence = model.predict_proba([
        preprocess_text(sample)
    ])[0].max()

    print("\nSAMPLE PREDICTION")
    print("Complaint:", sample)
    print("Category:", sample_prediction)
    print("Confidence:", float(sample_confidence))

    print("\nModel saved:", model_path)
    print("Report updated:", report_path)
    print("Macro F1 target achieved:", macro_f1 >= 0.85)

    return bundle


if __name__ == "__main__":
    train_tfidf_classifier()
