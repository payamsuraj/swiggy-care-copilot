
from pathlib import Path
from datetime import date

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from xgboost import XGBClassifier


ROOT_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"

RANDOM_STATE = 42
TARGET = "refund_requested"

EXCLUDED_COLUMNS = [
    "order_id",
    "customer_id",
    "order_date",
    "city",
    "membership_level",
    "segment_name",
    TARGET,
]


def markdown_table(df):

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


def prepare_model_data():

    df = pd.read_csv(
        PROCESSED_DIR / "orders_model.csv"
    )

    assert len(df) == 4000
    assert df["order_id"].is_unique
    assert df.isna().sum().sum() == 0
    assert set(df[TARGET].unique()) == {0, 1}

    y = df[TARGET].astype(int)

    X = df.drop(
        columns=EXCLUDED_COLUMNS,
        errors="ignore",
    ).copy()

    # Segment is a category, not an ordinal number.

    X["segment"] = X["segment"].astype(str)

    categorical_columns = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    X = pd.get_dummies(
        X,
        columns=categorical_columns,
        dtype=int,
    )

    X = X.astype(float)

    assert TARGET not in X.columns
    assert X.isna().sum().sum() == 0
    assert np.isfinite(X.to_numpy()).all()

    return df, X, y


def get_train_test_data():

    df, X, y = prepare_model_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    assert len(X_train) == 3200
    assert len(X_test) == 800

    assert set(X_train.index).isdisjoint(
        X_test.index
    )

    return df, X_train, X_test, y_train, y_test


def create_models():

    return {

        "Majority baseline": DummyClassifier(
            strategy="most_frequent",
        ),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    penalty="l2",
                    C=1.0,
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            bootstrap=True,
            oob_score=True,
            n_jobs=-1,
        ),

        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.3,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            tree_method="hist",
            n_jobs=2,
            verbosity=0,
        ),
    }


def evaluate_model(model, X, y, threshold=0.5):

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(
            y, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y, predictions, zero_division=0
        ),
        "F1": f1_score(
            y, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y, probabilities),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def run_baseline_training():

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    (
        df,
        X_train,
        X_test,
        y_train,
        y_test,
    ) = get_train_test_data()

    print("\nREFUND RISK BASELINE TRAINING")
    print("=" * 60)

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    print("Training refunds:", int(y_train.sum()))
    print("Testing refunds:", int(y_test.sum()))

    print(
        "Training refund rate:",
        round(y_train.mean() * 100, 4),
    )

    print(
        "Testing refund rate:",
        round(y_test.mean() * 100, 4),
    )

    print("\nMODEL FEATURES")

    for column in X_train.columns:
        print(column)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    models = create_models()

    results = []
    fitted_models = {}
    fold_results = []

    for name, model in models.items():

        print("\nTraining:", name)

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1,
            error_score="raise",
        )

        model.fit(X_train, y_train)

        train_metrics = evaluate_model(
            model,
            X_train,
            y_train,
        )

        test_metrics = evaluate_model(
            model,
            X_test,
            y_test,
        )

        result = {
            "Model": name,
            "Train_ROC_AUC": train_metrics["ROC_AUC"],
            "CV_Mean_ROC_AUC": float(scores.mean()),
            "CV_Std_ROC_AUC": float(scores.std()),
            **test_metrics,
        }

        result["Train_CV_Gap"] = (
            result["Train_ROC_AUC"]
            - result["CV_Mean_ROC_AUC"]
        )

        results.append(result)

        fold_results.append({
            "Model": name,
            **{
                f"Fold_{i + 1}": float(score)
                for i, score in enumerate(scores)
            },
        })

        fitted_models[name] = model

        print("CV ROC-AUC:", round(scores.mean(), 4))
        print("Test accuracy:", round(test_metrics["Accuracy"], 4))
        print("Test precision:", round(test_metrics["Precision"], 4))
        print("Test recall:", round(test_metrics["Recall"], 4))
        print("Test F1:", round(test_metrics["F1"], 4))
        print("Test ROC-AUC:", round(test_metrics["ROC_AUC"], 4))

        print("Confusion matrix:")

        print([
            [test_metrics["TN"], test_metrics["FP"]],
            [test_metrics["FN"], test_metrics["TP"]],
        ])

    results_df = pd.DataFrame(results)
    folds_df = pd.DataFrame(fold_results)

    # Select the best real classifier using training CV,
    # not test-set performance.

    candidates = results_df[
        results_df["Model"] != "Majority baseline"
    ]

    best_row = candidates.loc[
        candidates["CV_Mean_ROC_AUC"].idxmax()
    ]

    best_name = str(best_row["Model"])

    best_model = fitted_models[best_name]

    rf_oob = float(
        fitted_models["Random Forest"].oob_score_
    )

    model_bundle = {
        "version": "v1",
        "model_name": best_name,
        "model": best_model,
        "feature_columns": X_train.columns.tolist(),
        "threshold": 0.5,
        "random_state": RANDOM_STATE,
        "metrics": best_row.to_dict(),
        "training_date": date.today().isoformat(),
    }

    model_path = MODELS_DIR / "model_v1.pkl"

    joblib.dump(model_bundle, model_path)

    # Preserve segmentation results while making
    # repeated baseline runs safe.

    report_path = DOCS_DIR / "modelling_report.md"

    existing_report = (
        report_path.read_text(encoding="utf-8")
        if report_path.exists()
        else "# Part B - Refund Risk Modelling\n"
    )

    start_marker = "<!-- BASELINE_START -->"
    end_marker = "<!-- BASELINE_END -->"

    report_lines = [
        start_marker,
        "",
        "## 2. Baseline refund-risk modelling",
        "",
        "### Dataset and split",
        "",
        f"- Training orders: {len(X_train)}",
        f"- Testing orders: {len(X_test)}",
        f"- Training refund requests: {int(y_train.sum())}",
        f"- Testing refund requests: {int(y_test.sum())}",
        f"- Training refund rate: {y_train.mean()*100:.4f}%",
        f"- Testing refund rate: {y_test.mean()*100:.4f}%",
        f"- Number of model features: {X_train.shape[1]}",
        "- Stratified 80/20 split with random seed 42.",
        "- Five-fold stratified training cross-validation.",
        "- Classification threshold: 0.50.",
        "",
        "Identifiers, the target and redundant raw "
        "categorical columns were excluded.",
        "",
        "Customer segments and remaining categorical "
        "features were one-hot encoded.",
        "",
        "Logistic Regression uses a StandardScaler "
        "inside its pipeline so scaling is fitted "
        "independently within each training fold.",
        "",
        "Random Forest and XGBoost use unscaled features.",
        "",
        "### Majority-class baseline",
        "",
        "The dummy classifier always predicts the most "
        "frequent class. High accuracy alone can be "
        "misleading because refund requests are uncommon.",
        "",
        "### Test-set metrics",
        "",
        markdown_table(
            results_df[
                [
                    "Model",
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1",
                    "ROC_AUC",
                ]
            ]
        ),
        "",
        "### Confusion matrices",
        "",
        markdown_table(
            results_df[
                ["Model", "TN", "FP", "FN", "TP"]
            ]
        ),
        "",
        "Confusion matrix layout: [[TN, FP], [FN, TP]].",
        "",
        "### Cross-validation results",
        "",
        markdown_table(folds_df),
        "",
        markdown_table(
            results_df[
                [
                    "Model",
                    "Train_ROC_AUC",
                    "CV_Mean_ROC_AUC",
                    "CV_Std_ROC_AUC",
                    "Train_CV_Gap",
                ]
            ]
        ),
        "",
        "A large positive train-CV gap may indicate "
        "overfitting. A small gap is not proof that "
        "the model generalizes to production data.",
        "",
        "### Random Forest out-of-bag evaluation",
        "",
        f"Out-of-bag accuracy: {rf_oob:.4f}",
        "",
        "Out-of-bag predictions use trees whose "
        "bootstrap training samples excluded the "
        "corresponding observation.",
        "",
        "### Best untuned model",
        "",
        f"Selected model: **{best_name}**",
        "",
        f"Mean CV ROC-AUC: {best_row['CV_Mean_ROC_AUC']:.4f}",
        f"Test ROC-AUC: {best_row['ROC_AUC']:.4f}",
        f"Test F1: {best_row['F1']:.4f}",
        "",
        "Selection uses mean training cross-validation "
        "ROC-AUC rather than test performance.",
        "",
        "ROC-AUC measures ranking performance across "
        "thresholds and is useful when the positive "
        "class is relatively uncommon.",
        "",
        "### Limitations",
        "",
        "- Cleaning, customer segmentation and category "
        "discovery used the complete dataset before "
        "splitting, as a project simplification.",
        "- Repeated customers can occur across the "
        "training and test partitions.",
        "- A production evaluation should use temporal "
        "or customer-grouped splits and train-only "
        "preprocessing.",
        "- Actual delivery time is available only after "
        "delivery, so this model is intended for "
        "post-delivery support risk assessment.",
        "- Test results describe synthetic data, not "
        "real Swiggy customer performance.",
        "",
        "### Saved artifact",
        "",
        "- models/model_v1.pkl",
        "",
        end_marker,
    ]

    baseline_section = "\n".join(report_lines)

    if (
        start_marker in existing_report
        and end_marker in existing_report
    ):

        before = existing_report.split(
            start_marker, 1
        )[0]

        after = existing_report.split(
            end_marker, 1
        )[1]

        final_report = (
            before + baseline_section + after
        )

    else:

        final_report = (
            existing_report.rstrip()
            + "\n\n"
            + baseline_section
            + "\n"
        )

    report_path.write_text(
        final_report,
        encoding="utf-8",
    )

    registry_path = MODELS_DIR / "model_registry.md"

    registry_lines = [
        "# Model Registry",
        "",
        "## Refund risk model v1",
        "",
        f"- Training date: {date.today().isoformat()}",
        f"- Algorithm: {best_name}",
        "- Training dataset: data/processed/orders_model.csv",
        f"- Training rows: {len(X_train)}",
        f"- Test rows: {len(X_test)}",
        f"- Feature count: {X_train.shape[1]}",
        "- Random seed: 42",
        "- Threshold: 0.50",
        f"- CV ROC-AUC: {best_row['CV_Mean_ROC_AUC']:.4f}",
        f"- CV standard deviation: {best_row['CV_Std_ROC_AUC']:.4f}",
        f"- Test accuracy: {best_row['Accuracy']:.4f}",
        f"- Test precision: {best_row['Precision']:.4f}",
        f"- Test recall: {best_row['Recall']:.4f}",
        f"- Test F1: {best_row['F1']:.4f}",
        f"- Test ROC-AUC: {best_row['ROC_AUC']:.4f}",
        "- Artifact: models/model_v1.pkl",
        "- Status: Untuned baseline",
        "",
        "### Model parameters",
        "",
        "```text",
        repr(best_model.get_params()),
        "```",
        "",
    ]

    registry_path.write_text(
        "\n".join(registry_lines),
        encoding="utf-8",
    )

    print("\nFINAL MODEL COMPARISON")
    print(results_df.to_string(index=False))

    print("\nRANDOM FOREST OOB ACCURACY:", round(rf_oob, 4))

    print("\nBEST UNTUNED MODEL:", best_name)

    print("\nSAVED ARTIFACTS")
    print(model_path)
    print(report_path)
    print(registry_path)

    print("\nBaseline training completed successfully.")

    return results_df


if __name__ == "__main__":
    run_baseline_training()
