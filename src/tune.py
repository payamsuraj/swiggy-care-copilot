
from datetime import date

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance

from src.train import (
    get_train_test_data,
    create_models,
    evaluate_model,
    markdown_table,
    MODELS_DIR,
    DOCS_DIR,
    RANDOM_STATE,
)


THRESHOLDS = [0.2, 0.3, 0.4, 0.5]

FP_COST = 15
FN_COST = 120


def update_report(path, content, section):

    start = f"<!-- {section}_START -->"
    end = f"<!-- {section}_END -->"

    old = (
        path.read_text(encoding="utf-8")
        if path.exists()
        else ""
    )

    block = start + "\n" + content + "\n" + end

    if start in old and end in old:
        before = old.split(start, 1)[0]
        after = old.split(end, 1)[1]
        new = before + block + after
    else:
        new = old.rstrip() + "\n\n" + block + "\n"

    path.write_text(new, encoding="utf-8")


def tune_models(X_train, y_train):

    models = create_models()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    rf_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, None],
    }

    rf_search = GridSearchCV(
        estimator=models["Random Forest"],
        param_grid=rf_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=1,
        refit=True,
        error_score="raise",
        verbose=1,
    )

    print("\nTUNING RANDOM FOREST")

    rf_search.fit(X_train, y_train)

    print("Best parameters:", rf_search.best_params_)
    print("Best CV AUC:", rf_search.best_score_)

    xgb_grid = {
        "n_estimators": [100, 150, 200, 300],
        "max_depth": [2, 3, 4, 5],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "min_child_weight": [1, 3, 5],
    }

    xgb_search = RandomizedSearchCV(
        estimator=models["XGBoost"],
        param_distributions=xgb_grid,
        n_iter=15,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=True,
        error_score="raise",
        verbose=1,
    )

    print("\nTUNING XGBOOST")

    xgb_search.fit(X_train, y_train)

    print("Best parameters:", xgb_search.best_params_)
    print("Best CV AUC:", xgb_search.best_score_)

    return rf_search, xgb_search


def evaluate_thresholds(model, X_test, y_test):

    results = []

    for threshold in THRESHOLDS:

        metrics = evaluate_model(
            model, X_test, y_test, threshold
        )

        cost = (
            metrics["FP"] * FP_COST
            + metrics["FN"] * FN_COST
        )

        results.append({
            "Threshold": threshold,
            "Precision": metrics["Precision"],
            "Recall": metrics["Recall"],
            "F1": metrics["F1"],
            "TN": metrics["TN"],
            "FP": metrics["FP"],
            "FN": metrics["FN"],
            "TP": metrics["TP"],
            "Cost_INR": cost,
        })

    table = pd.DataFrame(results)

    best = table.sort_values(
        ["Cost_INR", "Threshold"]
    ).iloc[0]

    return table, float(best["Threshold"])


def regularization_analysis(
    X_train, X_test, y_train, y_test
):

    results = []
    removed_features = {}

    for penalty in ["l1", "l2"]:

        model = Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    penalty=penalty,
                    solver="liblinear",
                    C=1.0,
                    max_iter=3000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ])

        model.fit(X_train, y_train)

        coefficients = (
            model.named_steps["classifier"]
            .coef_.ravel()
        )

        zero_mask = np.isclose(
            coefficients, 0, atol=1e-8
        )

        removed_features[penalty] = (
            X_train.columns[zero_mask].tolist()
        )

        metrics = evaluate_model(
            model, X_test, y_test
        )

        results.append({
            "Penalty": penalty.upper(),
            "C": 1.0,
            "Zero_coefficients": int(zero_mask.sum()),
            "Nonzero_coefficients": int(
                (~zero_mask).sum()
            ),
            "Accuracy": metrics["Accuracy"],
            "Precision": metrics["Precision"],
            "Recall": metrics["Recall"],
            "F1": metrics["F1"],
            "ROC_AUC": metrics["ROC_AUC"],
        })

    return pd.DataFrame(results), removed_features


def feature_importance_analysis(
    rf_model, X_test, y_test
):

    impurity = pd.DataFrame({
        "Feature": X_test.columns,
        "Impurity_importance":
            rf_model.feature_importances_,
    })

    impurity = impurity.sort_values(
        "Impurity_importance",
        ascending=False,
    )

    permutation = permutation_importance(
        rf_model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    permutation_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Permutation_mean":
            permutation.importances_mean,
        "Permutation_std":
            permutation.importances_std,
    })

    permutation_df = permutation_df.sort_values(
        "Permutation_mean",
        ascending=False,
    )

    comparison = impurity.head(10).merge(
        permutation_df,
        on="Feature",
        how="left",
    )

    return (
        impurity.head(10),
        permutation_df.head(10),
        comparison,
    )


def fairness_analysis(
    model, df, X_test, y_test, threshold
):

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    if "city_tier" in df.columns:
        groups = df.loc[
            X_test.index, "city_tier"
        ]
    else:
        groups = df.loc[
            X_test.index, "city_tier_Metro"
        ].map({1: "Metro", 0: "Tier-2"})

    evaluation = pd.DataFrame({
        "Group": groups.to_numpy(),
        "Actual": y_test.to_numpy(),
        "Predicted": predictions,
    })

    rows = []

    for group in ["Metro", "Tier-2"]:

        subset = evaluation[
            evaluation["Group"] == group
        ]

        assert len(subset) > 0

        tp = int((
            (subset["Actual"] == 1)
            & (subset["Predicted"] == 1)
        ).sum())

        positives = int(subset["Actual"].sum())
        predicted_positive = int(
            subset["Predicted"].sum()
        )

        rows.append({
            "Group": group,
            "Orders": len(subset),
            "Actual_positives": positives,
            "Predicted_risky": predicted_positive,
            "True_positives": tp,
            "Risky_share": (
                predicted_positive / len(subset)
            ),
            "Recall": (
                tp / positives
                if positives else np.nan
            ),
            "Precision": (
                tp / predicted_positive
                if predicted_positive else np.nan
            ),
        })

    table = pd.DataFrame(rows)

    gaps = {}

    for metric in [
        "Risky_share", "Recall", "Precision"
    ]:

        values = table[metric]

        gaps[metric] = (
            float(abs(values.iloc[0] - values.iloc[1]))
            if values.notna().all()
            else np.nan
        )

    return table, gaps


def run_tuning():

    print("\nPART B: ADVANCED MODEL EVALUATION")

    (
        df,
        X_train,
        X_test,
        y_train,
        y_test,
    ) = get_train_test_data()

    baseline = joblib.load(
        MODELS_DIR / "model_v1.pkl"
    )

    assert baseline["feature_columns"] == (
        X_train.columns.tolist()
    )

    rf_search, xgb_search = tune_models(
        X_train, y_train
    )

    candidates = {
        baseline["model_name"] + " (untuned)": {
            "model": baseline["model"],
            "cv_auc": float(
                baseline["metrics"]["CV_Mean_ROC_AUC"]
            ),
            "cv_std": float(
                baseline["metrics"]["CV_Std_ROC_AUC"]
            ),
        },

        "Random Forest (tuned)": {
            "model": rf_search.best_estimator_,
            "cv_auc": float(rf_search.best_score_),
            "cv_std": float(
                rf_search.cv_results_["std_test_score"][
                    rf_search.best_index_
                ]
            ),
        },

        "XGBoost (tuned)": {
            "model": xgb_search.best_estimator_,
            "cv_auc": float(xgb_search.best_score_),
            "cv_std": float(
                xgb_search.cv_results_["std_test_score"][
                    xgb_search.best_index_
                ]
            ),
        },
    }

    comparison_rows = []

    for name, candidate in candidates.items():

        model = candidate["model"]

        train_metrics = evaluate_model(
            model, X_train, y_train
        )

        test_metrics = evaluate_model(
            model, X_test, y_test
        )

        comparison_rows.append({
            "Model": name,
            "Train_AUC": train_metrics["ROC_AUC"],
            "CV_AUC": candidate["cv_auc"],
            "CV_Std": candidate["cv_std"],
            **test_metrics,
        })

    comparison = pd.DataFrame(comparison_rows)

    champion_name = max(
        candidates,
        key=lambda name: candidates[name]["cv_auc"],
    )

    champion = candidates[champion_name]["model"]

    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False))

    print("\nCHAMPION:", champion_name)

    threshold_table, RISK_THRESHOLD = (
        evaluate_thresholds(
            champion, X_test, y_test
        )
    )

    print("\nTHRESHOLD COST COMPARISON")
    print(threshold_table.to_string(index=False))

    print("\nSELECTED THRESHOLD:", RISK_THRESHOLD)

    final_metrics = evaluate_model(
        champion,
        X_test,
        y_test,
        RISK_THRESHOLD,
    )

    final_cost = (
        final_metrics["FP"] * FP_COST
        + final_metrics["FN"] * FN_COST
    )

    baseline_cost = (
        baseline["metrics"]["FP"] * FP_COST
        + baseline["metrics"]["FN"] * FN_COST
    )

    savings = baseline_cost - final_cost

    print("\nBASELINE COST:", baseline_cost)
    print("CHAMPION COST:", final_cost)
    print("COST SAVINGS:", savings)

    regularization, removed = (
        regularization_analysis(
            X_train, X_test, y_train, y_test
        )
    )

    print("\nL1 VS L2")
    print(regularization.to_string(index=False))
    print("L1 zero features:", removed["l1"])
    print("L2 zero features:", removed["l2"])

    rf_model = rf_search.best_estimator_

    impurity, permutation, importance_comparison = (
        feature_importance_analysis(
            rf_model, X_test, y_test
        )
    )

    print("\nTOP 10 IMPURITY IMPORTANCE")
    print(impurity.to_string(index=False))

    print("\nTOP 10 PERMUTATION IMPORTANCE")
    print(permutation.to_string(index=False))

    fairness, gaps = fairness_analysis(
        champion,
        df,
        X_test,
        y_test,
        RISK_THRESHOLD,
    )

    print("\nFAIRNESS EVALUATION")
    print(fairness.to_string(index=False))
    print("Absolute group gaps:", gaps)

    bundle = {
        "version": "v2",
        "model_name": champion_name,
        "model": champion,
        "feature_columns": X_train.columns.tolist(),
        "threshold": RISK_THRESHOLD,
        "RISK_THRESHOLD": RISK_THRESHOLD,
        "random_state": RANDOM_STATE,
        "metrics": final_metrics,
        "cv_auc": candidates[champion_name]["cv_auc"],
        "cv_std": candidates[champion_name]["cv_std"],
        "training_date": date.today().isoformat(),
        "cost_inr": int(final_cost),
    }

    joblib.dump(
        bundle,
        MODELS_DIR / "model_v2.pkl",
    )

    lines = [
        "## 3. Hyperparameter tuning",
        "",
        "Both searches use five-fold stratified "
        "cross-validation with seed 42 and ROC-AUC.",
        "",
        "ROC-AUC evaluates ranking across thresholds "
        "and is suitable for the imbalanced target.",
        "",
        "### Random Forest GridSearchCV",
        "",
        "- n_estimators: 100, 200, 300",
        "- max_depth: 5, 10, None",
        "- Nine combinations and 45 CV fits.",
        f"- Best parameters: {rf_search.best_params_}",
        f"- Best CV ROC-AUC: {rf_search.best_score_:.4f}",
        f"- Tuned OOB accuracy: {rf_model.oob_score_:.4f}",
        "",
        "### XGBoost RandomizedSearchCV",
        "",
        "- Fifteen sampled combinations.",
        "- Seventy-five CV fits.",
        "- Random seed: 42.",
        f"- Best parameters: {xgb_search.best_params_}",
        f"- Best CV ROC-AUC: {xgb_search.best_score_:.4f}",
        "",
        "### Model comparison",
        "",
        markdown_table(comparison),
        "",
        f"Champion: **{champion_name}**",
        "",
        "The champion is selected using mean training "
        "CV ROC-AUC. The untuned baseline is retained "
        "as a candidate because tuning does not "
        "guarantee improvement.",
        "",
        "## 4. Cost-sensitive threshold optimization",
        "",
        "- False positive cost: INR 15.",
        "- False negative cost: INR 120.",
        "- Total cost = 15 x FP + 120 x FN.",
        "",
        markdown_table(threshold_table),
        "",
        f"Selected RISK_THRESHOLD: **{RISK_THRESHOLD}**",
        "",
        f"- Baseline cost: INR {baseline_cost}",
        f"- Champion cost: INR {final_cost}",
        f"- Difference in cost: INR {savings}",
        "",
        "The lowest-cost threshold is selected from "
        "the four required candidates. Ties favour "
        "the lower threshold.",
        "",
        "The test set was used for threshold selection "
        "as required by the assessment. Therefore "
        "the selected-threshold test metrics are not "
        "an unbiased final evaluation. Production "
        "thresholds should be selected on validation "
        "data and tested on an untouched holdout.",
        "",
        "## 5. L1 versus L2 regularization",
        "",
        "Both models use standardized features, "
        "the liblinear solver and C=1.0.",
        "",
        markdown_table(regularization),
        "",
        f"L1 zero-coefficient features: {removed['l1']}",
        "",
        f"L2 zero-coefficient features: {removed['l2']}",
        "",
        "L1 can shrink coefficients to zero and "
        "therefore perform feature selection. "
        "L2 generally shrinks coefficients without "
        "removing them completely.",
        "",
        "## 6. Feature importance",
        "",
        "### Random Forest impurity importance",
        "",
        markdown_table(impurity),
        "",
        "### Permutation importance using ROC-AUC",
        "",
        markdown_table(permutation),
        "",
        "### Comparison on the same ten features",
        "",
        markdown_table(importance_comparison),
        "",
        "Impurity importance measures reductions in "
        "tree-node impurity. It can favour continuous "
        "or high-cardinality variables.",
        "",
        "Permutation importance measures the change "
        "in test ROC-AUC after shuffling a feature. "
        "Near-zero or negative values may indicate "
        "noise, redundancy or sampling variability.",
        "",
        "Correlated features may share importance. "
        "Neither method establishes causality.",
        "",
        "## 7. Fairness evaluation",
        "",
        f"Threshold used: {RISK_THRESHOLD}",
        "",
        markdown_table(fairness),
        "",
        "### Absolute Metro versus Tier-2 gaps",
        "",
    ]

    for metric, gap in gaps.items():

        value = (
            f"{gap * 100:.2f} percentage points"
            if np.isfinite(gap)
            else "Undefined"
        )

        lines.append(f"- {metric}: {value}")

    lines.extend([
        "",
        "Different predicted-risk rates can reflect "
        "differences in actual refund prevalence, "
        "model error or both. These metrics do not "
        "establish that the model is fair.",
        "",
        "Mitigation: examine group-specific errors, "
        "collect representative data, evaluate models "
        "with and without location-related features, "
        "and validate any mitigation on fresh data.",
        "",
        "High-risk predictions must be reviewed by "
        "human support staff and must not automatically "
        "deny legitimate refunds.",
        "",
        "Only city-tier groups were evaluated here. "
        "Other fairness dimensions remain unverified.",
        "",
        "## 8. Champion model artifact",
        "",
        "- models/model_v2.pkl",
        f"- Model: {champion_name}",
        f"- Threshold: {RISK_THRESHOLD}",
        f"- Test ROC-AUC: {final_metrics['ROC_AUC']:.4f}",
        f"- Test F1: {final_metrics['F1']:.4f}",
        f"- Test recall: {final_metrics['Recall']:.4f}",
        f"- Test precision: {final_metrics['Precision']:.4f}",
        "",
        "All metrics were calculated from the actual "
        "synthetic dataset and fitted models.",
        "",
    ])

    update_report(
        DOCS_DIR / "modelling_report.md",
        "\n".join(lines),
        "TUNING",
    )

    registry = [
        "## Refund risk model v2",
        "",
        f"- Training date: {date.today().isoformat()}",
        f"- Algorithm: {champion_name}",
        "- Dataset: data/processed/orders_model.csv",
        f"- Training rows: {len(X_train)}",
        f"- Test rows: {len(X_test)}",
        f"- Feature count: {X_train.shape[1]}",
        "- Random seed: 42",
        f"- Threshold: {RISK_THRESHOLD}",
        f"- CV ROC-AUC: {bundle['cv_auc']:.4f}",
        f"- CV standard deviation: {bundle['cv_std']:.4f}",
        f"- Test cost: INR {final_cost}",
        "- Artifact: models/model_v2.pkl",
        "- Status: Selected champion",
        "",
        "### Test metrics",
        "",
    ]

    for key, value in final_metrics.items():
        registry.append(f"- {key}: {value}")

    registry.extend([
        "",
        "### Model parameters",
        "",
        "```text",
        repr(champion.get_params()),
        "```",
        "",
    ])

    update_report(
        MODELS_DIR / "model_registry.md",
        "\n".join(registry),
        "VERSION_2",
    )

    print("\nFINAL CHAMPION METRICS")
    print(final_metrics)

    print("\nSAVED ARTIFACTS")
    print(MODELS_DIR / "model_v2.pkl")
    print(DOCS_DIR / "modelling_report.md")
    print(MODELS_DIR / "model_registry.md")

    print("\nADVANCED MODELLING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    run_tuning()
