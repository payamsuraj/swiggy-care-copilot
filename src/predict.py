
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.features import build_features


ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"


@lru_cache(maxsize=2)
def load_model(version="v2"):
    """Load a saved refund-risk model."""

    if version not in ("v1", "v2"):
        raise ValueError("Version must be v1 or v2.")

    path = MODELS_DIR / f"model_{version}.pkl"

    if not path.exists():
        raise FileNotFoundError(path)

    return joblib.load(path)


@lru_cache(maxsize=1)
def load_segmenter():
    """Load the trained customer segmenter."""

    return joblib.load(MODELS_DIR / "segmenter.pkl")


def get_customer_segments(df):
    """Look up known customers and cluster new customers."""

    bundle = load_segmenter()
    lookup = bundle["customer_lookup"]

    segments = df["customer_id"].map(lookup)

    unknown = segments.isna()

    if unknown.any():
        values = df.loc[unknown, bundle["features"]]

        scaled = bundle["scaler"].transform(values)

        segments.loc[unknown] = bundle["model"].predict(
            scaled
        )

    return segments.astype(int)


def prepare_prediction_features(df, bundle):
    """Reproduce the training feature schema."""

    df = df.copy().reset_index(drop=True)

    df = df.drop(
        columns=["refund_requested"],
        errors="ignore",
    )

    features = build_features(df)

    features["segment"] = get_customer_segments(df)

    features["segment"] = features["segment"].astype(str)

    features = pd.get_dummies(
        features,
        columns=["distance_band", "segment"],
        dtype=int,
    )

    features = features.reindex(
        columns=bundle["feature_columns"],
        fill_value=0,
    )

    features = features.astype(float)

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Invalid numeric features.")

    return features


def predict_batch(orders, version="v2"):
    """Predict refund risk for multiple cleaned orders."""

    df = pd.DataFrame(orders).copy()

    if df.empty:
        raise ValueError("No orders supplied.")

    bundle = load_model(version)

    X = prepare_prediction_features(df, bundle)

    probabilities = bundle["model"].predict_proba(X)[:, 1]

    threshold = float(bundle["threshold"])

    return pd.DataFrame({
        "order_id": df["order_id"].to_numpy(),
        "refund_probability": probabilities,
        "threshold": threshold,
        "risk_flag": probabilities >= threshold,
        "model_version": version,
    })


def predict_one(order, version="v2"):
    """Predict refund risk for one cleaned order."""

    if not isinstance(order, dict):
        raise TypeError("Order must be a dictionary.")

    result = predict_batch([order], version)

    row = result.iloc[0]

    return {
        "order_id": str(row["order_id"]),
        "refund_probability": float(
            row["refund_probability"]
        ),
        "threshold": float(row["threshold"]),
        "risk_flag": bool(row["risk_flag"]),
        "model_version": version,
    }


RISK_THRESHOLD = float(load_model("v2")["threshold"])


def run_prediction_demo():
    """Validate single and batch prediction consistency."""

    orders = pd.read_csv(
        PROCESSED_DIR / "orders_clean.csv"
    )

    inputs = orders.drop(columns=["refund_requested"])

    print("\nSINGLE ORDER PREDICTION")

    sample = inputs.iloc[0].to_dict()

    print(predict_one(sample))

    print("\nBATCH PREDICTION")

    results = predict_batch(inputs)

    print(results.head().to_string(index=False))

    print("\nTotal predictions:", len(results))
    print("High-risk orders:", results["risk_flag"].sum())
    print("Threshold:", RISK_THRESHOLD)

    assert len(results) == len(inputs)

    assert results["refund_probability"].between(
        0, 1
    ).all()

    differences = []

    for i in range(20):
        single = predict_one(inputs.iloc[i].to_dict())

        batch_probability = results.iloc[i][
            "refund_probability"
        ]

        differences.append(
            abs(
                single["refund_probability"]
                - batch_probability
            )
        )

    maximum_difference = max(differences)

    print(
        "Maximum single/batch difference:",
        maximum_difference,
    )

    assert maximum_difference <= 1e-9

    output = PROCESSED_DIR / "refund_predictions.csv"

    results.to_csv(output, index=False)

    print("Predictions saved:", output)
    print("All prediction validation checks passed.")


if __name__ == "__main__":
    run_prediction_demo()
