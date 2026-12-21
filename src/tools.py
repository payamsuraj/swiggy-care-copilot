
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.predict import predict_one
from src.rag import retrieve


ROOT = Path(__file__).resolve().parents[1]

ORDERS_PATH = (
    ROOT / "data" / "processed" / "orders_clean.csv"
)

ORDER_PATTERN = re.compile(r"ORD\d{6}")


@lru_cache(maxsize=1)
def load_orders():
    """Load and cache the cleaned order dataset."""

    df = pd.read_csv(ORDERS_PATH)

    return df.set_index("order_id", drop=False)


def validate_order_id(order_id):
    """Validate the required ORD followed by six digits."""

    return (
        isinstance(order_id, str)
        and ORDER_PATTERN.fullmatch(order_id) is not None
    )


def error_response(code, message):
    """Return a consistent structured tool error."""

    return {
        "success": False,
        "error": code,
        "message": message,
    }


def get_order_details(order_id):
    """
    Retrieve verified details for a valid order ID.

    Returns a dictionary containing order details
    or a structured error.
    """

    if not validate_order_id(order_id):

        return error_response(
            "INVALID_ORDER_ID",
            "Order ID must be ORD followed by six digits.",
        )

    orders = load_orders()

    if order_id not in orders.index:

        return error_response(
            "ORDER_NOT_FOUND",
            f"Order {order_id} was not found.",
        )

    row = orders.loc[order_id]

    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])

    return {
        "success": True,
        "order_id": order_id,
        "customer_id": str(row["customer_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": actual - promised,
        "order_value_inr": float(
            row["order_value_inr"]
        ),
        "membership_level": str(
            row["membership_level"]
        ),
    }


def check_delay_compensation(order_id):
    """
    Calculate delivery compensation using policy P01.

    Delay of at least 60 minutes: INR 100.
    Delay of at least 30 minutes: INR 50.
    Otherwise: INR 0.
    """

    details = get_order_details(order_id)

    if not details["success"]:

        return details

    delay = details["delay_min"]

    if delay >= 60:

        compensation = 100

    elif delay >= 30:

        compensation = 50

    else:

        compensation = 0

    return {
        "success": True,
        "order_id": order_id,
        "delay_min": delay,
        "eligible": compensation > 0,
        "compensation_inr": compensation,
        "policy_id": "P01",
        "message": (
            f"Order {order_id} had a delay of "
            f"{delay} minutes. Eligible compensation "
            f"is INR {compensation}."
        ),
    }


def predict_refund_risk(order_id):
    """
    Predict refund risk using the champion model.

    Risk predictions support human review and must
    not automatically determine refund eligibility.
    """

    details = get_order_details(order_id)

    if not details["success"]:

        return details

    orders = load_orders()

    row = orders.loc[order_id].to_dict()

    row.pop("refund_requested", None)

    result = predict_one(row)

    if not isinstance(result, dict):

        return error_response(
            "PREDICTION_ERROR",
            "Unexpected prediction output.",
        )

    return {
        **result,
        "success": True,
        "order_id": order_id,
        "human_review_required": True,
    }


def search_policy(query):
    """
    Retrieve the three most relevant policy sections.
    """

    if not isinstance(query, str) or not query.strip():

        return error_response(
            "EMPTY_QUERY",
            "Policy query cannot be empty.",
        )

    results = retrieve(
        query,
        k=3,
        method="section",
    )

    policies = []

    for item in results:

        policies.append({
            "policy_id": str(item["policy_id"]),
            "title": str(item.get("title", "")),
            "text": str(item.get("text", "")),
            "score": float(item["score"]),
        })

    return {
        "success": True,
        "query": query,
        "results": policies,
    }


TOOLS = {
    "get_order_details": get_order_details,
    "check_delay_compensation": check_delay_compensation,
    "predict_refund_risk": predict_refund_risk,
    "search_policy": search_policy,
}


def run_tool_tests():

    print("\nORDER DETAILS")

    details = get_order_details("ORD000266")

    print(details)

    assert details["success"]

    assert details["delay_min"] == 104

    print("\nCOMPENSATION TESTS")

    cases = [
        ("ORD000266", 104, 100),
        ("ORD000047", 58, 50),
        ("ORD000009", 30, 50),
        ("ORD000001", 29, 0),
        ("ORD000002", 8, 0),
    ]

    for order_id, delay, amount in cases:

        result = check_delay_compensation(order_id)

        assert result["success"]

        assert result["delay_min"] == delay

        assert result["compensation_inr"] == amount

        print(
            order_id,
            "| Delay:", delay,
            "| Compensation:", amount,
            "| PASS",
        )

    print("\nINVALID ORDER TESTS")

    invalid = get_order_details("ORD00026")

    assert invalid["error"] == "INVALID_ORDER_ID"

    print(invalid)

    missing = get_order_details("ORD999999")

    assert missing["error"] == "ORDER_NOT_FOUND"

    print(missing)

    print("\nREFUND RISK TEST")

    risk = predict_refund_risk("ORD000266")

    print(risk)

    assert risk["success"]

    print("\nPOLICY SEARCH TEST")

    policies = search_policy(
        "How long does a card refund take?"
    )

    assert policies["success"]

    assert len(policies["results"]) == 3

    for item in policies["results"]:

        print(
            item["policy_id"],
            item["title"],
            round(item["score"], 6),
        )

    assert policies["results"][0]["policy_id"] == "P02"

    print("\nAll tool validation checks passed.")


if __name__ == "__main__":
    run_tool_tests()
