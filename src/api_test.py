
import json
import time
from pathlib import Path
from datetime import datetime
from uuid import uuid4
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import pandas as pd

BASE_URL = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parents[1]

results = []
session = "api-test-" + uuid4().hex


def test(name, endpoint, payload=None, expected=200, check=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")

    request = Request(
        BASE_URL + endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST"
    )

    start = time.perf_counter()

    try:
        with urlopen(request, timeout=180) as response:
            status = response.status
            body = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        status = error.code
        body = json.loads(error.read().decode("utf-8"))

    elapsed = (time.perf_counter() - start) * 1000
    passed = status == expected and (check is None or check(body))

    results.append({
        "test": name,
        "endpoint": endpoint,
        "request": payload,
        "response": body,
        "status": status,
        "expected_status": expected,
        "latency_ms": round(elapsed, 3),
        "passed": passed
    })

    print(
        f"{'PASS' if passed else 'FAIL'} | "
        f"{name} | HTTP {status} | {elapsed:.2f} ms"
    )


def main():
    orders = pd.read_csv(ROOT / "data/processed/orders_clean.csv")

    def get_order(order_id):
        row = orders.loc[orders["order_id"] == order_id]
        record = json.loads(row.iloc[0].to_json())
        record.pop("refund_requested", None)
        return record

    test(
        "Service health",
        "/health",
        check=lambda b: b["status"] == "ok" and b["model_version"] == "v2"
    )

    # Refund risk endpoint
    order1 = get_order("ORD000266")
    order2 = get_order("ORD000002")

    def valid_risk(b):
        return (
            0 <= b["refund_probability"] <= 1
            and b["threshold"] == 0.2
            and b["risk_flag"] == (b["refund_probability"] >= b["threshold"])
        )

    test("Risk prediction 1", "/predict-risk", order1, check=valid_risk)
    test("Risk prediction 2", "/predict-risk", order2, check=valid_risk)

    invalid_order = dict(order1)
    invalid_order["items_count"] = 0

    test("Invalid order", "/predict-risk", invalid_order, 422)

    # Ticket classification endpoint
    test(
        "Late delivery classification",
        "/triage",
        {"text": "My food arrived very late"},
        check=lambda b: b["category"] == "late_delivery"
    )

    test(
        "Payment failure classification",
        "/triage",
        {"text": "Money deducted but payment failed"},
        check=lambda b: b["category"] == "payment_failure"
    )

    test("Empty ticket", "/triage", {"text": ""}, 422)

    # Agent endpoint
    test(
        "Order compensation",
        "/ask",
        {
            "message": "My order ORD000266 was very late.",
            "session_id": session
        },
        check=lambda b: "100" in b["answer"] and "P01" in b["answer"]
    )

    test(
        "Remember previous order",
        "/ask",
        {
            "message": "Will I get any compensation for it?",
            "session_id": session
        },
        check=lambda b: "ORD000266" in b["answer"] and "100" in b["answer"]
    )

    test(
        "Card refund policy",
        "/ask",
        {
            "message": "How long does a card refund take?",
            "session_id": session
        },
        check=lambda b: "P02" in b["answer"]
    )

    test(
        "Out-of-scope question",
        "/ask",
        {
            "message": "What is the capital of Australia?",
            "session_id": "independent-" + session
        },
        check=lambda b: b["answer"].strip() == "No policy found for this question."
    )

    test(
        "Empty agent message",
        "/ask",
        {"message": "", "session_id": session},
        422
    )

    passed = sum(r["passed"] for r in results)

    report = [
        "# Part F: API Execution Log",
        "",
        f"Execution time: {datetime.now().isoformat()}",
        "",
        "## Server startup",
        "",
        "```powershell",
        "python -m uvicorn app:app --host 127.0.0.1 --port 8000",
        "```",
        "",
        "## Test summary",
        "",
        "| Test | HTTP status | Latency (ms) | Result |",
        "|---|---:|---:|---|"
    ]

    for r in results:
        outcome = "PASS" if r["passed"] else "FAIL"
        report.append(
            f"| {r['test']} | {r['status']} | "
            f"{r['latency_ms']} | {outcome} |"
        )

    report.extend([
        "",
        f"Tests passed: {passed}/{len(results)}",
        "",
        "Latency includes local HTTP overhead and any initial model loading.",
        "",
        "## Actual requests and responses",
        ""
    ])

    for r in results:
        report.extend([
            f"### {r['test']}",
            "",
            f"Endpoint: {r['endpoint']}",
            f"HTTP status: {r['status']}",
            f"Latency: {r['latency_ms']} ms",
            "",
            "```json",
            json.dumps(r, indent=2, ensure_ascii=False),
            "```",
            ""
        ])

    path = ROOT / "docs/api_log.md"
    path.write_text("\n".join(report), encoding="utf-8")

    print(f"\nTests passed: {passed}/{len(results)}")
    print(f"Report saved: {path}")

    assert passed == len(results), "Some API tests failed."


if __name__ == "__main__":
    main()
