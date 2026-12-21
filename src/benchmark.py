
"""Benchmark single and batch refund-risk predictions."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.predict import predict_one, predict_batch, load_model


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
DOCS = ROOT / "docs"

VERSION = "v2"
RANDOM_STATE = 42


def main():

    print("\nPART F: PREDICTION BENCHMARK")
    print("=" * 60)

    orders = pd.read_csv(DATA / "orders_clean.csv")

    orders = orders.drop(
        columns=["refund_requested"],
        errors="ignore"
    )

    assert len(orders) == 4000
    assert orders["order_id"].is_unique

    records = orders.to_dict(orient="records")

    print("Orders loaded:", len(records))
    print("Model version:", VERSION)

    # Warm up before measuring steady-state inference.
    load_model(VERSION)
    predict_one(records[0], version=VERSION)

    sample = orders.sample(
        n=100,
        random_state=RANDOM_STATE
    ).to_dict(orient="records")

    single_times = []
    single_results = []

    print("\nRunning 100 individual predictions...")

    for order in sample:

        start = perf_counter()

        result = predict_one(
            order,
            version=VERSION
        )

        elapsed = (perf_counter() - start) * 1000

        single_times.append(elapsed)
        single_results.append(result)

    single_avg = float(np.mean(single_times))
    single_median = float(np.median(single_times))
    single_p95 = float(np.percentile(single_times, 95))

    print(f"Average: {single_avg:.4f} ms")
    print(f"Median: {single_median:.4f} ms")
    print(f"P95: {single_p95:.4f} ms")

    print("\nRunning batch prediction for 4000 orders...")

    start = perf_counter()

    batch_results = predict_batch(
        records,
        version=VERSION
    )

    batch_total = (perf_counter() - start) * 1000

    batch_df = pd.DataFrame(batch_results)

    assert len(batch_df) == 4000
    assert batch_df["order_id"].is_unique

    batch_per_order = batch_total / len(batch_df)

    speedup = single_avg / batch_per_order

    print(f"Batch total: {batch_total:.4f} ms")
    print(f"Batch per order: {batch_per_order:.6f} ms")
    print(f"Per-order speedup: {speedup:.2f}x")

    print("\nChecking single/batch consistency...")

    batch_lookup = batch_df.set_index("order_id")

    comparisons = []

    for order, result in zip(
        sample[:20],
        single_results[:20]
    ):

        order_id = order["order_id"]

        single_probability = float(
            result["refund_probability"]
        )

        batch_probability = float(
            batch_lookup.loc[
                order_id,
                "refund_probability"
            ]
        )

        difference = abs(
            single_probability - batch_probability
        )

        comparisons.append({
            "order_id": order_id,
            "single_probability": single_probability,
            "batch_probability": batch_probability,
            "absolute_difference": difference,
            "passed": difference <= 1e-9
        })

    consistency = pd.DataFrame(comparisons)

    max_difference = float(
        consistency["absolute_difference"].max()
    )

    passed = int(consistency["passed"].sum())

    consistency.to_csv(
        DATA / "benchmark_consistency.csv",
        index=False
    )

    print(f"Consistency checks: {passed}/20")
    print(f"Maximum difference: {max_difference:.12f}")

    metrics = pd.DataFrame([
        {
            "metric": "single_predictions",
            "value": 100
        },
        {
            "metric": "single_average_ms",
            "value": single_avg
        },
        {
            "metric": "single_median_ms",
            "value": single_median
        },
        {
            "metric": "single_p95_ms",
            "value": single_p95
        },
        {
            "metric": "batch_orders",
            "value": len(batch_df)
        },
        {
            "metric": "batch_total_ms",
            "value": batch_total
        },
        {
            "metric": "batch_per_order_ms",
            "value": batch_per_order
        },
        {
            "metric": "per_order_speedup",
            "value": speedup
        },
        {
            "metric": "consistency_passed",
            "value": passed
        },
        {
            "metric": "maximum_difference",
            "value": max_difference
        }
    ])

    metrics.to_csv(
        DATA / "benchmark_results.csv",
        index=False
    )

    report = f"""
<!-- BENCHMARK_START -->

## Single versus batch prediction benchmark

### Methodology

- Model version: {VERSION}
- Random seed: {RANDOM_STATE}
- Timing method: Python perf_counter.
- Individual predictions: 100 sampled orders.
- Batch predictions: all 4000 cleaned orders.
- Model warm-up performed before measurement.
- Timings include feature preparation and prediction.
- Measurements are from the local machine.
- HTTP overhead is excluded from this benchmark.

### Actual benchmark results

| Metric | Measured result |
|---|---:|
| Individual predictions | 100 |
| Average single prediction | {single_avg:.4f} ms |
| Median single prediction | {single_median:.4f} ms |
| P95 single prediction | {single_p95:.4f} ms |
| Batch orders | {len(batch_df)} |
| Total batch prediction time | {batch_total:.4f} ms |
| Batch time per order | {batch_per_order:.6f} ms |
| Per-order speedup | {speedup:.2f}x |
| Consistency checks passed | {passed}/20 |
| Maximum probability difference | {max_difference:.12f} |

### Consistency validation

Twenty sampled orders were compared against their
corresponding batch predictions using order_id.

The in-memory probability tolerance was 1e-9.

Detailed results are stored in:

- data/processed/benchmark_results.csv
- data/processed/benchmark_consistency.csv

### When to use each approach

Single prediction is suitable for real-time customer
support requests involving one order.

Batch prediction is suitable for scheduled refund-risk
screening across thousands of orders.

Batch processing reduces repeated feature-preparation
and prediction overhead when measured speedup exceeds 1.

Both approaches use the same model version and should
produce equivalent probabilities for identical inputs.

Results depend on hardware, software versions and
system workload.

<!-- BENCHMARK_END -->
"""

    report_path = DOCS / "api_log.md"

    existing = (
        report_path.read_text(encoding="utf-8")
        if report_path.exists()
        else "# API Validation Report\n"
    )

    start_marker = "<!-- BENCHMARK_START -->"
    end_marker = "<!-- BENCHMARK_END -->"

    if start_marker in existing and end_marker in existing:

        before = existing.split(start_marker, 1)[0]

        after = existing.split(end_marker, 1)[1]

        updated = before + report.strip() + after

    else:

        updated = existing.rstrip() + "\n\n" + report

    report_path.write_text(
        updated,
        encoding="utf-8"
    )

    assert passed == 20, "Consistency validation failed."

    print("\nAll benchmark validation checks passed.")
    print("Benchmark results saved.")
    print("Report updated:", report_path)


if __name__ == "__main__":
    main()
