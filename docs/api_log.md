# Part F: API Execution Log

Execution time: 2026-12-21T21:47:15.991511

## Server startup

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## Test summary

| Test | HTTP status | Latency (ms) | Result |
|---|---:|---:|---|
| Service health | 200 | 44.824 | PASS |
| Risk prediction 1 | 200 | 1077.269 | PASS |
| Risk prediction 2 | 200 | 66.412 | PASS |
| Invalid order | 422 | 65.984 | PASS |
| Late delivery classification | 200 | 2343.282 | PASS |
| Payment failure classification | 200 | 58.161 | PASS |
| Empty ticket | 422 | 3.936 | PASS |
| Order compensation | 200 | 135.635 | PASS |
| Remember previous order | 200 | 98.463 | PASS |
| Card refund policy | 200 | 194.978 | PASS |
| Out-of-scope question | 200 | 75.576 | PASS |
| Empty agent message | 422 | 2.803 | PASS |

Tests passed: 12/12

Latency includes local HTTP overhead and any initial model loading.

## Actual requests and responses

### Service health

Endpoint: /health
HTTP status: 200
Latency: 44.824 ms

```json
{
  "test": "Service health",
  "endpoint": "/health",
  "request": null,
  "response": {
    "status": "ok",
    "model_version": "v2"
  },
  "status": 200,
  "expected_status": 200,
  "latency_ms": 44.824,
  "passed": true
}
```

### Risk prediction 1

Endpoint: /predict-risk
HTTP status: 200
Latency: 1077.269 ms

```json
{
  "test": "Risk prediction 1",
  "endpoint": "/predict-risk",
  "request": {
    "order_id": "ORD000266",
    "customer_id": "C0861",
    "order_date": "2026-05-08",
    "order_hour": 22,
    "city": "Bengaluru",
    "city_tier": "Metro",
    "cuisine_category": "North Indian",
    "membership_level": "Gold",
    "payment_mode": "UPI",
    "weather": "Clear",
    "items_count": 2,
    "order_value_inr": 406,
    "delivery_distance_km": 2.5,
    "promised_eta_min": 30,
    "actual_delivery_min": 134,
    "restaurant_rating": 3.7,
    "customer_age": 35.0,
    "customer_tenure_days": 899,
    "orders_last_90d": 15,
    "avg_order_value_inr": 338,
    "high_value_outlier": 0
  },
  "response": {
    "order_id": "ORD000266",
    "refund_probability": 0.6212218403816223,
    "threshold": 0.2,
    "risk_flag": true,
    "model_version": "v2"
  },
  "status": 200,
  "expected_status": 200,
  "latency_ms": 1077.269,
  "passed": true
}
```

### Risk prediction 2

Endpoint: /predict-risk
HTTP status: 200
Latency: 66.412 ms

```json
{
  "test": "Risk prediction 2",
  "endpoint": "/predict-risk",
  "request": {
    "order_id": "ORD000002",
    "customer_id": "C0973",
    "order_date": "2026-06-02",
    "order_hour": 16,
    "city": "Hyderabad",
    "city_tier": "Metro",
    "cuisine_category": "Fast Food",
    "membership_level": "Silver",
    "payment_mode": "UPI",
    "weather": "Rain",
    "items_count": 6,
    "order_value_inr": 688,
    "delivery_distance_km": 3.5,
    "promised_eta_min": 29,
    "actual_delivery_min": 37,
    "restaurant_rating": 3.2,
    "customer_age": 26.0,
    "customer_tenure_days": 347,
    "orders_last_90d": 8,
    "avg_order_value_inr": 811,
    "high_value_outlier": 0
  },
  "response": {
    "order_id": "ORD000002",
    "refund_probability": 0.08634959906339645,
    "threshold": 0.2,
    "risk_flag": false,
    "model_version": "v2"
  },
  "status": 200,
  "expected_status": 200,
  "latency_ms": 66.412,
  "passed": true
}
```

### Invalid order

Endpoint: /predict-risk
HTTP status: 422
Latency: 65.984 ms

```json
{
  "test": "Invalid order",
  "endpoint": "/predict-risk",
  "request": {
    "order_id": "ORD000266",
    "customer_id": "C0861",
    "order_date": "2026-05-08",
    "order_hour": 22,
    "city": "Bengaluru",
    "city_tier": "Metro",
    "cuisine_category": "North Indian",
    "membership_level": "Gold",
    "payment_mode": "UPI",
    "weather": "Clear",
    "items_count": 0,
    "order_value_inr": 406,
    "delivery_distance_km": 2.5,
    "promised_eta_min": 30,
    "actual_delivery_min": 134,
    "restaurant_rating": 3.7,
    "customer_age": 35.0,
    "customer_tenure_days": 899,
    "orders_last_90d": 15,
    "avg_order_value_inr": 338,
    "high_value_outlier": 0
  },
  "response": {
    "detail": [
      {
        "type": "greater_than",
        "loc": [
          "body",
          "items_count"
        ],
        "msg": "Input should be greater than 0",
        "input": 0,
        "ctx": {
          "gt": 0
        }
      }
    ]
  },
  "status": 422,
  "expected_status": 422,
  "latency_ms": 65.984,
  "passed": true
}
```

### Late delivery classification

Endpoint: /triage
HTTP status: 200
Latency: 2343.282 ms

```json
{
  "test": "Late delivery classification",
  "endpoint": "/triage",
  "request": {
    "text": "My food arrived very late"
  },
  "response": {
    "category": "late_delivery",
    "confidence": 0.9849669337272644
  },
  "status": 200,
  "expected_status": 200,
  "latency_ms": 2343.282,
  "passed": true
}
```

### Payment failure classification

Endpoint: /triage
HTTP status: 200
Latency: 58.161 ms

```json
{
  "test": "Payment failure classification",
  "endpoint": "/triage",
  "request": {
    "text": "Money deducted but payment failed"
  },
  "response": {
    "category": "payment_failure",
    "confidence": 0.9999104738235474
  },
  "status": 200,
  "expected_status": 200,
  "latency_ms": 58.161,
  "passed": true
}
```

### Empty ticket

Endpoint: /triage
HTTP status: 422
Latency: 3.936 ms

```json
{
  "test": "Empty ticket",
  "endpoint": "/triage",
  "request": {
    "text": ""
  },
  "response": {
    "detail": [
      {
        "type": "string_too_short",
        "loc": [
          "body",
          "text"
        ],
        "msg": "String should have at least 1 character",
        "input": "",
        "ctx": {
          "min_length": 1
        }
      }
    ]
  },
  "status": 422,
  "expected_status": 422,
  "latency_ms": 3.936,
  "passed": true
}
```

### Order compensation

Endpoint: /ask
HTTP status: 200
Latency: 135.635 ms

```json
{
  "test": "Order compensation",
  "endpoint": "/ask",
  "request": {
    "message": "My order ORD000266 was very late.",
    "session_id": "api-test-50c62ae189b443ffb1d153ef8fa5c367"
  },
  "response": {
    "answer": "Order ORD000266: promised 30 minutes, actual 134 minutes. Delay: 104 minutes. Eligible compensation: INR 100. [P01]",
    "trace": [
      {
        "thought": "Validate and retrieve the referenced order.",
        "action": "get_order_details",
        "action_input": {
          "order_id": "ORD000266"
        },
        "observation": {
          "success": true,
          "order_id": "ORD000266",
          "customer_id": "C0861",
          "city": "Bengaluru",
          "payment_mode": "UPI",
          "promised_eta_min": 30,
          "actual_delivery_min": 134,
          "delay_min": 104,
          "order_value_inr": 406.0,
          "membership_level": "Gold"
        }
      },
      {
        "thought": "Apply P01 to verified delivery delay.",
        "action": "check_delay_compensation",
        "action_input": {
          "order_id": "ORD000266"
        },
        "observation": {
          "success": true,
          "order_id": "ORD000266",
          "delay_min": 104,
          "eligible": true,
          "compensation_inr": 100,
          "policy_id": "P01",
          "message": "Order ORD000266 had a delay of 104 minutes. Eligible compensation is INR 100."
        }
      }
    ]
  },
  "status": 200,
  "expected_status": 200,
  "latency_ms": 135.635,
  "passed": true
}
```

### Remember previous order

Endpoint: /ask
HTTP status: 200
Latency: 98.463 ms

```json
{
  "test": "Remember previous order",
  "endpoint": "/ask",
  "request": {
    "message": "Will I get any compensation for it?",
    "session_id": "api-test-50c62ae189b443ffb1d153ef8fa5c367"
  },
  "response": {
    "answer": "Order ORD000266: promised 30 minutes, actual 134 minutes. Delay: 104 minutes. Eligible compensation: INR 100. [P01]",
    "trace": [
      {
        "thought": "Validate and retrieve the referenced order.",
        "action": "get_order_details",
        "action_input": {
          "order_id": "ORD000266"
        },
        "observation": {
          "success": true,
          "order_id": "ORD000266",
          "customer_id": "C0861",
          "city": "Bengaluru",
          "payment_mode": "UPI",
          "promised_eta_min": 30,
          "actual_delivery_min": 134,
          "delay_min": 104,
          "order_value_inr": 406.0,
          "membership_level": "Gold"
        }
      },
      {
        "thought": "Apply P01 to verified delivery delay.",
        "action": "check_delay_compensation",
        "action_input": {
          "order_id": "ORD000266"
        },
        "observation": {
          "success": true,
          "order_id": "ORD000266",
          "delay_min": 104,
          "eligible": true,
          "compensation_inr": 100,
          "policy_id": "P01",
          "message": "Order ORD000266 had a delay of 104 minutes. Eligible compensation is INR 100."
        }
      }
    ]
  },
  "status": 200,
  "expected_status": 200,
  "latency_ms": 98.463,
  "passed": true
}
```

### Card refund policy

Endpoint: /ask
HTTP status: 200
Latency: 194.978 ms

```json
{
  "test": "Card refund policy",
  "endpoint": "/ask",
  "request": {
    "message": "How long does a card refund take?",
    "session_id": "api-test-50c62ae189b443ffb1d153ef8fa5c367"
  },
  "response": {
    "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
    "trace": [
      {
        "thought": "Retrieve relevant support policy.",
        "action": "search_policy",
        "action_input": {
          "query": "How long does a card refund take?"
        },
        "observation": {
          "success": true,
          "query": "How long does a card refund take?",
          "results": [
            {
              "policy_id": "P02",
              "title": "Refund Timelines",
              "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
              "score": 0.7221833535465011
            },
            {
              "policy_id": "P01",
              "title": "Late Delivery Compensation",
              "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
              "score": 0.37895635216548357
            },
            {
              "policy_id": "P05",
              "title": "Failed Payments with Amount Deducted",
              "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
              "score": 0.3723878588339527
            }
          ]
        }
      }
    ]
  },
  "status": 200,
  "expected_status": 200,
  "latency_ms": 194.978,
  "passed": true
}
```

### Out-of-scope question

Endpoint: /ask
HTTP status: 200
Latency: 75.576 ms

```json
{
  "test": "Out-of-scope question",
  "endpoint": "/ask",
  "request": {
    "message": "What is the capital of Australia?",
    "session_id": "independent-api-test-50c62ae189b443ffb1d153ef8fa5c367"
  },
  "response": {
    "answer": "No policy found for this question.",
    "trace": [
      {
        "thought": "Retrieve relevant support policy.",
        "action": "search_policy",
        "action_input": {
          "query": "What is the capital of Australia?"
        },
        "observation": {
          "success": true,
          "query": "What is the capital of Australia?",
          "results": [
            {
              "policy_id": "P11",
              "title": "Gold Membership Benefits",
              "text": "## P11 - Gold Membership Benefits\nGold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days.",
              "score": 0.02069252424379027
            },
            {
              "policy_id": "P09",
              "title": "Account and Mobile Number Changes",
              "text": "## P09 - Account and Mobile Number Changes\nThe registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification.",
              "score": 0.020662574749566225
            },
            {
              "policy_id": "P10",
              "title": "App Problems",
              "text": "## P10 - App Problems\nFor crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number.",
              "score": 0.011820041382742253
            }
          ]
        }
      }
    ]
  },
  "status": 200,
  "expected_status": 200,
  "latency_ms": 75.576,
  "passed": true
}
```

### Empty agent message

Endpoint: /ask
HTTP status: 422
Latency: 2.803 ms

```json
{
  "test": "Empty agent message",
  "endpoint": "/ask",
  "request": {
    "message": "",
    "session_id": "api-test-50c62ae189b443ffb1d153ef8fa5c367"
  },
  "response": {
    "detail": [
      {
        "type": "string_too_short",
        "loc": [
          "body",
          "message"
        ],
        "msg": "String should have at least 1 character",
        "input": "",
        "ctx": {
          "min_length": 1
        }
      }
    ]
  },
  "status": 422,
  "expected_status": 422,
  "latency_ms": 2.803,
  "passed": true
}
```


<!-- BENCHMARK_START -->

## Single versus batch prediction benchmark

### Methodology

- Model version: v2
- Random seed: 42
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
| Average single prediction | 38.2339 ms |
| Median single prediction | 31.0693 ms |
| P95 single prediction | 63.1269 ms |
| Batch orders | 4000 |
| Total batch prediction time | 77.9956 ms |
| Batch time per order | 0.019499 ms |
| Per-order speedup | 1960.82x |
| Consistency checks passed | 20/20 |
| Maximum probability difference | 0.000000000000 |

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
