# Agent report

## Decision rules

- Reject malformed IDs before calling tools.
- Look up order; calculate compensation; optionally assess risk.
- Use remembered facts or earlier user messages.
- Retrieve policy evidence and apply similarity threshold.

## Eight fresh-session scenarios

### Scenario 1: ORD000266 delivered so late what do I get?

```json
{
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
  ],
  "classification": {
    "category": "wrong_or_missing_item",
    "confidence": 0.8220314979553223
  },
  "memory": {
    "buffer_words": 24,
    "dropped_turns": 0,
    "facts": {
      "last_order_id": "ORD000266"
    },
    "recalled": []
  }
}
```

### Scenario 2: ORD000047 arrived late

```json
{
  "answer": "Order ORD000047: promised 41 minutes, actual 99 minutes. Delay: 58 minutes. Eligible compensation: INR 50. [P01]",
  "trace": [
    {
      "thought": "Validate and retrieve the referenced order.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000047"
      },
      "observation": {
        "success": true,
        "order_id": "ORD000047",
        "customer_id": "C0536",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 41,
        "actual_delivery_min": 99,
        "delay_min": 58,
        "order_value_inr": 751.0,
        "membership_level": "Silver"
      }
    },
    {
      "thought": "Apply P01 to verified delivery delay.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000047"
      },
      "observation": {
        "success": true,
        "order_id": "ORD000047",
        "delay_min": 58,
        "eligible": true,
        "compensation_inr": 50,
        "policy_id": "P01",
        "message": "Order ORD000047 had a delay of 58 minutes. Eligible compensation is INR 50."
      }
    }
  ],
  "classification": {
    "category": "late_delivery",
    "confidence": 0.9921228289604187
  },
  "memory": {
    "buffer_words": 19,
    "dropped_turns": 0,
    "facts": {
      "last_order_id": "ORD000047"
    },
    "recalled": []
  }
}
```

### Scenario 3: ORD000009 reached after long wait

```json
{
  "answer": "Order ORD000009: promised 37 minutes, actual 67 minutes. Delay: 30 minutes. Eligible compensation: INR 50. [P01]",
  "trace": [
    {
      "thought": "Validate and retrieve the referenced order.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000009"
      },
      "observation": {
        "success": true,
        "order_id": "ORD000009",
        "customer_id": "C0056",
        "city": "Coimbatore",
        "payment_mode": "Card",
        "promised_eta_min": 37,
        "actual_delivery_min": 67,
        "delay_min": 30,
        "order_value_inr": 204.0,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Apply P01 to verified delivery delay.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000009"
      },
      "observation": {
        "success": true,
        "order_id": "ORD000009",
        "delay_min": 30,
        "eligible": true,
        "compensation_inr": 50,
        "policy_id": "P01",
        "message": "Order ORD000009 had a delay of 30 minutes. Eligible compensation is INR 50."
      }
    }
  ],
  "classification": {
    "category": "late_delivery",
    "confidence": 0.974869430065155
  },
  "memory": {
    "buffer_words": 21,
    "dropped_turns": 0,
    "facts": {
      "last_order_id": "ORD000009"
    },
    "recalled": []
  }
}
```

### Scenario 4: ORD000001 bit late

```json
{
  "answer": "Order ORD000001: promised 31 minutes, actual 60 minutes. Delay: 29 minutes. Eligible compensation: INR 0. [P01]",
  "trace": [
    {
      "thought": "Validate and retrieve the referenced order.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000001"
      },
      "observation": {
        "success": true,
        "order_id": "ORD000001",
        "customer_id": "C0304",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 31,
        "actual_delivery_min": 60,
        "delay_min": 29,
        "order_value_inr": 334.0,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Apply P01 to verified delivery delay.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000001"
      },
      "observation": {
        "success": true,
        "order_id": "ORD000001",
        "delay_min": 29,
        "eligible": false,
        "compensation_inr": 0,
        "policy_id": "P01",
        "message": "Order ORD000001 had a delay of 29 minutes. Eligible compensation is INR 0."
      }
    }
  ],
  "classification": {
    "category": "late_delivery",
    "confidence": 0.8985467553138733
  },
  "memory": {
    "buffer_words": 19,
    "dropped_turns": 0,
    "facts": {
      "last_order_id": "ORD000001"
    },
    "recalled": []
  }
}
```

### Scenario 5: ORD000002 fine just checking status

```json
{
  "answer": "Order ORD000002: promised 29 minutes, actual 37 minutes. Delay: 8 minutes. Eligible compensation: INR 0. [P01]",
  "trace": [
    {
      "thought": "Validate and retrieve the referenced order.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000002"
      },
      "observation": {
        "success": true,
        "order_id": "ORD000002",
        "customer_id": "C0973",
        "city": "Hyderabad",
        "payment_mode": "UPI",
        "promised_eta_min": 29,
        "actual_delivery_min": 37,
        "delay_min": 8,
        "order_value_inr": 688.0,
        "membership_level": "Silver"
      }
    },
    {
      "thought": "Apply P01 to verified delivery delay.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000002"
      },
      "observation": {
        "success": true,
        "order_id": "ORD000002",
        "delay_min": 8,
        "eligible": false,
        "compensation_inr": 0,
        "policy_id": "P01",
        "message": "Order ORD000002 had a delay of 8 minutes. Eligible compensation is INR 0."
      }
    }
  ],
  "classification": {
    "category": "app_or_account",
    "confidence": 0.8221947550773621
  },
  "memory": {
    "buffer_words": 21,
    "dropped_turns": 0,
    "facts": {
      "last_order_id": "ORD000002"
    },
    "recalled": []
  }
}
```

### Scenario 6: ORD999999 never reached me

```json
{
  "answer": "Order ORD999999 was not found.",
  "trace": [
    {
      "thought": "Validate and retrieve the referenced order.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD999999"
      },
      "observation": {
        "success": false,
        "error": "ORDER_NOT_FOUND",
        "message": "Order ORD999999 was not found."
      }
    }
  ],
  "classification": {
    "category": "late_delivery",
    "confidence": 0.46128714084625244
  },
  "memory": {
    "buffer_words": 9,
    "dropped_turns": 0,
    "facts": {
      "last_order_id": "ORD999999"
    },
    "recalled": []
  }
}
```

### Scenario 7: Where is ORD00026?

```json
{
  "answer": "Invalid order ID. Use ORD followed by six digits.",
  "trace": []
}
```

### Scenario 8: How long does a card refund take?

```json
{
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
  ],
  "classification": {
    "category": "refund_status",
    "confidence": 0.9967525005340576
  },
  "memory": {
    "buffer_words": 52,
    "dropped_turns": 0,
    "facts": {},
    "recalled": []
  }
}
```

## Twelve-turn conversation

### Turn 1: Hi, I am Aarav from Pune.

```json
{
  "answer": "Hello Aarav. How can I help with your order today? [MEMORY]",
  "trace": [],
  "classification": {
    "category": "late_delivery",
    "confidence": 0.5867801904678345
  },
  "memory": {
    "buffer_words": 17,
    "dropped_turns": 0,
    "facts": {
      "name": "Aarav",
      "city": "Pune"
    },
    "recalled": []
  }
}
```

### Turn 2: My order ORD000266 was very late.

```json
{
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
  ],
  "classification": {
    "category": "late_delivery",
    "confidence": 0.9971926808357239
  },
  "memory": {
    "buffer_words": 39,
    "dropped_turns": 0,
    "facts": {
      "name": "Aarav",
      "city": "Pune",
      "last_order_id": "ORD000266"
    },
    "recalled": [
      {
        "turn": 1,
        "text": "Hi, I am Aarav from Pune.",
        "score": 0.15235064923763275
      }
    ]
  }
}
```

### Turn 3: Will I get any compensation for it?

```json
{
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
  ],
  "classification": {
    "category": "refund_status",
    "confidence": 0.9684047102928162
  },
  "memory": {
    "buffer_words": 62,
    "dropped_turns": 0,
    "facts": {
      "name": "Aarav",
      "city": "Pune",
      "last_order_id": "ORD000266"
    },
    "recalled": [
      {
        "turn": 2,
        "text": "My order ORD000266 was very late.",
        "score": 0.11316128820180893
      },
      {
        "turn": 1,
        "text": "Hi, I am Aarav from Pune.",
        "score": 0.04513590410351753
      }
    ]
  }
}
```

### Turn 4: Also what is the refund timeline for UPI?

```json
{
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "Retrieve relevant support policy.",
      "action": "search_policy",
      "action_input": {
        "query": "Also what is the refund timeline for UPI?"
      },
      "observation": {
        "success": true,
        "query": "Also what is the refund timeline for UPI?",
        "results": [
          {
            "policy_id": "P02",
            "title": "Refund Timelines",
            "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
            "score": 0.5638976590350668
          },
          {
            "policy_id": "P12",
            "title": "Escalation",
            "text": "## P12 - Escalation\nA ticket that stays unresolved for 48 hours is escalated to a senior care executive, who must respond within 24 hours. Orders flagged as high refund risk are reviewed by a human before any automatic rejection.",
            "score": 0.372073708174136
          },
          {
            "policy_id": "P05",
            "title": "Failed Payments with Amount Deducted",
            "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
            "score": 0.34256528443362055
          }
        ]
      }
    }
  ],
  "classification": {
    "category": "refund_status",
    "confidence": 0.9900408387184143
  },
  "memory": {
    "buffer_words": 115,
    "dropped_turns": 0,
    "facts": {
      "name": "Aarav",
      "city": "Pune",
      "last_order_id": "ORD000266"
    },
    "recalled": [
      {
        "turn": 2,
        "text": "My order ORD000266 was very late.",
        "score": 0.2706969082355499
      },
      {
        "turn": 3,
        "text": "Will I get any compensation for it?",
        "score": 0.21778801083564758
      }
    ]
  }
}
```

### Turn 5: Can I use two promo codes next time?

```json
{
  "answer": "Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]",
  "trace": [
    {
      "thought": "Retrieve relevant support policy.",
      "action": "search_policy",
      "action_input": {
        "query": "Can I use two promo codes next time?"
      },
      "observation": {
        "success": true,
        "query": "Can I use two promo codes next time?",
        "results": [
          {
            "policy_id": "P08",
            "title": "Promo Codes and Discounts",
            "text": "## P08 - Promo Codes and Discounts\nOnly one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers.",
            "score": 0.6415667258086488
          },
          {
            "policy_id": "P06",
            "title": "Cash on Delivery Rules",
            "text": "## P06 - Cash on Delivery Rules\nCash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.",
            "score": 0.2859126399048904
          },
          {
            "policy_id": "P09",
            "title": "Account and Mobile Number Changes",
            "text": "## P09 - Account and Mobile Number Changes\nThe registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification.",
            "score": 0.2817064864532233
          }
        ]
      }
    }
  ],
  "classification": {
    "category": "app_or_account",
    "confidence": 0.6062890291213989
  },
  "memory": {
    "buffer_words": 150,
    "dropped_turns": 0,
    "facts": {
      "name": "Aarav",
      "city": "Pune",
      "last_order_id": "ORD000266"
    },
    "recalled": [
      {
        "turn": 2,
        "text": "My order ORD000266 was very late.",
        "score": 0.239859938621521
      },
      {
        "turn": 3,
        "text": "Will I get any compensation for it?",
        "score": 0.15326212346553802
      }
    ]
  }
}
```

### Turn 6: How do I change my registered mobile number?

```json
{
  "answer": "The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]",
  "trace": [
    {
      "thought": "Retrieve relevant support policy.",
      "action": "search_policy",
      "action_input": {
        "query": "How do I change my registered mobile number?"
      },
      "observation": {
        "success": true,
        "query": "How do I change my registered mobile number?",
        "results": [
          {
            "policy_id": "P09",
            "title": "Account and Mobile Number Changes",
            "text": "## P09 - Account and Mobile Number Changes\nThe registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification.",
            "score": 0.6367610245324818
          },
          {
            "policy_id": "P08",
            "title": "Promo Codes and Discounts",
            "text": "## P08 - Promo Codes and Discounts\nOnly one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers.",
            "score": 0.10508746361814574
          },
          {
            "policy_id": "P10",
            "title": "App Problems",
            "text": "## P10 - App Problems\nFor crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number.",
            "score": 0.095044233866439
          }
        ]
      }
    }
  ],
  "classification": {
    "category": "app_or_account",
    "confidence": 0.9998158812522888
  },
  "memory": {
    "buffer_words": 130,
    "dropped_turns": 3,
    "facts": {
      "name": "Aarav",
      "city": "Pune",
      "last_order_id": "ORD000266"
    },
    "recalled": [
      {
        "turn": 5,
        "text": "Can I use two promo codes next time?",
        "score": 0.22029800713062286
      },
      {
        "turn": 2,
        "text": "My order ORD000266 was very late.",
        "score": 0.13472770154476166
      }
    ]
  }
}
```

### Turn 7: Do Gold members get free delivery?

```json
{
  "answer": "Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]",
  "trace": [
    {
      "thought": "Retrieve relevant support policy.",
      "action": "search_policy",
      "action_input": {
        "query": "Do Gold members get free delivery?"
      },
      "observation": {
        "success": true,
        "query": "Do Gold members get free delivery?",
        "results": [
          {
            "policy_id": "P11",
            "title": "Gold Membership Benefits",
            "text": "## P11 - Gold Membership Benefits\nGold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days.",
            "score": 0.7699939025592949
          },
          {
            "policy_id": "P06",
            "title": "Cash on Delivery Rules",
            "text": "## P06 - Cash on Delivery Rules\nCash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.",
            "score": 0.45067584479736805
          },
          {
            "policy_id": "P01",
            "title": "Late Delivery Compensation",
            "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
            "score": 0.3081281387185291
          }
        ]
      }
    }
  ],
  "classification": {
    "category": "wrong_or_missing_item",
    "confidence": 0.6691774725914001
  },
  "memory": {
    "buffer_words": 115,
    "dropped_turns": 4,
    "facts": {
      "name": "Aarav",
      "city": "Pune",
      "last_order_id": "ORD000266"
    },
    "recalled": [
      {
        "turn": 2,
        "text": "My order ORD000266 was very late.",
        "score": 0.19211916625499725
      },
      {
        "turn": 3,
        "text": "Will I get any compensation for it?",
        "score": 0.1878727823495865
      }
    ]
  }
}
```

### Turn 8: The app freezes on the cart page.

```json
{
  "answer": "For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]",
  "trace": [
    {
      "thought": "Retrieve relevant support policy.",
      "action": "search_policy",
      "action_input": {
        "query": "The app freezes on the cart page."
      },
      "observation": {
        "success": true,
        "query": "The app freezes on the cart page.",
        "results": [
          {
            "policy_id": "P10",
            "title": "App Problems",
            "text": "## P10 - App Problems\nFor crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number.",
            "score": 0.55390338843293
          },
          {
            "policy_id": "P07",
            "title": "Order Cancellation",
            "text": "## P07 - Order Cancellation\nAn order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.",
            "score": 0.15758169190661525
          },
          {
            "policy_id": "P06",
            "title": "Cash on Delivery Rules",
            "text": "## P06 - Cash on Delivery Rules\nCash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.",
            "score": 0.14841134125363362
          }
        ]
      }
    }
  ],
  "classification": {
    "category": "app_or_account",
    "confidence": 0.9997876286506653
  },
  "memory": {
    "buffer_words": 121,
    "dropped_turns": 5,
    "facts": {
      "name": "Aarav",
      "city": "Pune",
      "last_order_id": "ORD000266"
    },
    "recalled": [
      {
        "turn": 2,
        "text": "My order ORD000266 was very late.",
        "score": 0.1881716251373291
      },
      {
        "turn": 7,
        "text": "Do Gold members get free delivery?",
        "score": 0.12960518896579742
      }
    ]
  }
}
```

### Turn 9: What is the cancellation fee after the restaurant accepts?

```json
{
  "answer": "An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]",
  "trace": [
    {
      "thought": "Retrieve relevant support policy.",
      "action": "search_policy",
      "action_input": {
        "query": "What is the cancellation fee after the restaurant accepts?"
      },
      "observation": {
        "success": true,
        "query": "What is the cancellation fee after the restaurant accepts?",
        "results": [
          {
            "policy_id": "P07",
            "title": "Order Cancellation",
            "text": "## P07 - Order Cancellation\nAn order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.",
            "score": 0.7850709168847083
          },
          {
            "policy_id": "P05",
            "title": "Failed Payments with Amount Deducted",
            "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
            "score": 0.3701564114099098
          },
          {
            "policy_id": "P04",
            "title": "Food Quality Complaints",
            "text": "## P04 - Food Quality Complaints\nComplaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review.",
            "score": 0.36112461901287124
          }
        ]
      }
    }
  ],
  "classification": {
    "category": "refund_status",
    "confidence": 0.5393376350402832
  },
  "memory": {
    "buffer_words": 131,
    "dropped_turns": 6,
    "facts": {
      "name": "Aarav",
      "city": "Pune",
      "last_order_id": "ORD000266"
    },
    "recalled": [
      {
        "turn": 4,
        "text": "Also what is the refund timeline for UPI?",
        "score": 0.3241252601146698
      },
      {
        "turn": 7,
        "text": "Do Gold members get free delivery?",
        "score": 0.30650830268859863
      }
    ]
  }
}
```

### Turn 10: Is Cash on Delivery allowed for a 2500 rupee order?

```json
{
  "answer": "Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]",
  "trace": [
    {
      "thought": "Retrieve relevant support policy.",
      "action": "search_policy",
      "action_input": {
        "query": "Is Cash on Delivery allowed for a 2500 rupee order?"
      },
      "observation": {
        "success": true,
        "query": "Is Cash on Delivery allowed for a 2500 rupee order?",
        "results": [
          {
            "policy_id": "P06",
            "title": "Cash on Delivery Rules",
            "text": "## P06 - Cash on Delivery Rules\nCash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.",
            "score": 0.7241320559437354
          },
          {
            "policy_id": "P08",
            "title": "Promo Codes and Discounts",
            "text": "## P08 - Promo Codes and Discounts\nOnly one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers.",
            "score": 0.32459863954324225
          },
          {
            "policy_id": "P11",
            "title": "Gold Membership Benefits",
            "text": "## P11 - Gold Membership Benefits\nGold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days.",
            "score": 0.2580111389327473
          }
        ]
      }
    }
  ],
  "classification": {
    "category": "payment_failure",
    "confidence": 0.9993171691894531
  },
  "memory": {
    "buffer_words": 134,
    "dropped_turns": 7,
    "facts": {
      "name": "Aarav",
      "city": "Pune",
      "last_order_id": "ORD000266"
    },
    "recalled": [
      {
        "turn": 7,
        "text": "Do Gold members get free delivery?",
        "score": 0.41997218132019043
      },
      {
        "turn": 9,
        "text": "What is the cancellation fee after the restaurant accepts?",
        "score": 0.2302502691745758
      }
    ]
  }
}
```

### Turn 11: Remind me which order I complained about and what is my name?

```json
{
  "answer": "Your name is Aarav. Your remembered order is ORD000266. [MEMORY]",
  "trace": [],
  "classification": {
    "category": "wrong_or_missing_item",
    "confidence": 0.9969321489334106
  },
  "memory": {
    "buffer_words": 115,
    "dropped_turns": 8,
    "facts": {
      "name": "Aarav",
      "city": "Pune",
      "last_order_id": "ORD000266"
    },
    "recalled": [
      {
        "turn": 2,
        "text": "My order ORD000266 was very late.",
        "score": 0.49215736985206604
      },
      {
        "turn": 3,
        "text": "Will I get any compensation for it?",
        "score": 0.18800047039985657
      }
    ]
  }
}
```

### Turn 12: What did I ask earlier about changing my number?

```json
{
  "answer": "Earlier, in turn 6, you asked: How do I change my registered mobile number? [MEMORY]",
  "trace": [],
  "classification": {
    "category": "app_or_account",
    "confidence": 0.8845728039741516
  },
  "memory": {
    "buffer_words": 139,
    "dropped_turns": 8,
    "facts": {
      "name": "Aarav",
      "city": "Pune",
      "last_order_id": "ORD000266"
    },
    "recalled": [
      {
        "turn": 6,
        "text": "How do I change my registered mobile number?",
        "score": 0.5552092790603638
      },
      {
        "turn": 11,
        "text": "Remind me which order I complained about and what is my name?",
        "score": 0.30589908361434937
      }
    ]
  }
}
```

## Single versus multiple agents

A single agent keeps routing deterministic.
It shares one session memory across tools.
It is easier to test and debug locally.
Multiple agents could specialize in payments and delivery.
They would need coordination and shared state.
That adds latency and possible inconsistent decisions.
This prototype therefore uses one rule-based agent.
Production deployment would require authentication and human oversight.
