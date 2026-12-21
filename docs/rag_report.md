# Rag Report

Pending actual execution and results.

<!-- POLICY_STORE_START -->
# Part D - RAG Policy Retrieval

## Policy chunking

- Section-based chunks: 12
- Fixed-size chunks: 15
- Fixed chunk size: 200 characters
- Fixed chunk overlap: 0 characters
- Policy IDs: P01, P02, P03, P04, P05, P06, P07, P08, P09, P10, P11, P12
- Embedding model: all-MiniLM-L6-v2
- Section embedding shape: (12, 384)
- Fixed embedding shape: (15, 384)

Section chunking preserves complete policy rules.
Fixed-size chunking may split sentences, words and policy conditions.

## Examples of broken fixed-size chunks

### F02

Policies overlapped: ['P01', 'P02']

```text
 more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.

## P02 - Refund Timelines
Approved refunds go back to the original paym
```

Boundary splits a word: 'to the original payment method. Wallet r'

### F03

Policies overlapped: ['P02']

```text
ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl
```

Boundary splits a word: 'hen the order was placed.\n\n## P03 - Miss'

### F05

Policies overlapped: ['P03', 'P04']

```text
, whichever the customer prefers.

## P04 - Food Quality Complaints
Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a ref
```

Boundary splits a word: 'laints receive a refund of up to 100 per'

## Cosine similarity validation

- Manual formula: dot(a,b)/(norm(a)*norm(b))
- Random seed: 42
- Compared pairs: 30
- Maximum absolute difference: 6.74046539695e-08
- Required tolerance: 0.000001
- Validation: PASSED

## Storage

Policy metadata is stored in JSON files.
Embeddings are stored in NumPy NPY files.
No paid vector database is required.

<!-- POLICY_STORE_END -->
