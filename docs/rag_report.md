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

<!-- RAG_EVAL_START -->
## Retrieval evaluation

Twelve mandatory policy queries were evaluated.
Hit@1 checks whether the first result is correct.
Hit@3 checks whether any of the first three results is correct.
Fixed chunks count as correct when they overlap the expected policy.

Keyword baseline uses unique token overlap after stopword removal.

```text
 Method    Hit@1    Hit@3
  Fixed 0.833333 0.916667
Keyword 0.416667 0.666667
Section 0.833333 0.916667
```

### Individual retrieval results

```text
 Method                                                                 Query Expected        Top1                                    Top3  Top1_score  Hit@1  Hit@3
Section        My food reached after an hour, do I get anything for the wait?      P01         P04                         P04 | P01 | P03    0.445999      0      1
  Fixed        My food reached after an hour, do I get anything for the wait?      P01 F05:P03,P04         F05:P03,P04 | F01:P01 | F09:P07    0.410492      0      1
Keyword        My food reached after an hour, do I get anything for the wait?      P01         P04                         P04 | P01 | P05    2.000000      0      1
Section How long until the money is back in my bank account after cancelling?      P02         P02                         P02 | P05 | P07    0.533959      1      1
  Fixed How long until the money is back in my bank account after cancelling?      P02     F03:P02         F03:P02 | F07:P05,P06 | F09:P07    0.481800      1      1
Keyword How long until the money is back in my bank account after cancelling?      P02         P05                         P05 | P09 | P01    2.000000      0      0
Section                                       They forgot to include my raita      P03         P03                         P03 | P11 | P08    0.307988      1      1
  Fixed                                       They forgot to include my raita      P03 F04:P02,P03 F04:P02,P03 | F13:P10,P11 | F14:P11,P12    0.273965      1      1
Keyword                                       They forgot to include my raita      P03         P01                         P01 | P02 | P03    0.000000      0      1
Section                  The biryani was stone cold and soggy when it arrived      P04         P04                         P04 | P03 | P05    0.276282      1      1
  Fixed                  The biryani was stone cold and soggy when it arrived      P04 F05:P03,P04     F05:P03,P04 | F03:P02 | F04:P02,P03    0.248798      1      1
Keyword                  The biryani was stone cold and soggy when it arrived      P04         P04                         P04 | P01 | P02    1.000000      1      1
Section           Amount debited from my UPI but the order did not go through      P05         P05                         P05 | P06 | P07    0.519016      1      1
  Fixed           Amount debited from my UPI but the order did not go through      P05 F06:P04,P05 F06:P04,P05 | F07:P05,P06 | F08:P06,P07    0.470808      1      1
Keyword           Amount debited from my UPI but the order did not go through      P05         P02                         P02 | P05 | P01    4.000000      0      1
Section                             Can I pay by cash for a 3000 rupee order?      P06         P06                         P06 | P08 | P05    0.550656      1      1
  Fixed                             Can I pay by cash for a 3000 rupee order?      P06 F08:P06,P07     F08:P06,P07 | F01:P01 | F06:P04,P05    0.499395      1      1
Keyword                             Can I pay by cash for a 3000 rupee order?      P06         P01                         P01 | P02 | P05    1.000000      0      0
Section          I changed my mind right after placing the order, any charge?      P07         P07                         P07 | P03 | P08    0.408789      1      1
  Fixed          I changed my mind right after placing the order, any charge?      P07     F09:P07         F09:P07 | F06:P04,P05 | F15:P12    0.478136      1      1
Keyword          I changed my mind right after placing the order, any charge?      P07         P07                         P07 | P01 | P05    4.000000      1      1
Section                                       Can I use two coupons together?      P08         P08                         P08 | P06 | P07    0.424649      1      1
  Fixed                                       Can I use two coupons together?      P08 F10:P07,P08     F10:P07,P08 | F09:P07 | F08:P06,P07    0.379585      1      1
Keyword                                       Can I use two coupons together?      P08         P01                         P01 | P02 | P03    0.000000      0      0
Section               I got a new SIM and need to update my registered number      P09         P09                         P09 | P10 | P08    0.490538      1      1
  Fixed               I got a new SIM and need to update my registered number      P09 F11:P08,P09 F11:P08,P09 | F12:P09,P10 | F13:P10,P11    0.364624      1      1
Keyword               I got a new SIM and need to update my registered number      P09         P09                         P09 | P10 | P01    2.000000      1      1
Section                              The app freezes whenever I open the cart      P10         P10                         P10 | P04 | P06    0.530621      1      1
  Fixed                              The app freezes whenever I open the cart      P10 F13:P10,P11 F13:P10,P11 | F12:P09,P10 | F04:P02,P03    0.410987      1      1
Keyword                              The app freezes whenever I open the cart      P10         P10                         P10 | P01 | P02    1.000000      1      1
Section                     Do Gold members pay delivery fee on small orders?      P11         P11                         P11 | P06 | P01    0.662287      1      1
  Fixed                     Do Gold members pay delivery fee on small orders?      P11 F08:P06,P07         F08:P06,P07 | F01:P01 | F09:P07    0.484038      0      0
Keyword                     Do Gold members pay delivery fee on small orders?      P11         P11                         P11 | P06 | P01    4.000000      1      1
Section              Nobody solved my issue for three days, who do I talk to?      P12         P03                         P03 | P10 | P05    0.332236      0      0
  Fixed              Nobody solved my issue for three days, who do I talk to?      P12     F15:P12     F15:P12 | F13:P10,P11 | F04:P02,P03    0.304369      1      1
Keyword              Nobody solved my issue for three days, who do I talk to?      P12         P02                         P02 | P11 | P01    1.000000      0      0
```

### Top-1 retrieval failures

```text
 Method                                                                 Query Expected        Top1                            Top3  Top1_score  Hit@1  Hit@3
Section        My food reached after an hour, do I get anything for the wait?      P01         P04                 P04 | P01 | P03    0.445999      0      1
  Fixed        My food reached after an hour, do I get anything for the wait?      P01 F05:P03,P04 F05:P03,P04 | F01:P01 | F09:P07    0.410492      0      1
Keyword        My food reached after an hour, do I get anything for the wait?      P01         P04                 P04 | P01 | P05    2.000000      0      1
Keyword How long until the money is back in my bank account after cancelling?      P02         P05                 P05 | P09 | P01    2.000000      0      0
Keyword                                       They forgot to include my raita      P03         P01                 P01 | P02 | P03    0.000000      0      1
Keyword           Amount debited from my UPI but the order did not go through      P05         P02                 P02 | P05 | P01    4.000000      0      1
Keyword                             Can I pay by cash for a 3000 rupee order?      P06         P01                 P01 | P02 | P05    1.000000      0      0
Keyword                                       Can I use two coupons together?      P08         P01                 P01 | P02 | P03    0.000000      0      0
  Fixed                     Do Gold members pay delivery fee on small orders?      P11 F08:P06,P07 F08:P06,P07 | F01:P01 | F09:P07    0.484038      0      0
Section              Nobody solved my issue for three days, who do I talk to?      P12         P03                 P03 | P10 | P05    0.332236      0      0
Keyword              Nobody solved my issue for three days, who do I talk to?      P12         P02                 P02 | P11 | P01    1.000000      0      0
```

Keyword retrieval can fail when customers use
different vocabulary from the policy document.
For example, raita may not occur in a policy
describing missing food items.

Semantic retrieval can identify related concepts,
but overlapping food and delivery vocabulary
can also produce incorrect rankings.

## Evidence threshold calibration

- Selected MIN_SCORE: 0.2071781633
- False refusals: 0
- False acceptances: 0

```text
                                                                Query Expected  In_scope Top1    Score  Correct_policy  Accepted  False_refusal  False_acceptance
       My food reached after an hour, do I get anything for the wait?      P01      True  P04 0.445999           False      True          False             False
How long until the money is back in my bank account after cancelling?      P02      True  P02 0.533959            True      True          False             False
                                      They forgot to include my raita      P03      True  P03 0.307988            True      True          False             False
                 The biryani was stone cold and soggy when it arrived      P04      True  P04 0.276282            True      True          False             False
          Amount debited from my UPI but the order did not go through      P05      True  P05 0.519016            True      True          False             False
                            Can I pay by cash for a 3000 rupee order?      P06      True  P06 0.550656            True      True          False             False
         I changed my mind right after placing the order, any charge?      P07      True  P07 0.408789            True      True          False             False
                                      Can I use two coupons together?      P08      True  P08 0.424649            True      True          False             False
              I got a new SIM and need to update my registered number      P09      True  P09 0.490538            True      True          False             False
                             The app freezes whenever I open the cart      P10      True  P10 0.530621            True      True          False             False
                    Do Gold members pay delivery fee on small orders?      P11      True  P11 0.662287            True      True          False             False
             Nobody solved my issue for three days, who do I talk to?      P12      True  P03 0.332236           False      True          False             False
                                    What is the capital of Australia?     NONE     False  P11 0.020693           False     False          False             False
                           Recommend a good laptop under 60000 rupees     NONE     False  P10 0.138074           False     False          False             False
                                     How do I invest in mutual funds?     NONE     False  P02 0.046191           False     False          False             False
```

The threshold was calibrated using these same
15 evaluation questions. Therefore these results
are not independent evidence of generalization.
New unseen questions are needed for further validation.

A high similarity score does not guarantee
that the retrieved policy is correct.

## RAG versus fine-tuning

RAG retrieves information at inference time.
Fine-tuning changes the parameters of a model.
RAG allows policy updates without model retraining.
Fine-tuning can improve task-specific behavior.
RAG supports explicit source citations.
Fine-tuning does not guarantee factual recall.
RAG is suitable for frequently changing policies.
Both approaches require independent evaluation.

<!-- RAG_EVAL_END -->

<!-- MOCK_LLM_START -->
## Prompt engineering and mock LLM

- Goal: grounded customer support answers.
- Context: retrieved policies or verified memory.
- Constraint: no invented information.
- Format: fewer than 80 words with citations.
- Examples: grounded answer and refusal.
- Generator: deterministic extractive mock LLM.
- No external generation API or paid service.
- MIN_SCORE: 0.2071781633

## End-to-end answer evaluation

- Policy questions: 12
- Correct policy citations: 10
- Out-of-scope questions: 3
- Correct refusals: 3
- False refusals: 0
- False acceptances: 0
- Maximum answer words: 45

```text
                                                                Query Expected Top1    Score                                                                                                                                                                                                                                                           Answer Citation  Refused  Correct  Word_count
       My food reached after an hour, do I get anything for the wait?      P01  P04 0.445999                          Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]      P04    False    False          39
How long until the money is back in my bank account after cancelling?      P02  P02 0.533959 Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]      P02    False     True          45
                                      They forgot to include my raita      P03  P03 0.307988                                                         A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]      P03    False     True          33
                 The biryani was stone cold and soggy when it arrived      P04  P04 0.276282                          Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]      P04    False     True          39
          Amount debited from my UPI but the order did not go through      P05  P05 0.519016                               If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]      P05    False     True          37
                            Can I pay by cash for a 3000 rupee order?      P06  P06 0.550656                                                                              Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]      P06    False     True          31
         I changed my mind right after placing the order, any charge?      P07  P07 0.408789                   An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]      P07    False     True          43
                                      Can I use two coupons together?      P08  P08 0.424649                                                                                 Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]      P08    False     True          27
              I got a new SIM and need to update my registered number      P09  P09 0.490538                    The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]      P09    False     True          34
                             The app freezes whenever I open the cart      P10  P10 0.530621                                                    For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]      P10    False     True          34
                    Do Gold members pay delivery fee on small orders?      P11  P11 0.662287                                                                               Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]      P11    False     True          32
             Nobody solved my issue for three days, who do I talk to?      P12  P03 0.332236                                                         A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]      P03    False    False          33
                                    What is the capital of Australia?     NONE  P11 0.020693                                                                                                                                                                                                                               No policy found for this question.     NONE     True     True           6
                           Recommend a good laptop under 60000 rupees     NONE  P10 0.138074                                                                                                                                                                                                                               No policy found for this question.     NONE     True     True           6
                                     How do I invest in mutual funds?     NONE  P02 0.046191                                                                                                                                                                                                                               No policy found for this question.     NONE     True     True           6
```

## Limitations

The mock LLM extracts evidence rather than
performing unrestricted language generation.
It may return an incorrect policy when the
retriever ranks the wrong section first.
A similarity threshold cannot guarantee
correctness of an accepted policy.
Threshold calibration and evaluation used
the same questions, so generalization remains
unverified on independent queries.
Human review is required for uncertain cases.

<!-- MOCK_LLM_END -->
