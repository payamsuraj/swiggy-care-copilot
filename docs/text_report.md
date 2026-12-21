# Part C - Ticket Text Classification

## Text preprocessing

Text is lowercased. URLs, mentions, hashtags, order references, punctuation and digits are removed.
Stopwords are removed except negation words.
WordNet noun lemmatization is used by default.

## Five preprocessing examples

- Original: the wallet payment did not go through yet money is gone, also unable to update my delivery address in the application
  - Processed: wallet payment not go yet money gone also unable update delivery address application

- Original: the promo code field does not load and the screen goes blank, need a quick solution
  - Processed: promo code field not load screen go blank need quick solution

- Original: I have been waiting since 46 minutes beyond the promised time, please help
  - Processed: waiting since minute beyond promised time please help

- Original: Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!
  - Processed: cancelled order last week money not returned also packed wrong item forgot extra side urgent

- Original: food still has not reached me after waiting so long, kindly resolve
  - Processed: food still not reached waiting long kindly resolve

## Stemming versus lemmatization

| Word | Stem | Lemma |
|---|---|---|
| studies | studi | study |
| delivering | deliv | delivering |
| orders | order | order |

Stemming uses heuristic suffix removal. Lemmatization preserves dictionary forms, although default noun lemmatization may not normalize verbs.

## Bag of Words and TF-IDF

### Bag of Words

- Vocabulary size: 204
- Matrix shape: (900, 204)
- Sparsity: 96.0692%

### TF-IDF

- Vocabulary size: 204
- Matrix shape: (900, 204)
- Sparsity: 96.0692%

These full-corpus vectorizers are for descriptive analysis only. Classification vectorizers must be fitted exclusively on training data.

## Manual TF-IDF calculation

TF = term count / document token count.
IDF = ln(N / document frequency).
TF-IDF = TF multiplied by IDF.

Example document: promised refund nothing come back account disappointed

Term: nothing

TF = 1 / 7 = 0.142857

IDF = ln(900 / 25) = 3.583519

TF-IDF = 0.142857 x 3.583519 = 0.511931

### Top five terms

| Term | TF | IDF | TF-IDF |
|---|---:|---:|---:|
| nothing | 0.142857 | 3.583519 | 0.511931 |
| come | 0.142857 | 3.583519 | 0.511931 |
| back | 0.142857 | 2.952247 | 0.421750 |
| promised | 0.142857 | 2.813411 | 0.401916 |
| account | 0.142857 | 2.612740 | 0.373249 |

The manual formula uses unsmoothed IDF and normalized term frequency. Scikit-learn's default TF-IDF uses smoothed IDF and L2 normalization, so values differ.

## Class balance

| Category | Tickets |
|---|---:|
| refund_status | 150 |
| wrong_or_missing_item | 150 |
| payment_failure | 150 |
| late_delivery | 150 |
| app_or_account | 150 |
| food_quality | 150 |

Total tickets: 900.

Number of categories: 6.

Balanced classes: True.

<!-- TFIDF_START -->
## TF-IDF logistic regression classifier

### Experimental setup

- Stratified 80/20 train-test split.
- Random seed: 42.
- Training tickets: 720.
- Testing tickets: 180.
- TF-IDF uses unigrams and bigrams.
- Vocabulary fitted on training data only.
- Logistic regression with C=1.0.
- Training vocabulary: 835.

### Test performance

- Accuracy: 0.966667
- Macro F1: 0.966744
- Required macro F1: 0.85
- Target achieved: True

### Per-class metrics

| category | precision | recall | f1-score | support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.966667 | 0.966667 | 0.966667 | 30.0 |
| food_quality | 1.0 | 0.966667 | 0.983051 | 30.0 |
| late_delivery | 0.966667 | 0.966667 | 0.966667 | 30.0 |
| payment_failure | 0.9375 | 1.0 | 0.967742 | 30.0 |
| refund_status | 0.935484 | 0.966667 | 0.95082 | 30.0 |
| wrong_or_missing_item | 1.0 | 0.933333 | 0.965517 | 30.0 |

### Confusion matrix

Rows represent actual categories. Columns represent predicted categories.

| actual_category | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 0 | 0 | 0 | 1 | 29 | 0 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 1 | 28 |

### Misclassified examples

Total incorrect predictions: 6.

| ticket_id | ticket_text | category | predicted_category | confidence | correct |
| --- | --- | --- | --- | --- | --- |
| T0273 | the masala dosa I paid for is missing in the delivery, also I was promised a refund but nothing has come back to my account | wrong_or_missing_item | refund_status | 0.402285 | False |
| T0547 | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | 0.409872 | False |
| T0177 | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | wrong_or_missing_item | late_delivery | 0.456753 | False |
| T0646 | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | 0.445968 | False |
| T0091 | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | 0.504874 | False |

The dataset contains synthetic complaints. Repeated templates may make classification easier than real customer support messages.

The same ticket split will be used for the MiniLM and PyTorch classifier.

Classifier confidence is a model probability and is not guaranteed to be calibrated.

<!-- TFIDF_END -->

<!-- MLP_START -->
## MiniLM embeddings and PyTorch MLP

### Architecture and training

- Encoder: all-MiniLM-L6-v2.
- Embedding dimensions: 384.
- Frozen pretrained sentence encoder.
- Architecture: 384 -> 128 -> 64 -> 6.
- ReLU hidden activations.
- Dropout: 0.20.
- Optimizer: Adam.
- Learning rate: 0.001.
- Weight decay: 0.0001.
- Loss: CrossEntropyLoss on raw logits.
- Batch size: 32.
- Epochs: 100.
- Random seed: 42.
- Device: CPU.
- Original ticket text used for semantic embeddings.
- Identical train/test ticket IDs as TF-IDF.
- Test evaluation uses eval mode and no_grad.

### Embedding shapes

- Training: (720, 384)
- Testing: (180, 384)

### Training loss

| epoch | training_loss |
| --- | --- |
| 1 | 1.742338 |
| 10 | 0.093118 |
| 20 | 0.026507 |
| 30 | 0.015957 |
| 40 | 0.012659 |
| 50 | 0.006934 |
| 60 | 0.009471 |
| 70 | 0.004186 |
| 80 | 0.004387 |
| 90 | 0.002642 |
| 100 | 0.00316 |

### Test performance

- Accuracy: 0.977778
- Macro F1: 0.977866

### Per-class metrics

| category | precision | recall | f1-score | support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.935484 | 0.966667 | 0.95082 | 30.0 |
| food_quality | 1.0 | 0.966667 | 0.983051 | 30.0 |
| late_delivery | 1.0 | 0.966667 | 0.983051 | 30.0 |
| payment_failure | 0.967742 | 1.0 | 0.983607 | 30.0 |
| refund_status | 0.966667 | 0.966667 | 0.966667 | 30.0 |
| wrong_or_missing_item | 1.0 | 1.0 | 1.0 | 30.0 |

### Confusion matrix

Rows are actual labels; columns are predictions.

| actual_category | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 0 | 29 | 0 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

### Misclassified examples

Total mistakes: 4.

| ticket_id | ticket_text | category | predicted_category | confidence | correct |
| --- | --- | --- | --- | --- | --- |
| T0514 | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | 0.4981450140476227 | False |
| T0646 | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | 0.9680039882659912 | False |
| T0091 | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | 0.9079859852790833 | False |
| T0756 | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | 0.8568800091743469 | False |

### Initial model comparison

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| TF-IDF Logistic Regression | 0.966667 | 0.966744 |
| MiniLM PyTorch MLP | 0.977778 | 0.977866 |

Both models use the same held-out tickets.
The synthetic dataset may contain repeated templates.
High test performance does not establish real-world reliability.
Detailed error comparison and routing selection follow separately.

<!-- MLP_END -->