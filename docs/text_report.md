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
