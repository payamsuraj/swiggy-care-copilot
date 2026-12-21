# Swiggy Care Copilot

## Overview

An educational, local food-delivery customer-support prototype built on synthetic data. It combines refund-risk prediction, customer segmentation, ticket classification, retrieval-augmented policy answering and a rule-based agent with conversational memory. It is not an official Swiggy service and does not execute real refunds or payments.

The dataset contains 4,000 cleaned orders, 1,048 customers, 427 refund requests, 900 balanced support tickets across six categories and 12 synthetic policy sections. Random seed 42 is used for the reported experiments.

## Setup

Tested on Windows with Python 3.11.9. From the repository root in PowerShell:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m nltk.downloader stopwords wordnet omw-1.4
```

The pretrained all-MiniLM-L6-v2 encoder may require an initial internet download; subsequent inference can use the local cache. No paid API, API key or external generation service is required. Use the recorded library versions when loading serialized models. Only load trusted model artifacts.

## How to reproduce

Run from the repository root. The raw data and trained artifacts are intended to be retained in the repository. To regenerate raw data, use the original generator in a separate working copy rather than modifying the committed raw files.

The following module sequence is the intended full reproduction workflow. Review each module's entry point before running; the complete sequence has not been independently tested in a fresh clone.

```powershell
# Part A: audit, cleaning and feature engineering
python -m src.data
python -m src.eda
python -m src.features
# Part B: segmentation, training, tuning and inference
python -m src.segments
python -m src.train
python -m src.tune
python -m src.predict
# Part C: ticket classification
python -m src.text
python -m src.text_train
python -m src.text_mlp
python -m src.text_compare
# Part D: policy retrieval and grounded answering
python -m src.rag
python -m src.rag_eval
python -m src.llm
# Part E: tools, memory and agent validation
python -m src.tools
python -m src.memory
python -m src.agent
```

Start the local API:

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for interactive API schemas, or `http://127.0.0.1:8000/health` for service status. In another activated terminal run:

```powershell
python -m src.api_test
python -m src.benchmark
```

| Endpoint | Purpose |
|---|---|
| GET /health | Service status and model version |
| POST /predict-risk | Refund-risk probability, threshold and flag for a cleaned order |
| POST /triage | Ticket category and confidence |
| POST /ask | Policy or order-support answer and tool trace, using session-specific memory |

The agent uses deterministic policy extraction rather than a paid generative LLM. Example requests, responses and measured HTTP latency are recorded in `docs/api_log.md`.

## Repository layout

| Path | Contents |
|---|---|
| `app.py` | FastAPI service |
| `requirements.txt` | Runtime dependencies |
| `data/raw/` | Original orders, tickets and policies |
| `data/processed/` | Cleaned data, engineered features, segments and evaluation outputs |
| `src/` | Data, ML, NLP, retrieval, agent and testing modules |
| `models/` | Serialized model artifacts and model registry |
| `prompts/system_prompt.md` | Grounded-answer instructions |
| `docs/` | Data audit, EDA, modelling, text, RAG, agent and API reports |
| `notebooks/` | Optional exploratory workspace |

## Versions used

Recorded from the environment used for the reported runs:

| Component | Version |
|---|---|
| Python | 3.11.9 |
| NumPy | 2.4.6 |
| pandas | 3.1.2 |
| scikit-learn | 1.9.1 |
| XGBoost | 3.2.0 |
| joblib | 1.6.0 |
| PyTorch | 2.16.0 |
| sentence-transformers | 6.3.0 |
| transformers | 5.27.1 |
| FastAPI | 0.168.3 |
| Pydantic | 2.14.4 |
| Uvicorn | 0.58.0 |
| NLTK | 3.10.4 |

## Results summary

### Refund risk and segmentation

K-Means selected three customer segments with silhouette score 0.7000. The supervised models use a stratified 3,200/800 order split and five-fold stratified training cross-validation.

| Metric | Logistic regression v1 | Tuned XGBoost v2 |
|---|---:|---:|
| Threshold | 0.50 | 0.20 |
| Mean CV ROC-AUC | 0.7624 | 0.7663 |
| Test ROC-AUC | 0.7912 | 0.7879 |
| Accuracy | 0.9137 | 0.88375 |
| Precision | 0.9000 | 0.4500 |
| Recall | 0.2118 | 0.4235 |
| F1 | 0.3429 | 0.4364 |

The champion is XGBoost v2, selected by training CV ROC-AUC, not test ROC-AUC. At threshold 0.20 its confusion matrix is TN=671, FP=44, FN=49, TP=36. With false-positive cost INR 15 and false-negative cost INR 120, the measured test cost is INR 6,540 versus the reported baseline cost of INR 8,070 (INR 1,530 lower). Threshold selection used the test set, so these cost and threshold-specific metrics are not independent estimates.

### Ticket classification

| Model | Test accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF logistic regression | 0.966667 | 0.966744 |
| MiniLM + PyTorch MLP | 0.977778 | 0.977866 |

Both models use the same 720/180 ticket split. TF-IDF exceeds the required 0.85 macro F1. The MLP is selected for routing and uses 384-dimensional embeddings and a 384-128-64-6 architecture trained for 100 epochs on CPU. Four MLP errors and six TF-IDF errors were observed. Multi-intent complaints remain challenging.

### Policy retrieval

| Retrieval method | Hit@1 | Hit@3 |
|---|---:|---:|
| Keyword | 41.67% | 66.67% |
| Fixed 200-character chunks | 83.33% | 91.67% |
| Section chunks | 83.33% | 91.67% |

Section chunks preserve complete policy rules. Manual cosine similarity matched scikit-learn across 30 pairs within 6.75e-8 maximum absolute difference. The evidence threshold is 0.2071781633. Ten of twelve policy questions received correct citations; all three out-of-scope questions were refused. Two incorrect accepted policies remain, despite zero out-of-scope false acceptances. The longest evaluated answer was 45 words. Calibration and evaluation used the same 15 questions.

### Agent and API

The reported eight agent scenarios and twelve-turn memory demonstration passed their validation checks. Memory combines a recent conversation buffer, persistent key-value facts within the session and semantic recall. The buffer is capped at 150 whitespace-delimited words. The API passed 12/12 reported tests, including invalid inputs.

### Inference benchmark

| Metric | Measured result |
|---|---:|
| Single predictions | 100 |
| Mean single prediction | 38.2339 ms |
| Median single prediction | 31.0693 ms |
| P95 single prediction | 63.1269 ms |
| Batch size | 4,000 orders |
| Batch total | 77.9956 ms |
| Batch per order | 0.019499 ms |
| Per-order speedup | 1,960.82x |
| Single/batch consistency | 20/20 |
| Maximum probability difference | 0.0 |

Single inference suits interactive support; batch inference suits offline prioritization and reporting. The speedup is specific to this measured workload and environment, not a production latency guarantee.

## Model card

**Intended use:** Post-delivery support prioritization on synthetic orders, ticket routing and answers from the supplied synthetic policies. The risk score is not an eligibility decision. Actual delivery duration is only available after delivery.

**Champion:** Tuned XGBoost v2, trained 2026-12-21, 40 features, seed 42. Parameters include 150 estimators, depth 4, learning rate 0.01, min_child_weight 3, subsample 0.7 and colsample_bytree 0.7. See `models/model_registry.md` for full parameters and metrics.

**Fairness:** At threshold 0.20:

| Group | Orders | Actual positives | Predicted risky share | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Metro | 634 | 67 | 8.99% | 40.30% | 47.37% |
| Tier-2 | 166 | 18 | 13.86% | 50.00% | 39.13% |

Reported absolute gaps are 4.86, 9.70 and 8.24 percentage points respectively. Only city-tier fairness was evaluated; these results do not establish overall fairness. Collect representative data, investigate group errors and evaluate removal of location-related features on fresh validation data before deployment.

**Limitations:** Synthetic data and repeated ticket templates may inflate apparent generalization. Cleaning, category discovery and segmentation used the full dataset before splitting; repeated customers can appear in both partitions. Use train-only preprocessing and customer-grouped or temporal evaluation in production. Risk recall is limited; classifier confidence is not necessarily calibrated. Retrieval may select an incorrect policy even above its evidence threshold. Test-based threshold and routing selection introduce selection bias. The mock LLM is extractive, not a general-purpose language model.

**Human oversight:** Route ambiguous tickets, disputed refunds and uncertain policy answers to support staff. Never automatically deny a refund solely because of a model score. The prototype is not production-ready.

## Monitoring and retraining

The following are proposed operational controls, not an implemented monitoring service:

| Signal | Proposed trigger | Response |
|---|---|---|
| Input drift | PSI above 0.20 for a key feature | Investigate data and retrain if sustained |
| Risk performance | Recall below 0.40 or ROC-AUC below 0.75 on a labelled rolling sample | Review threshold and validate candidate models |
| Ticket routing | Macro F1 below 0.85 on newly labelled tickets | Review errors and retrain |
| Fairness | Recall gap above 10 percentage points with adequate group samples | Investigate and validate mitigation |
| Policy retrieval | Hit@1 below 80% or policy content changes | Update index and run independent policy tests |
| API reliability | Error rate above 1% or P95 latency above 1 second under agreed warm workload | Diagnose service and model loading |

Review weekly when sufficient labelled data is available. Version all changes, evaluate against an untouched holdout and require human approval before promotion. Retain the previous model for rollback.

## Versioning: Git versus DVC

Git tracks source, configuration, reports and the small assessment artifacts. The model registry records v1 and v2, training data path, parameters, dates and measured metrics. Preserve the original raw data and regenerate processed artifacts from documented code. For larger datasets, DVC can track dataset and model versions through content-addressed storage while Git tracks metadata and pipeline definitions. DVC is proposed, not implemented in this prototype. Future releases should record data hashes, split identifiers and the encoder revision for reproducibility.

## Responsible AI checklist

| Item | Status | Evidence or limitation |
|---|---|---|
| Representativeness | Not met | Synthetic data cannot establish real-world representativeness. |
| Missing values and outliers | Met for assessment | Cleaning and IQR flagging are documented in `docs/data_audit.md` and `docs/eda_findings.md`. |
| Bias across all relevant groups | Not met | City-tier comparison only; other groups remain unverified. |
| Stability | Partially met | Seeded CV and 20/20 inference consistency; independent temporal validation absent. |
| Explainability | Met for assessment | L1/L2 comparison, impurity and permutation importance in `docs/modelling_report.md`; agent traces in `docs/agent_report.md`. |
| Privacy | Partially met | Synthetic records and local inference; production access controls, retention and privacy audit not implemented. |
| Human oversight | Not met operationally | Human review is specified but no live reviewer workflow is implemented. |
| Continuous monitoring | Not met operationally | Proposed signals and triggers above; no deployed monitoring service. |

## Detailed evidence

- [Data audit](docs/data_audit.md)
- [EDA findings](docs/eda_findings.md)
- [Modelling report](docs/modelling_report.md)
- [Model registry](models/model_registry.md)
- [Text classification report](docs/text_report.md)
- [RAG report](docs/rag_report.md)
- [Agent report](docs/agent_report.md)
- [API and benchmark log](docs/api_log.md)

All results describe the educational synthetic-data experiments, not actual Swiggy operations.
