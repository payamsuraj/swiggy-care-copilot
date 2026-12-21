
from pathlib import Path
from collections import Counter
import re
import math

import pandas as pd
import numpy as np

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DOCS_DIR = ROOT_DIR / "docs"
MODELS_DIR = ROOT_DIR / "models"

RANDOM_STATE = 42

STOP_WORDS = set(stopwords.words("english"))

# Preserve negation because it changes complaint meaning.
STOP_WORDS -= {"no", "not", "nor", "never"}

STEMMER = PorterStemmer()
LEMMATIZER = WordNetLemmatizer()


def clean_text(text):
    """Remove unwanted patterns and tokenize text."""

    text = str(text).lower()

    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"\bord[\s-]*\d+\b", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)

    return text.split()


def preprocess_text(text, method="lemma"):
    """Remove stopwords and normalize tokens."""

    tokens = clean_text(text)

    tokens = [
        word for word in tokens
        if word not in STOP_WORDS
    ]

    if method == "stem":
        tokens = [
            STEMMER.stem(word)
            for word in tokens
        ]

    elif method == "lemma":
        tokens = [
            LEMMATIZER.lemmatize(word)
            for word in tokens
        ]

    else:
        raise ValueError("Use stem or lemma.")

    return " ".join(tokens)


def calculate_sparsity(matrix):
    """Percentage of matrix entries equal to zero."""

    total = matrix.shape[0] * matrix.shape[1]

    return 100 * (1 - matrix.nnz / total)


def manual_tfidf(documents, document_index=0):
    """Calculate unsmoothed TF-IDF manually."""

    tokenized = [
        document.split()
        for document in documents
    ]

    n_documents = len(tokenized)

    document = tokenized[document_index]

    counts = Counter(document)

    results = []

    for term, count in counts.items():

        tf = count / len(document)

        df = sum(
            term in tokens
            for tokens in tokenized
        )

        idf = math.log(n_documents / df)

        results.append({
            "term": term,
            "count": count,
            "document_frequency": df,
            "tf": tf,
            "idf": idf,
            "tfidf": tf * idf,
        })

    return pd.DataFrame(results).sort_values(
        "tfidf",
        ascending=False,
    )


def run_text_preprocessing():

    tickets = pd.read_csv(
        RAW_DIR / "tickets.csv"
    )

    print("\nPART C: TEXT PREPROCESSING")

    print("Dataset shape:", tickets.shape)

    print("\nClass distribution:")
    print(tickets["category"].value_counts())

    tickets["cleaned_text"] = tickets[
        "ticket_text"
    ].apply(preprocess_text)

    assert tickets["cleaned_text"].str.strip().ne("").all()

    examples = tickets.sample(
        5,
        random_state=RANDOM_STATE,
    )

    print("\nFIVE PREPROCESSING EXAMPLES")

    report = [
        "# Part C - Ticket Text Classification",
        "",
        "## Text preprocessing",
        "",
        "Text is lowercased. URLs, mentions, hashtags, "
        "order references, punctuation and digits are removed.",
        "Stopwords are removed except negation words.",
        "WordNet noun lemmatization is used by default.",
        "",
        "## Five preprocessing examples",
        "",
    ]

    for _, row in examples.iterrows():

        original = row["ticket_text"]
        cleaned = row["cleaned_text"]

        print("\nOriginal:", original)
        print("Processed:", cleaned)

        report.extend([
            f"- Original: {original}",
            f"  - Processed: {cleaned}",
            "",
        ])

    report.extend([
        "## Stemming versus lemmatization",
        "",
        "| Word | Stem | Lemma |",
        "|---|---|---|",
    ])

    for word in ["studies", "delivering", "orders"]:

        stem = STEMMER.stem(word)
        lemma = LEMMATIZER.lemmatize(word)

        print(word, stem, lemma)

        report.append(
            f"| {word} | {stem} | {lemma} |"
        )

    report.extend([
        "",
        "Stemming uses heuristic suffix removal. "
        "Lemmatization preserves dictionary forms, "
        "although default noun lemmatization may not "
        "normalize verbs.",
        "",
        "## Bag of Words and TF-IDF",
        "",
    ])

    documents = tickets["cleaned_text"].tolist()

    bow_vectorizer = CountVectorizer()

    bow_matrix = bow_vectorizer.fit_transform(
        documents
    )

    tfidf_vectorizer = TfidfVectorizer()

    tfidf_matrix = tfidf_vectorizer.fit_transform(
        documents
    )

    for name, matrix, vectorizer in [
        ("Bag of Words", bow_matrix, bow_vectorizer),
        ("TF-IDF", tfidf_matrix, tfidf_vectorizer),
    ]:

        vocabulary_size = len(
            vectorizer.vocabulary_
        )

        sparsity = calculate_sparsity(matrix)

        print("\n", name)
        print("Vocabulary:", vocabulary_size)
        print("Shape:", matrix.shape)
        print("Sparsity:", round(sparsity, 4))

        report.extend([
            f"### {name}",
            "",
            f"- Vocabulary size: {vocabulary_size}",
            f"- Matrix shape: {matrix.shape}",
            f"- Sparsity: {sparsity:.4f}%",
            "",
        ])

    report.extend([
        "These full-corpus vectorizers are for descriptive "
        "analysis only. Classification vectorizers must "
        "be fitted exclusively on training data.",
        "",
        "## Manual TF-IDF calculation",
        "",
        "TF = term count / document token count.",
        "IDF = ln(N / document frequency).",
        "TF-IDF = TF multiplied by IDF.",
        "",
    ])

    manual = manual_tfidf(documents)

    print("\nManual TF-IDF top five terms:")
    print(manual.head(5).to_string(index=False))

    top = manual.iloc[0]

    token_count = len(documents[0].split())

    report.extend([
        f"Example document: {documents[0]}",
        "",
        f"Term: {top['term']}",
        "",
        f"TF = {int(top['count'])} / "
        f"{token_count} = {top['tf']:.6f}",
        "",
        f"IDF = ln({len(documents)} / "
        f"{int(top['document_frequency'])}) "
        f"= {top['idf']:.6f}",
        "",
        f"TF-IDF = {top['tf']:.6f} x "
        f"{top['idf']:.6f} = {top['tfidf']:.6f}",
        "",
        "### Top five terms",
        "",
        "| Term | TF | IDF | TF-IDF |",
        "|---|---:|---:|---:|",
    ])

    for _, row in manual.head(5).iterrows():

        report.append(
            f"| {row['term']} | "
            f"{row['tf']:.6f} | "
            f"{row['idf']:.6f} | "
            f"{row['tfidf']:.6f} |"
        )

    report.extend([
        "",
        "The manual formula uses unsmoothed IDF "
        "and normalized term frequency. Scikit-learn's "
        "default TF-IDF uses smoothed IDF and L2 "
        "normalization, so values differ.",
        "",
        "## Class balance",
        "",
        "| Category | Tickets |",
        "|---|---:|",
    ])

    counts = tickets["category"].value_counts()

    for category, count in counts.items():

        report.append(
            f"| {category} | {count} |"
        )

    report.extend([
        "",
        f"Total tickets: {len(tickets)}.",
        "",
        f"Number of categories: {len(counts)}.",
        "",
        f"Balanced classes: {counts.nunique() == 1}.",
        "",
    ])

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    DOCS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = PROCESSED_DIR / "tickets_clean.csv"

    tickets.to_csv(output, index=False)

    report_path = DOCS_DIR / "text_report.md"

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\nProcessed tickets saved:", output)
    print("Text report saved:", report_path)
    print("Text preprocessing completed successfully.")


if __name__ == "__main__":
    run_text_preprocessing()



# Ticket classification inference

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def load_ticket_classifier():
    import torch
    from sentence_transformers import SentenceTransformer
    from src.text_mlp import TicketMLP

    root = Path(__file__).resolve().parents[1]

    checkpoint = torch.load(
        root / "models" / "ticket_mlp_v1.pt",
        map_location="cpu",
        weights_only=True,
    )

    encoder = SentenceTransformer(
        checkpoint["encoder_name"],
        device="cpu",
    )

    model = TicketMLP(
        input_dim=checkpoint["input_dim"],
        num_classes=checkpoint["num_classes"],
    )

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return encoder, model, checkpoint["classes"]


def classify_ticket(text):
    import torch

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Ticket text must not be empty.")

    encoder, model, classes = load_ticket_classifier()

    embedding = encoder.encode(
        [text.strip()],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    features = torch.tensor(
        embedding,
        dtype=torch.float32,
    )

    with torch.no_grad():
        logits = model(features)
        probabilities = torch.softmax(logits, dim=1)
        confidence, prediction = probabilities.max(dim=1)

    return {
        "category": classes[prediction.item()],
        "confidence": float(confidence.item()),
    }
