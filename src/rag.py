
import re
import json
from pathlib import Path
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]

POLICY_PATH = ROOT / "data" / "raw" / "policies.md"
PROCESSED = ROOT / "data" / "processed"
DOCS = ROOT / "docs"

ENCODER_NAME = "all-MiniLM-L6-v2"
RANDOM_STATE = 42


@lru_cache(maxsize=1)
def get_encoder():
    return SentenceTransformer(
        ENCODER_NAME,
        device="cpu",
        local_files_only=True,
    )


def read_policies():
    return POLICY_PATH.read_text(encoding="utf-8")


def chunk_by_section(text):
    pattern = r"(?m)^##\s+(P\d{2})\s*[-–]\s*(.+)$"

    matches = list(re.finditer(pattern, text))
    chunks = []

    for i, match in enumerate(matches):

        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(text)
        )

        chunks.append({
            "policy_id": match.group(1),
            "title": match.group(2).strip(),
            "text": text[match.start():end].strip(),
            "start": match.start(),
            "end": end,
        })

    return chunks


def chunk_fixed(text, chunk_size=200):

    sections = chunk_by_section(text)
    chunks = []

    for start in range(0, len(text), chunk_size):

        end = min(start + chunk_size, len(text))

        policy_ids = [
            section["policy_id"]
            for section in sections
            if start < section["end"]
            and end > section["start"]
        ]

        chunks.append({
            "chunk_id": f"F{len(chunks) + 1:02d}",
            "text": text[start:end],
            "policy_ids": policy_ids,
            "start": start,
            "end": end,
        })

    return chunks


def embed_texts(texts):

    return get_encoder().encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def cosine(a, b):

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def validate_cosine(embeddings):

    rng = np.random.default_rng(RANDOM_STATE)
    differences = []

    for _ in range(30):

        i, j = rng.choice(
            len(embeddings),
            size=2,
            replace=False,
        )

        manual = cosine(
            embeddings[i],
            embeddings[j],
        )

        sklearn_score = float(
            cosine_similarity(
                embeddings[i:i+1],
                embeddings[j:j+1],
            )[0, 0]
        )

        differences.append(
            abs(manual - sklearn_score)
        )

    maximum = max(differences)

    assert maximum <= 1e-6

    return maximum


def build_policy_store():

    PROCESSED.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)

    text = read_policies()

    sections = chunk_by_section(text)
    fixed = chunk_fixed(text)

    expected_ids = [
        f"P{i:02d}" for i in range(1, 13)
    ]

    assert [
        x["policy_id"] for x in sections
    ] == expected_ids

    section_embeddings = embed_texts(
        [x["text"] for x in sections]
    )

    fixed_embeddings = embed_texts(
        [x["text"] for x in fixed]
    )

    assert section_embeddings.shape == (12, 384)
    assert fixed_embeddings.shape == (len(fixed), 384)

    max_difference = validate_cosine(
        section_embeddings
    )

    (PROCESSED / "policy_sections.json").write_text(
        json.dumps(
            sections,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    (PROCESSED / "policy_fixed_chunks.json").write_text(
        json.dumps(
            fixed,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    np.save(
        PROCESSED / "policy_section_embeddings.npy",
        section_embeddings,
    )

    np.save(
        PROCESSED / "policy_fixed_embeddings.npy",
        fixed_embeddings,
    )

    load_policy_store.cache_clear()

    report = [
        "# Part D - RAG Policy Retrieval",
        "",
        "## Policy chunking",
        "",
        f"- Section-based chunks: {len(sections)}",
        f"- Fixed-size chunks: {len(fixed)}",
        "- Fixed chunk size: 200 characters",
        "- Fixed chunk overlap: 0 characters",
        f"- Policy IDs: {', '.join(expected_ids)}",
        f"- Embedding model: {ENCODER_NAME}",
        f"- Section embedding shape: {section_embeddings.shape}",
        f"- Fixed embedding shape: {fixed_embeddings.shape}",
        "",
        "Section chunking preserves complete policy rules.",
        "Fixed-size chunking may split sentences, "
        "words and policy conditions.",
        "",
        "## Examples of broken fixed-size chunks",
        "",
    ]

    examples = []

    for chunk in fixed:

        end = chunk["end"]

        if (
            end < len(text)
            and text[end - 1].isalnum()
            and text[end].isalnum()
        ):
            examples.append(chunk)

    for chunk in examples[:3]:

        report.extend([
            f"### {chunk['chunk_id']}",
            "",
            f"Policies overlapped: {chunk['policy_ids']}",
            "",
            "```text",
            chunk["text"],
            "```",
            "",
            "Boundary splits a word: "
            + repr(
                text[
                    max(0, chunk["end"] - 20):
                    chunk["end"] + 20
                ]
            ),
            "",
        ])

    report.extend([
        "## Cosine similarity validation",
        "",
        "- Manual formula: dot(a,b)/(norm(a)*norm(b))",
        "- Random seed: 42",
        "- Compared pairs: 30",
        f"- Maximum absolute difference: {max_difference:.12g}",
        "- Required tolerance: 0.000001",
        "- Validation: PASSED",
        "",
        "## Storage",
        "",
        "Policy metadata is stored in JSON files.",
        "Embeddings are stored in NumPy NPY files.",
        "No paid vector database is required.",
        "",
    ])

    report_path = DOCS / "rag_report.md"

    start_marker = "<!-- POLICY_STORE_START -->"
    end_marker = "<!-- POLICY_STORE_END -->"

    section = (
        start_marker + "\n"
        + "\n".join(report)
        + "\n" + end_marker
    )

    previous = (
        report_path.read_text(encoding="utf-8")
        if report_path.exists()
        else ""
    )

    if start_marker in previous and end_marker in previous:
        previous = (
            previous.split(start_marker, 1)[0]
            + section
            + previous.split(end_marker, 1)[1]
        )
    else:
        previous = previous.rstrip() + "\n\n" + section

    report_path.write_text(
        previous.strip() + "\n",
        encoding="utf-8",
    )

    print("Section chunks:", len(sections))
    print("Fixed chunks:", len(fixed))
    print("Section embeddings:", section_embeddings.shape)
    print("Fixed embeddings:", fixed_embeddings.shape)
    print("Broken chunk examples:", len(examples[:3]))
    print("Maximum cosine difference:", max_difference)
    print("Cosine validation: PASSED")
    print("Policy store saved successfully.")
    print("Report saved:", report_path)


@lru_cache(maxsize=2)
def load_policy_store(method="section"):

    if method == "section":
        metadata_file = "policy_sections.json"
        embedding_file = "policy_section_embeddings.npy"

    elif method == "fixed":
        metadata_file = "policy_fixed_chunks.json"
        embedding_file = "policy_fixed_embeddings.npy"

    else:
        raise ValueError("Unknown chunking method.")

    chunks = json.loads(
        (PROCESSED / metadata_file).read_text(
            encoding="utf-8"
        )
    )

    embeddings = np.load(
        PROCESSED / embedding_file,
        allow_pickle=False,
    )

    return chunks, embeddings


def retrieve(query, k=3, method="section"):

    if not isinstance(query, str) or not query.strip():
        return []

    if k <= 0:
        return []

    chunks, embeddings = load_policy_store(method)

    query_embedding = embed_texts(
        [query.strip()]
    )[0]

    scores = [
        cosine(query_embedding, vector)
        for vector in embeddings
    ]

    indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )[:k]

    return [
        {
            **chunks[i],
            "score": float(scores[i]),
        }
        for i in indices
    ]


if __name__ == "__main__":
    build_policy_store()
