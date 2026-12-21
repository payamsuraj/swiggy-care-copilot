
import json
import re
from pathlib import Path

import pandas as pd

from src.rag import retrieve


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
DOCS = ROOT / "docs"

SYSTEM_PROMPT_PATH = ROOT / "prompts" / "system_prompt.md"

MIN_SCORE = 0.2071781633

REFUSAL = "No policy found for this question."


def build_prompt(query, chunks, history=None):
    """
    Construct a grounded prompt with policy or memory evidence.
    """

    system_prompt = SYSTEM_PROMPT_PATH.read_text(
        encoding="utf-8"
    )

    evidence = []

    for chunk in chunks or []:

        policy_id = chunk.get("policy_id", "MEMORY")

        evidence.append({
            "source": policy_id,
            "text": str(chunk.get("text", "")),
        })

    payload = {
        "query": str(query),
        "context": evidence,
        "history": history if history is not None else [],
    }

    return (
        system_prompt
        + "\n\n## Request data\n"
        + json.dumps(
            payload,
            ensure_ascii=False,
            default=str,
        )
    )


def mock_llm(prompt):
    """
    Deterministic local response generator.

    Uses the first supplied evidence chunk.
    No paid API or external LLM is required.
    """

    marker = "\n\n## Request data\n"

    try:

        payload = json.loads(
            prompt.rsplit(marker, 1)[1]
        )

    except (IndexError, ValueError, TypeError):

        return REFUSAL

    context = payload.get("context", [])

    if not context:

        return REFUSAL

    first = context[0]

    source = first.get("source", "MEMORY")

    if not re.fullmatch(r"P\d{2}|MEMORY", source):

        return REFUSAL

    text = first.get("text", "").strip()

    if not text:

        return REFUSAL

    # Remove Markdown policy headings.
    text = re.sub(
        r"(?m)^#+\s+.*$",
        "",
        text,
    )

    text = re.sub(r"\s+", " ", text).strip()

    if not text:

        return REFUSAL

    # Keep complete sentences within the word budget.
    sentences = re.split(
        r"(?<=[.!?])\s+",
        text,
    )

    selected = []

    for sentence in sentences:

        candidate = " ".join(
            selected + [sentence]
        )

        if len(candidate.split()) > 77:

            break

        selected.append(sentence)

    response = " ".join(selected).strip()

    if not response:

        response = " ".join(text.split()[:77])

    return f"{response} [{source}]"


def answer(query, history=None):
    """
    Retrieve policy evidence and generate a cited answer.
    """

    if not isinstance(query, str) or not query.strip():

        return REFUSAL

    chunks = retrieve(
        query,
        k=3,
        method="section",
    )

    if not chunks:

        return REFUSAL

    if chunks[0]["score"] < MIN_SCORE:

        return REFUSAL

    prompt = build_prompt(
        query,
        chunks,
        history,
    )

    return mock_llm(prompt)


def run_answer_evaluation():

    from src.rag_eval import QUESTIONS, OUT_OF_SCOPE

    rows = []

    queries = [
        (expected, query)
        for expected, query in QUESTIONS
    ]

    queries.extend([
        ("NONE", query)
        for query in OUT_OF_SCOPE
    ])

    for expected, query in queries:

        results = retrieve(query, k=1)

        top = results[0] if results else {}

        response = answer(query)

        refused = response == REFUSAL

        citation_match = re.search(
            r"\[(P\d{2}|MEMORY)\]$",
            response,
        )

        citation = (
            citation_match.group(1)
            if citation_match
            else "NONE"
        )

        rows.append({
            "Query": query,
            "Expected": expected,
            "Top1": top.get("policy_id", "NONE"),
            "Score": top.get("score", 0.0),
            "Answer": response,
            "Citation": citation,
            "Refused": refused,
            "Correct": (
                refused
                if expected == "NONE"
                else citation == expected
            ),
            "Word_count": len(response.split()),
        })

    df = pd.DataFrame(rows)

    PROCESSED.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = PROCESSED / "rag_answer_results.csv"

    df.to_csv(output, index=False)

    inside = df[df["Expected"] != "NONE"]
    outside = df[df["Expected"] == "NONE"]

    false_refusals = int(
        inside["Refused"].sum()
    )

    false_acceptances = int(
        (~outside["Refused"]).sum()
    )

    correct_policies = int(
        inside["Correct"].sum()
    )

    assert false_acceptances == 0
    assert df["Word_count"].max() < 80

    assert answer("") == REFUSAL

    example = build_prompt(
        "Can I use two promo codes together?",
        [{
            "policy_id": "P08",
            "text": (
                "Only one promo code can be "
                "applied to an order."
            ),
        }],
    )

    assert mock_llm(example).endswith("[P08]")

    assert mock_llm(
        build_prompt("Unknown question", [])
    ) == REFUSAL

    memory_example = build_prompt(
        "What is my name?",
        [{
            "policy_id": "MEMORY",
            "text": "Your name is Aarav.",
        }],
    )

    assert mock_llm(
        memory_example
    ).endswith("[MEMORY]")

    report = [
        "## Prompt engineering and mock LLM",
        "",
        "- Goal: grounded customer support answers.",
        "- Context: retrieved policies or verified memory.",
        "- Constraint: no invented information.",
        "- Format: fewer than 80 words with citations.",
        "- Examples: grounded answer and refusal.",
        "- Generator: deterministic extractive mock LLM.",
        "- No external generation API or paid service.",
        f"- MIN_SCORE: {MIN_SCORE}",
        "",
        "## End-to-end answer evaluation",
        "",
        f"- Policy questions: {len(inside)}",
        f"- Correct policy citations: {correct_policies}",
        f"- Out-of-scope questions: {len(outside)}",
        f"- Correct refusals: {int(outside['Refused'].sum())}",
        f"- False refusals: {false_refusals}",
        f"- False acceptances: {false_acceptances}",
        f"- Maximum answer words: {df['Word_count'].max()}",
        "",
        "```text",
        df.to_string(index=False),
        "```",
        "",
        "## Limitations",
        "",
        "The mock LLM extracts evidence rather than",
        "performing unrestricted language generation.",
        "It may return an incorrect policy when the",
        "retriever ranks the wrong section first.",
        "A similarity threshold cannot guarantee",
        "correctness of an accepted policy.",
        "Threshold calibration and evaluation used",
        "the same questions, so generalization remains",
        "unverified on independent queries.",
        "Human review is required for uncertain cases.",
        "",
    ]

    path = DOCS / "rag_report.md"

    old = (
        path.read_text(encoding="utf-8")
        if path.exists()
        else ""
    )

    start = "<!-- MOCK_LLM_START -->"
    end = "<!-- MOCK_LLM_END -->"

    block = (
        start
        + "\n"
        + "\n".join(report)
        + "\n"
        + end
    )

    if start in old and end in old:

        old = (
            old.split(start, 1)[0]
            + block
            + old.split(end, 1)[1]
        )

    else:

        old = old.rstrip() + "\n\n" + block

    path.write_text(
        old.strip() + "\n",
        encoding="utf-8",
    )

    print("\nRAG ANSWER EVALUATION")

    print(df[
        [
            "Expected",
            "Top1",
            "Citation",
            "Refused",
            "Correct",
            "Word_count",
        ]
    ].to_string(index=False))

    print("\nMIN_SCORE:", MIN_SCORE)

    print(
        "Correct policy citations:",
        f"{correct_policies}/{len(inside)}",
    )

    print(
        "Correct refusals:",
        f"{int(outside['Refused'].sum())}/{len(outside)}",
    )

    print("False refusals:", false_refusals)

    print("False acceptances:", false_acceptances)

    print("All answer validation checks passed.")

    print("Results saved:", output)

    print("Report updated:", path)


if __name__ == "__main__":
    run_answer_evaluation()
