
import re
from pathlib import Path

import pandas as pd

from src.rag import retrieve, load_policy_store


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PROCESSED = ROOT / "data" / "processed"


QUESTIONS = [
    ("P01", "My food reached after an hour, do I get anything for the wait?"),
    ("P02", "How long until the money is back in my bank account after cancelling?"),
    ("P03", "They forgot to include my raita"),
    ("P04", "The biryani was stone cold and soggy when it arrived"),
    ("P05", "Amount debited from my UPI but the order did not go through"),
    ("P06", "Can I pay by cash for a 3000 rupee order?"),
    ("P07", "I changed my mind right after placing the order, any charge?"),
    ("P08", "Can I use two coupons together?"),
    ("P09", "I got a new SIM and need to update my registered number"),
    ("P10", "The app freezes whenever I open the cart"),
    ("P11", "Do Gold members pay delivery fee on small orders?"),
    ("P12", "Nobody solved my issue for three days, who do I talk to?"),
]


OUT_OF_SCOPE = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]


STOPWORDS = set("""
a an the is are was were be been being
i me my you your it its they them their
we our of for to from in on at by with
and or but do does did can could would
should will how what when where who
this that these those have has had
""".split())


def tokenize(text):
    return {
        word
        for word in re.findall(r"[a-z0-9]+", text.lower())
        if word not in STOPWORDS
    }


def keyword_retrieve(query, k=3):

    chunks, _ = load_policy_store("section")
    query_words = tokenize(query)

    results = []

    for chunk in chunks:

        words = tokenize(chunk["text"])

        score = len(query_words.intersection(words))

        results.append({
            **chunk,
            "score": score,
        })

    return sorted(
        results,
        key=lambda x: x["score"],
        reverse=True,
    )[:k]


def contains_policy(result, expected):

    if "policy_id" in result:
        return result["policy_id"] == expected

    return expected in result.get("policy_ids", [])


def result_label(result):

    if "policy_id" in result:
        return result["policy_id"]

    return (
        result["chunk_id"]
        + ":"
        + ",".join(result["policy_ids"])
    )


def evaluate_retrieval():

    rows = []

    for expected, query in QUESTIONS:

        methods = {
            "Section": retrieve(query, 3, "section"),
            "Fixed": retrieve(query, 3, "fixed"),
            "Keyword": keyword_retrieve(query, 3),
        }

        for method, results in methods.items():

            hit1 = contains_policy(
                results[0], expected
            )

            hit3 = any(
                contains_policy(r, expected)
                for r in results
            )

            rows.append({
                "Method": method,
                "Query": query,
                "Expected": expected,
                "Top1": result_label(results[0]),
                "Top3": " | ".join(
                    result_label(r)
                    for r in results
                ),
                "Top1_score": results[0]["score"],
                "Hit@1": int(hit1),
                "Hit@3": int(hit3),
            })

    details = pd.DataFrame(rows)

    summary = (
        details.groupby("Method")[["Hit@1", "Hit@3"]]
        .mean()
        .reset_index()
    )

    return details, summary


def evaluate_threshold():

    rows = []

    all_queries = [
        (expected, query, True)
        for expected, query in QUESTIONS
    ]

    all_queries += [
        ("NONE", query, False)
        for query in OUT_OF_SCOPE
    ]

    for expected, query, in_scope in all_queries:

        top = retrieve(query, 1, "section")[0]

        rows.append({
            "Query": query,
            "Expected": expected,
            "In_scope": in_scope,
            "Top1": top["policy_id"],
            "Score": top["score"],
            "Correct_policy": (
                in_scope
                and top["policy_id"] == expected
            ),
        })

    results = pd.DataFrame(rows)

    highest_outside = results.loc[
        ~results["In_scope"], "Score"
    ].max()

    lowest_inside = results.loc[
        results["In_scope"], "Score"
    ].min()

    # Choose a threshold that rejects all three
    # specified out-of-scope calibration questions.
    if highest_outside < lowest_inside:

        threshold = float(
            (highest_outside + lowest_inside) / 2
        )

    else:

        threshold = float(highest_outside + 0.000001)

    results["Accepted"] = (
        results["Score"] >= threshold
    )

    results["False_refusal"] = (
        results["In_scope"]
        & ~results["Accepted"]
    )

    results["False_acceptance"] = (
        ~results["In_scope"]
        & results["Accepted"]
    )

    return results, threshold


def run_evaluation():

    PROCESSED.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)

    details, summary = evaluate_retrieval()

    thresholds, min_score = evaluate_threshold()

    details.to_csv(
        PROCESSED / "rag_retrieval_results.csv",
        index=False,
    )

    summary.to_csv(
        PROCESSED / "rag_retrieval_summary.csv",
        index=False,
    )

    thresholds.to_csv(
        PROCESSED / "rag_threshold_results.csv",
        index=False,
    )

    failures = details[
        details["Hit@1"] == 0
    ]

    false_refusals = int(
        thresholds["False_refusal"].sum()
    )

    false_acceptances = int(
        thresholds["False_acceptance"].sum()
    )

    report = [
        "## Retrieval evaluation",
        "",
        "Twelve mandatory policy queries were evaluated.",
        "Hit@1 checks whether the first result is correct.",
        "Hit@3 checks whether any of the first three results is correct.",
        "Fixed chunks count as correct when they overlap the expected policy.",
        "",
        "Keyword baseline uses unique token overlap after stopword removal.",
        "",
        "```text",
        summary.to_string(index=False),
        "```",
        "",
        "### Individual retrieval results",
        "",
        "```text",
        details.to_string(index=False),
        "```",
        "",
        "### Top-1 retrieval failures",
        "",
        "```text",
        failures.to_string(index=False),
        "```",
        "",
        "Keyword retrieval can fail when customers use",
        "different vocabulary from the policy document.",
        "For example, raita may not occur in a policy",
        "describing missing food items.",
        "",
        "Semantic retrieval can identify related concepts,",
        "but overlapping food and delivery vocabulary",
        "can also produce incorrect rankings.",
        "",
        "## Evidence threshold calibration",
        "",
        f"- Selected MIN_SCORE: {min_score:.10f}",
        f"- False refusals: {false_refusals}",
        f"- False acceptances: {false_acceptances}",
        "",
        "```text",
        thresholds.to_string(index=False),
        "```",
        "",
        "The threshold was calibrated using these same",
        "15 evaluation questions. Therefore these results",
        "are not independent evidence of generalization.",
        "New unseen questions are needed for further validation.",
        "",
        "A high similarity score does not guarantee",
        "that the retrieved policy is correct.",
        "",
        "## RAG versus fine-tuning",
        "",
        "RAG retrieves information at inference time.",
        "Fine-tuning changes the parameters of a model.",
        "RAG allows policy updates without model retraining.",
        "Fine-tuning can improve task-specific behavior.",
        "RAG supports explicit source citations.",
        "Fine-tuning does not guarantee factual recall.",
        "RAG is suitable for frequently changing policies.",
        "Both approaches require independent evaluation.",
        "",
    ]

    path = DOCS / "rag_report.md"

    old = (
        path.read_text(encoding="utf-8")
        if path.exists()
        else ""
    )

    start = "<!-- RAG_EVAL_START -->"
    end = "<!-- RAG_EVAL_END -->"

    block = (
        start + "\n"
        + "\n".join(report)
        + "\n" + end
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

    print("\nRETRIEVAL ACCURACY")
    print(summary.to_string(index=False))

    print("\nTHRESHOLD EVALUATION")
    print(
        thresholds[
            ["Expected", "Top1", "Score", "Accepted"]
        ].to_string(index=False)
    )

    print("\nSelected MIN_SCORE:", min_score)
    print("False refusals:", false_refusals)
    print("False acceptances:", false_acceptances)

    print("\nEvaluation files saved.")
    print("RAG report updated:", path)


if __name__ == "__main__":
    run_evaluation()
