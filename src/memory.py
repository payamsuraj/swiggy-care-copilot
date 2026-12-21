
import re
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


MAX_CONTEXT_TOKENS = 150

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedding_model():
    """Load the shared sentence embedding model."""

    return SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu",
    )


def embed_text(text):
    """Convert text into a normalized vector."""

    model = get_embedding_model()

    return np.asarray(
        model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )


def cosine_similarity(a, b):
    """Calculate cosine similarity safely."""

    a = np.asarray(a)
    b = np.asarray(b)

    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


class Memory:
    """
    Session-specific conversational memory.

    Includes:
    1. Recent conversation buffer.
    2. Persistent key-value facts.
    3. Semantic vector memory.
    """

    def __init__(self):

        self.buffer = []

        self.facts = {}

        self.vector_store = []

        self.turn_count = 0

        self.dropped_turns = 0

        self.dropped_messages = 0

    def extract_facts(self, text):
        """Extract explicitly stated customer facts."""

        name_match = re.search(
            r"\b(?:my name is|i am|i'm)\s+"
            r"([A-Za-z]+)(?=\s+from\b|[.!?,]|$)",
            text,
            flags=re.IGNORECASE,
        )

        if name_match:

            self.facts["name"] = (
                name_match.group(1).title()
            )

        city_match = re.search(
            r"\b(?:i am from|i'm from|"
            r"i live in|from)\s+"
            r"([A-Za-z]+(?:\s+[A-Za-z]+)?)"
            r"(?=[.!?,]|$)",
            text,
            flags=re.IGNORECASE,
        )

        if city_match:

            self.facts["city"] = (
                city_match.group(1).title()
            )

        order_match = re.search(
            r"\bORD[0-9]{6}\b",
            text,
            flags=re.IGNORECASE,
        )

        if order_match:

            self.facts["last_order_id"] = (
                order_match.group(0).upper()
            )

    def get_fact(self, key, default=None):
        """Safely retrieve a remembered fact."""

        return self.facts.get(key, default)

    def buffer_size(self):
        """Count whitespace-separated words."""

        return sum(
            len(item["text"].split())
            for item in self.buffer
        )

    def trim_buffer(self):
        """Remove oldest turns until within budget."""

        while (
            self.buffer
            and self.buffer_size()
            > MAX_CONTEXT_TOKENS
        ):

            oldest_turn = self.buffer[0]["turn"]

            before = len(self.buffer)

            self.buffer = [
                item
                for item in self.buffer
                if item["turn"] != oldest_turn
            ]

            self.dropped_messages += (
                before - len(self.buffer)
            )

            self.dropped_turns += 1

    def add_user(self, text):
        """Remember a customer message."""

        text = str(text).strip()

        self.turn_count += 1

        self.extract_facts(text)

        self.buffer.append({
            "role": "user",
            "text": text,
            "turn": self.turn_count,
        })

        if text:

            self.vector_store.append({
                "turn": self.turn_count,
                "text": text,
                "embedding": embed_text(text),
            })

        self.trim_buffer()

    def add_ai(self, text):
        """Remember an assistant response."""

        self.buffer.append({
            "role": "AI",
            "text": str(text).strip(),
            "turn": self.turn_count,
        })

        self.trim_buffer()

    def add_turn(self, user_text, ai_text):
        """Store a complete conversation turn."""

        self.add_user(user_text)

        self.add_ai(ai_text)

    def recall(
        self,
        query,
        k=2,
        exclude_turn=None,
    ):
        """Retrieve semantically relevant user turns."""

        if (
            not self.vector_store
            or not str(query).strip()
            or k <= 0
        ):

            return []

        query_vector = embed_text(query)

        results = []

        for item in self.vector_store:

            if item["turn"] == exclude_turn:
                continue

            score = cosine_similarity(
                query_vector,
                item["embedding"],
            )

            results.append({
                "turn": item["turn"],
                "text": item["text"],
                "score": score,
            })

        results.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        return results[:k]

    def get_context(self, query, k=2):
        """Combine all three memory types."""

        return {
            "buffer": [
                dict(item)
                for item in self.buffer
            ],
            "facts": dict(self.facts),
            "recalled": self.recall(
                query,
                k=k,
                exclude_turn=self.turn_count,
            ),
            "buffer_words": self.buffer_size(),
            "dropped_turns": self.dropped_turns,
            "dropped_messages": (
                self.dropped_messages
            ),
        }

    def format_context(self, query):
        """Prepare readable memory for the prompt."""

        context = self.get_context(query)

        lines = ["[MEMORY]", "Known facts:"]

        for key, value in context["facts"].items():

            lines.append(f"{key}: {value}")

        lines.append("\nRecent conversation:")

        for item in context["buffer"]:

            lines.append(
                f"{item['role']}: {item['text']}"
            )

        lines.append("\nRelevant earlier messages:")

        for item in context["recalled"]:

            lines.append(
                f"Turn {item['turn']}: "
                f"{item['text']} "
                f"(score={item['score']:.4f})"
            )

        return "\n".join(lines)


def run_memory_tests():

    memory = Memory()

    print("\nKEY-VALUE MEMORY TEST")

    memory.add_turn(
        "Hi, I am Aarav from Pune.",
        "Hello Aarav. How can I help you?",
    )

    memory.add_turn(
        "My order ORD000266 was very late.",
        "I can check the delivery delay.",
    )

    assert memory.get_fact("name") == "Aarav"

    assert memory.get_fact("city") == "Pune"

    assert (
        memory.get_fact("last_order_id")
        == "ORD000266"
    )

    assert memory.get_fact("unknown") is None

    print(memory.facts)

    memory.add_turn(
        "Will I get any compensation for it?",
        "I will check the compensation policy.",
    )

    memory.add_turn(
        "Also what is the refund timeline for UPI?",
        "I will check the refund policy.",
    )

    memory.add_turn(
        "Can I use two promo codes next time?",
        "Only one promo code is permitted.",
    )

    memory.add_turn(
        "How do I change my registered mobile number?",
        "I will check the account policy.",
    )

    print("\nBUFFER MEMORY TEST")

    messages = [
        "Do Gold members get free delivery?",
        "The app freezes on the cart page.",
        "What is the cancellation fee?",
        "Is cash on delivery allowed?",
    ]

    for message in messages:

        memory.add_turn(
            message,
            "This is a memory test response "
            "used to verify that the oldest "
            "conversation turns are removed "
            "when the context limit is exceeded.",
        )

        assert (
            memory.buffer_size()
            <= MAX_CONTEXT_TOKENS
        )

    assert memory.dropped_turns > 0

    assert all(
        item["turn"] != 1
        for item in memory.buffer
    )

    assert len(memory.vector_store) == 10

    print("Buffer words:", memory.buffer_size())

    print("Maximum:", MAX_CONTEXT_TOKENS)

    print("Dropped turns:", memory.dropped_turns)

    print("Vector entries:", len(memory.vector_store))

    print("\nPERSISTENT FACTS TEST")

    assert memory.get_fact("name") == "Aarav"

    assert (
        memory.get_fact("last_order_id")
        == "ORD000266"
    )

    print(memory.facts)

    print("\nVECTOR RECALL TEST")

    recalled = memory.recall(
        "What did I ask earlier about changing my number?",
        k=2,
    )

    for item in recalled:

        print(
            "Turn:", item["turn"],
            "| Score:", round(item["score"], 6),
            "| Text:", item["text"],
        )

    assert any(
        item["turn"] == 6
        for item in recalled
    )

    print("\nSESSION ISOLATION TEST")

    another_session = Memory()

    assert another_session.facts == {}

    assert another_session.buffer == []

    assert another_session.vector_store == []

    print("Independent sessions: PASS")

    print("\nCOMBINED MEMORY CONTEXT")

    print(
        memory.format_context(
            "What is my order number?"
        )
    )

    print("\nAll memory validation checks passed.")


if __name__ == "__main__":

    run_memory_tests()
