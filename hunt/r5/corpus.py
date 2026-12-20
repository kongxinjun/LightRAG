"""Tiny deterministic corpus for the round-5 REST probes.

Every document is a few sentences that pair vocabulary names, so the fake
LLM (``fake_openai.py``) extracts a predictable graph. Each document also
carries a unique marker token (``mk<doc>x``) used to check that a deleted
document's text is no longer retrievable.
"""

from __future__ import annotations

import json
import random

VOCAB = [
    "Alice Chen", "Bob Rivera", "Carol Diaz", "Dmitri Volkov", "Erin Walsh",
    "Acme Corp", "Zephyr Labs", "Orion Bank", "Nimbus Cloud", "Helios Energy",
    "Project Atlas", "Project Borealis", "Quantum Ledger", "Kestrel Drone",
    "Lisbon", "Osaka", "Nairobi", "Quito", "张伟", "北辰科技", "AT&T", "C#",
]

TEMPLATES = [
    "{a} signed a contract with {b} in {c}.",
    "{a} hired {b} to lead {c}.",
    "{a} and {b} co-founded {c}.",
    "Reports say {a} invested in {b}.",
    "{a} moved its research office to {c}.",
]


def make_doc(seed: int, n_sent: int = 4) -> tuple[str, str]:
    rng = random.Random(seed)
    marker = f"mk{seed}x"
    sents = []
    for _ in range(n_sent):
        a, b, c = rng.sample(VOCAB, 3)
        sents.append(rng.choice(TEMPLATES).format(a=a, b=b, c=c))
    sents.append(f"The internal reference code is {marker}.")
    return " ".join(sents), marker


if __name__ == "__main__":
    print(json.dumps(VOCAB, ensure_ascii=False))
