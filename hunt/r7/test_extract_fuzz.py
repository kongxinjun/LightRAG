"""Round 7: LLM extraction-output grammar fuzz.

Differential property: the ingest parser and the deletion-rebuild parser read
the SAME cached text, so they must agree.

  EX1 text mode:  _process_extraction_result(R) == _rebuild_from_extraction_result(R)
  EX2 JSON mode:  _process_json_extraction_result(R) == _rebuild_from_extraction_result(R)
  EX3 a well-formed record line keeps being extracted, unchanged, when garbage
      lines are put around it (text mode).
  EX4 no extracted entity name / endpoint contains the tuple or completion
      delimiter.

    pytest hunt/r7/test_extract_fuzz.py -p no:cacheprovider -q
"""

from __future__ import annotations

import asyncio
import json
import os

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from lightrag.operate import (
    _process_extraction_result,
    _process_json_extraction_result,
    _rebuild_from_extraction_result,
)

pytestmark = pytest.mark.offline
TD, DONE = "<|#|>", "<|COMPLETE|>"
N = int(os.environ.get("HUNT_EXAMPLES", "300"))


class KV:
    async def get_by_id(self, key):
        return {"file_path": "f.txt"}


def _norm(res):
    nodes, edges = res
    n = {k: sorted((d.get("entity_type"), d.get("description")) for d in v) for k, v in nodes.items()}
    e = {tuple(k): sorted((d.get("keywords"), d.get("description")) for d in v) for k, v in edges.items()}
    return n, e


def run(coro):
    return asyncio.get_event_loop().run_until_complete(coro) if False else asyncio.run(coro)


names = st.one_of(
    st.sampled_from(["Alice", "Bob", "C#", "AT&T", "北京", "Zoë", "O'Reilly", "A (B)", "x|y", "#1", "entity", "relation"]),
    st.text(st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=12),
)
words = st.text(st.characters(blacklist_categories=("Cs", "Cc")), min_size=0, max_size=20)


@st.composite
def text_record(draw):
    if draw(st.booleans()):
        return f"entity{TD}{draw(names)}{TD}{draw(st.sampled_from(['person','org','']))}{TD}{draw(words)}"
    return f"relation{TD}{draw(names)}{TD}{draw(names)}{TD}{draw(words)}{TD}{draw(words)}"


garbage = st.one_of(
    words,
    st.sampled_from(
        [
            "Here are the entities:",
            "```",
            "```text",
            "{",
            "[1]",
            '{"note": 1}',
            "entity" + TD,
            TD * 3,
            "<|#|",
            "##",
            "relation<|#|>A<|#|>B",
            "(entity<|#|>Alice<|#|>person<|#|>x)",
            DONE,
        ]
    ),
)


@st.composite
def text_output(draw):
    lines = draw(st.lists(st.one_of(text_record(), garbage), min_size=0, max_size=8))
    out = "\n".join(lines)
    if draw(st.booleans()):
        out += "\n" + DONE
    return draw(st.sampled_from(["", "```\n", "  "])) + out


@settings(max_examples=N, deadline=None, suppress_health_check=list(HealthCheck))
@given(text_output())
def test_ex1_text_ingest_equals_rebuild(raw):
    a = _norm(asyncio.run(_process_extraction_result(raw, "c1", 1, "f.txt")))
    b = _norm(asyncio.run(_rebuild_from_extraction_result(KV(), raw, "c1", 1)))
    assert a == b, (raw, a, b)


json_prefix = st.sampled_from(
    ["", "\n", "```json\n", "json\n", "Here is the result:\n", "Result #1: ", "﻿", "Sure!\n```json\n", "Output:\n```\n"]
)
json_suffix = st.sampled_from(["", "\n```", " [1]", "\nHope this helps {ok}", "\n"])


@st.composite
def json_output(draw):
    ents = [
        {"name": draw(names), "type": draw(st.sampled_from(["person", "org", ""])), "description": draw(words)}
        for _ in range(draw(st.integers(0, 3)))
    ]
    rels = [
        {"source": draw(names), "target": draw(names), "keywords": draw(words), "description": draw(words)}
        for _ in range(draw(st.integers(0, 2)))
    ]
    body = json.dumps({"entities": ents, "relationships": rels}, ensure_ascii=draw(st.booleans()))
    return draw(json_prefix) + body + draw(json_suffix)


@settings(max_examples=N, deadline=None, suppress_health_check=list(HealthCheck))
@given(json_output())
def test_ex2_json_ingest_equals_rebuild(raw):
    a = _norm(asyncio.run(_process_json_extraction_result(raw, "c1", 1, "f.txt")))
    b = _norm(asyncio.run(_rebuild_from_extraction_result(KV(), raw, "c1", 1)))
    assert a == b, (raw, a, b)


@settings(max_examples=N, deadline=None, suppress_health_check=list(HealthCheck))
@given(st.lists(garbage, max_size=4), st.lists(garbage, max_size=4))
def test_ex3_valid_record_survives_garbage(before, after):
    rec = f"entity{TD}Alice{TD}person{TD}Alice is an engineer."
    alone = _norm(asyncio.run(_process_extraction_result(rec + "\n" + DONE, "c1", 1, "f.txt")))
    raw = "\n".join(before + [rec] + after + [DONE])
    mixed = _norm(asyncio.run(_process_extraction_result(raw, "c1", 1, "f.txt")))
    assert alone[0]["Alice"][0] in mixed[0].get("Alice", []), (raw, mixed)


@settings(max_examples=N, deadline=None, suppress_health_check=list(HealthCheck))
@given(text_output())
def test_ex4_no_delimiter_in_names(raw):
    nodes, edges = asyncio.run(_process_extraction_result(raw, "c1", 1, "f.txt"))
    for name in list(nodes) + [x for k in edges for x in k]:
        assert TD not in name and DONE not in name and "<|" not in name, (raw, name)
