"""Round 7: recursive-character chunker ("R") properties.

  R1 no loss: every non-whitespace character of the input appears, in order,
     in the concatenation of the chunks with overlaps removed (checked as a
     subsequence of the chunk texts in order);
  R2 every chunk within chunk_token_size tokens (the documented hard target);
  R3 no empty chunk, chunk_order_index dense from 0.
"""

from __future__ import annotations

import os

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import hunt  # noqa: F401
from lightrag.chunker.recursive_character import chunking_by_recursive_character
from lightrag.utils import TiktokenTokenizer

pytestmark = pytest.mark.offline
N = int(os.environ.get("HUNT_EXAMPLES", "300"))
TOK = TiktokenTokenizer("gpt-4o-mini")

alphabet = st.sampled_from(list("ab c\n\n\n。，、 好的北京") + ["\n\n", "  ", "\t", "é", "🚀", "#", "|", "```"])
texts = st.lists(alphabet, min_size=0, max_size=400).map("".join)


def nonspace(s):
    return [c for c in s if not c.isspace()]


@settings(max_examples=N, deadline=None, suppress_health_check=list(HealthCheck))
@given(texts, st.integers(8, 80), st.integers(0, 20), st.sampled_from([None, ["\n\n", "\n", "。", " ", ""], ["|"]]))
def test_r_chunker(text, size, ov, seps):
    ov = min(ov, size - 1)
    chunks = chunking_by_recursive_character(TOK, text, size, chunk_overlap_token_size=ov, separators=seps)
    for i, c in enumerate(chunks):
        assert c["content"].strip(), (text, chunks)
        assert c["chunk_order_index"] == i
        if seps is None or "" in seps:
            assert len(TOK.encode(c["content"])) <= size, (size, c["content"])
    # R1 subsequence with overlap: greedily match input chars against chunk
    # stream, allowing each chunk to restart up to `ov` tokens back.
    want = nonspace(text)
    pos = 0
    for c in chunks:
        cs = nonspace(c["content"])
        # the smallest overlap k consistent on both sides
        ok = None
        for k in range(0, (min(len(cs), pos) if ov else 0) + 1):
            if want[pos - k : pos] == cs[:k] and want[pos : pos + len(cs) - k] == cs[k:]:
                ok = k
                break
        assert ok is not None, ("gap or reorder", text, size, ov, seps, [x["content"] for x in chunks])
        rest = cs[ok:]
        pos += len(rest)
    assert pos == len(want), ("tail lost", text, size, ov, seps, [x["content"] for x in chunks])
