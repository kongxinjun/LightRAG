"""Round 3: paragraph-semantic (P) and recursive-character (R) chunker properties.

P1 every chunk's stored content fits chunk_token_size (documented hard bound);
P2 no word of the input is lost (each input word occurs in some chunk);
P3 chunk_order_index is 0..n-1.
"""

from __future__ import annotations

import json
import os
import re
import tempfile

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import hunt  # noqa: F401
from lightrag.utils import TiktokenTokenizer, Tokenizer

pytestmark = pytest.mark.offline
EX = int(os.environ.get("HUNT_EXAMPLES", "300"))


class _Char:
    def encode(self, s):
        return [ord(c) for c in s]

    def decode(self, t):
        return "".join(chr(x) for x in t)


TOKS = {"char": Tokenizer("char", _Char()), "tiktoken": TiktokenTokenizer("gpt-4o-mini")}

word = st.sampled_from(["alpha", "beta", "gamma", "東京", "数据", "x" * 30, "Ünï", "🚀", "w1", "end."])
para = st.lists(word, min_size=1, max_size=60).map(" ".join)


def _table(rows):
    return '<table id="t1" format="json">' + json.dumps(rows, ensure_ascii=False) + "</table>"


table = st.lists(st.lists(word, min_size=2, max_size=3), min_size=1, max_size=25).map(_table)
body = st.lists(st.one_of(para, para, para, table, st.sampled_from(["Short anchor.", "Note:"])), min_size=1, max_size=8).map("\n".join)
row = st.fixed_dictionaries(
    {
        "heading": st.sampled_from(["Intro", "Methods", "Results", "参考文献", "A", ""]),
        "level": st.integers(1, 4),
        "content": body,
    }
)


@pytest.mark.parametrize("tok_name", sorted(TOKS))
@settings(max_examples=EX, deadline=None, suppress_health_check=list(HealthCheck))
@given(rows=st.lists(row, min_size=1, max_size=7), size=st.integers(64, 600), ov=st.just(0))
def test_paragraph_semantic(tok_name, rows, size, ov):
    from lightrag.chunker.paragraph_semantic import chunking_by_paragraph_semantic

    tok = TOKS[tok_name]
    parents: list[str] = []
    out_rows = []
    for r in rows:
        lvl = r["level"]
        parents = parents[: lvl - 1]
        out_rows.append({"type": "content", "heading": r["heading"], "parent_headings": list(parents),
                         "level": lvl, "content": r["content"]})
        parents.append(r["heading"])
    d = tempfile.mkdtemp()
    p = os.path.join(d, "doc.blocks.jsonl")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(x, ensure_ascii=False) for x in out_rows))
    content = "\n\n".join(r["content"] for r in rows)
    chunks = chunking_by_paragraph_semantic(tok, content, chunk_token_size=size, blocks_path=p,
                                            chunk_overlap_token_size=min(ov, size // 4))
    assert [c["chunk_order_index"] for c in chunks] == list(range(len(chunks)))
    over = [(i, c["tokens"], len(tok.encode(c["content"]))) for i, c in enumerate(chunks)
            if len(tok.encode(c["content"])) > size]
    assert not over, f"P1 chunks over {size}: {over[:3]}"
    joined = "\n".join(c["content"] for c in chunks)
    in_words = set(re.findall(r"[A-Za-z0-9Üï]+|[東京数据]+|🚀", content))
    flat = re.sub(r"\s+", "", joined)
    lost = {w for w in in_words if w not in flat}
    assert not lost, f"P2 lost words {sorted(lost)[:8]}"
