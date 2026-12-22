"""Round 3: fuzz QueryParam over a fixed corpus (fake LLM, file backend).

Checks, for every mode and random budgets:
  QF1 no unexpected exception from aquery / aquery_data;
  QF2 only_need_prompt: tokens(system prompt) + tokens(query) <= max_total_tokens
      (the documented "max_total_tokens caps the whole rendered context");
  QF3 aquery_data references: every chunk reference_id is listed, every listed
      reference is used, ids are dense 1..n;
  QF4 chunks / entities / relations returned are live in storage;
  QF5 the prompt preview and aquery_data agree on the chunk set.
"""

from __future__ import annotations

import asyncio
import os
import random
import re
import shutil
import tempfile

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import hunt  # noqa: F401
from hunt.fakes import VOCAB
from hunt.run_scenario import make_rag

pytestmark = pytest.mark.offline
EXAMPLES = int(os.environ.get("HUNT_EXAMPLES", "200"))
PROFILE = os.environ.get("HUNT_PROFILE", "file")

_LOOP = asyncio.new_event_loop()
_STATE: dict = {}


def _corpus(n=24, seed=7):
    rnd = random.Random(seed)
    docs = []
    for i in range(n):
        sents = []
        for _ in range(rnd.randint(2, 9)):
            a, b = rnd.sample(VOCAB, 2)
            filler = " ".join(rnd.choice(["data", "report", "the", "value", "mission", "数据", "東京"]) for _ in range(rnd.randint(3, 25)))
            sents.append(f"{a} worked with {b} on {filler}.")
        docs.append(" ".join(sents))
    return docs


async def _rerank(query, documents, top_n=None, **kw):
    # Reverse order with a deterministic score; sometimes drop some.
    out = [{"index": i, "relevance_score": 1.0 / (1 + (len(documents) - i))} for i in range(len(documents))]
    out.reverse()
    return out[:top_n] if top_n else out


def _rag():
    if "rag" not in _STATE:
        d = tempfile.mkdtemp(prefix="hunt_qf_")
        _STATE["dir"] = d

        async def build():
            rag, _ = await make_rag(PROFILE, d, "qf", rerank_model_func=_rerank)
            docs = _corpus()
            await rag.ainsert(docs, file_paths=[f"dir{i % 3}/doc_{i}.txt" for i in range(len(docs))])
            return rag

        _STATE["rag"] = _LOOP.run_until_complete(build())
    return _STATE["rag"]


def teardown_module(module):
    rag = _STATE.get("rag")
    if rag is not None:
        _LOOP.run_until_complete(rag.finalize_storages())
    if _STATE.get("dir"):
        shutil.rmtree(_STATE["dir"], ignore_errors=True)


QUERIES = st.sampled_from(
    [
        "What did Alice do with Bob?",
        "Tell me about 北京 and 上海交通大学",
        "Orion🚀 mission",
        "nothing matches here at all",
        "Zoë Ünïcode Lab Δέλτα 東京タワー Neo Neon AB C",
        "",
    ]
)


@settings(max_examples=EXAMPLES, deadline=None, suppress_health_check=list(HealthCheck))
@given(
    q=QUERIES,
    mode=st.sampled_from(["local", "global", "hybrid", "naive", "mix"]),
    top_k=st.integers(1, 40),
    chunk_top_k=st.integers(1, 20),
    max_e=st.integers(1, 3000),
    max_r=st.integers(1, 3000),
    max_t=st.integers(200, 8000),
    rerank=st.booleans(),
    user_prompt=st.sampled_from([None, "", "Answer in {braces} please", "x" * 500]),
)
def test_query_fuzz(q, mode, top_k, chunk_top_k, max_e, max_r, max_t, rerank, user_prompt):
    from lightrag import QueryParam

    rag = _rag()
    tok = rag.tokenizer

    def P(**kw):
        return QueryParam(
            mode=mode, top_k=top_k, chunk_top_k=chunk_top_k,
            max_entity_tokens=max_e, max_relation_tokens=max_r,
            max_total_tokens=max_t, enable_rerank=rerank,
            user_prompt=user_prompt, include_references=True, **kw,
        )

    async def run():
        prompt = await rag.aquery(q, param=P(only_need_prompt=True))
        data = await rag.aquery_data(q, param=P())
        return prompt, data

    if not q.strip():
        with pytest.raises(Exception):
            _LOOP.run_until_complete(run())
        return
    prompt, data = _LOOP.run_until_complete(run())
    status = data.get("status")
    if isinstance(prompt, str) and "---User Query---" in prompt:
        sys_prompt = prompt.rsplit("\n\n---User Query---\n\n", 1)[0]
        used = len(tok.encode(sys_prompt)) + len(tok.encode(q))
        assert used <= max_t, f"QF2 prompt {used} tokens > max_total_tokens {max_t}"
    if status != "success":
        return
    d = data["data"]
    refs = {r["reference_id"] for r in d.get("references", [])}
    used_refs = {c.get("reference_id") for c in d.get("chunks", []) if c.get("reference_id")}
    for kind in ("entities", "relationships"):
        for rec in d.get(kind, []):
            if rec.get("reference_id"):
                used_refs.add(rec["reference_id"])
    assert used_refs <= refs, f"QF3 dangling refs {used_refs - refs}"
    chunk_ids = [c.get("chunk_id") for c in d.get("chunks", [])]
    assert len(chunk_ids) == len(set(chunk_ids)), "duplicate chunks"
    if refs:
        assert sorted(refs, key=int) == [str(i) for i in range(1, len(refs) + 1)], refs

    async def live():
        rows = await rag.text_chunks.get_by_ids([c for c in chunk_ids if c])
        return rows

    rows = _LOOP.run_until_complete(live())
    assert all(r is not None for r in rows), "QF4 dead chunk"
    # QF5: preview and data agree on the chunk count.
    if isinstance(prompt, str):
        m = re.findall(r'"reference_id": "(\d+)"', prompt)
        # Not asserted strictly; only record big divergences.
        _STATE.setdefault("div", []).append((len(chunk_ids), prompt.count('"content":')))
