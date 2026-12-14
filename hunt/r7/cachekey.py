"""Answer-cache key oracle.

For a base QueryParam and one variation at a time (a request field, a live
config attribute, or a corpus write between the two queries), check:

    the variant's rendered prompt differs from the base's
    AND the variant was answered without an answer-LLM call  -> STALE

The prompt is read with ``only_need_prompt`` (no cache involved). The answer
LLM is a FakeLLM whose answer calls are counted.

    python -m hunt.r7.cachekey
"""

from __future__ import annotations

import asyncio
import copy
import json
import shutil
import tempfile
import uuid

from hunt.fakes import FakeLLM
from hunt.run_scenario import DOCS, make_rag

Q = "Who is Alice and how is Acme Corp related to Bob?"


def variants():
    yield "top_k", dict(top_k=2)
    yield "chunk_top_k", dict(chunk_top_k=1)
    yield "max_entity_tokens", dict(max_entity_tokens=60)
    yield "max_relation_tokens", dict(max_relation_tokens=60)
    yield "max_total_tokens", dict(max_total_tokens=900)
    yield "hl_keywords", dict(hl_keywords=["Carol Ann"])
    yield "ll_keywords", dict(ll_keywords=["Dave"])
    yield "user_prompt", dict(user_prompt="Answer in French.")
    yield "response_type", dict(response_type="Bullet Points")
    yield "history", dict(conversation_history=[{"role": "user", "content": "hi"}])
    yield "enable_rerank", dict(enable_rerank=False)
    yield "include_references", dict(include_references=True)
    yield "stream", dict(stream=True)


async def _answer(rag, llm, param):
    from lightrag import QueryParam

    before = llm.calls.count("answer")
    res = await rag.aquery(Q, param=QueryParam(**param))
    if hasattr(res, "__aiter__"):
        res = "".join([x async for x in res])
    return res, llm.calls.count("answer") - before


async def _prompt(rag, param):
    from lightrag import QueryParam

    p = dict(param, only_need_prompt=True, stream=False)
    return await rag.aquery(Q, param=QueryParam(**p))


async def fresh(tmp, **extra):
    wd = tempfile.mkdtemp(prefix="r7ck-", dir=tmp)
    llm = FakeLLM()

    async def rerank(query, documents, top_n=None, **kw):
        # reverse order, so rerank on/off changes the context
        n = len(documents)
        return [{"index": n - 1 - i, "relevance_score": 1.0 - i / (n + 1)} for i in range(n)][: top_n or n]

    rag, _ = await make_rag(
        "file", wd, f"ck_{uuid.uuid4().hex[:6]}", llm=llm, enable_llm_cache=True, rerank_model_func=rerank, **extra
    )
    for doc_id, text in DOCS.items():
        await rag.ainsert(text, ids=[doc_id], file_paths=[f"{doc_id}.txt"])
    return rag, llm, wd


async def run(tmp="/tmp/lightrag-r7"):
    issues, rows = [], []
    rag, llm, wd = await fresh(tmp)
    try:
        for mode in ["local", "global", "hybrid", "naive", "mix"]:
            base = dict(mode=mode, top_k=10, chunk_top_k=5, enable_rerank=True)
            p0 = await _prompt(rag, base)
            await _answer(rag, llm, base)
            # same request again must hit
            _, n = await _answer(rag, llm, base)
            rows.append((mode, "repeat", "hit" if n == 0 else "MISS"))
            for name, delta in variants():
                v = dict(base, **delta)
                pv = await _prompt(rag, v)
                _, n = await _answer(rag, llm, v)
                differs = pv != p0
                rows.append((mode, name, f"prompt_differs={differs} llm_calls={n}"))
                if differs and n == 0:
                    issues.append({"mode": mode, "variant": name, "kind": "STALE"})
                # restore the base entry for the next variant
        # live config changes and corpus writes
        cfg_changes = [
            ("related_chunk_number", 1),
            ("kg_chunk_pick_method", "WEIGHT"),
            ("enable_content_headings", True),
            ("user_prompt_prefix", "Be brief."),
        ]
        for attr, val in cfg_changes:
            for mode in ["mix", "naive", "local"]:
                base = dict(mode=mode, top_k=10, chunk_top_k=5, enable_rerank=False)
                p0 = await _prompt(rag, base)
                await _answer(rag, llm, base)
                old = getattr(rag, attr, None)
                try:
                    setattr(rag, attr, val)
                except Exception as e:  # noqa: BLE001
                    rows.append((mode, f"cfg:{attr}", f"setattr failed {e}"))
                    continue
                pv = await _prompt(rag, base)
                _, n = await _answer(rag, llm, base)
                rows.append((mode, f"cfg:{attr}", f"prompt_differs={pv != p0} llm_calls={n}"))
                if pv != p0 and n == 0:
                    issues.append({"mode": mode, "variant": f"cfg:{attr}", "kind": "STALE"})
                setattr(rag, attr, old)
        writes = [
            ("edit_entity", lambda: rag.aedit_entity("Alice", {"description": "Alice is a pilot now."})),
            ("create_relation", lambda: rag.acreate_relation("Alice", "Dave", {"description": "Alice mentors Dave", "keywords": "mentor"})),
            ("rename", lambda: rag.aedit_entity("Bob", {"entity_name": "Robert"})),
            ("delete_doc", lambda: rag.adelete_by_doc_id("doc-b")),
            ("insert_doc", lambda: rag.ainsert("Alice met Neon at Acme Corp.", ids=["doc-z"])),
            ("custom_kg", lambda: rag.ainsert_custom_kg({"entities": [{"entity_name": "Alice", "entity_type": "person", "description": "Alice CK", "source_id": "ck1"}], "chunks": [{"content": "Alice CK chunk", "source_id": "ck1"}]})),
            ("delete_entity", lambda: rag.adelete_by_entity("Carol Ann")),
        ]
        for name, fn in writes:
            for mode in ["mix", "naive", "local", "global"]:
                base = dict(mode=mode, top_k=10, chunk_top_k=5, enable_rerank=False)
                await _answer(rag, llm, base)
            snaps = {}
            for mode in ["mix", "naive", "local", "global"]:
                snaps[mode] = await _prompt(rag, dict(mode=mode, top_k=10, chunk_top_k=5, enable_rerank=False))
            try:
                await fn()
            except Exception as e:  # noqa: BLE001
                rows.append(("-", f"write:{name}", f"failed {type(e).__name__}: {e}"[:200]))
                continue
            for mode in ["mix", "naive", "local", "global"]:
                base = dict(mode=mode, top_k=10, chunk_top_k=5, enable_rerank=False)
                pv = await _prompt(rag, base)
                _, n = await _answer(rag, llm, base)
                rows.append((mode, f"write:{name}", f"prompt_differs={pv != snaps[mode]} llm_calls={n}"))
                if pv != snaps[mode] and n == 0:
                    issues.append({"mode": mode, "variant": f"write:{name}", "kind": "STALE"})
    finally:
        await rag.finalize_storages()
        shutil.rmtree(wd, ignore_errors=True)
    for r in rows:
        print(*r, sep="\t")
    print(json.dumps({"issues": issues}))


if __name__ == "__main__":
    asyncio.run(run())
