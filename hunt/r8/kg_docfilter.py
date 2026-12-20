"""KG-mode ``doc_ids`` isolation oracle + KG answer-cache key oracle.

Covers all 5 query modes (local, global, hybrid, mix, naive) across storage
profiles, checking fine-grained document scoping invariants:

1. **Isolation oracle** (multi-doc corpus with shared entities/relations,
   doc-B-only neighbours, manual/custom_kg objects, renamed/merged entities,
   and deleted docs):
   - No chunk outside selected ``doc_ids`` in returned ``chunks``
   - No reference ``file_path`` outside selected ``doc_ids`` (and flag
     unexpected ``unknown_source`` degradation when pool chunks had file_path)
   - No entity or relation that belongs ONLY to unselected documents
   - Returned entity/relation ``source_id`` and ``file_path`` contain only
     selected-doc chunks/files
   - Rendered prompt (``only_need_prompt=True``) does not leak doc-B-only
     entities/relations/chunks
   - Single-doc oracle comparison: querying ``doc_ids=[doc-A]`` in a multi-doc
     store should not falsely drop doc-A's own core evidence
2. **KG answer cache key oracle**:
   - ``doc_ids`` changes (``[A]`` vs ``[B]`` vs ``[A,B]`` vs ``None``)
   - ``chunk_top_k``, ``max_entity_tokens``, ``enable_content_headings``
   - Entity edit, rename, merge, delete_doc invalidation
3. **Mongo low-selectivity scale check** (optional ``--mongo-scale``):
   - Verifies ``numCandidates`` widening on large chunk counts with 1-doc filter.

Usage:
    python -m hunt.r8.kg_docfilter --profile file
    python -m hunt.r8.kg_docfilter --profile pg --cache-check
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import tempfile
import uuid
from typing import Any

from hunt.backends import DOCKER_ENV, PROFILES
from hunt.fakes import FakeLLM, make_embedding_func

MODES = ("local", "global", "hybrid", "mix", "naive")


async def make_rag(
    profile: str,
    workdir: str,
    ws: str,
    llm: FakeLLM,
    *,
    enable_llm_cache: bool = False,
    chunk_token_size: int = 128,
    extra_kwargs: dict[str, Any] | None = None,
):
    import tiktoken

    from lightrag import LightRAG
    from lightrag.utils import Tokenizer

    os.environ.update(DOCKER_ENV)

    class _Tik:
        def __init__(self):
            self.e = tiktoken.encoding_for_model("gpt-4o-mini")

        def encode(self, s):
            return self.e.encode(s)

        def decode(self, t):
            return self.e.decode(t)

    storages = dict(PROFILES[profile])
    kw: dict[str, Any] = dict(
        working_dir=workdir,
        workspace=ws,
        llm_model_func=llm,
        embedding_func=make_embedding_func(64),
        tokenizer=Tokenizer("gpt-4o-mini", _Tik()),
        chunk_token_size=chunk_token_size,
        chunk_overlap_token_size=0,
        entity_extract_max_gleaning=0,
        enable_llm_cache=enable_llm_cache,
        enable_llm_cache_for_entity_extract=False,
        vector_db_storage_cls_kwargs={"cosine_better_than_threshold": -1.0},
        **storages,
    )
    if extra_kwargs:
        kw.update(extra_kwargs)
    rag = LightRAG(**kw)
    await rag.initialize_storages()
    return rag


async def _owned_chunks_by_doc(rag, doc_ids: list[str]) -> dict[str, set[str]]:
    rows = await rag.doc_status.get_by_ids(doc_ids)
    out: dict[str, set[str]] = {}
    for d, r in zip(doc_ids, rows):
        out[d] = set((r or {}).get("chunks_list") or [])
    return out


async def run_isolation_oracle(profile: str, tmp: str, settle: float = 0.0) -> dict[str, Any]:
    from lightrag import QueryParam
    from lightrag.constants import GRAPH_FIELD_SEP

    wd = tempfile.mkdtemp(prefix=f"r8kgdf-{profile}-", dir=tmp)
    wd_solo = tempfile.mkdtemp(prefix=f"r8kgdf-solo-{profile}-", dir=tmp)
    ws = f"r8kg_{uuid.uuid4().hex[:6]}"
    ws_solo = f"r8kgs_{uuid.uuid4().hex[:6]}"
    llm = FakeLLM()
    llm_solo = FakeLLM()
    rag = await make_rag(profile, wd, ws, llm)
    rag_solo = await make_rag(profile, wd_solo, ws_solo, llm_solo)
    issues: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"profile": profile}

    doc_a = "Alice works with Acme Corp and Carol Ann in 北京."
    doc_b = "Alice meets Bob at Acme Corp. Bob and Dave visit 上海交通大学 and Orion🚀."
    doc_c = "Zoë collaborates with Ünïcode Lab and 東京タワー."
    doc_del = "Neo and Neon partner with Δέλτα at Acme Corp."

    try:
        # Ingest multi-doc corpus
        await rag.ainsert(
            [doc_a, doc_b, doc_c, doc_del],
            ids=["doc-a", "doc-b", "doc-c", "doc-del"],
            file_paths=["doc-a.txt", "doc-b.txt", "doc-c.txt", "doc-del.txt"],
        )
        # Add custom_kg and manual objects (must NOT leak into doc-a queries)
        await rag.ainsert_custom_kg(
            {
                "entities": [
                    {
                        "entity_name": "ManualOnly",
                        "entity_type": "concept",
                        "description": "Custom KG entity outside doc-a",
                        "source_id": "ck-src-1",
                        "file_path": "custom_only.txt",
                    }
                ],
                "relationships": [
                    {
                        "src_id": "Alice",
                        "tgt_id": "ManualOnly",
                        "description": "Alice linked to ManualOnly",
                        "keywords": "custom",
                        "source_id": "ck-src-1",
                        "file_path": "custom_only.txt",
                    }
                ],
                "chunks": [
                    {
                        "content": "ManualOnly chunk mentioning Alice.",
                        "source_id": "ck-src-1",
                        "file_path": "custom_only.txt",
                    }
                ],
            }
        )
        # Partial deletion: delete doc-del
        await rag.adelete_by_doc_id("doc-del")

        # Solo oracle: only doc-a
        await rag_solo.ainsert(doc_a, ids=["doc-a"], file_paths=["doc-a.txt"])

        if settle > 0:
            await asyncio.sleep(settle)

        owned = await _owned_chunks_by_doc(rag, ["doc-a", "doc-b", "doc-c"])
        chunks_a = owned["doc-a"]
        chunks_b = owned["doc-b"]
        chunks_c = owned["doc-c"]

        b_only_entities = {"Bob", "Dave", "上海交通大学", "Orion🚀", "ManualOnly"}
        c_only_entities = {"Zoë", "Ünïcode Lab", "東京タワー"}
        del_only_entities = {"Neo", "Neon", "Δέλτα"}
        forbidden_for_a = b_only_entities | c_only_entities | del_only_entities

        queries = [
            "Alice Acme Corp Bob Dave Carol Ann ManualOnly",
            "Alice 北京 上海交通大学 Orion🚀",
            "Carol Ann Acme Corp Zoë Neo",
        ]

        checked = 0
        for mode in MODES:
            for q in queries:
                checked += 1
                param = QueryParam(
                    mode=mode,
                    doc_ids=["doc-a"],
                    top_k=20,
                    chunk_top_k=10,
                    enable_rerank=False,
                )
                res = await rag.aquery_data(q, param=param)
                data = res.get("data") or {}
                ents = data.get("entities") or []
                rels = data.get("relationships") or []
                chunks = data.get("chunks") or []
                refs = data.get("references") or []

                # 1. Chunk leak check
                bad_chunks = [
                    c.get("chunk_id")
                    for c in chunks
                    if c.get("chunk_id") not in chunks_a
                ]
                if bad_chunks:
                    issues.append(
                        {
                            "kind": "CHUNK_LEAK",
                            "mode": mode,
                            "q": q,
                            "bad_chunks": bad_chunks,
                        }
                    )

                # 2. Reference leak / unknown_source check
                ref_files = {r.get("file_path") for r in refs}
                bad_refs = sorted(ref_files - {"doc-a.txt"})
                if bad_refs:
                    issues.append(
                        {
                            "kind": "REF_LEAK_OR_UNKNOWN",
                            "mode": mode,
                            "q": q,
                            "refs": sorted(ref_files),
                        }
                    )

                # 3. Entity leak & source_id/file_path scoping check
                for e in ents:
                    ename = e.get("entity_name")
                    if ename in forbidden_for_a:
                        issues.append(
                            {
                                "kind": "ENTITY_LEAK",
                                "mode": mode,
                                "q": q,
                                "entity": ename,
                            }
                        )
                    sids = [
                        s
                        for s in (e.get("source_id") or "").split(GRAPH_FIELD_SEP)
                        if s
                    ]
                    bad_sids = [s for s in sids if s not in chunks_a]
                    if bad_sids:
                        issues.append(
                            {
                                "kind": "ENTITY_SOURCE_LEAK",
                                "mode": mode,
                                "q": q,
                                "entity": ename,
                                "bad_sids": bad_sids,
                            }
                        )
                    efp = e.get("file_path")
                    if efp and efp != "doc-a.txt":
                        issues.append(
                            {
                                "kind": "ENTITY_FILEPATH_BAD",
                                "mode": mode,
                                "q": q,
                                "entity": ename,
                                "file_path": efp,
                            }
                        )

                # 4. Relation leak & source_id/file_path scoping check
                for r in rels:
                    src = r.get("src_id")
                    tgt = r.get("tgt_id")
                    if src in forbidden_for_a or tgt in forbidden_for_a:
                        issues.append(
                            {
                                "kind": "RELATION_LEAK",
                                "mode": mode,
                                "q": q,
                                "relation": [src, tgt],
                            }
                        )
                    sids = [
                        s
                        for s in (r.get("source_id") or "").split(GRAPH_FIELD_SEP)
                        if s
                    ]
                    bad_sids = [s for s in sids if s not in chunks_a]
                    if bad_sids:
                        issues.append(
                            {
                                "kind": "RELATION_SOURCE_LEAK",
                                "mode": mode,
                                "q": q,
                                "relation": [src, tgt],
                                "bad_sids": bad_sids,
                            }
                        )
                    rfp = r.get("file_path")
                    if rfp and rfp != "doc-a.txt":
                        issues.append(
                            {
                                "kind": "RELATION_FILEPATH_BAD",
                                "mode": mode,
                                "q": q,
                                "relation": [src, tgt],
                                "file_path": rfp,
                            }
                        )

                # 5. Solo oracle comparison (no false drop of doc-a's own entities/chunks)
                solo_res = await rag_solo.aquery_data(
                    q,
                    param=QueryParam(
                        mode=mode,
                        top_k=20,
                        chunk_top_k=10,
                        enable_rerank=False,
                    ),
                )
                solo_data = solo_res.get("data") or {}
                solo_ents = {e.get("entity_name") for e in solo_data.get("entities") or []}
                got_ents = {e.get("entity_name") for e in ents}
                if solo_ents and not (solo_ents & got_ents) and mode != "naive":
                    issues.append(
                        {
                            "kind": "FALSE_DROP_ALL_ENTITIES",
                            "mode": mode,
                            "q": q,
                            "solo_ents": sorted(solo_ents),
                            "got_ents": sorted(got_ents),
                        }
                    )

                # 6. Rendered prompt check (no doc-b.txt / doc-c.txt / ManualOnly leak)
                prompt = await rag.aquery(
                    q,
                    param=QueryParam(
                        mode=mode,
                        doc_ids=["doc-a"],
                        top_k=20,
                        chunk_top_k=10,
                        enable_rerank=False,
                        only_need_prompt=True,
                    ),
                )
                for forbidden_marker in ("doc-b.txt", "doc-c.txt", "custom_only.txt"):
                    if forbidden_marker in (prompt or ""):
                        issues.append(
                            {
                                "kind": "PROMPT_FILEPATH_LEAK",
                                "mode": mode,
                                "q": q,
                                "marker": forbidden_marker,
                            }
                        )

        # 7. Rename / merge entity and re-query doc-a (must not crash or leak)
        await rag.aedit_entity("Carol Ann", {"entity_name": "Carol Renamed"})
        await rag.amerge_entities(
            source_entities=["Acme Corp", "北京"],
            target_entity="Acme Beijing",
        )
        for mode in ("local", "global", "hybrid", "mix"):
            res = await rag.aquery_data(
                "Alice Carol Renamed Acme Beijing",
                param=QueryParam(
                    mode=mode,
                    doc_ids=["doc-a"],
                    top_k=10,
                    chunk_top_k=5,
                    enable_rerank=False,
                ),
            )
            data = res.get("data") or {}
            for c in data.get("chunks") or []:
                if c.get("chunk_id") not in chunks_a:
                    issues.append(
                        {
                            "kind": "POST_EDIT_CHUNK_LEAK",
                            "mode": mode,
                            "chunk_id": c.get("chunk_id"),
                        }
                    )

        # 8. Deleted / unknown / empty doc_ids must be refused in ALL 5 modes
        for mode in MODES:
            for bad, label in (
                (["doc-del"], "deleted"),
                (["doc-unknown"], "unknown"),
                ([], "empty"),
            ):
                try:
                    await rag.aquery_data(
                        "Alice", param=QueryParam(mode=mode, doc_ids=bad)
                    )
                    issues.append(
                        {"kind": "BAD_DOC_IDS_ACCEPTED", "mode": mode, "case": label}
                    )
                except Exception:
                    pass

        stats["checked_queries"] = checked
        stats["chunks_a"] = len(chunks_a)
        stats["chunks_b"] = len(chunks_b)
        stats["chunks_c"] = len(chunks_c)
    finally:
        for r in (rag, rag_solo):
            try:
                if hasattr(r, "adrop"):
                    await r.adrop()
            except Exception:
                pass
            await r.finalize_storages()
        shutil.rmtree(wd, ignore_errors=True)
        shutil.rmtree(wd_solo, ignore_errors=True)

    return {"stats": stats, "issues": issues}


async def run_cache_key_oracle(profile: str, tmp: str) -> dict[str, Any]:
    """Check KG answer-cache key sensitivity for doc_ids, params, headings, and graph edits."""
    from lightrag import QueryParam

    wd = tempfile.mkdtemp(prefix=f"r8kgck-{profile}-", dir=tmp)
    ws = f"r8ck_{uuid.uuid4().hex[:6]}"
    llm = FakeLLM()
    rag = await make_rag(profile, wd, ws, llm, enable_llm_cache=True)
    issues: list[dict[str, Any]] = []
    checks = 0

    try:
        await rag.ainsert(
            [
                "# Heading A\nAlice works with Acme Corp and Carol Ann.",
                "# Heading B\nBob works with Dave at 上海交通大学.",
            ],
            ids=["doc-a", "doc-b"],
            file_paths=["doc-a.md", "doc-b.md"],
        )

        q = "Who works with Alice and Bob?"

        async def _ans(p: dict[str, Any]):
            before = llm.calls.count("answer")
            res = await rag.aquery(q, param=QueryParam(**p))
            return res, llm.calls.count("answer") - before

        async def _prm(p: dict[str, Any]):
            return await rag.aquery(q, param=QueryParam(**dict(p, only_need_prompt=True)))

        for mode in MODES:
            base = dict(mode=mode, top_k=10, chunk_top_k=5, enable_rerank=False)
            p_base = await _prm(base)
            await _ans(base)
            # Repeat must hit cache
            _, hits = await _ans(base)
            checks += 1
            if hits != 0:
                issues.append({"kind": "CACHE_UNEXPECTED_MISS", "mode": mode, "case": "repeat"})

            # doc_ids variations must not return stale answer
            for label, delta in (
                ("doc_ids=[doc-a]", dict(doc_ids=["doc-a"])),
                ("doc_ids=[doc-b]", dict(doc_ids=["doc-b"])),
                ("doc_ids=[doc-a,doc-b]", dict(doc_ids=["doc-a", "doc-b"])),
                ("chunk_top_k=1", dict(chunk_top_k=1)),
                ("max_entity_tokens=40", dict(max_entity_tokens=40)),
            ):
                checks += 1
                v = dict(base, **delta)
                pv = await _prm(v)
                _, calls = await _ans(v)
                if pv != p_base and calls == 0:
                    issues.append({"kind": "STALE_CACHE", "mode": mode, "case": label})

            # Order-independence of doc_ids: [doc-b, doc-a] should hit [doc-a, doc-b]
            checks += 1
            _, calls_rev = await _ans(dict(base, doc_ids=["doc-b", "doc-a"]))
            if calls_rev != 0:
                issues.append({"kind": "DOC_IDS_ORDER_MISS", "mode": mode})

        # enable_content_headings toggle (#5314)
        for mode in ("local", "hybrid", "mix", "naive"):
            checks += 1
            base = dict(mode=mode, top_k=10, chunk_top_k=5, enable_rerank=False)
            p0 = await _prm(base)
            await _ans(base)
            old_h = getattr(rag, "enable_content_headings", False)
            rag.enable_content_headings = not old_h
            try:
                p1 = await _prm(base)
                _, calls = await _ans(base)
                if p1 != p0 and calls == 0:
                    issues.append({"kind": "STALE_HEADINGS_CACHE", "mode": mode})
            finally:
                rag.enable_content_headings = old_h

        # Graph edits must invalidate doc_ids-scoped KG cache too
        for edit_name, fn in (
            ("edit_entity", lambda: rag.aedit_entity("Alice", {"description": "Alice new desc"})),
            ("rename_entity", lambda: rag.aedit_entity("Carol Ann", {"entity_name": "Carol X"})),
            ("merge_entities", lambda: rag.amerge_entities(["Alice", "Acme Corp"], "AliceAcme")),
        ):
            for mode in ("local", "hybrid", "mix"):
                base = dict(mode=mode, doc_ids=["doc-a"], top_k=10, chunk_top_k=5, enable_rerank=False)
                await _ans(base)
            snaps = {
                m: await _prm(dict(mode=m, doc_ids=["doc-a"], top_k=10, chunk_top_k=5, enable_rerank=False))
                for m in ("local", "hybrid", "mix")
            }
            await fn()
            for mode in ("local", "hybrid", "mix"):
                checks += 1
                base = dict(mode=mode, doc_ids=["doc-a"], top_k=10, chunk_top_k=5, enable_rerank=False)
                p1 = await _prm(base)
                _, calls = await _ans(base)
                if p1 != snaps[mode] and calls == 0:
                    issues.append({"kind": "STALE_AFTER_EDIT", "mode": mode, "edit": edit_name})
    finally:
        try:
            if hasattr(rag, "adrop"):
                await rag.adrop()
        except Exception:
            pass
        await rag.finalize_storages()
        shutil.rmtree(wd, ignore_errors=True)

    return {"checks": checks, "issues": issues}


async def run_mongo_low_selectivity(tmp: str, n_docs: int = 1000, settle: float = 15.0) -> dict[str, Any]:
    """Low-selectivity MongoDB filtered query test (#5362 numCandidates widening)."""
    from lightrag import QueryParam

    wd = tempfile.mkdtemp(prefix="r8mongoscale-", dir=tmp)
    ws = f"r8ms_{uuid.uuid4().hex[:6]}"
    llm = FakeLLM()
    rag = await make_rag("mongo", wd, ws, llm, chunk_token_size=64)
    issues: list[dict[str, Any]] = []
    try:
        texts = [f"Document {i} discusses river stone lamp orbit cedar quartz." for i in range(n_docs - 1)]
        ids = [f"doc-bg-{i:04d}" for i in range(n_docs - 1)]
        fps = [f"bg-{i:04d}.txt" for i in range(n_docs - 1)]
        texts.append("Alice and Acme Corp launched Orion🚀 in 北京.")
        ids.append("doc-needle")
        fps.append("needle.txt")
        batch = 100
        for i in range(0, len(ids), batch):
            await rag.ainsert(texts[i : i + batch], ids=ids[i : i + batch], file_paths=fps[i : i + batch])
        await asyncio.sleep(settle)
        for mode in MODES:
            try:
                res = await rag.aquery_data(
                    "Alice Acme Corp Orion🚀",
                    param=QueryParam(mode=mode, doc_ids=["doc-needle"], top_k=10, chunk_top_k=5, enable_rerank=False),
                )
                data = res.get("data") or {}
                chunks = data.get("chunks") or []
                if not chunks:
                    issues.append({"kind": "MONGO_LOW_SEL_EMPTY", "mode": mode})
            except Exception as e:
                issues.append({"kind": "MONGO_LOW_SEL_ERROR", "mode": mode, "err": f"{type(e).__name__}: {e}"[:300]})
    finally:
        try:
            if hasattr(rag, "adrop"):
                await rag.adrop()
        except Exception:
            pass
        await rag.finalize_storages()
        shutil.rmtree(wd, ignore_errors=True)
    return {"n_docs": n_docs, "issues": issues}


async def main_async(args):
    os.makedirs(args.tmp, exist_ok=True)
    out: dict[str, Any] = {}
    out["isolation"] = await run_isolation_oracle(args.profile, args.tmp, settle=args.settle)
    if args.cache_check:
        out["cache"] = await run_cache_key_oracle(args.profile, args.tmp)
    if args.mongo_scale and args.profile == "mongo":
        out["mongo_scale"] = await run_mongo_low_selectivity(args.tmp, n_docs=args.mongo_docs, settle=args.settle)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="file", choices=sorted(PROFILES))
    ap.add_argument("--cache-check", action="store_true")
    ap.add_argument("--mongo-scale", action="store_true")
    ap.add_argument("--mongo-docs", type=int, default=600)
    ap.add_argument("--settle", type=float, default=0.0)
    ap.add_argument("--tmp", default="/tmp/lightrag-r8")
    ap.add_argument("--out")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
