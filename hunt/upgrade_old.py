"""Round 3 upgrade test, OLD side. Run with an old lightrag-hku venv:

    /tmp/old/bin/python hunt/upgrade_old.py PROFILE WORKDIR WORKSPACE OUT.json

Imports only the installed (old) lightrag plus hunt/fakes.py (LLM-free), so
the checkout's lightrag/ is never on sys.path. Builds a small history
(insert, rename, manual objects, delete) and writes a plain snapshot.
"""

import asyncio
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != os.path.dirname(HERE)]
sys.path.insert(0, HERE)
import fakes  # noqa: E402
import backends  # noqa: E402

for k, v in backends.DOCKER_ENV.items():
    os.environ.setdefault(k, v)

DOCS = {
    "u1": "Alice met Bob. Bob met Carol Ann. Orion🚀 visited 北京.",
    "u2": "Alice worked with Dave. Acme Corp hired Zoë. Neon met Neo.",
    "u3": "Bob and Dave founded Acme Corp. 東京タワー hosted Δέλτα.",
    "u4": "Zoë met Alice. Carol Ann joined Acme Corp.",
}


async def snap(rag):
    g = rag.chunk_entity_relation_graph
    nodes = {}
    for n in await g.get_all_nodes():
        nid = n.get("entity_id") or n.get("id")
        nodes[nid] = {k: n.get(k) for k in ("source_id", "description", "entity_type", "file_path")}
    edges = {}
    for e in await g.get_all_edges():
        key = "|".join(sorted((e["source"], e["target"])))
        edges[key] = {k: e.get(k) for k in ("source_id", "description", "weight", "keywords")}
    from lightrag.base import DocStatus

    ds = {}
    for st in DocStatus:
        for k, v in (await rag.doc_status.get_docs_by_status(st)).items():
            g_ = (lambda f: v.get(f)) if isinstance(v, dict) else (lambda f: getattr(v, f, None))
            ds[k] = {"status": st.value, "chunks_list": sorted(g_("chunks_list") or [])}
    chunk_ids = sorted({c for d in ds.values() for c in d["chunks_list"]})
    chunks = await rag.text_chunks.get_by_ids(chunk_ids)
    return {
        "version": __import__("lightrag").__version__,
        "nodes": nodes,
        "edges": edges,
        "doc_status": ds,
        "chunks": {c: (r or {}).get("content") for c, r in zip(chunk_ids, chunks)},
    }


async def main(profile, wd, ws, out):
    from lightrag import LightRAG
    from lightrag.utils import EmbeddingFunc, Tokenizer
    import tiktoken

    class _Tik:
        def __init__(self):
            self.e = tiktoken.encoding_for_model("gpt-4o-mini")

        def encode(self, s):
            return self.e.encode(s)

        def decode(self, t):
            return self.e.decode(t)

    async def embed(texts, **kw):
        import numpy as np

        return np.array([fakes.fake_embed_vector(t, 64) for t in texts])

    rag = LightRAG(
        working_dir=wd, workspace=ws, llm_model_func=fakes.FakeLLM(),
        embedding_func=EmbeddingFunc(embedding_dim=64, max_token_size=8192, func=embed),
        tokenizer=Tokenizer("gpt-4o-mini", _Tik()),
        chunk_token_size=64, chunk_overlap_token_size=8, entity_extract_max_gleaning=1,
        vector_db_storage_cls_kwargs={"cosine_better_than_threshold": 0.0},
        **backends.PROFILES[profile],
    )
    await rag.initialize_storages()
    try:
        from lightrag.kg.shared_storage import initialize_pipeline_status

        await initialize_pipeline_status()
    except Exception:
        pass
    await rag.ainsert(list(DOCS.values()), ids=list(DOCS), file_paths=[f"{k}.txt" for k in DOCS])
    log = []
    for label, coro in (
        ("rename Orion🚀->Orion", lambda: rag.aedit_entity("Orion🚀", {"entity_name": "Orion"})),
        ("create Manual M", lambda: rag.acreate_entity("Manual M", {"description": "hand made", "entity_type": "thing"})),
        ("relation Manual M~Alice", lambda: rag.acreate_relation("Manual M", "Alice", {"description": "curated", "keywords": "k", "weight": 2.0})),
        ("edit Bob", lambda: rag.aedit_entity("Bob", {"description": "Bob edited by hand"})),
        ("delete u4", lambda: rag.adelete_by_doc_id("u4")),
    ):
        try:
            r = await coro()
            log.append((label, str(getattr(r, "status", "ok"))))
        except Exception as e:
            log.append((label, f"EXC {type(e).__name__}: {e}"))
    s = await snap(rag)
    s["log"] = log
    await rag.finalize_storages()
    with open(out, "w") as f:
        json.dump(s, f, ensure_ascii=False, indent=1, default=str)
    print("old", s["version"], "nodes", len(s["nodes"]), "edges", len(s["edges"]), log)


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:5]))
