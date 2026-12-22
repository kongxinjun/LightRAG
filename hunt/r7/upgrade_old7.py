"""Round 7 upgrade test, OLD side. Run with an old release's venv:

    /tmp/old/bin/python hunt/r7/upgrade_old7.py PROFILE WORKDIR WORKSPACE OUT.json

Imports only the installed lightrag plus hunt/fakes.py and hunt/backends.py.
History: inserts (two documents sharing an identical first chunk, which old
releases stored ONCE under a content-only chunk id), rename, merge, manual
entity / relation, description edit, custom KG, custom chunks, a deletion.
"""

import asyncio
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path = [p for p in sys.path if os.path.abspath(p or ".") not in (ROOT, os.getcwd())]
sys.path.insert(0, HERE)
import backends  # noqa: E402
import fakes  # noqa: E402

for k, v in backends.DOCKER_ENV.items():
    os.environ.setdefault(k, v)

SHARED = (
    "Alice met Bob at Acme Corp in 北京. Bob and Carol Ann discussed Orion🚀 with Dave. "
    "Zoë and Neon reviewed the plans of Acme Corp. Alice wrote to Zoë about Neon and Neo. "
    "Dave signed the contract with Acme Corp while Carol Ann watched. "
    "Then Bob and Zoë flew to 北京 where Alice and Dave met Carol Ann again, "
    "and Orion🚀 was presented to Acme Corp by Neon and Neo in front of everyone."
)
DOCS = {
    "u1": "Alice met Bob. Bob met Carol Ann. Orion🚀 visited 北京.",
    "u2": "Alice worked with Dave. Acme Corp hired Zoë. Neon met Neo.",
    "u3": "Bob and Dave founded Acme Corp. 東京タワー hosted Δέλτα.",
    "u4": "Zoë met Alice. Carol Ann joined Acme Corp.",
    "u5": SHARED + "\n\nAfterwards 東京タワー was lit and Δέλτα met Bob.",
    "u6": SHARED + "\n\nLater Ünïcode Lab hired Neo and Alice.",
}


async def doc_statuses(rag):
    from lightrag.base import DocStatus

    ds = rag.doc_status
    out = {}
    if hasattr(ds, "get_docs_by_statuses"):
        rows = await ds.get_docs_by_statuses(list(DocStatus))
    else:
        rows = {}
        for st in DocStatus:
            rows.update(await ds.get_docs_by_status(st))
    for k, v in rows.items():
        g = (lambda f: v.get(f)) if isinstance(v, dict) else (lambda f: getattr(v, f, None))
        st = g("status")
        out[k] = {"status": getattr(st, "value", st), "chunks_list": sorted(g("chunks_list") or [])}
    return out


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
    ds = await doc_statuses(rag)
    chunk_ids = sorted({c for d in ds.values() for c in d["chunks_list"]})
    chunks = await rag.text_chunks.get_by_ids(chunk_ids)
    return {
        "version": __import__("lightrag").__version__,
        "nodes": nodes,
        "edges": edges,
        "doc_status": ds,
        "chunks": {c: {"content": (r or {}).get("content"), "full_doc_id": (r or {}).get("full_doc_id")} for c, r in zip(chunk_ids, chunks)},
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

    import re

    OLD_INPUT = re.compile(r"Text:\n```\n(.*?)\n```", re.S)

    class OldLLM(fakes.FakeLLM):
        """Old releases put the chunk in the system prompt (`Text:` block)."""

        def answer(self, prompt, system_prompt, history_messages, kwargs):
            sp = system_prompt or ""
            m = OLD_INPUT.search(sp)
            if m and "Extract entities and relationships" in (prompt or "") and not history_messages:
                return "extract", "\n".join(fakes.extraction_rows(m.group(1)) + [fakes.DONE])
            if history_messages and "Based on the last extraction task" in (prompt or ""):
                return "glean", fakes.DONE
            return super().answer(prompt, system_prompt, history_messages, kwargs)

    rag = LightRAG(
        working_dir=wd, workspace=ws, llm_model_func=OldLLM(),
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
        ("merge [Neon,Neo]->Neon", lambda: rag.amerge_entities(["Neon", "Neo"], "Neon")),
        ("create Manual M", lambda: rag.acreate_entity("Manual M", {"description": "hand made", "entity_type": "thing"})),
        ("relation Manual M~Alice", lambda: rag.acreate_relation("Manual M", "Alice", {"description": "curated", "keywords": "k", "weight": 2.0})),
        ("edit Bob", lambda: rag.aedit_entity("Bob", {"description": "Bob edited by hand"})),
        ("custom_kg", lambda: rag.ainsert_custom_kg({
            "chunks": [{"content": "Custom chunk about Dave and Kai.", "source_id": "ck-1", "file_path": "ck.txt"}],
            "entities": [{"entity_name": "Kai", "entity_type": "person", "description": "Kai from custom kg", "source_id": "ck-1"}],
            "relationships": [{"src_id": "Kai", "tgt_id": "Dave", "description": "Kai knows Dave", "keywords": "knows", "weight": 1.0, "source_id": "ck-1"}],
        })),
        ("custom_chunks", lambda: rag.ainsert_custom_chunks("cc full", ["Alice and Kai met at Acme Corp.", "Zoë called Kai."], doc_id="cc1")),
        ("delete u4", lambda: rag.adelete_by_doc_id("u4")),
    ):
        try:
            r = await coro()
            log.append((label, str(getattr(r, "status", "ok"))))
        except Exception as e:
            log.append((label, f"EXC {type(e).__name__}: {e}"[:300]))
    s = await snap(rag)
    s["log"] = log
    await rag.finalize_storages()
    with open(out, "w") as f:
        json.dump(s, f, ensure_ascii=False, indent=1, default=str)
    shared = [c for c, r in s["chunks"].items() if sum(c in d["chunks_list"] for d in s["doc_status"].values()) > 1]
    print("old", s["version"], "nodes", len(s["nodes"]), "edges", len(s["edges"]), "shared_chunks", len(shared), log)


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:5]))
