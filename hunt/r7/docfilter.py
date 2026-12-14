"""doc_ids oracle: naive queries restricted to documents, on every vector backend.

For each query the selection's own exact top-k is computed from the chunks the
documents really own (doc_status.chunks_list -> text_chunks -> fake embedding),
then compared with what LightRAG returned:

* LEAK     a returned chunk (or reference file) belongs to a document outside
           the selection;
* MISSING  an exact top-k chunk of the selection was not returned (recall);
* SHORT    fewer rows than min(k, selection chunks above threshold);
* REFUSE   a valid selection was refused / an invalid one was accepted.

Vector-only profiles: KV / graph / doc_status stay on files so that only the
vector backend varies.

    python -m hunt.r7.docfilter --profile file --docs 60 --queries 200
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import shutil
import tempfile
import time
import uuid

import numpy as np

from hunt.backends import DOCKER_ENV
from hunt.fakes import DONE, fake_embed_vector

VEC = {
    "file": "NanoVectorDBStorage",
    "faiss": "FaissVectorDBStorage",
    "pg": "PGVectorStorage",
    "qdrant": "QdrantVectorDBStorage",
    "mongo": "MongoVectorDBStorage",
    "opensearch": "OpenSearchVectorDBStorage",
    "milvus": "MilvusVectorDBStorage",
}

WORDS = (
    "river stone lamp orbit cedar quartz ember falcon harbor violet maple "
    "signal copper tundra lantern meadow glacier willow saffron basalt cobalt "
    "nectar prism raven summit thistle umber vapor wharf yarrow zephyr"
).split()


class NullLLM:
    """Extraction finds nothing; answers echo the chunk ids in the context."""

    def __init__(self):
        self.calls = 0

    async def __call__(self, prompt, system_prompt=None, history_messages=None, **kw):
        self.calls += 1
        p = (prompt or "") + "\n" + (system_prompt or "")
        if "Extract entities and relationships" in p or "Based on the last extraction" in p:
            ans = DONE
        elif "high_level_keywords" in p:
            ans = json.dumps({"high_level_keywords": [], "low_level_keywords": []})
        else:
            import hashlib

            ans = "ANSWER " + hashlib.md5(p.encode()).hexdigest()
        if kw.get("stream"):

            async def gen():
                yield ans

            return gen()
        return ans


def doc_text(rng: random.Random, i: int, n_sent: int) -> str:
    sents = []
    for s in range(n_sent):
        ws = rng.sample(WORDS, 6)
        sents.append(f"Doc {i} part {s}: " + " ".join(ws) + ".")
    return "\n\n".join(sents)


async def make(profile: str, workdir: str, ws: str, llm):
    import os

    import tiktoken

    from lightrag import LightRAG
    from lightrag.utils import Tokenizer

    from hunt.fakes import make_embedding_func

    os.environ.update(DOCKER_ENV)

    class _Tik:
        def __init__(self):
            self.e = tiktoken.encoding_for_model("gpt-4o-mini")

        def encode(self, s):
            return self.e.encode(s)

        def decode(self, t):
            return self.e.decode(t)

    rag = LightRAG(
        working_dir=workdir,
        workspace=ws,
        llm_model_func=llm,
        embedding_func=make_embedding_func(64),
        tokenizer=Tokenizer("gpt-4o-mini", _Tik()),
        chunk_token_size=64,
        chunk_overlap_token_size=0,
        entity_extract_max_gleaning=0,
        max_parallel_insert=4,
        vector_db_storage_cls_kwargs={"cosine_better_than_threshold": -1.0},
        kv_storage="JsonKVStorage",
        graph_storage="NetworkXStorage",
        doc_status_storage="JsonDocStatusStorage",
        vector_storage=VEC[profile],
    )
    await rag.initialize_storages()
    return rag


async def owned_chunks(rag, doc_ids):
    st = await rag.doc_status.get_by_ids(list(doc_ids))
    out = {}
    for d, row in zip(doc_ids, st):
        cl = (row or {}).get("chunks_list") or []
        rows = await rag.text_chunks.get_by_ids(cl)
        for cid, r in zip(cl, rows):
            if r:
                out[cid] = (d, r["content"], r.get("file_path"))
    return out


async def run(args):
    from lightrag import QueryParam

    rng = random.Random(args.seed)
    workdir = tempfile.mkdtemp(prefix=f"r7df-{args.profile}-", dir=args.tmp)
    ws = f"r7df_{uuid.uuid4().hex[:6]}"
    llm = NullLLM()
    rag = await make(args.profile, workdir, ws, llm)
    report = {"profile": args.profile, "issues": [], "stats": {}}
    try:
        ids = [f"doc-df{i:05d}" for i in range(args.docs)]
        texts = [doc_text(rng, i, rng.randint(1, args.max_sent)) for i in range(args.docs)]
        t0 = time.time()
        B = 50
        for s in range(0, len(ids), B):
            await rag.ainsert(texts[s : s + B], ids=ids[s : s + B], file_paths=[f"{d}.txt" for d in ids[s : s + B]])
        report["stats"]["ingest_s"] = round(time.time() - t0, 1)
        # a custom-chunk document too
        await rag.ainsert_custom_chunks("cc", ["custom river stone", "custom ember prism"], doc_id="doc-custom-cc")
        ids.append("doc-custom-cc")
        # delete a few documents: they must be refused afterwards
        deleted = ids[:3]
        for d in deleted:
            await rag.adelete_by_doc_id(d)
        live = [d for d in ids if d not in deleted]
        if args.profile in ("mongo",):
            await asyncio.sleep(args.settle)
        owned = await owned_chunks(rag, live)
        by_doc: dict[str, list[str]] = {}
        for cid, (d, _, _) in owned.items():
            by_doc.setdefault(d, []).append(cid)
        report["stats"]["chunks"] = len(owned)
        vecs = {cid: fake_embed_vector(c, 64) for cid, (_, c, _) in owned.items()}

        for qi in range(args.queries):
            size = rng.choice([1, 1, 2, 3, 5, 10, 25, max(1, len(live) // 4)])
            sel = sorted(rng.sample(live, min(size, len(live))))
            k = rng.choice([1, 3, 5, 10, 20])
            q = " ".join(rng.sample(WORDS, 3))
            qv = fake_embed_vector(q, 64)
            cand = [cid for d in sel for cid in by_doc.get(d, [])]
            scored = sorted(((float(np.dot(qv, vecs[c])), c) for c in cand), reverse=True)
            exact = [c for _, c in scored[:k]]
            kth = scored[min(k, len(scored)) - 1][0] if scored else None
            try:
                r = await rag.aquery_data(
                    q, param=QueryParam(mode="naive", doc_ids=sel, chunk_top_k=k, enable_rerank=False)
                )
            except Exception as e:  # noqa: BLE001
                report["issues"].append({"kind": "REFUSE", "q": q, "sel": sel, "err": f"{type(e).__name__}: {e}"[:300]})
                continue
            data = r.get("data") or {}
            got = [c.get("chunk_id") for c in data.get("chunks", [])]
            refs = {x.get("file_path") for x in data.get("references", [])}
            leak = [c for c in got if c not in owned or owned[c][0] not in sel]
            ref_leak = sorted(refs - {f"{d}.txt" for d in sel} - {"unknown_source", None} - ({"custom_kg", "cc"} if "doc-custom-cc" in sel else set()))
            missing = [c for c in exact if c not in got]
            # ties at the k-th score make the exact set ambiguous: ignore those
            if kth is not None:
                missing = [c for c in missing if float(np.dot(qv, vecs[c])) > kth + 1e-6]
            if leak or ref_leak:
                report["issues"].append({"kind": "LEAK", "q": q, "sel": sel, "k": k, "leak": leak, "ref_leak": ref_leak})
            if missing:
                report["issues"].append(
                    {"kind": "MISSING", "q": q, "sel_n": len(sel), "cand": len(cand), "k": k, "got": len(got), "missing": len(missing)}
                )
            elif len(got) < min(k, len(cand)):
                report["issues"].append({"kind": "SHORT", "q": q, "sel_n": len(sel), "cand": len(cand), "k": k, "got": len(got)})
        # refusals that must happen
        for bad, why in ((deleted[:1], "deleted"), (["doc-nope"], "unknown"), ([], "empty")):
            try:
                await rag.aquery_data("river", param=QueryParam(mode="naive", doc_ids=bad))
                report["issues"].append({"kind": "REFUSE", "case": why, "err": "accepted"})
            except Exception as e:  # noqa: BLE001
                report["stats"][f"refused_{why}"] = type(e).__name__
        report["stats"]["queries"] = args.queries
    finally:
        try:
            await rag.adrop() if hasattr(rag, "adrop") else None
        except Exception:
            pass
        await rag.finalize_storages()
        if not args.keep:
            shutil.rmtree(workdir, ignore_errors=True)
    kinds = {}
    for i in report["issues"]:
        kinds[i["kind"]] = kinds.get(i["kind"], 0) + 1
    report["summary"] = kinds
    print(json.dumps({"profile": args.profile, "summary": kinds, "stats": report["stats"]}))
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="file", choices=sorted(VEC))
    ap.add_argument("--docs", type=int, default=60)
    ap.add_argument("--max-sent", type=int, default=8)
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--settle", type=float, default=15)
    ap.add_argument("--tmp", default="/tmp/lightrag-r7")
    ap.add_argument("--out")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
