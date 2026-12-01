"""Round 3: real-LLM differential for deletion rebuild.

    python -m hunt.real_e2e [--profile file]

1. W1: insert d1 + d2, delete d2 (LLM cache kept).
2. W2: seed W1's LLM cache, insert d1 alone (every extraction is a cache hit).
The graph entity/relation sets after (1) must equal (2): the deletion rebuild
re-parses the same cached extraction output the fresh insert parses.
Invariants are checked on both.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import tempfile
import uuid

import hunt  # noqa: F401
from hunt.backends import DOCKER_ENV, PROFILES
from hunt.state import check_invariants, snapshot

for _k, _v in DOCKER_ENV.items():
    os.environ.setdefault(_k, _v)

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = {
    d: open(os.path.join(HERE, "corpus", f"{d}.txt"), encoding="utf-8").read()
    for d in ("d1", "d2")
}


async def build(profile, wd, ws, llm, emb):
    from lightrag import LightRAG

    rag = LightRAG(
        working_dir=wd, workspace=ws, llm_model_func=llm, embedding_func=emb,
        chunk_token_size=int(os.environ.get("HUNT_CHUNK", "300")),
        chunk_overlap_token_size=30, max_parallel_insert=2,
        llm_model_max_async=4, embedding_func_max_async=1,
        **PROFILES[profile],
    )
    await rag.initialize_storages()
    return rag


def sets(s):
    return set(s["nodes"]), set(s["edges"])


async def main(profile):
    from hunt.real import real_funcs

    llm, emb, model = real_funcs()
    print(f"[{profile}] model={model}")
    root = tempfile.mkdtemp(prefix="hunt_real_")
    ws1, ws2 = f"r1_{uuid.uuid4().hex[:6]}", f"r2_{uuid.uuid4().hex[:6]}"
    r1 = await build(profile, os.path.join(root, "w1"), ws1, llm, emb)
    await r1.ainsert([DOCS["d1"], DOCS["d2"]], ids=["d1", "d2"], file_paths=["d1.txt", "d2.txt"])
    s12 = await snapshot(r1)
    print("  after d1+d2:", len(s12["nodes"]), "nodes", len(s12["edges"]), "edges",
          {k: v["status"] for k, v in s12["doc_status"].items()})
    cache = await r1.llm_response_cache.get_by_ids(list((await _all_keys(r1.llm_response_cache))))
    res = await r1.adelete_by_doc_id("d2")
    print("  delete d2:", res.status, res.status_code, (res.message or "")[:200])
    s1d = await snapshot(r1)
    inv1 = check_invariants(s1d)

    r2 = await build(profile, os.path.join(root, "w2"), ws2, llm, emb)
    keys = await _all_keys(r1.llm_response_cache)
    rows = await r1.llm_response_cache.get_by_ids(keys)
    await r2.llm_response_cache.upsert({k: v for k, v in zip(keys, rows) if v})
    await r2.llm_response_cache.index_done_callback()
    await r2.ainsert(DOCS["d1"], ids=["d1"], file_paths=["d1.txt"])
    s1 = await snapshot(r2)
    inv2 = check_invariants(s1)

    n1d, e1d = sets(s1d)
    n1, e1 = sets(s1)
    out = {
        "nodes_after_delete": len(n1d), "nodes_fresh": len(n1),
        "only_after_delete": sorted(n1d - n1)[:30], "only_fresh": sorted(n1 - n1d)[:30],
        "edges_only_after_delete": sorted(e1d - e1)[:30], "edges_only_fresh": sorted(e1 - e1d)[:30],
        "inv_after_delete": inv1[:20], "inv_fresh": inv2[:20],
    }
    # Description drift for shared nodes (informational).
    drift = [n for n in n1 & n1d if s1["nodes"][n]["description"] != s1d["nodes"][n]["description"]]
    out["desc_drift"] = len(drift)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    with open(os.path.join("/tmp", f"r3_real_{profile}.json"), "w") as f:
        json.dump({"s12": s12, "s1d": s1d, "s1": s1}, f, ensure_ascii=False, default=str)
    await r1.finalize_storages()
    await r2.finalize_storages()
    if profile != "file":
        pass
    shutil.rmtree(root, ignore_errors=True)


async def _all_keys(kv):
    if hasattr(kv, "_data"):
        async with kv._storage_lock:
            return list(kv._data.keys())
    from hunt.state import _kv_rows

    return list((await _kv_rows(kv)).keys())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="file")
    asyncio.run(main(ap.parse_args().profile))
