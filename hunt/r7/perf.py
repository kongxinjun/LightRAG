"""Scaling of ingest / delete / rename / query with the document count N.

FakeLLM extraction over the hunt vocabulary, so a few hub entities collect a
source from almost every document (the realistic worst case for merges and
deletions). Per checkpoint: seconds per inserted document over the last batch,
one deletion, one rename + rename back, five mix queries.

    python -m hunt.r7.perf --profile pg-table --checkpoints 100,500,1000,2000
"""

from __future__ import annotations

import argparse
import asyncio
import cProfile
import json
import os
import pstats
import random
import shutil
import tempfile
import time
import uuid

import hunt  # noqa: F401
from hunt.backends import DOCKER_ENV
from hunt.fakes import VOCAB, FakeLLM


class BoundedLLM(FakeLLM):
    """FakeLLM whose summary stays short, like a real one (the stock fake
    concatenates every description, so hub entities grow without bound)."""

    def answer(self, prompt, system_prompt, history_messages, kwargs):
        kind, ans = super().answer(prompt, system_prompt, history_messages, kwargs)
        if kind == "summary":
            ans = (ans[:300] or "summary")
        return kind, ans

for _k, _v in DOCKER_ENV.items():
    os.environ.setdefault(_k, _v)
from hunt.run_scenario import make_rag  # noqa: E402


def doc(rng, i):
    sents = []
    for _ in range(4):
        a, b = rng.sample(VOCAB, 2)
        sents.append(f"{a} met {b} on day {i} near item{rng.randint(0, 10**6)}.")
    return " ".join(sents)


async def main(a):
    from lightrag import QueryParam

    rng = random.Random(1)
    wd = tempfile.mkdtemp(prefix="r7perf-", dir=a.tmp)
    ws = f"perf_{uuid.uuid4().hex[:6]}"
    rag, _ = await make_rag(a.profile, wd, ws, llm=BoundedLLM(), max_parallel_insert=4, enable_llm_cache=False)
    cps = [int(x) for x in a.checkpoints.split(",")]
    n = 0
    rows = []
    prof = cProfile.Profile() if a.profile_at else None
    try:
        for cp in cps:
            t0 = time.time()
            batch_start = n
            while n < cp:
                k = min(a.batch, cp - n)
                ids = [f"p{n + j:06d}" for j in range(k)]
                await rag.ainsert([doc(rng, n + j) for j in range(k)], ids=ids, file_paths=[f"{d}.txt" for d in ids])
                n += k
            ingest_per_doc = (time.time() - t0) / max(1, n - batch_start)
            # last batch alone
            t1 = time.time()
            ids = [f"q{cp:06d}_{j}" for j in range(a.batch)]
            if prof and cp == a.profile_at:
                prof.enable()
            await rag.ainsert([doc(rng, 10**7 + j) for j in range(a.batch)], ids=ids, file_paths=[f"{d}.txt" for d in ids])
            batch_per_doc = (time.time() - t1) / a.batch
            t2 = time.time()
            await rag.adelete_by_doc_id(ids[0])
            delete_s = time.time() - t2
            if prof and cp == a.profile_at:
                prof.disable()
            t3 = time.time()
            await rag.aedit_entity("Alice", {"entity_name": "Alice2"})
            await rag.aedit_entity("Alice2", {"entity_name": "Alice"})
            rename_s = (time.time() - t3) / 2
            t4 = time.time()
            for i in range(5):
                await rag.aquery_data(f"Alice Bob {i}", param=QueryParam(mode="mix", top_k=20, chunk_top_k=10))
            query_s = (time.time() - t4) / 5
            node = await rag.chunk_entity_relation_graph.get_node("Alice")
            src = len((node or {}).get("source_id", "").split("<SEP>"))
            row = dict(N=n, ingest_per_doc=round(ingest_per_doc, 4), batch_per_doc=round(batch_per_doc, 4),
                       delete_s=round(delete_s, 3), rename_s=round(rename_s, 3), query_s=round(query_s, 3), alice_sources=src)
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        if prof:
            prof.dump_stats(os.path.join(a.tmp, f"perf_{a.profile}.prof"))
            pstats.Stats(prof).sort_stats("cumulative").print_stats(25)
        await rag.finalize_storages()
        shutil.rmtree(wd, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="pg-table")
    ap.add_argument("--checkpoints", default="100,500,1000,2000")
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--profile-at", type=int, default=0)
    ap.add_argument("--tmp", default="/tmp/lightrag-r7")
    asyncio.run(main(ap.parse_args()))
