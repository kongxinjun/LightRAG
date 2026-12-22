"""Cancellation storm against aquery (SDK, no server).

Thousands of queries with a slow LLM / embedding / reranker, each cut at a
random point: a timeout around the whole call, a stream abandoned after k
chunks (closed or just dropped), a stream cancelled while waiting for the next
chunk. Afterwards every limiter (role LLMs, embedding, rerank) must be idle
with all workers alive, no task may be left behind, and fresh queries must
still complete at full concurrency.

    python -m hunt.r7.cancel_storm --n 3000
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import random
import resource
import shutil
import tempfile
import time
import uuid

from hunt.fakes import FakeLLM
from hunt.run_scenario import DOCS, make_rag


class SlowLLM(FakeLLM):
    async def __call__(self, prompt, system_prompt=None, history_messages=None, **kw):
        kind, answer = self.answer(prompt, system_prompt, history_messages, kw)
        self.calls.append(kind)
        if kind in ("keywords", "answer"):
            await asyncio.sleep(random.uniform(0, 0.03))
        if kw.get("stream"):

            async def gen():
                try:
                    for i in range(0, len(answer), 4):
                        await asyncio.sleep(random.uniform(0, 0.005))
                        yield answer[i : i + 4]
                finally:
                    STATS["gen_closed"] += 1

            STATS["gen_opened"] += 1
            return gen()
        return answer


STATS = {"gen_opened": 0, "gen_closed": 0}


async def one(rag, rng, QueryParam):
    mode = rng.choice(["local", "global", "hybrid", "naive", "mix"])
    stream = rng.random() < 0.6
    q = rng.choice(
        [
            "Who is Alice and how is Acme Corp related to Bob?",
            "What does Dave study at 上海交通大学?",
            "Tell me about Neo and Orion🚀",
            f"random {rng.random()}",
        ]
    )
    action = rng.choice(["timeout", "abandon", "aclose", "cancel_iter", "full"])
    deadline = rng.uniform(0.0, 0.08)

    async def run():
        res = await rag.aquery(q, param=QueryParam(mode=mode, stream=stream, top_k=5, chunk_top_k=3))
        if hasattr(res, "__aiter__"):
            k = rng.randint(0, 3)
            n = 0
            if action == "cancel_iter":
                async def drain():
                    async for _ in res:
                        pass

                t = asyncio.ensure_future(drain())
                await asyncio.sleep(rng.uniform(0, 0.01))
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass
                return "cancel_iter"
            async for _ in res:
                n += 1
                if action in ("abandon", "aclose") and n >= k:
                    break
            if action == "aclose":
                await res.aclose()
            return "stream"
        return "str"

    try:
        if action == "timeout":
            await asyncio.wait_for(run(), deadline)
        else:
            await run()
        return "ok"
    except asyncio.TimeoutError:
        return "timeout"


async def stats(rag):
    out = {}
    for name, fn in (("llm", rag.get_llm_queue_status), ("emb", rag.get_embedding_queue_status), ("rerank", rag.get_rerank_queue_status)):
        try:
            out[name] = await fn()
        except Exception as e:  # noqa: BLE001
            out[name] = f"{type(e).__name__}: {e}"
    return out


def flatten_busy(s):
    """Every queue whose in_flight / running / queued is non-zero."""
    busy = []

    def walk(o, path):
        if isinstance(o, dict):
            if "in_flight" in o:
                for k in ("in_flight", "running", "queued", "physical_queued"):
                    if o.get(k):
                        busy.append(f"{path}.{k}={o[k]}")
                if o.get("initialized") and o.get("worker_count") != o.get("max_async"):
                    busy.append(f"{path}.workers={o.get('worker_count')}/{o.get('max_async')}")
            for k, v in o.items():
                walk(v, f"{path}.{k}")

    walk(s, "")
    return busy


async def main(args):
    from lightrag import QueryParam

    rng = random.Random(args.seed)
    wd = tempfile.mkdtemp(prefix="r7cs-", dir=args.tmp)
    llm = SlowLLM()

    async def rerank(query, documents, top_n=None, **kw):
        await asyncio.sleep(random.uniform(0, 0.02))
        n = len(documents)
        return [{"index": i, "relevance_score": 1.0 - i / (n + 1)} for i in range(n)][: top_n or n]

    rag, _ = await make_rag(
        "file", wd, f"cs_{uuid.uuid4().hex[:6]}", llm=llm, enable_llm_cache=args.cache, rerank_model_func=rerank,
        llm_model_max_async=2, embedding_func_max_async=2,
    )
    for doc_id, text in DOCS.items():
        await rag.ainsert(text, ids=[doc_id])
    await asyncio.sleep(0.5)
    gc.collect()
    base_tasks = len(asyncio.all_tasks())
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.time()
    outcomes: dict[str, int] = {}
    sem = asyncio.Semaphore(args.conc)

    async def guarded():
        async with sem:
            try:
                r = await one(rag, rng, QueryParam)
            except Exception as e:  # noqa: BLE001
                r = f"exc:{type(e).__name__}:{str(e)[:80]}"
            outcomes[r] = outcomes.get(r, 0) + 1

    await asyncio.gather(*(guarded() for _ in range(args.n)))
    storm_s = time.time() - t0
    for _ in range(30):
        await asyncio.sleep(0.2)
        gc.collect()
        s = await stats(rag)
        if not flatten_busy(s):
            break
    busy = flatten_busy(s)
    left = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    names = {}
    for t in left:
        c = t.get_coro()
        nm = getattr(c, "__qualname__", repr(c))[:80]
        names[nm] = names.get(nm, 0) + 1
    # liveness: 8 fresh queries in parallel must all finish quickly
    t1 = time.time()
    live = await asyncio.wait_for(
        asyncio.gather(*(rag.aquery(f"Alice Bob {i}", param=QueryParam(mode="mix")) for i in range(8)), return_exceptions=True),
        30,
    )
    live_s = time.time() - t1
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rep = {
        "n": args.n,
        "storm_s": round(storm_s, 1),
        "outcomes": outcomes,
        "busy_after": busy,
        "tasks_base": base_tasks,
        "tasks_after": len(left),
        "task_kinds": names,
        "gen_opened": STATS["gen_opened"],
        "gen_closed": STATS["gen_closed"],
        "live_ok": sum(1 for x in live if isinstance(x, str)),
        "live_s": round(live_s, 2),
        "maxrss_mb": (round(rss0 / 2**20), round(rss1 / 2**20)),
    }
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    await rag.finalize_storages()
    shutil.rmtree(wd, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--conc", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--tmp", default="/tmp/lightrag-r7")
    asyncio.run(main(ap.parse_args()))
