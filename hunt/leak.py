"""Round 3: memory growth under repeated queries and insert/delete cycles.

    python -m hunt.leak --profile file --rounds 6
"""
import argparse, asyncio, gc, os, random, resource, tempfile, tracemalloc, uuid
import hunt  # noqa: F401
from hunt.backends import DOCKER_ENV
for k, v in DOCKER_ENV.items(): os.environ.setdefault(k, v)
from hunt.run_scenario import make_rag
from hunt.fakes import VOCAB


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # macOS: bytes


async def main(a):
    rnd = random.Random(3)
    rag, _ = await make_rag(a.profile, tempfile.mkdtemp(), f"lk_{uuid.uuid4().hex[:6]}")
    from lightrag import QueryParam
    docs = [" ".join(f"{rnd.choice(VOCAB)} met {rnd.choice(VOCAB)} on day {i}-{j}." for j in range(8)) for i in range(30)]
    await rag.ainsert(docs, ids=[f"k{i}" for i in range(len(docs))])
    tracemalloc.start(25)
    snaps = []
    for r in range(a.rounds):
        for i in range(a.queries):
            q = f"{rnd.choice(VOCAB)} and {rnd.choice(VOCAB)} question {r}-{i}"
            await rag.aquery_data(q, param=QueryParam(mode=rnd.choice(["local", "global", "mix", "naive", "hybrid"]), enable_rerank=False))
            await rag.aquery(q, param=QueryParam(mode="mix", enable_rerank=False))
        # insert/delete cycle
        d = f"cyc{r}"
        await rag.ainsert(" ".join(f"{rnd.choice(VOCAB)} met {rnd.choice(VOCAB)} cycle {r}." for _ in range(6)), ids=[d])
        await rag.adelete_by_doc_id(d)
        gc.collect()
        cur, peak = tracemalloc.get_traced_memory()
        snaps.append(tracemalloc.take_snapshot())
        print(f"round {r}: traced {cur/1e6:.1f} MB (peak {peak/1e6:.1f})  maxrss {rss_mb():.0f} MB", flush=True)
    if len(snaps) >= 3:
        top = snaps[-1].compare_to(snaps[1], "lineno")[:12]
        print("growth since round 1:")
        for s in top:
            print("  ", s)
    await rag.finalize_storages()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="file")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--queries", type=int, default=150)
    asyncio.run(main(ap.parse_args()))
