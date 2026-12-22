"""Long mixed-load soak against a running server; samples RSS / fds / threads.

    python hunt/r7/soak.py --base http://127.0.0.1:19680 --pid PID --minutes 75 --out soak.jsonl

Load: text inserts, deletions of random processed documents (keeps the corpus
between --min-docs and --max-docs), /query in every mode, /query/stream cut at
random points, Ollama /api/chat, paginated listing. Every --every seconds one
sample line: rss_mb, fds, threads, docs, pipeline busy, request error counts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r5"))
from corpus import make_doc  # noqa: E402


def proc_stats(pid):
    rss = int(subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip() or 0)
    lsof = subprocess.run(["lsof", "-p", str(pid)], capture_output=True, text=True).stdout.splitlines()
    thr = subprocess.run(["ps", "-M", "-p", str(pid)], capture_output=True, text=True).stdout.splitlines()
    return {"rss_mb": round(rss / 1024, 1), "fds": max(0, len(lsof) - 1), "threads": max(0, len(thr) - 1)}


async def main(a):
    rng = random.Random(a.seed)
    c = httpx.AsyncClient(base_url=a.base, timeout=120)
    errs: dict[str, int] = {}
    counts: dict[str, int] = {}
    seq = 0
    live: list[str] = []
    stop_at = time.time() + a.minutes * 60
    out = open(a.out, "a")

    def bump(d, k):
        d[k] = d.get(k, 0) + 1

    async def refresh_docs():
        r = await c.post("/documents/paginated", json={"page": 1, "page_size": 200, "status_filter": "processed"})
        if r.status_code == 200:
            live[:] = [d["id"] for d in r.json().get("documents", [])]

    async def op():
        nonlocal seq
        k = rng.random()
        try:
            if k < 0.18:
                seq += 1
                text = make_doc(seq)[0]
                r = await c.post("/documents/text", json={"text": text, "file_source": f"soak-{seq}.txt"})
                bump(counts, "insert")
            elif k < 0.26 and len(live) > a.min_docs:
                d = rng.choice(live)
                r = await c.request("DELETE", "/documents/delete_document", json={"doc_ids": [d], "delete_file": False})
                bump(counts, "delete")
            elif k < 0.6:
                mode = rng.choice(["local", "global", "hybrid", "naive", "mix"])
                r = await c.post("/query", json={"query": f"Alice Bob {rng.random():.3f}", "mode": mode})
                bump(counts, "query")
            elif k < 0.85:
                mode = rng.choice(["local", "naive", "mix"])
                cut = rng.choice([0, 1, 3, 10**6])
                async with c.stream("POST", "/query/stream", json={"query": f"Carol {rng.random():.3f}", "mode": mode}) as r:
                    n = 0
                    async for _ in r.aiter_lines():
                        n += 1
                        if n >= cut:
                            break
                bump(counts, "stream")
            elif k < 0.95:
                r = await c.post("/api/chat", json={"model": "lightrag:latest", "stream": False, "messages": [{"role": "user", "content": f"/mix Dave {rng.random():.3f}"}]})
                bump(counts, "ollama")
            else:
                r = await c.post("/documents/paginated", json={"page": 1, "page_size": 50})
                bump(counts, "page")
            if r.status_code >= 400 and r.status_code not in (409,):
                bump(errs, f"{r.status_code}")
        except Exception as e:  # noqa: BLE001
            bump(errs, type(e).__name__)

    last = 0.0
    while time.time() < stop_at:
        await asyncio.gather(*(op() for _ in range(a.conc)))
        if len(live) > a.max_docs:
            pass
        if time.time() - last >= a.every:
            last = time.time()
            await refresh_docs()
            try:
                h = (await c.get("/health")).json()
                busy = h.get("pipeline_busy")
            except Exception as e:  # noqa: BLE001
                busy = f"health {type(e).__name__}"
            rec = {"t": round(time.time()), **proc_stats(a.pid), "docs": len(live), "busy": busy, "counts": dict(counts), "errs": dict(errs)}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(json.dumps(rec), flush=True)
    await c.aclose()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--minutes", type=float, default=75)
    ap.add_argument("--conc", type=int, default=6)
    ap.add_argument("--every", type=float, default=30)
    ap.add_argument("--min-docs", type=int, default=40)
    ap.add_argument("--max-docs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="/tmp/lightrag-r7/srv/soak.jsonl")
    asyncio.run(main(ap.parse_args()))
