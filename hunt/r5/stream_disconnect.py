"""Disconnect streaming clients at random points and look for leaks.

    .venv/bin/python hunt/r5/stream_disconnect.py --base http://127.0.0.1:19654 \
        --fake http://127.0.0.1:18952 --pid <server pid> --rounds 200

Endpoints: ``/query/stream`` (all modes), Ollama ``/api/chat`` and
``/api/generate`` with ``stream: true``. Each round opens a stream and closes
it after 0 bytes, after the first line, after k lines, or at the end. The fake
LLM streams slowly (``stream_pieces`` x ``stream_delay``) so most cuts land
while the upstream stream is open.

Afterwards: upstream streams still open at the fake, file descriptors and
threads of the server process versus the baseline, and whether the server
still answers concurrent queries (an LLM slot leaked per cut would starve
them once the leaks pass MAX_ASYNC) and still processes documents.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_model import Api  # noqa: E402
from corpus import make_doc  # noqa: E402


def fds(pid: int) -> int:
    out = subprocess.run(["lsof", "-p", str(pid)], capture_output=True, text=True).stdout
    return max(0, len(out.splitlines()) - 1)


def sockets(pid: int) -> int:
    out = subprocess.run(["lsof", "-a", "-p", str(pid), "-i"], capture_output=True, text=True).stdout
    return max(0, len(out.splitlines()) - 1)


def threads(pid: int) -> int:
    out = subprocess.run(["ps", "-M", "-p", str(pid)], capture_output=True, text=True).stdout
    return max(0, len(out.splitlines()) - 1)


def request_for(kind: str, i: int, mode: str) -> tuple[str, dict]:
    q = f"Who hired Bob Rivera, variant {i}?"
    if kind == "query_stream":
        return "/query/stream", {"query": q, "mode": mode, "stream": True}
    if kind == "ollama_chat":
        return "/api/chat", {"model": "lightrag:latest", "stream": True, "messages": [{"role": "user", "content": f"/{mode} {q}"}]}
    return "/api/generate", {"model": "lightrag:latest", "stream": True, "prompt": q}


def one(base: str, kind: str, i: int, mode: str, cut: str, rng: random.Random) -> dict:
    path, body = request_for(kind, i, mode)
    lines = 0
    t = time.time()
    with httpx.Client(base_url=base, timeout=60) as c:
        try:
            with c.stream("POST", path, json=body) as r:
                status = r.status_code
                if cut == "headers":
                    return {"kind": kind, "cut": cut, "status": status, "lines": 0}
                k = 1 if cut == "first" else rng.randint(2, 12) if cut == "mid" else 10**9
                for _line in r.iter_lines():
                    lines += 1
                    if lines >= k:
                        break
        except httpx.HTTPError as e:
            return {"kind": kind, "cut": cut, "error": repr(e)[:200]}
    return {"kind": kind, "cut": cut, "status": status, "lines": lines, "secs": round(time.time() - t, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--fake", required=True)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--out", default="/tmp/lightrag-r5/stream.json")
    args = ap.parse_args()
    fake = httpx.Client(base_url=args.fake, timeout=30)
    api = Api(args.base)
    rng = random.Random(3)
    # seed data so kg modes reach the LLM
    texts = [make_doc(9000 + i)[0] for i in range(4)]
    api.req("POST", "/documents/texts", json={"texts": texts, "file_sources": [f"s{i}.txt" for i in range(4)]})
    api.wait_idle()
    fake.post("/admin/config", json={"faults": [], "stream_pieces": 40, "stream_delay": 0.08})
    time.sleep(1)
    base_fd, base_sock, base_thr = fds(args.pid), sockets(args.pid), threads(args.pid)
    jobs = []
    for i in range(args.rounds):
        kind = rng.choice(["query_stream", "ollama_chat", "ollama_generate"])
        mode = rng.choice(["naive", "local", "global", "hybrid", "mix"])
        cut = rng.choice(["headers", "first", "mid", "mid", "full"])
        jobs.append((kind, i, mode, cut))
    results = []
    with cf.ThreadPoolExecutor(args.parallel) as ex:
        futs = [ex.submit(one, args.base, k, i, m, c, random.Random(i)) for k, i, m, c in jobs]
        for f in cf.as_completed(futs):
            results.append(f.result())
    time.sleep(8)
    st = fake.get("/admin/stats").json()
    after = {"fd": fds(args.pid), "sock": sockets(args.pid), "threads": threads(args.pid)}
    # starvation check: concurrent non-stream queries must all finish
    fake.post("/admin/config", json={"stream_pieces": 1, "stream_delay": 0})
    t = time.time()
    with cf.ThreadPoolExecutor(12) as ex:
        qs = list(ex.map(lambda i: httpx.post(f"{args.base}/query", json={"query": f"After cut {i}: who hired Bob Rivera?", "mode": "mix"}, timeout=120).status_code, range(12)))
    q_secs = time.time() - t
    # pipeline still works
    text, marker = make_doc(9900)
    api.req("POST", "/documents/text", json={"text": text, "file_source": "after.txt"})
    api.wait_idle(120)
    docs, _ = api.all_docs()
    after_doc = [d["status"] for d in docs if d.get("file_path") == "after.txt"]
    summary = {
        "rounds": len(results),
        "errors": [r for r in results if "error" in r][:10],
        "non200": [r for r in results if r.get("status") not in (200, None)][:10],
        "by_cut": {c: sum(1 for r in results if r.get("cut") == c) for c in ("headers", "first", "mid", "full")},
        "upstream_streams_open_after": st.get("streams_open"),
        "upstream_streams_started": st.get("streams_started"),
        "upstream_streams_aborted": st.get("streams_aborted"),
        "llm_inflight_after": st.get("inflight"),
        "baseline": {"fd": base_fd, "sock": base_sock, "threads": base_thr},
        "after": after,
        "concurrent_queries": qs,
        "concurrent_query_secs": round(q_secs, 1),
        "doc_after": after_doc,
        "pipeline": {k: v for k, v in api.pipeline().items() if k in ("busy", "request_pending", "latest_message")},
    }
    Path(args.out).write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
