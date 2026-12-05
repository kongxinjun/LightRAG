"""O10: what a rate-limited embedding provider does to a batch, over REST.

    .venv/bin/python hunt/r5/o10.py --base http://127.0.0.1:19660 --fake http://127.0.0.1:18956 \
        --log /tmp/lightrag-r5/o10/lightrag.log --mode window --window 120 --docs 12

Modes:
* ``window`` -- the fake answers 429 once more than ``--window`` embedding
  INPUTS were accepted in the last 60 s (an Ark-style item quota);
* ``random`` -- each embedding request is answered 429 with probability ``--rate``.

Inserts ``--docs`` documents, waits, then runs ``reprocess_failed`` up to
``--rounds`` times (``--gap`` seconds apart, so the window refills). Records
the doc statuses, the server's abort/halt lines, and the fake's embedding log
(input-hash per request -> shows LightRAG's own retries per batch).
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_model import Api  # noqa: E402
from corpus import make_doc  # noqa: E402


def log_marks(path: Path, start: int) -> tuple[dict, int]:
    text = path.read_text(errors="replace") if path.exists() else ""
    chunk = text[start:]
    marks = {
        "aborting": len(re.findall(r"Aborting pipeline batch due to storage flush error", chunk)),
        "halted": len(re.findall(r"Pipeline halted on internal storage error", chunk)),
        "embed_errors": len(re.findall(r"Error embedding pending vector ops", chunk)),
        "flush_lines": re.findall(r"flush: embedding (\d+) vectors in (\d+) batch", chunk)[:40],
        # #4929: pipeline re-flushes in place, and what a failed flush kept.
        "reflush": len(re.findall(r"Index flush failed transiently", chunk)),
        "kept": [int(a) for a in re.findall(r"(\d+) embedded and kept for the next flush", chunk)][:20],
    }
    return marks, len(text)


def retries(embed_log: list) -> dict:
    by_hash = collections.defaultdict(list)
    for t, h, n, outcome in embed_log:
        by_hash[h].append((t, outcome, n))
    tries = collections.Counter()
    gave_up = 0
    gaps = []
    for h, seq in by_hash.items():
        seq.sort()
        # split into attempts belonging to one flush: retries come within 70 s
        run = [seq[0]]
        for item in seq[1:]:
            if item[0] - run[-1][0] < 70:
                run.append(item)
            else:
                tries[len(run)] += 1
                gave_up += all(o != "ok" for _, o, _ in run)
                run = [item]
        tries[len(run)] += 1
        gave_up += all(o != "ok" for _, o, _ in run)
        for a, b in zip(seq, seq[1:]):
            if a[1] != "ok":
                gaps.append(round(b[0] - a[0], 1))
    return {"attempts_per_batch_hist": dict(sorted(tries.items())), "batches_given_up": gave_up, "retry_gaps_s": sorted(gaps)[:12] + (["..."] if len(gaps) > 12 else [])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--fake", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--mode", choices=["window", "random"], default="window")
    ap.add_argument("--window", type=int, default=120)
    ap.add_argument("--rate", type=float, default=0.3)
    ap.add_argument("--docs", type=int, default=12)
    ap.add_argument("--sent", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--gap", type=float, default=65)
    ap.add_argument("--seed", type=int, default=70000)
    ap.add_argument("--out", default="/tmp/lightrag-r5/o10.jsonl")
    ap.add_argument("--retry-after", default="1", help='429 Retry-After: "1", "none", "window" or seconds')
    args = ap.parse_args()
    api = Api(args.base)
    fake = httpx.Client(base_url=args.fake, timeout=30)
    logp = Path(args.log)
    fake.post("/admin/config", json={"faults": [], "embed_rpm_items": 0})
    api.wait_idle()
    api.retry_busy(lambda: api.req("DELETE", "/documents"), "clear")
    api.wait_idle()
    time.sleep(1)
    if args.mode == "window":
        fake.post("/admin/config", json={"faults": [], "embed_rpm_items": args.window, "embed_retry_after": args.retry_after})
    else:
        fake.post("/admin/config", json={"faults": [{"kind": "embed", "mode": "429", "rate": args.rate}], "embed_rpm_items": 0, "seed": args.seed})
    fake.post("/admin/reset")
    _, pos = log_marks(logp, 0)
    docs = [make_doc(args.seed + i, n_sent=args.sent) for i in range(args.docs)]
    t0 = time.time()
    r = api.req("POST", "/documents/texts", json={"texts": [d[0] for d in docs], "file_sources": [f"o{args.seed + i}.txt" for i in range(args.docs)]})
    assert r.status_code == 200, r.text
    api.wait_idle(1800)
    result = {"mode": args.mode, "window": args.window if args.mode == "window" else None, "rate": args.rate if args.mode == "random" else None, "docs": args.docs, "retry_after": args.retry_after, "rounds": []}

    def record(label: str):
        nonlocal pos
        c = api.counts()
        marks, pos = log_marks(logp, pos)
        el = fake.get("/admin/embed_log").json()
        row = {"label": label, "t": round(time.time() - t0), "processed": c.get("processed"), "failed": c.get("failed"), "marks": {k: v for k, v in marks.items() if k not in ("flush_lines", "kept")}, "flush_sizes": [int(a) for a, _ in marks["flush_lines"]][:30], "kept_on_failure": marks["kept"], "embed_requests": len(el), "embed_429": sum(1 for e in el if e[3] != "ok"), "retry": retries(el)}
        docs_, _ = api.all_docs(status="failed")
        row["errors"] = sorted({(d.get("error_msg") or "")[:140] for d in docs_})[:3]
        result["rounds"].append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        fake.post("/admin/reset")

    record("initial")
    for k in range(args.rounds):
        if not api.counts().get("failed"):
            break
        time.sleep(args.gap)
        rr = api.retry_busy(lambda: api.req("POST", "/documents/reprocess_failed"), "reprocess")
        assert rr.status_code == 200, rr.text
        api.wait_idle(1800)
        record(f"reprocess_{k + 1}")
    fake.post("/admin/config", json={"faults": [], "embed_rpm_items": 0})
    with open(args.out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
