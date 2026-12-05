"""Insert a corpus directory once and watch it to the end (no reprocess), for the #4892 real-provider retest.

    .venv/bin/python hunt/r5/ark_ingest.py --base http://127.0.0.1:19680 --docs /tmp/lr4892/ark/corpus/docs \
        --proxy http://127.0.0.1:18980 --out /tmp/lr4892/ark/timeline.jsonl

Prints one line per minute (elapsed, status counts, the proxy's per-status counts) and a final summary.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lrapi import LR  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--proxy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--max-hours", type=float, default=8)
    args = ap.parse_args()
    lr = LR(args.base)
    files = sorted(args.docs.iterdir())
    t0 = time.time()
    for i in range(0, len(files), args.batch):
        part = files[i : i + args.batch]
        lr.insert_texts([f.read_text(encoding="utf-8") for f in part], [f.name for f in part])
    out = open(args.out, "a", encoding="utf-8")
    idle_seen = 0
    while time.time() - t0 < args.max_hours * 3600:
        time.sleep(60)
        counts = lr.status_counts()
        p = lr.pipeline()
        proxy = httpx.get(args.proxy + "/_proxy/stats", timeout=10).json()
        row = {"min": round((time.time() - t0) / 60, 1), "counts": counts, "busy": p.get("busy"), "proxy": proxy}
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()
        print(json.dumps(row, ensure_ascii=False), flush=True)
        moving = any(counts.get(k) for k in ("pending", "parsing", "analyzing", "processing", "preprocessed"))
        idle_seen = idle_seen + 1 if not (p.get("busy") or moving) else 0
        if idle_seen >= 2:
            break
    print(json.dumps({"done": True, "seconds": round(time.time() - t0), "counts": lr.status_counts()}), flush=True)


if __name__ == "__main__":
    main()
