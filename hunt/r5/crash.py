"""kill -9 the server mid-pipeline / mid-delete, restart it, check recovery.

    .venv/bin/python hunt/r5/crash.py --name cr --port 19657 --fake-port 18955 --rounds 8

Each round: clear, insert N docs (extraction slowed by the fake), SIGKILL the
process group after a random delay, restart on the same storage, wait for the
pipeline, record statuses; then reprocess failed docs and require the graph,
the chunk text and the doc listing to match the model. Every third round kills
during a document deletion instead.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from api_model import Api, expected_graph  # noqa: E402
from corpus import make_doc  # noqa: E402

PY = str(HERE.parents[1] / ".venv/bin/python")


def srv(cmd: list[str]) -> str:
    return subprocess.run([PY, str(HERE / "lrserver.py"), *cmd], capture_output=True, text=True, check=True).stdout


def check(api: Api, texts: dict[str, str], markers: dict[str, str]) -> dict:
    docs, _ = api.all_docs()
    status = {d["id"]: d["status"] for d in docs}
    g = api.graph()
    nodes = {n["id"] for n in g["nodes"]}
    edges = {frozenset((e["source"], e["target"])) for e in g["edges"]}
    live = [i for i in status if i in texts]
    ents, rels = expected_graph([texts[i] for i in live if status[i] == "processed"])
    all_e, all_r = expected_graph([texts[i] for i in live])
    miss_chunk = []
    for i in live:
        if status[i] != "processed":
            continue
        data = api.query_data(f"The internal reference code is {markers[i]}.", "naive")
        if not any(markers[i] in (c.get("content") or "") for c in (data.get("data") or {}).get("chunks") or []):
            miss_chunk.append(i)
    return {
        "status": sorted(status.values()),
        "unknown_docs": sorted(set(status) - set(texts)),
        "missing_nodes": sorted(ents - nodes),
        "missing_edges": [sorted(x) for x in rels - edges],
        "extra_nodes": sorted(nodes - all_e),
        "extra_edges": [sorted(x) for x in edges - all_r],
        "dangling": [sorted(e) for e in edges if not set(e) <= nodes],
        "chunk_missing": miss_chunk,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cr")
    ap.add_argument("--port", type=int, default=19657)
    ap.add_argument("--fake-port", type=int, default=18955)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--docs", type=int, default=8)
    ap.add_argument("--out", default="/tmp/lightrag-r5/crash.jsonl")
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    fake = httpx.Client(base_url=f"http://127.0.0.1:{args.fake_port}", timeout=30)
    rng = random.Random(21)
    start = ["start", "--name", args.name, "--port", str(args.port), "--fake-port", str(args.fake_port), "--coverage"]
    srv(start)
    for rnd in range(args.rounds):
        api = Api(base)
        fake.post("/admin/config", json={"delay": {}, "faults": []})
        api.wait_idle()
        api.retry_busy(lambda: api.req("DELETE", "/documents"), "clear")
        api.wait_idle()
        texts, markers = {}, {}
        batch = [make_doc(50000 + rnd * 100 + i, n_sent=5) for i in range(args.docs)]
        srcs = [f"c{rnd}_{i}.txt" for i in range(args.docs)]
        during_delete = rnd % 3 == 2
        if during_delete:
            r = api.req("POST", "/documents/texts", json={"texts": [b[0] for b in batch], "file_sources": srcs})
            api.wait_idle()
        fake.post("/admin/config", json={"delay": {"extract": 0.8, "glean": 0.4, "embed": 0.6 if during_delete else 0.2, "summary": 0.5}})
        if not during_delete:
            r = api.req("POST", "/documents/texts", json={"texts": [b[0] for b in batch], "file_sources": srcs})
        track = r.json()["track_id"]
        listed = []
        for _ in range(100):
            listed = api.req("GET", f"/documents/track_status/{track}").json()["documents"]
            if len(listed) >= args.docs:
                break
            time.sleep(0.05)
        for d in listed:
            k = srcs.index(d["file_path"])
            texts[d["id"]], markers[d["id"]] = batch[k]
        deleted = []
        if during_delete:
            deleted = rng.sample(sorted(texts), 3)
            api.req("DELETE", "/documents/delete_document", json={"doc_ids": deleted, "delete_file": False, "delete_llm_cache": rng.random() < 0.5})
        delay = rng.uniform(0.3, 6.0)
        time.sleep(delay)
        before = api.counts()
        srv(["stop", "--name", args.name, "--kill"])
        fake.post("/admin/config", json={"delay": {}})
        t = time.time()
        srv(start)
        api = Api(base)
        row: dict = {"round": rnd, "kill_after_s": round(delay, 1), "during_delete": during_delete, "counts_before_kill": before}
        row["after_restart_raw"] = api.counts()
        # FileProcessingPipeline.md 8.2: a restart does not start a run; a scan does.
        sc = api.retry_busy(lambda: api.req("POST", "/documents/scan"), "scan")
        row["scan"] = sc.json().get("status")
        try:
            api.wait_idle(300)
            row["restart_idle_s"] = round(time.time() - t, 1)
        except AssertionError as e:
            row["restart_stuck"] = str(e)[:300]
        row["after_restart_counts"] = api.counts()
        docs, _ = api.all_docs()
        row["after_restart_failed"] = [(d.get("file_path"), (d.get("error_msg") or "")[:160]) for d in docs if d["status"] == "failed"]
        if during_delete:
            # finish what the user asked for: delete the chosen docs again
            remaining = [i for i in deleted if any(d["id"] == i for d in docs)]
            row["delete_survivors"] = [(i, next(d["status"] for d in docs if d["id"] == i)) for i in remaining]
            if remaining:
                rr = api.retry_busy(lambda: api.req("DELETE", "/documents/delete_document", json={"doc_ids": remaining, "delete_file": False, "delete_llm_cache": False}), "delete")
                row["redelete"] = rr.json().get("status")
                api.wait_idle()
            for i in deleted:
                texts.pop(i, None)
        rr = api.retry_busy(lambda: api.req("POST", "/documents/reprocess_failed"), "reprocess")
        api.wait_idle(300)
        row["final"] = check(api, texts, markers)
        flags = [k for k in ("missing_nodes", "missing_edges", "extra_nodes", "extra_edges", "dangling", "chunk_missing", "unknown_docs") if row["final"][k]]
        if any(s != "processed" for s in row["final"]["status"]):
            flags.append("not_all_processed")
        row["flags"] = flags
        with open(args.out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({k: row.get(k) for k in ("round", "kill_after_s", "during_delete", "counts_before_kill", "after_restart_raw", "restart_idle_s", "restart_stuck", "after_restart_counts", "delete_survivors", "flags")}), flush=True)
    srv(["stop", "--name", args.name])


if __name__ == "__main__":
    main()
