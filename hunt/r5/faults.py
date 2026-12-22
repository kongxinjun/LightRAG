"""Fault injection through the fake OpenAI service, observed over REST.

    .venv/bin/python hunt/r5/faults.py --base http://127.0.0.1:19653 --fake http://127.0.0.1:18951 \
        --out /tmp/lightrag-r5/faults.jsonl [--only embed:429]

For every (prompt kind, fault mode) pair: clear the workspace, arm the fault,
insert a batch, wait for the pipeline, record the outcome; then disarm, run
``/documents/reprocess_failed`` and check the end state against the model
(``api_model.expected_graph``). Flags per scenario:

* ``stuck``      -- a document neither processed nor failed once idle
* ``loss``       -- a PROCESSED document whose entities/relations or chunk text
                    are missing (silent data loss)
* ``leak``       -- a FAILED document whose chunk text is retrievable
* ``unhealed``   -- after disarm + reprocess the state still differs from the model
* ``query_5xx``  -- a query answered 5xx while the fault was armed (recorded,
                    expected for LLM-dependent modes)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_model import Api, expected_graph  # noqa: E402
from corpus import make_doc  # noqa: E402

KINDS = {
    "extract": ["429", "500", "timeout", "badjson", "truncate", "empty"],
    "glean": ["429", "500", "timeout", "badjson", "truncate"],
    "summary": ["429", "500", "timeout", "empty", "truncate"],
    "embed": ["429", "500", "timeout", "short", "nan"],
    "keywords": ["429", "500", "badjson", "empty"],
}


def arm(fake: httpx.Client, rules: list[dict], **extra) -> None:
    r = fake.post("/admin/config", json={"faults": rules, "seed": 11, **extra})
    r.raise_for_status()
    fake.post("/admin/reset")


def snapshot(api: Api, texts_by_id: dict[str, str], markers: dict[str, str]) -> dict:
    docs, _ = api.all_docs()
    status = {d["id"]: d["status"] for d in docs}
    errors = {d["id"]: (d.get("error_msg") or "")[:300] for d in docs if d["status"] == "failed"}
    g = api.graph()
    nodes = {n["id"] for n in g["nodes"]}
    edges = {frozenset((e["source"], e["target"])) for e in g["edges"]}
    dangling = [sorted(e) for e in edges if not set(e) <= nodes]
    processed = [i for i, s in status.items() if s == "processed"]
    ents, rels = expected_graph([texts_by_id[i] for i in processed])
    loss = {"nodes": sorted(ents - nodes), "edges": [sorted(x) for x in rels - edges]}
    chunk_loss, chunk_leak = [], []
    for doc_id, marker in markers.items():
        data = api.query_data(f"The internal reference code is {marker}.", "naive")
        chunks = (data.get("data") or {}).get("chunks") or []
        found = any(marker in (c.get("content") or "") for c in chunks)
        if status.get(doc_id) == "processed" and not found:
            chunk_loss.append(doc_id)
        if status.get(doc_id) != "processed" and found:
            chunk_leak.append(doc_id)
    all_ents, all_rels = expected_graph(list(texts_by_id.values()))
    extra = {"nodes": sorted(nodes - all_ents), "edges": [sorted(x) for x in edges - all_rels]}
    return {
        "status": status,
        "errors": errors,
        "stuck": [i for i, s in status.items() if s not in ("processed", "failed")],
        "missing_docs": sorted(set(texts_by_id) - set(status)),
        "loss": loss if (loss["nodes"] or loss["edges"]) else None,
        "chunk_loss": chunk_loss,
        "chunk_leak": chunk_leak,
        "extra": extra if (extra["nodes"] or extra["edges"]) else None,
        "dangling": dangling,
        "pipeline_msg": api.pipeline().get("latest_message"),
    }


def run_scenario(api: Api, fake: httpx.Client, kind: str, mode: str, rate: float, n_docs: int, seed0: int, idle_timeout: float) -> dict:
    api.wait_idle()
    arm(fake, [])
    r = api.retry_busy(lambda: api.req("DELETE", "/documents"), "clear")
    assert r.status_code == 200, r.text
    api.wait_idle()
    rule = {"kind": kind, "mode": mode, "rate": rate, "seconds": 60}
    arm(fake, [rule])
    texts, markers, srcs = {}, {}, []
    batch = []
    for i in range(n_docs):
        text, marker = make_doc(seed0 + i, n_sent=6)
        batch.append((text, marker, f"f{seed0 + i}.txt"))
    t0 = time.time()
    r = api.req("POST", "/documents/texts", json={"texts": [b[0] for b in batch], "file_sources": [b[2] for b in batch]})
    assert r.status_code == 200, r.text
    track = r.json()["track_id"]
    docs = []
    for _ in range(100):
        docs = api.req("GET", f"/documents/track_status/{track}").json().get("documents", [])
        if len(docs) >= n_docs:
            break
        time.sleep(0.1)
    by_src = {b[2]: b for b in batch}
    for d in docs:
        texts[d["id"]] = by_src[d["file_path"]][0]
        markers[d["id"]] = by_src[d["file_path"]][1]
    out: dict = {"kind": kind, "mode": mode, "rate": rate}
    try:
        api.wait_idle(timeout=idle_timeout)
        out["armed_idle_s"] = round(time.time() - t0, 1)
    except AssertionError as e:
        out["armed_idle_timeout"] = str(e)[:300]
        arm(fake, [])
        api.wait_idle(timeout=idle_timeout)
    # queries while armed
    q = {}
    for mode_q in ("naive", "mix"):
        rq = api.http.post("/query", json={"query": "Who hired Bob Rivera?", "mode": mode_q})
        q[mode_q] = rq.status_code
    out["query_status_armed"] = q
    stats = fake.get("/admin/stats").json()
    out["fired"] = stats.get("faults")
    # disarm before reading: retrieval checks need embeddings themselves
    arm(fake, [])
    out["armed"] = snapshot(api, texts, markers)
    rr = api.retry_busy(lambda: api.req("POST", "/documents/reprocess_failed"), "reprocess")
    out["reprocess_http"] = rr.status_code
    api.wait_idle(timeout=idle_timeout)
    out["healed"] = snapshot(api, texts, markers)
    a, h = out["armed"], out["healed"]
    out["flags"] = sorted(
        f
        for f, cond in [
            ("stuck", a["stuck"] or h["stuck"]),
            ("loss", a["loss"] or a["chunk_loss"] or h["loss"] or h["chunk_loss"]),
            ("leak", a["chunk_leak"]),
            ("dangling", a["dangling"] or h["dangling"]),
            ("extra", h["extra"]),
            ("missing_docs", a["missing_docs"] or h["missing_docs"]),
            ("unhealed", any(s != "processed" for s in h["status"].values())),
            ("query_5xx", any(v >= 500 for v in q.values())),
        ]
        if cond
    )
    out["n_failed_armed"] = sum(1 for s in a["status"].values() if s == "failed")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--fake", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="kind:mode[,kind:mode]")
    ap.add_argument("--rate", type=float, default=0.5)
    ap.add_argument("--docs", type=int, default=6)
    ap.add_argument("--idle-timeout", type=float, default=600)
    args = ap.parse_args()
    api = Api(args.base)
    fake = httpx.Client(base_url=args.fake, timeout=30)
    pairs = [(k, m) for k, ms in KINDS.items() for m in ms]
    if args.only:
        pairs = [tuple(x.split(":")) for x in args.only.split(",")]
    seed = 1000
    for kind, mode in pairs:
        seed += 100
        t = time.time()
        try:
            res = run_scenario(api, fake, kind, mode, args.rate, args.docs, seed, args.idle_timeout)
        except AssertionError as e:
            res = {"kind": kind, "mode": mode, "error": str(e)[:1500], "flags": ["harness_error"]}
        res["elapsed"] = round(time.time() - t, 1)
        with open(args.out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
        print(kind, mode, res.get("flags"), res.get("n_failed_armed"), res.get("fired"), res["elapsed"], flush=True)


if __name__ == "__main__":
    main()
