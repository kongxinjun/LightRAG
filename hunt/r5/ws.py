"""Two servers, one WORKING_DIR/INPUT_DIR, different WORKSPACE: isolation.

    .venv/bin/python hunt/r5/ws.py --a http://127.0.0.1:19661 --b http://127.0.0.1:19662 \
        --fake http://127.0.0.1:18957 --input-dir /tmp/lightrag-r5/ws/inputs

The documented multi-workspace deployment (ServerInstanceContract.md): one
instance per workspace. Interleaves the same operations with the SAME file
names and texts on both, and checks that each instance only ever sees and
changes its own data, busy flags and files; the LIGHTRAG-WORKSPACE header on
writes must not redirect them.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_model import Api  # noqa: E402
from corpus import make_doc  # noqa: E402

FAILS: list[str] = []


def expect(cond: bool, msg: str) -> None:
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def names(api: Api) -> set[str]:
    docs, _ = api.all_docs()
    return {d.get("file_path") for d in docs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--fake", required=True)
    ap.add_argument("--input-dir", required=True)
    args = ap.parse_args()
    A, B = Api(args.a), Api(args.b)
    fake = httpx.Client(base_url=args.fake, timeout=30)
    inp = Path(args.input_dir)
    for api in (A, B):
        api.wait_idle()
        api.retry_busy(lambda api=api: api.req("DELETE", "/documents"), "clear")
        api.wait_idle()

    # 1. same names, different texts, concurrently
    ta = [make_doc(80000 + i) for i in range(5)]
    tb = [make_doc(81000 + i) for i in range(5)]
    srcs = [f"same{i}.txt" for i in range(5)]
    with cf.ThreadPoolExecutor(4) as ex:
        ex.submit(A.req, "POST", "/documents/texts", json={"texts": [t for t, _ in ta], "file_sources": srcs}).result()
        ex.submit(B.req, "POST", "/documents/texts", json={"texts": [t for t, _ in tb], "file_sources": srcs}).result()
    A.wait_idle(), B.wait_idle()
    expect(names(A) == set(srcs) and names(B) == set(srcs), "both see exactly their 5 same-named docs")
    qa = A.query_data(f"The internal reference code is {tb[0][1]}.", "naive")
    leak = [c["file_path"] for c in (qa.get("data") or {}).get("chunks", []) if tb[0][1] in c.get("content", "")]
    expect(not leak, "A cannot retrieve B's text")

    # 2. uploads with the same file name land in each workspace's own input dir
    for api, (text, _m), tag in ((A, ta[0], "A"), (B, tb[0], "B")):
        r = api.req("POST", "/documents/upload", files={"file": ("up.txt", f"{tag} {text}".encode(), "text/plain")})
        expect(r.status_code == 200 and r.json().get("status") == "success", f"upload up.txt to {tag}: {r.text[:120]}")
    A.wait_idle(), B.wait_idle()
    files = sorted(str(p.relative_to(inp)) for p in inp.rglob("up.txt"))
    expect(len(files) == 2 and all("/" in f for f in files), f"two up.txt in per-workspace dirs: {files}")

    # 3. busy isolation: B slow, A must be free to delete/clear
    fake.post("/admin/config", json={"delay": {"extract": 2.0}})
    tb2 = [make_doc(82000 + i) for i in range(6)]
    B.req("POST", "/documents/texts", json={"texts": [t for t, _ in tb2], "file_sources": [f"slow{i}.txt" for i in range(6)]})
    time.sleep(1.5)
    pa, pb = A.pipeline(), B.pipeline()
    expect(pb.get("busy") and not pa.get("busy"), f"busy flags isolated: A={pa.get('busy')} B={pb.get('busy')}")
    ha = A.http.get("/health").json()
    hb_via_a = A.http.get("/health", headers={"LIGHTRAG-WORKSPACE": "wb"})
    expect(hb_via_a.status_code == 200, f"/health on A with header wb answers 200 (got {hb_via_a.status_code} {hb_via_a.text[:120]})")
    docs_a, _ = A.all_docs()
    victim = next(d["id"] for d in docs_a if d.get("file_path") == "up.txt")
    r = A.req("DELETE", "/documents/delete_document", json={"doc_ids": [victim], "delete_file": True, "delete_llm_cache": True})
    expect(r.json().get("status") == "deletion_started", f"A can delete while B is busy: {r.text[:150]}")
    A.wait_idle()
    files = sorted(str(p.relative_to(inp)) for p in inp.rglob("up.txt"))
    expect(len(files) == 1 and files[0].startswith("wb"), f"A's delete_file removed only A's up.txt: {files}")
    r = A.req("DELETE", "/documents")
    expect(r.status_code == 200 and r.json().get("status") == "success", f"A can clear while B is busy: {r.text[:150]}")
    A.wait_idle()
    B.wait_idle(300)
    fake.post("/admin/config", json={"delay": {}})
    cb = B.counts()
    expect(cb.get("processed") == 12 and not cb.get("failed"), f"B unaffected by A's clear: {cb}")
    expect(A.counts().get("all") == 0, f"A empty after clear: {A.counts()}")
    g = B.graph()
    expect(len(g["nodes"]) > 0, "B graph intact")

    # 4. header on writes does not redirect
    t, _ = make_doc(83000)
    r = A.http.post("/documents/text", json={"text": t, "file_source": "hdr.txt"}, headers={"LIGHTRAG-WORKSPACE": "wb"})
    A.wait_idle(), B.wait_idle()
    expect("hdr.txt" in names(A) and "hdr.txt" not in names(B), "header on a write does not redirect it")

    # 5. scan only picks its own directory
    (inp / "wa").mkdir(parents=True, exist_ok=True)
    (inp / "wb").mkdir(parents=True, exist_ok=True)
    (inp / "wa" / "scanA.txt").write_text(make_doc(84000)[0])
    (inp / "wb" / "scanB.txt").write_text(make_doc(84001)[0])
    (inp / "root.txt").write_text(make_doc(84002)[0])
    A.retry_busy(lambda: A.req("POST", "/documents/scan"), "scan")
    A.wait_idle()
    na, nb = names(A), names(B)
    expect("scanA.txt" in na and "scanB.txt" not in na and "root.txt" not in na, f"A's scan sees only its dir: {sorted(na)}")
    expect("scanA.txt" not in nb, "B untouched by A's scan")

    # 6. query cache clear is per workspace
    for api in (A, B):
        api.req("POST", "/query", json={"query": "Who leads Project Atlas?", "mode": "mix"})
    r = A.req("DELETE", "/documents/query_cache")
    deleted_a = r.json().get("deleted")
    r2 = B.req("DELETE", "/documents/query_cache")
    expect(deleted_a and r2.json().get("deleted"), f"each cache clear deletes its own rows: A={deleted_a} B={r2.json().get('deleted')}")

    print(json.dumps({"fails": FAILS}, indent=1))


if __name__ == "__main__":
    main()
