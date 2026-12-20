"""Round 7 upgrade test, NEW side (this checkout).

    python -m hunt.r7.upgrade_new7 PROFILE WORKDIR WORKSPACE OLD.json

Opens data written by hunt/r7/upgrade_old7.py under an old release, compares
it with the old snapshot, then: queries in every mode, naive doc_ids per
document, deletion of one of two documents sharing a legacy chunk, deletion of
everything else, re-insert. Prints every loss and failed operation.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

import hunt  # noqa: F401
from hunt.backends import DOCKER_ENV

for _k, _v in DOCKER_ENV.items():
    os.environ.setdefault(_k, _v)

from hunt.r7.upgrade_old7 import DOCS, snap  # noqa: E402
from hunt.run_scenario import make_rag  # noqa: E402


async def main(profile, wd, ws, old_path):
    from lightrag import QueryParam

    old = json.load(open(old_path))
    out = []

    def note(*a):
        out.append(" ".join(str(x) for x in a))
        print(*a, flush=True)

    try:
        rag, llm = await make_rag(profile, wd, ws)
    except Exception as e:
        note("OPEN FAILED", type(e).__name__, str(e)[:600])
        return
    try:
        new = await snap(rag)
        for k in ("nodes", "edges"):
            lost = sorted(set(old[k]) - set(new[k]))
            extra = sorted(set(new[k]) - set(old[k]))
            changed = sorted(x for x in set(old[k]) & set(new[k]) if old[k][x] != new[k][x])
            note(f"{k}: lost={lost} extra={extra} changed={changed[:5]}")
        for d, v in old["doc_status"].items():
            nv = new["doc_status"].get(d)
            if nv is None or nv["status"] != v["status"] or nv["chunks_list"] != v["chunks_list"]:
                note("doc_status differs", d, v, nv)
        lost_chunks = [c for c, r in old["chunks"].items() if new["chunks"].get(c, {}).get("content") != r["content"]]
        note("chunks lost/changed:", lost_chunks)

        for mode in ["local", "global", "hybrid", "naive", "mix"]:
            try:
                r = await rag.aquery_data("Alice Acme Corp Bob", param=QueryParam(mode=mode, top_k=20, chunk_top_k=20))
                note(f"query {mode}: {r.get('status')} chunks={len(r['data'].get('chunks', []))} ents={len(r['data'].get('entities', []))}")
            except Exception as e:
                note(f"query {mode} EXC {type(e).__name__}: {e}"[:400])

        async def doc_query(d):
            want = set(new["doc_status"][d]["chunks_list"])
            try:
                r = await rag.aquery_data(DOCS.get(d, "Kai Alice Zoë")[:80], param=QueryParam(mode="naive", doc_ids=[d], chunk_top_k=50, enable_rerank=False))
                got = {c.get("chunk_id") for c in r["data"].get("chunks", [])}
                return f"got={len(got)} want={len(want)} missing={sorted(want - got)} extra={sorted(got - want)}"
            except Exception as e:
                return f"EXC {type(e).__name__}: {e}"[:300]

        for d, v in new["doc_status"].items():
            if v["status"] == "processed":
                note("doc_ids", d, await doc_query(d))

        shared = [c for c in new["chunks"] if sum(c in v["chunks_list"] for v in new["doc_status"].values()) > 1]
        note("shared chunks:", shared)
        for d in ["u5", "u1", "u2", "u3", "u6", "cc1"]:
            try:
                r = await rag.adelete_by_doc_id(d)
                note(f"delete {d}: {r.status} {(r.message or '')[:300]}")
            except Exception as e:
                note(f"delete {d} EXC {type(e).__name__}: {e}"[:500])
            if d == "u5" and shared:
                rows = await rag.text_chunks.get_by_ids(shared)
                note("  shared chunk rows after deleting u5:", [bool(x) for x in rows])
                if "u6" in new["doc_status"]:
                    note("  u6 doc_ids:", await doc_query("u6"))
        after = await snap(rag)
        note("remaining nodes:", sorted(after["nodes"]))
        note("remaining edges:", sorted(after["edges"]))
        note("remaining docs:", {k: v["status"] for k, v in after["doc_status"].items()})
        await rag.ainsert(DOCS["u1"], ids=["u1"], file_paths=["u1.txt"])
        again = await snap(rag)
        note("reinsert u1:", again["doc_status"].get("u1", {}).get("status"), "nodes", len(again["nodes"]))
    finally:
        await rag.finalize_storages()


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:5]))
