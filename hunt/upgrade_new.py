"""Round 3 upgrade test, NEW side (this checkout).

    python -m hunt.upgrade_new PROFILE WORKDIR WORKSPACE OLD.json

Opens data written by an old release (hunt/upgrade_old.py), compares it with
the old snapshot, then keeps operating on it: queries, deletions, re-insert,
admin edits. Any loss against the old snapshot or failed operation is printed.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

import hunt  # noqa: F401
from hunt.backends import DOCKER_ENV
from hunt.state import check_invariants, snapshot

for _k, _v in DOCKER_ENV.items():
    os.environ.setdefault(_k, _v)

from hunt.run_scenario import make_rag  # noqa: E402
from hunt.upgrade_old import DOCS  # noqa: E402


def _ids(v):
    if v is None:
        return []
    return sorted(x for x in str(v).split("<SEP>") if x)


async def main(profile, wd, ws, old_path):
    old = json.load(open(old_path))
    rag, _ = await make_rag(profile, wd, ws)
    probs = []
    try:
        s = await snapshot(rag)
        on, nn = set(old["nodes"]), set(s["nodes"])
        if on != nn:
            probs.append(f"nodes changed on open: lost={sorted(on - nn)} new={sorted(nn - on)}")
        oe = {k.replace("|", "<SEP>") for k in old["edges"]}
        ne = set(s["edges"])
        if oe != ne:
            probs.append(f"edges changed on open: lost={sorted(oe - ne)} new={sorted(ne - oe)}")
        for n in on & nn:
            if _ids(old["nodes"][n]["source_id"]) != s["nodes"][n]["source_id"]:
                probs.append(f"node {n} source_id {old['nodes'][n]['source_id']} -> {s['nodes'][n]['source_id']}")
            if (old["nodes"][n]["description"] or "") != (s["nodes"][n]["description"] or ""):
                probs.append(f"node {n} description changed on open")
        ods = {k: v["status"] for k, v in old["doc_status"].items()}
        nds = {k: v["status"] for k, v in s["doc_status"].items()}
        if ods != nds:
            probs.append(f"doc_status changed on open: {ods} -> {nds}")
        inv = check_invariants(s)
        if inv:
            probs.append(f"invariants on open: {inv[:8]}")

        if os.environ.get("HUNT_REPAIR"):
            from lightrag.tools.kg_integrity_repair import audit_kg_integrity

            rep = await audit_kg_integrity(rag, apply=True)
            print("  repair:", {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in rep.items()})
            print("  repair orphans:", rep.get("orphan_entities"), rep.get("orphan_relations"), "anchorless:", rep.get("anchorless_docs"))

        from lightrag import QueryParam

        for mode in ["local", "global", "hybrid", "naive", "mix"]:
            try:
                r = await rag.aquery_data("Alice Bob Orion 北京", param=QueryParam(mode=mode, enable_rerank=False))
                if r.get("status") != "success":
                    probs.append(f"query {mode}: {r.get('status')} {r.get('message')}")
            except Exception as e:
                probs.append(f"query {mode} raised {type(e).__name__}: {e}")

        steps = [
            ("edit Alice", lambda: rag.aedit_entity("Alice", {"description": "Alice after upgrade"})),
            ("rename Neo->Neo X", lambda: rag.aedit_entity("Neo", {"entity_name": "Neo X"})),
            ("delete u1", lambda: rag.adelete_by_doc_id("u1")),
            ("insert u4 again", lambda: rag.ainsert(DOCS["u4"], ids=["u4"], file_paths=["u4.txt"])),
            ("delete u2", lambda: rag.adelete_by_doc_id("u2")),
            ("delete u3", lambda: rag.adelete_by_doc_id("u3")),
            ("delete u4", lambda: rag.adelete_by_doc_id("u4")),
        ]
        for label, fn in steps:
            try:
                r = await fn()
                st = getattr(r, "status", None)
                code = getattr(r, "status_code", None)
                msg = (getattr(r, "message", "") or "")[:200]
                print(f"  {label}: {st} {code} {msg}" if st else f"  {label}: ok")
                if st and st != "success":
                    probs.append(f"{label}: {st} {code} {msg}")
            except Exception as e:
                probs.append(f"{label} raised {type(e).__name__}: {str(e)[:300]}")
                print(f"  {label}: raised {type(e).__name__}: {str(e)[:300]}")
            s2 = await snapshot(rag)
            inv = check_invariants(s2)
            if inv:
                probs.append(f"after {label}: {inv[:6]}")
        s3 = await snapshot(rag)
        left = sorted(s3["nodes"])
        print("  final nodes:", left, "edges:", sorted(s3["edges"]))
        if "Manual M" not in s3["nodes"]:
            probs.append("manual entity 'Manual M' lost")
        if "Alice<SEP>Manual M" not in s3["edges"] and "Manual M<SEP>Alice" not in s3["edges"]:
            probs.append("manual relation Manual M~Alice lost")
    finally:
        await rag.finalize_storages()
    for p in probs:
        print("  PROBLEM", p)
    if not probs:
        print("  ok")


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:5]))
