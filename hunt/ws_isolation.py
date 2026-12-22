"""Round 3: workspace isolation differential.

Two LightRAG instances on the same backends, workspaces chosen so one name is
a prefix of the other (and the default/empty workspace). Every write in A,
including a full clear (the /documents/clear storage drops), must leave B's
snapshot and B's read APIs unchanged, and B's reads must never return A-only
names.

    python -m hunt.ws_isolation --profile pg [--pair w,w_1]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import tempfile
import uuid

import hunt  # noqa: F401
from hunt.backends import DOCKER_ENV
from hunt.state import diff, snapshot

for _k, _v in DOCKER_ENV.items():
    os.environ.setdefault(_k, _v)

from hunt.run_scenario import make_rag  # noqa: E402

DOCS_A = [
    "Alice met Bob. Bob met Carol Ann. Orion🚀 visited 北京.",
    "Neon worked with Neo. Acme Corp hired Dave.",
]
DOCS_B = [
    "Alice met Zoë. Zoë met Dave. 上海交通大学 hosted Δέλτα.",
    "Bob is here. Ünïcode Lab partnered with Acme Corp.",
]
A_ONLY = {"Bob", "Carol Ann", "Orion🚀", "北京", "Neon", "Neo", "Alicia", "Manual A"}


async def b_reads(rag):
    g = rag.chunk_entity_relation_graph
    out = {}
    out["all_labels"] = sorted(await g.get_all_labels())
    try:
        out["popular"] = sorted(await g.get_popular_labels(100))
    except Exception as e:
        out["popular"] = f"ERR {type(e).__name__}: {e}"
    srch = {}
    for q in ["Bob", "Neo", "Orion", "北京", "Ali", "Carol", "Manual"]:
        try:
            srch[q] = sorted(await g.search_labels(q, 50))
        except Exception as e:
            srch[q] = f"ERR {type(e).__name__}"
    out["search"] = srch
    kg = await g.get_knowledge_graph("*", max_depth=3, max_nodes=1000)
    out["kg_nodes"] = sorted(n.id for n in kg.nodes)
    from lightrag import QueryParam

    qd = {}
    for mode in ["local", "global", "naive", "mix"]:
        r = await rag.aquery_data("Alice Bob Neo Orion🚀 北京 Dave", param=QueryParam(mode=mode, enable_rerank=False))
        d = r.get("data", {}) if isinstance(r, dict) else {}
        qd[mode] = {
            "entities": sorted(e.get("entity_name") for e in d.get("entities", [])),
            "chunks": sorted(c.get("content", "")[:30] for c in d.get("chunks", [])),
        }
    out["query"] = qd
    return out


def leaks(reads) -> list[str]:
    found = []
    vals = dict(reads)
    vals["search"] = list(reads.get("search", {}).values())
    blob = json.dumps(vals, ensure_ascii=False)
    for name in A_ONLY:
        if name == "Bob":  # Bob is also in B ("Bob is here.")
            continue
        if json.dumps(name, ensure_ascii=False)[1:-1] in blob:
            found.append(name)
    return found


async def clear_all(rag):
    from lightrag.base import BaseVectorStorage

    res = []
    for st in [
        rag.text_chunks, rag.full_docs, rag.full_entities, rag.full_relations,
        rag.entity_chunks, rag.relation_chunks, rag.entities_vdb,
        rag.relationships_vdb, rag.chunks_vdb, rag.chunk_entity_relation_graph,
        rag.doc_status,
    ]:
        if st is None:
            continue
        if isinstance(st, BaseVectorStorage):
            res.append(await st.drop_all_models())
        else:
            res.append(await st.drop())
    res.append(await rag.llm_response_cache.drop())
    return res


async def main(profile: str, pair: tuple[str, str]):
    wd = tempfile.mkdtemp(prefix="hunt_ws_")
    suffix = uuid.uuid4().hex[:6]
    wa = pair[0] and f"{pair[0]}{suffix}" if pair[0] else ""
    wb = pair[1].replace("@", suffix) if pair[1] else ""
    # Make B's workspace extend A's (prefix relation) when asked.
    if pair[0] and pair[1].startswith(pair[0]):
        wb = wa + pair[1][len(pair[0]):]
    print(f"[{profile}] A={wa!r} B={wb!r}")
    ra, _ = await make_rag(profile, wd, wa)
    rb, _ = await make_rag(profile, wd, wb)
    problems = []
    try:
        await rb.ainsert(DOCS_B, ids=["db0", "db1"], file_paths=["b0.txt", "b1.txt"])
        await asyncio.sleep(float(os.environ.get("HUNT_SETTLE", "0")))
        base_reads = await b_reads(rb)
        base_snap = await snapshot(rb)
        if leaks(base_reads):
            problems.append(f"baseline leak?? {leaks(base_reads)}")

        steps = [
            ("insert A", lambda: ra.ainsert(DOCS_A, ids=["da0", "da1"], file_paths=["a0.txt", "a1.txt"])),
            ("create A", lambda: ra.acreate_entity("Manual A", {"description": "m", "entity_type": "t"})),
            ("rename A Alice->Alicia", lambda: ra.aedit_entity("Alice", {"entity_name": "Alicia"})),
            ("merge A Neon->Neo", lambda: ra.amerge_entities(["Neon"], "Neo")),
            ("delete_entity A Dave", lambda: ra.adelete_by_entity("Dave")),
            ("delete doc A da0 (cache)", lambda: ra.adelete_by_doc_id("da0", delete_llm_cache=True)),
            ("clear A", lambda: clear_all(ra)),
        ]
        for label, fn in steps:
            try:
                r = await fn()
            except Exception as e:
                problems.append(f"{label}: raised {type(e).__name__}: {e}")
                continue
            await asyncio.sleep(float(os.environ.get("HUNT_SETTLE", "0")))
            snap = await snapshot(rb)
            reads = await b_reads(rb)
            d = diff(base_snap, snap)
            if d:
                problems.append(f"{label}: B snapshot changed: {d[:6]}")
            rd = diff(base_reads, reads)
            if rd:
                problems.append(f"{label}: B reads changed: {rd[:6]}")
            lk = leaks(reads)
            if lk:
                problems.append(f"{label}: A-only names visible in B: {lk}")
            if label == "clear A":
                print("  clear results:", [x.get("status") if isinstance(x, dict) else x for x in r])
                sa = await snapshot(ra)
                left = {k: len(v) for k, v in sa["kv"].items() if v}
                if sa["nodes"] or sa["edges"] or left:
                    problems.append(f"clear A left data in A: nodes={len(sa['nodes'])} kv={left}")
    finally:
        try:
            await clear_all(rb)
            await clear_all(ra)
        except Exception:
            pass
        await ra.finalize_storages()
        await rb.finalize_storages()
        shutil.rmtree(wd, ignore_errors=True)
    for p in problems:
        print("  PROBLEM", p)
    if not problems:
        print("  ok")
    return problems


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="file")
    ap.add_argument("--pair", default="w,w_1")
    a = ap.parse_args()
    asyncio.run(main(a.profile, tuple(a.pair.split(","))))
