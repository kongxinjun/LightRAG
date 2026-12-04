"""Function-level storage contract probe, diffed across backends (round 4).

    python -m hunt.contract_diff --profile P --out X.json
    python -m hunt.contract_diff --compare A.json B.json ...

Calls each storage method directly with edge-case inputs (empty lists,
duplicates, missing ids, hostile ids, batches around chunking limits, partial
upserts) and records a normalized result per case, keyed by storage kind.
``--compare`` prints every case on which the backends of one kind disagree.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import traceback
import unicodedata
import uuid

from hunt.backends import DOCKER_ENV, PROFILES

NFC = unicodedata.normalize("NFC", "école")
NFD = unicodedata.normalize("NFD", "école")
IDS = [
    "plain",
    "with space",
    "quote'single",
    'dq"double',
    "back\\slash",
    "pct%_under",
    "sep<SEP>x",
    "emoji🚀",
    NFC,
    NFD,
    "x" * 300,
    "中文标识",
    "trailing ",
    " leading",
    "a/b",
    "a:b",
    "$dollar",
    "dot.name",
    "*star",
    "?q",
    "new\nline",
    "tab\tid",
    "brace{x}",
    "semi;colon -- c",
    "back`tick",
]


def R(v):
    """Normalize a result for comparison."""
    if isinstance(v, dict):
        return {str(k): R(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [R(x) for x in v]
    if isinstance(v, set):
        return sorted(R(x) for x in v)
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, (str, int, bool)) or v is None:
        return v
    return repr(v)[:120]


class Probe:
    def __init__(self):
        self.out: dict[str, object] = {}

    async def case(self, kind: str, name: str, fn):
        key = f"{kind}::{name}"
        try:
            self.out[key] = R(await fn())
        except Exception as e:  # recorded, compared like a value
            self.out[key] = f"EXC {type(e).__name__}: {str(e)[:160]}"


def chunk_row(i, content=None):
    return {
        "content": content if content is not None else f"content {i}",
        "tokens": 3,
        "chunk_order_index": 0,
        "full_doc_id": f"doc-{i}",
        "file_path": f"f{i}.txt",
    }


async def kv_cases(p: Probe, kv, label="kv"):
    async def upsert_all():
        await kv.upsert({k: chunk_row(i, f"c-{i}") for i, k in enumerate(IDS)})
        await kv.index_done_callback()
        return "ok"

    await p.case(label, "upsert_empty", lambda: kv.upsert({}))
    await p.case(label, "get_by_ids_empty", lambda: kv.get_by_ids([]))
    await p.case(label, "filter_keys_empty", lambda: kv.filter_keys(set()))
    await p.case(label, "delete_empty", lambda: kv.delete([]))
    await p.case(label, "upsert_hostile", upsert_all)

    async def roundtrip():
        bad = {}
        for i, k in enumerate(IDS):
            row = await kv.get_by_id(k)
            got = None if row is None else row.get("content")
            if got != f"c-{i}":
                bad[repr(k)[:40]] = got
        return bad

    await p.case(label, "get_by_id_hostile", roundtrip)

    async def batch_alignment():
        ask = [IDS[2], "missing-1", IDS[0], IDS[2], NFD, NFC]
        rows = await kv.get_by_ids(ask)
        return [None if r is None else r.get("content") for r in rows]

    await p.case(label, "get_by_ids_dup_missing_order", batch_alignment)
    await p.case(
        label, "filter_keys_hostile", lambda: kv.filter_keys(set(IDS) | {"missing-2"})
    )

    async def partial_upsert():
        await kv.upsert({"plain": {"content": "v2"}})
        row = await kv.get_by_id("plain")
        return {k: v for k, v in (row or {}).items() if k not in ("create_time", "update_time", "_id")}

    await p.case(label, "partial_upsert_fields", partial_upsert)

    async def extra_field():
        await kv.upsert({"with space": {**chunk_row(1, "v3"), "extra_field": "E"}})
        row = await kv.get_by_id("with space")
        return (row or {}).get("extra_field")

    await p.case(label, "extra_field_kept", extra_field)

    async def timestamps():
        await kv.upsert({"ts-1": chunk_row(9)})
        r1 = await kv.get_by_id("ts-1")
        await asyncio.sleep(1.1)
        await kv.upsert({"ts-1": {**chunk_row(9, "upd"), "create_time": 5}})
        r2 = await kv.get_by_id("ts-1")
        return {
            "create_kept": (r1 or {}).get("create_time") == (r2 or {}).get("create_time"),
            "update_moved": (r2 or {}).get("update_time", 0) > (r1 or {}).get("update_time", 0),
            "has_create": "create_time" in (r1 or {}),
        }

    await p.case(label, "timestamps", timestamps)

    async def delete_dup_missing():
        await kv.delete([IDS[1], IDS[1], "missing-3"])
        await kv.index_done_callback()
        return sorted(repr(x)[:30] for x in await kv.filter_keys({IDS[1], IDS[0]}))

    await p.case(label, "delete_dup_missing", delete_dup_missing)

    async def nfc_nfd_distinct():
        await kv.upsert({NFC: chunk_row(1, "nfc"), NFD: chunk_row(2, "nfd")})
        a = await kv.get_by_id(NFC)
        b = await kv.get_by_id(NFD)
        return [(a or {}).get("content"), (b or {}).get("content")]

    await p.case(label, "nfc_nfd_distinct", nfc_nfd_distinct)

    async def case_distinct():
        await kv.upsert({"CaseX": chunk_row(1, "upper"), "casex": chunk_row(2, "lower")})
        a = await kv.get_by_id("CaseX")
        b = await kv.get_by_id("casex")
        return [(a or {}).get("content"), (b or {}).get("content")]

    await p.case(label, "case_distinct", case_distinct)

    async def big_batch():
        n = 2100
        keys = [f"big-{i:05d}" for i in range(n)]
        await kv.upsert({k: chunk_row(i) for i, k in enumerate(keys)})
        await kv.index_done_callback()
        rows = await kv.get_by_ids(keys)
        missing = await kv.filter_keys(set(keys))
        await kv.delete(keys)
        await kv.index_done_callback()
        after = await kv.filter_keys(set(keys))
        return {
            "rows": sum(1 for r in rows if r),
            "len": len(rows),
            "missing": len(missing),
            "after_delete_missing": len(after),
        }

    await p.case(label, "big_batch_2100", big_batch)

    async def long_id():
        k = "L" * 2000
        await kv.upsert({k: chunk_row(1, "long")})
        r = await kv.get_by_id(k)
        return (r or {}).get("content")

    await p.case(label, "id_2000_chars", long_id)

    async def empty_string_id():
        await kv.upsert({"": chunk_row(1, "empty")})
        r = await kv.get_by_id("")
        return (r or {}).get("content")

    await p.case(label, "empty_string_id", empty_string_id)

    async def content_roundtrip():
        weird = "nul-free line sep ퟿ 𝔘 \\x00 'q' \"d\" <SEP> \r\n end "
        await kv.upsert({"weird-content": chunk_row(1, weird)})
        r = await kv.get_by_id("weird-content")
        return (r or {}).get("content") == weird

    await p.case(label, "content_roundtrip", content_roundtrip)

    async def is_empty_after():
        return await kv.is_empty()

    await p.case(label, "is_empty_nonempty", is_empty_after)


def ent_row(name, desc="d"):
    return {
        "content": f"{name}\n{desc}",
        "entity_name": name,
        "source_id": "chunk-1",
        "file_path": "f.txt",
        "description": desc,
    }


def rel_row(s, t, desc="d"):
    return {
        "content": f"{s}\t{t}\nkw\n{desc}",
        "src_id": s,
        "tgt_id": t,
        "source_id": "chunk-1",
        "file_path": "f.txt",
        "keywords": "kw",
        "description": desc,
    }


async def vec_cases(p: Probe, ents, rels, label="vec"):
    from lightrag.utils import compute_mdhash_id

    names = ["Alice", "Bob", "Carol O'Neil", 'Dq"X', "Back\\S", NFC, NFD, "🚀Rocket", "中文实体", "x" * 200]
    ids = {n: compute_mdhash_id(n, prefix="ent-") for n in names}

    async def up():
        await ents.upsert({ids[n]: ent_row(n, f"desc of {n}") for n in names})
        await ents.index_done_callback()
        return "ok"

    await p.case(label, "upsert_entities", up)
    await p.case(label, "upsert_empty", lambda: ents.upsert({}))
    await p.case(label, "get_by_ids_empty", lambda: ents.get_by_ids([]))
    await p.case(label, "delete_empty", lambda: ents.delete([]))

    async def by_id():
        bad = {}
        for n in names:
            r = await ents.get_by_id(ids[n])
            if (r or {}).get("entity_name") != n:
                bad[repr(n)[:30]] = (r or {}).get("entity_name")
        return bad

    await p.case(label, "get_by_id_roundtrip", by_id)

    async def by_ids_align():
        ask = [ids["Bob"], "ent-missing", ids["Alice"], ids["Bob"]]
        rows = await ents.get_by_ids(ask)
        return [None if r is None else r.get("entity_name") for r in rows]

    await p.case(label, "get_by_ids_dup_missing_order", by_ids_align)

    async def by_ids_id_field():
        rows = await ents.get_by_ids([ids["Alice"]])
        return sorted(k for k in (rows[0] or {}).keys()) if rows else None

    await p.case(label, "get_by_ids_fields", by_ids_id_field)

    async def strict():
        rows = await ents.get_by_ids_strict([ids["Bob"], "ent-missing", ids["Bob"]])
        return [None if r is None else r.get("entity_name") for r in rows]

    await p.case(label, "get_by_ids_strict", strict)

    async def vecs():
        v = await ents.get_vectors_by_ids([ids["Alice"], "ent-missing", ids["Alice"]])
        return {"keys": sorted(k == ids["Alice"] for k in v), "dim": [len(x) for x in v.values()]}

    await p.case(label, "get_vectors_by_ids", vecs)

    async def q(top_k):
        res = await ents.query("Alice\ndesc of Alice", top_k=top_k)
        return [r.get("entity_name") for r in res][:3] + [len(res)]

    await p.case(label, "query_top1", lambda: q(1))
    await p.case(label, "query_top0", lambda: q(0))
    await p.case(label, "query_top1000", lambda: q(1000))

    async def q_fields():
        res = await ents.query("Alice\ndesc of Alice", top_k=1)
        return sorted(res[0].keys()) if res else None

    await p.case(label, "query_fields", q_fields)

    async def del_entity():
        out = {}
        for n in ["Carol O'Neil", 'Dq"X', "Back\\S", NFD]:
            await ents.delete_entity(n)
        await ents.index_done_callback()
        for n in names:
            out[repr(n)[:20]] = (await ents.get_by_id(ids[n])) is not None
        return out

    await p.case(label, "delete_entity_hostile", del_entity)

    async def rel_ops():
        pairs = [("Alice", "Bob"), ("Carol O'Neil", "Bob"), ('Dq"X', "Alice"), ("Back\\S", "Bob"), (NFD, "Bob"), (NFC, "Bob"), ("Bob", "Zed")]
        rids = {pr: compute_mdhash_id(pr[0] + pr[1], prefix="rel-") for pr in pairs}
        await rels.upsert({rids[pr]: rel_row(*pr) for pr in pairs})
        await rels.index_done_callback()
        for n in ["Carol O'Neil", 'Dq"X', "Back\\S", NFD]:
            await rels.delete_entity_relation(n)
        await rels.index_done_callback()
        return {f"{pr[0][:8]!r}~{pr[1]}": (await rels.get_by_id(rids[pr])) is not None for pr in pairs}

    await p.case(label, "delete_entity_relation_hostile", rel_ops)

    async def big():
        n = 1100
        rows = {f"ent-big{i:05d}": ent_row(f"Big{i}") for i in range(n)}
        await ents.upsert(rows)
        await ents.index_done_callback()
        got = await ents.get_by_ids(list(rows))
        v = await ents.get_vectors_by_ids(list(rows))
        await ents.delete(list(rows))
        await ents.index_done_callback()
        after = await ents.get_by_ids(list(rows))
        return {"got": sum(1 for r in got if r), "vecs": len(v), "after": sum(1 for r in after if r)}

    await p.case(label, "big_batch_1100", big)

    async def update_meta():
        await ents.upsert({ids["Alice"]: ent_row("Alice", "second description")})
        await ents.index_done_callback()
        r = await ents.get_by_id(ids["Alice"])
        res = await ents.query("Alice\nsecond description", top_k=1)
        return [(r or {}).get("description"), (r or {}).get("content"), res[0].get("entity_name") if res else None]

    await p.case(label, "update_overwrites", update_meta)

    await p.case(label, "count", lambda: ents.get_exact_count())
    await p.case(label, "is_empty", lambda: ents.is_empty())


async def graph_cases(p: Probe, g, label="graph"):
    def nd(n, **kw):
        return {"entity_id": n, "entity_type": "person", "description": f"d {n}", "source_id": "c1", "file_path": "f", "created_at": 1, **kw}

    def ed(**kw):
        return {"weight": 1.0, "description": "e", "keywords": "k", "source_id": "c1", "file_path": "f", "created_at": 1, **kw}

    hostile = ["Alice", "Bob", "Carol O'Neil", 'Dq"X', "Back\\S", NFC, NFD, "🚀Rocket", "中文实体", "x" * 300, "a`b", "semi;colon -- c", "%_pct", "{brace}", "$d", "new\nline", "sep<SEP>x", "Label:Colon"]

    async def up():
        for n in hostile:
            await g.upsert_node(n, nd(n))
        await g.index_done_callback()
        return "ok"

    await p.case(label, "upsert_hostile_nodes", up)

    async def rt():
        bad = {}
        for n in hostile:
            node = await g.get_node(n)
            if not node or node.get("entity_id") != n or node.get("description") != f"d {n}":
                bad[repr(n)[:30]] = None if not node else (node.get("entity_id"), node.get("description"))
            if not await g.has_node(n):
                bad[repr(n)[:30] + ":has"] = False
        return bad

    await p.case(label, "node_roundtrip", rt)

    async def edges():
        await g.upsert_edge("Alice", "Bob", ed(description="ab"))
        await g.upsert_edge("Carol O'Neil", 'Dq"X', ed(description="cd"))
        await g.upsert_edge("Back\\S", NFD, ed(description="bn"))
        await g.upsert_edge(NFC, "🚀Rocket", ed(description="nr"))
        await g.index_done_callback()
        return {
            "ab": (await g.get_edge("Alice", "Bob") or {}).get("description"),
            "ba": (await g.get_edge("Bob", "Alice") or {}).get("description"),
            "cd_rev": (await g.get_edge('Dq"X', "Carol O'Neil") or {}).get("description"),
            "bn": (await g.get_edge("Back\\S", NFD) or {}).get("description"),
            "bn_nfc": (await g.get_edge("Back\\S", NFC) or {}).get("description"),
            "has_rev": await g.has_edge("Bob", "Alice"),
            "has_missing": await g.has_edge("Alice", "Nobody"),
        }

    await p.case(label, "edges_basic", edges)

    async def upsert_reverse():
        await g.upsert_edge("Bob", "Alice", ed(description="ba2"))
        await g.index_done_callback()
        e = await g.get_node_edges("Alice")
        return {
            "ab": (await g.get_edge("Alice", "Bob") or {}).get("description"),
            "count": len(e or []),
        }

    await p.case(label, "upsert_reverse_same_edge", upsert_reverse)

    async def partial_node():
        await g.upsert_node("Alice", {"entity_id": "Alice", "description": "only desc"})
        n = await g.get_node("Alice")
        return {k: v for k, v in (n or {}).items() if k in ("entity_type", "description", "source_id")}

    await p.case(label, "partial_node_upsert", partial_node)

    async def partial_edge():
        await g.upsert_edge("Alice", "Bob", {"description": "only"})
        e = await g.get_edge("Alice", "Bob")
        return {k: v for k, v in (e or {}).items() if k in ("weight", "description", "keywords")}

    await p.case(label, "partial_edge_upsert", partial_edge)

    async def missing():
        return {
            "get_node": await g.get_node("Nobody"),
            "has_node": await g.has_node("Nobody"),
            "degree": await g.node_degree("Nobody"),
            "edge_degree": await g.edge_degree("Nobody", "Alice"),
            "get_edge": await g.get_edge("Nobody", "Alice"),
            "node_edges": await g.get_node_edges("Nobody"),
            "isolated_edges": await g.get_node_edges("中文实体"),
        }

    await p.case(label, "missing_semantics", missing)

    async def batches():
        ids = ["Alice", "Nobody", "Alice", 'Dq"X', NFD]
        nodes = await g.get_nodes_batch(ids)
        degs = await g.node_degrees_batch(ids)
        edges = await g.get_nodes_edges_batch(ids)
        hn = await g.has_nodes_batch(ids)
        return {
            "nodes": sorted(repr(k)[:12] for k in nodes),
            "degs": {repr(k)[:12]: v for k, v in degs.items()},
            "edges": {repr(k)[:12]: sorted(tuple(sorted(x)) for x in v) for k, v in edges.items()},
            "has": sorted(repr(k)[:12] for k in hn),
        }

    await p.case(label, "batch_dup_missing", batches)

    async def edges_batch():
        pairs = [{"src": "Alice", "tgt": "Bob"}, {"src": "Bob", "tgt": "Alice"}, {"src": "Alice", "tgt": "Nobody"}, {"src": "Alice", "tgt": "Bob"}, {"src": 'Dq"X', "tgt": "Carol O'Neil"}]
        res = await g.get_edges_batch(pairs)
        deg = await g.edge_degrees_batch([("Alice", "Bob"), ("Bob", "Alice"), ("Nobody", "Alice")])
        return {
            "edges": sorted(f"{k[0][:6]}>{k[1][:6]}:{v.get('description')}" for k, v in res.items()),
            "deg": sorted(f"{k[0][:6]}>{k[1][:6]}:{v}" for k, v in deg.items()),
        }

    await p.case(label, "edges_batch", edges_batch)

    # round 6: get_ranked_edges_batch (main @ 5d0b15273). Contract: pairs
    # sorted, rank == edge_degrees_batch, rank descending, total = distinct
    # count before the cut; ties are the backend's choice, so compare sets.
    async def ranked():
        out = {}
        nodes = ["Alice", "Nobody", "Alice", 'Dq"X', NFD, "Back\\S", "Carol O'Neil"]
        full, total = await g.get_ranked_edges_batch(nodes, None)
        out["total"] = total
        out["n_full"] = len(full)
        out["pairs_sorted"] = all(e[0] <= e[1] for e in full)
        out["rank_desc"] = all(full[i][2] >= full[i + 1][2] for i in range(len(full) - 1))
        degs = await g.edge_degrees_batch([(e[0], e[1]) for e in full]) if full else {}
        out["rank_eq_degree"] = all(degs.get((e[0], e[1])) == e[2] for e in full)
        out["full"] = sorted(f"{e[0][:6]}~{e[1][:6]}:{e[2]}" for e in full)
        for lim in (0, 1, 2):
            cut, t = await g.get_ranked_edges_batch(nodes, lim)
            out[f"lim{lim}"] = (len(cut), t)
        out["empty"] = await g.get_ranked_edges_batch([], 5)
        out["missing_only"] = await g.get_ranked_edges_batch(["Nobody"], 5)
        return out

    await p.case(label, "ranked_edges_batch", ranked)

    async def empties():
        return {
            "nodes_batch": await g.get_nodes_batch([]),
            "deg_batch": await g.node_degrees_batch([]),
            "edges_batch": await g.get_edges_batch([]),
            "ne_batch": await g.get_nodes_edges_batch([]),
            "has_batch": await g.has_nodes_batch([]),
            "remove_nodes": await g.remove_nodes([]),
            "remove_edges": await g.remove_edges([]),
            "up_nodes": await g.upsert_nodes_batch([]),
            "up_edges": await g.upsert_edges_batch([]),
            "edeg": await g.edge_degrees_batch([]),
        }

    await p.case(label, "empty_inputs", empties)

    async def batch_upserts():
        await g.upsert_nodes_batch([("B1", nd("B1")), ("B1", nd("B1", description="second")), ("B2", nd("B2"))])
        await g.upsert_edges_batch([("B1", "B2", ed(description="x1")), ("B2", "B1", ed(description="x2")), ("B1", "Ghost", ed(description="g"))])
        await g.index_done_callback()
        return {
            "b1": (await g.get_node("B1") or {}).get("description"),
            "e": (await g.get_edge("B1", "B2") or {}).get("description"),
            "ghost_node": await g.get_node("Ghost"),
            "ghost_edge": (await g.get_edge("B1", "Ghost") or {}).get("description"),
        }

    await p.case(label, "batch_upsert_dups_and_dangling", batch_upserts)

    async def upsert_edge_dangling():
        await g.upsert_edge("Lonely1", "Lonely2", ed(description="dangling"))
        await g.index_done_callback()
        return {
            "n1": await g.has_node("Lonely1"),
            "n1node": sorted((await g.get_node("Lonely1") or {}).keys()),
            "edge": (await g.get_edge("Lonely1", "Lonely2") or {}).get("description"),
        }

    await p.case(label, "upsert_edge_missing_endpoints", upsert_edge_dangling)

    async def remove_edges_ops():
        await g.remove_edges([("Bob", "Alice"), ("Nobody", "Alice"), ("Bob", "Alice")])
        await g.index_done_callback()
        return {"ab": await g.has_edge("Alice", "Bob"), "deg_alice": await g.node_degree("Alice")}

    await p.case(label, "remove_edges_reversed_dup", remove_edges_ops)

    async def delete_node_cascade():
        await g.delete_node(NFC)
        await g.index_done_callback()
        return {
            "nfc": await g.has_node(NFC),
            "nfd": await g.has_node(NFD),
            "rocket_edges": await g.get_node_edges("🚀Rocket"),
            "edge_nfd": await g.has_edge("Back\\S", NFD),
        }

    await p.case(label, "delete_node_nfc_only", delete_node_cascade)

    async def remove_nodes_hostile():
        await g.remove_nodes(["Carol O'Neil", "Nobody", "Carol O'Neil", "a`b", "semi;colon -- c"])
        await g.index_done_callback()
        return {
            "carol": await g.has_node("Carol O'Neil"),
            "dq_edges": await g.get_node_edges('Dq"X'),
            "ab": await g.has_node("a`b"),
            "semi": await g.has_node("semi;colon -- c"),
        }

    await p.case(label, "remove_nodes_hostile", remove_nodes_hostile)

    async def labels():
        al = await g.get_all_labels()
        return {"n": len(al), "sorted": al == sorted(al), "has_nfd": NFD in al, "has_nl": "new\nline" in al}

    await p.case(label, "all_labels", labels)

    async def iter_l():
        out = []
        async for b in g.iter_labels(3):
            out.extend(b)
        return {"n": len(out), "uniq": len(set(out)), "eq_all": sorted(out) == sorted(await g.get_all_labels())}

    await p.case(label, "iter_labels", iter_l)

    async def iter_e():
        out = []
        async for b in g.iter_edges(2):
            out.extend(b)
        alle = await g.get_all_edges()
        key = lambda e: tuple(sorted((str(e.get("source")), str(e.get("target")))))
        return {"n": len(out), "all": len(alle), "same": sorted(map(key, out)) == sorted(map(key, alle))}

    await p.case(label, "iter_edges", iter_e)

    async def all_nodes():
        nodes = await g.get_all_nodes()
        return {"n": len(nodes), "ids": all("id" in n or "entity_id" in n for n in nodes)}

    await p.case(label, "all_nodes", all_nodes)

    async def kg():
        res = await g.get_knowledge_graph("*", max_depth=2, max_nodes=1000)
        res2 = await g.get_knowledge_graph("Alice", max_depth=1, max_nodes=1000)
        res3 = await g.get_knowledge_graph('Dq"X', max_depth=1, max_nodes=1000)
        res4 = await g.get_knowledge_graph("Nobody", max_depth=1, max_nodes=1000)
        res5 = await g.get_knowledge_graph("*", max_depth=2, max_nodes=2)
        f = lambda r: (len(r.nodes), len(r.edges), r.is_truncated)
        return {"star": f(res), "alice": f(res2), "dq": f(res3), "nobody": f(res4), "star2": f(res5)}

    await p.case(label, "knowledge_graph", kg)

    async def kg_edge_ids():
        res = await g.get_knowledge_graph("*", max_depth=3, max_nodes=1000)
        node_ids = {n.id for n in res.nodes}
        dangling = [e for e in res.edges if e.source not in node_ids or e.target not in node_ids]
        dup = len(res.edges) - len({tuple(sorted((e.source, e.target))) for e in res.edges})
        return {"dangling": len(dangling), "dup": dup}

    await p.case(label, "kg_consistency", kg_edge_ids)

    async def kg_trunc():
        res = await g.get_knowledge_graph("*", max_depth=3, max_nodes=3)
        node_ids = {n.id for n in res.nodes}
        dangling = [e for e in res.edges if e.source not in node_ids or e.target not in node_ids]
        return {"n": len(res.nodes), "dangling": len(dangling), "trunc": res.is_truncated}

    await p.case(label, "kg_truncated_consistency", kg_trunc)

    await p.case(label, "popular", lambda: g.get_popular_labels(3))

    async def search():
        out = {}
        for q in ["Alice", "alice", "Ali", "中文", "Rocket", "Dq", "x" * 50, "", "%", "_", "\\", "'"]:
            res = await g.search_labels(q, 50)
            out[repr(q)[:14]] = sorted(repr(x)[:14] for x in res)
        return out

    await p.case(label, "search_labels", search)

    async def prop_types():
        await g.upsert_node("Typed", nd("Typed", weight_i=3, flag=True, score=0.5))
        n = await g.get_node("Typed")
        return {k: type(v).__name__ for k, v in (n or {}).items() if k in ("weight_i", "flag", "score", "created_at")}

    await p.case(label, "property_types", prop_types)

    async def edge_weight_type():
        await g.upsert_edge("Typed", "Bob", ed(weight=2.5))
        e = await g.get_edge("Typed", "Bob")
        return {k: (type(v).__name__, v) for k, v in (e or {}).items() if k in ("weight", "created_at")}

    await p.case(label, "edge_value_types", edge_weight_type)

    async def degree_after_ops():
        return {repr(n)[:10]: await g.node_degree(n) for n in ["Alice", "Bob", "Typed", 'Dq"X', "B1"]}

    await p.case(label, "degrees_final", degree_after_ops)


async def docstatus_cases(p: Probe, ds, label="docstatus"):
    from lightrag.base import DocStatus

    def doc(i, status, fp, **kw):
        return {
            "status": status,
            "content_summary": f"s{i}",
            "content_length": 10 + i,
            "chunks_count": 1,
            "chunks_list": [f"chunk-{i}"],
            "created_at": f"2026-01-01T00:00:{i:02d}+00:00",
            "updated_at": f"2026-01-01T00:00:{i:02d}+00:00",
            "file_path": fp,
            "track_id": "t1" if i % 2 else "t2",
            "metadata": {"k": i},
            **kw,
        }

    fps = ["a.txt", "dir/b.txt", "quote'c.txt", 'dq"d.txt', "back\\e.txt", NFC + ".txt", NFD + ".txt", "🚀f.txt", "中文.pdf", "pct%_.txt", "A.TXT", "a.txt "]
    statuses = [DocStatus.PENDING, DocStatus.PROCESSING, DocStatus.PROCESSED, DocStatus.FAILED, DocStatus.PREPROCESSED, DocStatus.PARSING]

    async def up():
        await ds.upsert({f"doc-{i}": doc(i, statuses[i % len(statuses)], fp) for i, fp in enumerate(fps)})
        await ds.index_done_callback()
        return "ok"

    await p.case(label, "upsert", up)

    async def by_fp():
        out = {}
        for fp in fps + ["missing.txt", "a", "A.txt", "b.txt"]:
            r = await ds.get_doc_by_file_path(fp)
            out[repr(fp)[:16]] = None if r is None else r.get("content_summary")
        return out

    await p.case(label, "get_doc_by_file_path", by_fp)

    async def by_base():
        out = {}
        for fp in ["b.txt", "a.txt", "e.txt", "中文.pdf", "missing"]:
            try:
                r = await ds.get_doc_by_file_basename(fp)
            except TypeError:
                r = "TypeError"
            out[fp] = r if isinstance(r, str) or r is None else r[0]
        return out

    await p.case(label, "get_doc_by_file_basename", by_base)

    async def counts():
        return await ds.get_status_counts()

    await p.case(label, "status_counts", counts)
    await p.case(label, "all_status_counts", lambda: ds.get_all_status_counts())

    async def by_statuses():
        r = await ds.get_docs_by_statuses([DocStatus.PENDING, DocStatus.FAILED], strict=True)
        return sorted(r.keys())

    await p.case(label, "get_docs_by_statuses", by_statuses)

    async def by_statuses_empty():
        return await ds.get_docs_by_statuses([], strict=True)

    await p.case(label, "get_docs_by_statuses_empty", by_statuses_empty)

    async def by_track():
        r = await ds.get_docs_by_track_id("t1")
        return sorted(r.keys())

    await p.case(label, "by_track", by_track)

    async def doc_fields():
        r = await ds.get_by_id("doc-2")
        return sorted((r or {}).keys())

    await p.case(label, "get_by_id_fields", doc_fields)

    async def page():
        out = []
        for sort_field in ["created_at", "updated_at", "id", "file_path"]:
            for d in ["asc", "desc"]:
                seen = []
                pg = 1
                while True:
                    docs, total = await ds.get_docs_paginated(status_filter=None, page=pg, page_size=10, sort_field=sort_field, sort_direction=d)
                    if not docs:
                        break
                    seen.extend(x[0] for x in docs)
                    pg += 1
                    if pg > 10:
                        break
                out.append((sort_field, d, len(seen), len(set(seen)), total))
        return out

    await p.case(label, "paginated", page)

    async def upd_fields():
        await ds.update_doc_status_fields("doc-0", {"error_msg": "boom"})
        r = await ds.get_by_id("doc-0")
        return [(r or {}).get("error_msg"), (r or {}).get("status")]

    await p.case(label, "update_doc_status_fields", upd_fields)

    async def upd_missing():
        return await ds.update_doc_status_fields("doc-missing", {"error_msg": "boom"})

    await p.case(label, "update_doc_status_fields_missing", upd_missing)

    async def meta_roundtrip():
        await ds.upsert({"doc-meta": doc(50, DocStatus.PROCESSED, "m.txt", metadata={"nested": {"a": [1, 2]}, "unicode": "中文", "q": "'\""})})
        r = await ds.get_by_id("doc-meta")
        return (r or {}).get("metadata")

    await p.case(label, "metadata_roundtrip", meta_roundtrip)

    async def by_ids():
        r = await ds.get_docs_by_ids(["doc-1", "doc-missing", "doc-1"])
        return sorted(r.keys()) if isinstance(r, dict) else R(r)

    await p.case(label, "get_docs_by_ids", by_ids)

    async def count_by():
        return await ds.count_docs_by_statuses([DocStatus.PROCESSED, DocStatus.FAILED])

    await p.case(label, "count_docs_by_statuses", count_by)

    async def content_hash():
        await ds.upsert({"doc-h": doc(60, DocStatus.PROCESSED, "h.txt", content_hash="abc123")})
        r = await ds.get_doc_by_content_hash("abc123")
        r2 = await ds.get_doc_by_content_hash("nope")
        return [None if r is None else r[0], r2]

    await p.case(label, "content_hash", content_hash)


async def run(profile, out):
    from hunt.run_scenario import make_rag

    os.environ.update(DOCKER_ENV)
    work = tempfile.mkdtemp(prefix=f"r4c-{profile}-")
    ws = f"c{uuid.uuid4().hex[:8]}"
    rag, _ = await make_rag(profile, work, ws)
    p = Probe()
    names = {
        "kv": type(rag.text_chunks).__name__,
        "vec": type(rag.entities_vdb).__name__,
        "graph": type(rag.chunk_entity_relation_graph).__name__,
        "docstatus": type(rag.doc_status).__name__,
    }
    try:
        await kv_cases(p, rag.text_chunks)
        await vec_cases(p, rag.entities_vdb, rag.relationships_vdb)
        await graph_cases(p, rag.chunk_entity_relation_graph)
        await docstatus_cases(p, rag.doc_status)
    finally:
        try:
            for s in (rag.text_chunks, rag.entities_vdb, rag.relationships_vdb, rag.chunk_entity_relation_graph, rag.doc_status):
                await s.drop()
        except Exception:
            traceback.print_exc()
        await rag.finalize_storages()
    json.dump({"profile": profile, "classes": names, "cases": p.out}, open(out, "w"), ensure_ascii=False, indent=1)


def compare(paths):
    reps = [json.load(open(x)) for x in paths]
    for kind in ("kv", "vec", "graph", "docstatus"):
        seen = {}
        for r in reps:
            cls = r["classes"][kind]
            if cls not in seen:
                seen[cls] = r
        cases = sorted({k for r in seen.values() for k in r["cases"] if k.startswith(kind + "::")})
        print(f"===== {kind}: {', '.join(seen)}")
        for c in cases:
            vals = {cls: json.dumps(r["cases"].get(c), ensure_ascii=False, sort_keys=True) for cls, r in seen.items()}
            if len(set(vals.values())) > 1:
                print(f"--- {c}")
                groups = {}
                for cls, v in vals.items():
                    groups.setdefault(v, []).append(cls)
                for v, clss in sorted(groups.items(), key=lambda kv: -len(kv[1])):
                    print(f"   {','.join(clss)}: {v[:600]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile")
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs="*")
    a = ap.parse_args()
    if a.compare:
        compare(a.compare)
    else:
        asyncio.run(run(a.profile, a.out))
