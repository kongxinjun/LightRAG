"""Round 3: iter_labels / iter_edges / export_graph vs get_all_nodes / get_all_edges.

    python -m hunt.export_diff --profile pg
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
from hunt.run_nasty import NAMES

for _k, _v in DOCKER_ENV.items():
    os.environ.setdefault(_k, _v)

from hunt.run_scenario import make_rag  # noqa: E402


async def main(profile):
    from lightrag.tools.export_graph import export_graph

    wd = tempfile.mkdtemp(prefix="hunt_exp_")
    rag, _ = await make_rag(profile, wd, f"e_{uuid.uuid4().hex[:8]}")
    g = rag.chunk_entity_relation_graph
    problems = []
    try:
        names = [n.strip() for n in NAMES]
        names = list(dict.fromkeys(names))
        created = []
        for n in names:
            try:
                await rag.acreate_entity(n, {"description": f"d {n}", "entity_type": "t"})
                created.append(n)
            except Exception as e:
                print("  create failed", repr(n), type(e).__name__)
        for a, b in zip(created, created[1:]):
            await rag.acreate_relation(a, b, {"description": f"{a}->{b}", "keywords": "k", "weight": 1.0})
        await rag.ainsert("Alice met Bob. Bob met Carol Ann. Orion🚀 visited 北京.")
        all_nodes = sorted((n.get("entity_id") or n.get("id")) for n in await g.get_all_nodes())
        all_edges = sorted(tuple(sorted((e["source"], e["target"]))) for e in await g.get_all_edges())
        for bs in (1, 2, 3, 7, 500):
            labels = []
            async for batch in g.iter_labels(bs):
                labels.extend(batch)
            if sorted(labels) != all_nodes:
                problems.append(
                    f"iter_labels({bs}) != get_all_nodes: missing={sorted(set(all_nodes)-set(labels))[:5]} extra={sorted(set(labels)-set(all_nodes))[:5]} dup={len(labels)-len(set(labels))}"
                )
            edges = []
            async for batch in g.iter_edges(bs):
                edges.extend(tuple(sorted((e["source"], e["target"]))) for e in batch)
            if sorted(edges) != all_edges:
                problems.append(
                    f"iter_edges({bs}) != get_all_edges: missing={sorted(set(all_edges)-set(edges))[:3]} extra={sorted(set(edges)-set(all_edges))[:3]} n={len(edges)} vs {len(all_edges)}"
                )
            nodes = await g.get_nodes_batch(all_nodes[:]) if hasattr(g, "get_nodes_batch") else {}
            miss = [n for n in all_nodes if n not in nodes]
            if miss:
                problems.append(f"get_nodes_batch missing {miss[:5]}")
        for fmt in ("jsonl", "csv", "graphml"):
            out = os.path.join(wd, f"exp_{fmt}")
            rep = await export_graph(g, out, fmt=fmt, batch_size=3)
            repd = rep.as_dict()
            if fmt == "jsonl":
                lines = [json.loads(x) for x in open(os.path.join(out, "graph.jsonl"), encoding="utf-8")]
                en = sorted(x["id"] for x in lines if x["type"] == "node")
                ee = sorted(tuple(sorted((x["source"], x["target"]))) for x in lines if x["type"] == "edge")
                if en != all_nodes:
                    problems.append(f"export jsonl nodes differ: missing={sorted(set(all_nodes)-set(en))[:5]} extra={sorted(set(en)-set(all_nodes))[:5]}")
                if ee != all_edges:
                    problems.append(f"export jsonl edges differ: {len(ee)} vs {len(all_edges)}")
                for x in lines:
                    if x["type"] == "node" and x["properties"].get("description") != f"d {x['id']}" and x["id"] in created:
                        problems.append(f"export node desc mismatch {x['id']!r}: {x['properties'].get('description')!r}")
            if fmt == "graphml":
                import networkx as nx

                G = nx.read_graphml(os.path.join(out, "graph.graphml"))
                if sorted(G.nodes) != all_nodes:
                    problems.append(f"graphml nodes differ: missing={sorted(set(all_nodes)-set(G.nodes))[:5]} extra={sorted(set(G.nodes)-set(all_nodes))[:5]}")
                if G.number_of_edges() != len(all_edges):
                    problems.append(f"graphml edges {G.number_of_edges()} vs {len(all_edges)}")
            if fmt == "csv":
                import csv

                with open(os.path.join(out, "nodes.csv"), newline="", encoding="utf-8") as f:
                    cn = sorted(r["entity_id"] for r in csv.DictReader(f))
                if cn != all_nodes:
                    problems.append(f"csv nodes differ: missing={sorted(set(all_nodes)-set(cn))[:5]} extra={sorted(set(cn)-set(all_nodes))[:5]}")
            if not repd.get("consistent", True):
                problems.append(f"export {fmt} reported inconsistent: {repd}")
        print(f"[{profile}] nodes={len(all_nodes)} edges={len(all_edges)}")
    finally:
        try:
            await g.drop()
        except Exception:
            pass
        await rag.finalize_storages()
        shutil.rmtree(wd, ignore_errors=True)
    for p in problems:
        print("  PROBLEM", p)
    if not problems:
        print("  ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="file")
    asyncio.run(main(ap.parse_args().profile))
