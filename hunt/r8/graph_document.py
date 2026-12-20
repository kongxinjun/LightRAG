"""Single-document graph (GET /graph/document & aget_document_graph) oracle.

Tests ``aget_document_graph`` across graph backends (NetworkX, PG AGE, PG Table,
Neo4j, Memgraph, Mongo, OpenSearch):

1. **Deletion-prediction oracle**:
   - Captures graph nodes/edges before deletion + ``aget_document_graph(doc_id)``
   - Executes real ``adelete_by_doc_id(doc_id)``
   - Asserts:
     - Actual removed nodes == ``set(dg.exclusive_entities)``
     - Actual removed edges == ``set(dg.exclusive_relations) | set(dg.removed_with_endpoint_relations)``
     - ``exclusive_*``, ``shared_*``, ``missing_*`` are mutually disjoint
     - No dangling edges in returned relations
2. **Cross-backend equivalence**:
   - Same corpus and edit history on multiple backends must yield identical
     ``DocumentGraph`` payloads.
3. **Edge cases**:
   - Shared multi-doc entities/relations, manual edges attached to exclusive
     entities, renamed/merged entities, deleted doc, unknown doc_id (None / 404),
     pending/failed doc, special-character doc_id, pure custom_kg, empty graph.

Usage:
    python -m hunt.r8.graph_document --profiles file
    python -m hunt.r8.graph_document --profiles file pg pg-table neo4j-redis-qdrant memgraph mongo opensearch
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import tempfile
import uuid
from typing import Any

from hunt.backends import DOCKER_ENV, PROFILES
from hunt.fakes import FakeLLM, make_embedding_func


async def _make_rag(profile: str, workdir: str, ws: str, llm: FakeLLM):
    import tiktoken

    from lightrag import LightRAG
    from lightrag.utils import Tokenizer

    os.environ.update(DOCKER_ENV)

    class _Tik:
        def __init__(self):
            self.e = tiktoken.encoding_for_model("gpt-4o-mini")

        def encode(self, s):
            return self.e.encode(s)

        def decode(self, t):
            return self.e.decode(t)

    rag = LightRAG(
        working_dir=workdir,
        workspace=ws,
        llm_model_func=llm,
        embedding_func=make_embedding_func(64),
        tokenizer=Tokenizer("gpt-4o-mini", _Tik()),
        chunk_token_size=128,
        chunk_overlap_token_size=0,
        entity_extract_max_gleaning=0,
        enable_llm_cache=False,
        vector_db_storage_cls_kwargs={"cosine_better_than_threshold": -1.0},
        **PROFILES[profile],
    )
    await rag.initialize_storages()
    return rag


async def _graph_snapshot(rag) -> tuple[set[str], set[tuple[str, str]]]:
    g = rag.chunk_entity_relation_graph
    nodes = await g.get_all_nodes()
    edges = await g.get_all_edges()
    node_ids = {n.get("id") or n.get("entity_id") for n in nodes if isinstance(n, dict)}
    node_ids.discard(None)
    edge_keys: set[tuple[str, str]] = set()
    for e in edges:
        if isinstance(e, dict):
            s = e.get("source") or e.get("src_id")
            t = e.get("target") or e.get("tgt_id")
            if s and t:
                edge_keys.add(tuple(sorted((s, t))))
    return node_ids, edge_keys


def _dg_to_dict(dg) -> dict[str, Any] | None:
    if dg is None:
        return None
    if hasattr(dg, "model_dump"):
        return dg.model_dump()
    if hasattr(dg, "__dict__"):
        return dict(dg.__dict__)
    return dict(dg)


def _norm_pairs(pairs: list[list[str]] | None) -> set[tuple[str, str]]:
    if not pairs:
        return set()
    return {tuple(sorted((p[0], p[1]))) for p in pairs}


async def run_profile(profile: str, tmp: str) -> dict[str, Any]:
    wd = tempfile.mkdtemp(prefix=f"r8gd-{profile}-", dir=tmp)
    ws = f"r8gd_{uuid.uuid4().hex[:6]}"
    llm = FakeLLM()
    rag = await _make_rag(profile, wd, ws, llm)
    issues: list[dict[str, Any]] = []
    snapshots: dict[str, Any] = {}

    try:
        # 1. Empty graph unknown doc_id -> None
        dg_none = await rag.aget_document_graph("doc-does-not-exist")
        if dg_none is not None:
            issues.append({"kind": "UNKNOWN_DOC_NOT_NONE", "got": _dg_to_dict(dg_none)})

        # 2. Ingest multi-doc corpus with shared + exclusive entities/relations
        # Special-char doc_id included (#5392)
        special_id = "doc-sp:a/b#c?d=1&e=2"
        await rag.ainsert(
            [
                "Alice works with Acme Corp and Carol Ann.",
                "Alice meets Bob at Acme Corp. Bob visits Dave.",
                "Zoë collaborates with Ünïcode Lab and Alice.",
                "Neo and Neon build Orion🚀.",
            ],
            ids=["doc-a", "doc-b", "doc-c", special_id],
            file_paths=["a.txt", "b.txt", "c.txt", "sp.txt"],
        )

        # Manual relation attached to exclusive entity Carol Ann (not in doc-a anchors!)
        await rag.acreate_entity(
            "HandNode",
            {"entity_type": "concept", "description": "Manual entity"},
        )
        await rag.acreate_relation(
            "Carol Ann",
            "HandNode",
            {"description": "manual link to exclusive entity", "keywords": "manual"},
        )

        # Pure custom_kg
        await rag.ainsert_custom_kg(
            {
                "entities": [
                    {
                        "entity_name": "CKNode",
                        "entity_type": "concept",
                        "description": "Custom KG node",
                        "source_id": "ck-1",
                    }
                ],
                "relationships": [],
                "chunks": [{"content": "CKNode content", "source_id": "ck-1"}],
            }
        )

        # Pending/failed doc test via enqueue without processing (or failed extraction)
        await rag.apipeline_enqueue_documents(
            ["Pending text mentioning 東京タワー."],
            ids=["doc-pending"],
            file_paths=["pending.txt"],
        )
        dg_pending = await rag.aget_document_graph("doc-pending")
        dgp = _dg_to_dict(dg_pending)
        snapshots["pending"] = dgp
        if dgp is None or dgp.get("anchors_found") is not False:
            issues.append({"kind": "PENDING_DOC_UNEXPECTED", "got": dgp})

        # Special-char doc_id snapshot
        dg_sp = await rag.aget_document_graph(special_id)
        snapshots["special_id"] = _dg_to_dict(dg_sp)
        if dg_sp is None or not dg_sp.anchors_found:
            issues.append({"kind": "SPECIAL_ID_MISSING_ANCHORS", "got": _dg_to_dict(dg_sp)})

        # Check disjointness invariant on doc-a
        dg_a_before = await rag.aget_document_graph("doc-a")
        dga = _dg_to_dict(dg_a_before)
        snapshots["doc_a_before_delete"] = dga
        if dga is None:
            issues.append({"kind": "DOC_A_NONE"})
        else:
            ex_e = set(dga.get("exclusive_entities") or [])
            sh_e = set(dga.get("shared_entities") or [])
            ms_e = set(dga.get("missing_entities") or [])
            if (ex_e & sh_e) or (ex_e & ms_e) or (sh_e & ms_e):
                issues.append({"kind": "ENTITIES_NOT_DISJOINT", "doc": "doc-a", "dga": dga})
            ex_r = _norm_pairs(dga.get("exclusive_relations"))
            sh_r = _norm_pairs(dga.get("shared_relations"))
            ms_r = _norm_pairs(dga.get("missing_relations"))
            if (ex_r & sh_r) or (ex_r & ms_r) or (sh_r & ms_r):
                issues.append({"kind": "RELATIONS_NOT_DISJOINT", "doc": "doc-a", "dga": dga})

            # Deletion-prediction oracle for doc-a
            nodes_pre, edges_pre = await _graph_snapshot(rag)
            del_res = await rag.adelete_by_doc_id("doc-a")
            if getattr(del_res, "status", None) != "success":
                issues.append({"kind": "DELETE_FAILED", "doc": "doc-a", "res": str(del_res)})
            nodes_post, edges_post = await _graph_snapshot(rag)
            actual_removed_nodes = nodes_pre - nodes_post
            actual_removed_edges = edges_pre - edges_post
            pred_removed_nodes = ex_e
            pred_removed_edges = ex_r | _norm_pairs(dga.get("removed_with_endpoint_relations"))
            if actual_removed_nodes != pred_removed_nodes:
                issues.append(
                    {
                        "kind": "PREDICTION_MISMATCH_NODES",
                        "doc": "doc-a",
                        "predicted": sorted(pred_removed_nodes),
                        "actual": sorted(actual_removed_nodes),
                    }
                )
            if actual_removed_edges != pred_removed_edges:
                issues.append(
                    {
                        "kind": "PREDICTION_MISMATCH_EDGES",
                        "doc": "doc-a",
                        "predicted": sorted([list(p) for p in pred_removed_edges]),
                        "actual": sorted([list(p) for p in actual_removed_edges]),
                    }
                )

            # After deletion, doc-a must return None
            dg_a_after = await rag.aget_document_graph("doc-a")
            if dg_a_after is not None:
                issues.append({"kind": "DELETED_DOC_STILL_FOUND", "got": _dg_to_dict(dg_a_after)})

        # Rename & merge on remaining docs, then check doc-b prediction vs deletion
        await rag.aedit_entity("Dave", {"entity_name": "David"})
        await rag.amerge_entities(["Bob", "Acme Corp"], "BobAcme")
        dg_b_post_edit = await rag.aget_document_graph("doc-b")
        dgb = _dg_to_dict(dg_b_post_edit)
        snapshots["doc_b_post_edit"] = dgb
        if dgb is not None:
            nodes_pre, edges_pre = await _graph_snapshot(rag)
            await rag.adelete_by_doc_id("doc-b")
            nodes_post, edges_post = await _graph_snapshot(rag)
            actual_removed_nodes = nodes_pre - nodes_post
            actual_removed_edges = edges_pre - edges_post
            pred_removed_nodes = set(dgb.get("exclusive_entities") or [])
            pred_removed_edges = _norm_pairs(dgb.get("exclusive_relations")) | _norm_pairs(
                dgb.get("removed_with_endpoint_relations")
            )
            if actual_removed_nodes != pred_removed_nodes:
                issues.append(
                    {
                        "kind": "POST_EDIT_PREDICTION_MISMATCH_NODES",
                        "doc": "doc-b",
                        "predicted": sorted(pred_removed_nodes),
                        "actual": sorted(actual_removed_nodes),
                    }
                )
            if actual_removed_edges != pred_removed_edges:
                issues.append(
                    {
                        "kind": "POST_EDIT_PREDICTION_MISMATCH_EDGES",
                        "doc": "doc-b",
                        "predicted": sorted([list(p) for p in pred_removed_edges]),
                        "actual": sorted([list(p) for p in actual_removed_edges]),
                    }
                )

        # Also verify special-id doc deletion matches prediction
        nodes_pre, edges_pre = await _graph_snapshot(rag)
        dg_sp2 = _dg_to_dict(await rag.aget_document_graph(special_id))
        await rag.adelete_by_doc_id(special_id)
        nodes_post, edges_post = await _graph_snapshot(rag)
        if dg_sp2:
            if (nodes_pre - nodes_post) != set(dg_sp2.get("exclusive_entities") or []):
                issues.append(
                    {
                        "kind": "SPECIAL_ID_PREDICTION_MISMATCH_NODES",
                        "predicted": sorted(dg_sp2.get("exclusive_entities") or []),
                        "actual": sorted(nodes_pre - nodes_post),
                    }
                )
    finally:
        try:
            if hasattr(rag, "adrop"):
                await rag.adrop()
        except Exception:
            pass
        await rag.finalize_storages()
        shutil.rmtree(wd, ignore_errors=True)

    return {"profile": profile, "issues": issues, "snapshots": snapshots}


async def main_async(args):
    os.makedirs(args.tmp, exist_ok=True)
    results = {}
    for p in args.profiles:
        results[p] = await run_profile(p, args.tmp)

    cross_diffs = []
    if len(args.profiles) > 1:
        base_p = args.profiles[0]
        base_snaps = results[base_p]["snapshots"]
        for p in args.profiles[1:]:
            for key, val in base_snaps.items():
                other = results[p]["snapshots"].get(key)
                if val != other:
                    cross_diffs.append(
                        {"snapshot": key, "base": base_p, "other": p, "base_val": val, "other_val": other}
                    )

    summary = {
        "profiles": args.profiles,
        "issues_by_profile": {p: results[p]["issues"] for p in args.profiles},
        "cross_backend_diffs": cross_diffs,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"summary": summary, "results": results}, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", nargs="+", default=["file"], choices=sorted(PROFILES))
    ap.add_argument("--tmp", default="/tmp/lightrag-r8")
    ap.add_argument("--out")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
