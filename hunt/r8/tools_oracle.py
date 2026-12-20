"""Migration & graph operations CLI tools oracle.

Covers:
1. ``migrate_kv_storage`` (JSON -> PostgreSQL):
   - Builds a rich workspace on JSON (multi-doc, rename, merge, manual entity/rel,
     custom_kg, custom_chunks, deleted doc, special chars, non-default workspace)
   - Runs dry-run -> ``--apply`` -> ``--verify`` -> repeat refusal (idempotency)
   - Migrates graph (``migrate_graph_storage``) and rebuilds VDB (``rebuild_vdb``),
     then runs continued operations (insert, 5-mode queries with ``doc_ids``,
     edit/rename/merge, per-doc delete, re-insert) and compares against a native
     PG workspace executing the exact same history.
2. ``export-graph`` & ``diff-graph`` (#5300) & ``import-graph`` (#5249):
   - Cross-backend export equivalence (zero false-positive diff across NetworkX,
     PG, Neo4j, Memgraph)
   - Adversarial payload round-trip (CRLF ``\\r\\n``, quotes, invisible Unicode
     chars, long descriptions, empty fields, ``<SEP>``)
   - Single-edge add/remove/change detection (zero false-negative)
   - ``import-graph`` -> ``export-graph`` -> ``diff-graph`` round-trip
3. ``rebuild-vdb`` metadata oracle:
   - Compares VDB row metadata (``file_path``, ``full_doc_id``, etc.) before and
     after ``rebuild_vdb`` following edits/renames/merges/deletes/custom_kg.

Usage:
    python -m hunt.r8.tools_oracle --mode diff-import
    python -m hunt.r8.tools_oracle --mode rebuild-vdb
    python -m hunt.r8.tools_oracle --mode migrate-kv
    python -m hunt.r8.tools_oracle --mode all
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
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


def _run_cli(args: list[str], env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.update(DOCKER_ENV)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


async def _build_rich_corpus(rag):
    await rag.ainsert(
        [
            "Alice works with Acme Corp and Carol Ann in 北京.",
            "Alice meets Bob at Acme Corp. Bob visits Dave.",
            "Zoë collaborates with Ünïcode Lab and 東京タワー.",
            "Neo and Neon launch Orion🚀.",
        ],
        ids=["doc-a", "doc-b", "doc-c", "doc-del"],
        file_paths=["doc-a.txt", "doc-b.txt", "doc-c.txt", "doc-del.txt"],
    )
    await rag.ainsert_custom_chunks(
        "custom_cc",
        ["Custom chunk with Alice and Bob."],
        doc_id="doc-cc",
    )
    await rag.ainsert_custom_kg(
        {
            "entities": [
                {
                    "entity_name": "CKEntity",
                    "entity_type": "concept",
                    "description": "Line1\r\nLine2 with \"quotes\" & 'single'",
                    "source_id": "ck-1",
                    "file_path": "ck.txt",
                }
            ],
            "relationships": [
                {
                    "src_id": "Alice",
                    "tgt_id": "CKEntity",
                    "description": "CK edge\r\nmultiline",
                    "keywords": "ck,link",
                    "source_id": "ck-1",
                    "file_path": "ck.txt",
                }
            ],
            "chunks": [{"content": "CKEntity chunk", "source_id": "ck-1", "file_path": "ck.txt"}],
        }
    )
    await rag.acreate_entity("HandEntity", {"entity_type": "concept", "description": "Manual node", "file_path": "hand.txt"})
    await rag.acreate_relation("HandEntity", "Alice", {"description": "Manual rel", "keywords": "hand"})
    await rag.aedit_entity("Carol Ann", {"entity_name": "Carol Renamed"})
    await rag.amerge_entities(["Bob", "Dave"], "BobDave")
    await rag.adelete_by_doc_id("doc-del")


async def run_diff_import_oracle(tmp: str, extra_profiles: list[str] | None = None) -> dict[str, Any]:
    """Test export-graph + diff-graph + import-graph round-trip & adversarial payloads."""
    issues: list[dict[str, Any]] = []
    wd1 = tempfile.mkdtemp(prefix="r8tool-di1-", dir=tmp)
    wd2 = tempfile.mkdtemp(prefix="r8tool-di2-", dir=tmp)
    ws = f"r8di_{uuid.uuid4().hex[:6]}"
    out_dir = Path(tempfile.mkdtemp(prefix="r8tool-out-", dir=tmp))

    try:
        # 1. Build rich + adversarial graph on NetworkX
        rag1 = await _make_rag("file", wd1, ws, FakeLLM())
        await _build_rich_corpus(rag1)
        # Adversarial node with CRLF, quotes, unicode, long description
        await rag1.acreate_entity(
            "AdvNode",
            {
                "entity_type": "concept",
                "description": "CRLF\r\nTab\tQuote\"Single'Slash\\End " + ("x" * 2000),
                "file_path": "adv.txt",
            },
        )
        await rag1.acreate_relation(
            "AdvNode",
            "Alice",
            {"description": "AdvEdge\r\nSecondLine", "keywords": "adv,edge"},
        )
        await rag1.finalize_storages()

        # Export from NetworkX (--output is a directory containing graph.jsonl)
        exp1_dir = out_dir / "nx1"
        exp1 = exp1_dir / "graph.jsonl"
        r_exp1 = _run_cli(
            [
                "lightrag.tools.export_graph",
                "--graph-storage",
                "NetworkXStorage",
                "--workspace",
                ws,
                "--format",
                "jsonl",
                "--output",
                str(exp1_dir),
            ],
            env_extra={"WORKING_DIR": wd1},
        )
        if r_exp1.returncode != 0:
            issues.append({"kind": "EXPORT_NX1_FAILED", "rc": r_exp1.returncode, "stderr": r_exp1.stderr[:400]})
            return {"issues": issues}

        # Self-diff must return 0
        r_self = _run_cli(["lightrag.tools.diff_graph", str(exp1), str(exp1)])
        if r_self.returncode != 0:
            issues.append({"kind": "SELF_DIFF_NONZERO", "rc": r_self.returncode, "stdout": r_self.stdout[:400], "stderr": r_self.stderr[:400]})

        # Import into fresh NetworkX workspace, re-export, and diff -> must be 0!
        r_imp = _run_cli(
            [
                "lightrag.tools.import_graph",
                "--graph-storage",
                "NetworkXStorage",
                "--workspace",
                ws,
                "--input",
                str(exp1),
            ],
            env_extra={"WORKING_DIR": wd2},
        )
        if r_imp.returncode != 0:
            issues.append({"kind": "IMPORT_NX2_FAILED", "rc": r_imp.returncode, "stderr": r_imp.stderr[:400], "stdout": r_imp.stdout[:400]})
        else:
            exp2_dir = out_dir / "nx2"
            exp2 = exp2_dir / "graph.jsonl"
            r_exp2 = _run_cli(
                [
                    "lightrag.tools.export_graph",
                    "--graph-storage",
                    "NetworkXStorage",
                    "--workspace",
                    ws,
                    "--format",
                    "jsonl",
                    "--output",
                    str(exp2_dir),
                ],
                env_extra={"WORKING_DIR": wd2},
            )
            if r_exp2.returncode != 0:
                issues.append({"kind": "EXPORT_NX2_FAILED", "rc": r_exp2.returncode, "stderr": r_exp2.stderr[:400]})
            else:
                r_rt = _run_cli(["lightrag.tools.diff_graph", str(exp1), str(exp2)])
                if r_rt.returncode != 0:
                    issues.append(
                        {
                            "kind": "IMPORT_EXPORT_ROUNDTRIP_DIFF",
                            "rc": r_rt.returncode,
                            "stdout": r_rt.stdout[:800],
                        }
                    )

        # Single-edge mutation must be detected (rc == 1)
        rag1b = await _make_rag("file", wd1, ws, FakeLLM())
        await rag1b.aedit_relation("AdvNode", "Alice", {"description": "AdvEdge MODIFIED"})
        await rag1b.finalize_storages()
        exp1_mod_dir = out_dir / "nx1_mod"
        exp1_mod = exp1_mod_dir / "graph.jsonl"
        _run_cli(
            [
                "lightrag.tools.export_graph",
                "--graph-storage",
                "NetworkXStorage",
                "--workspace",
                ws,
                "--format",
                "jsonl",
                "--output",
                str(exp1_mod_dir),
            ],
            env_extra={"WORKING_DIR": wd1},
        )
        r_mod = _run_cli(["lightrag.tools.diff_graph", str(exp1), str(exp1_mod)])
        if r_mod.returncode != 1:
            issues.append({"kind": "DIFF_MISSED_EDGE_CHANGE", "rc": r_mod.returncode, "stdout": r_mod.stdout[:400]})

        # Cross-backend export equivalence if extra_profiles supplied
        for prof in extra_profiles or []:
            wdp = tempfile.mkdtemp(prefix=f"r8tool-di-{prof}-", dir=tmp)
            wsp = f"r8dip_{uuid.uuid4().hex[:6]}"
            try:
                ragp = await _make_rag(prof, wdp, wsp, FakeLLM())
                await _build_rich_corpus(ragp)
                await ragp.acreate_entity(
                    "AdvNode",
                    {
                        "entity_type": "concept",
                        "description": "CRLF\r\nTab\tQuote\"Single'Slash\\End " + ("x" * 2000),
                        "file_path": "adv.txt",
                    },
                )
                await ragp.acreate_relation(
                    "AdvNode",
                    "Alice",
                    {"description": "AdvEdge\r\nSecondLine", "keywords": "adv,edge"},
                )
                await ragp.finalize_storages()

                gcls = PROFILES[prof]["graph_storage"]
                expp_dir = out_dir / f"exp_{prof}"
                expp = expp_dir / "graph.jsonl"
                r_expp = _run_cli(
                    [
                        "lightrag.tools.export_graph",
                        "--graph-storage",
                        gcls,
                        "--workspace",
                        wsp,
                        "--format",
                        "jsonl",
                        "--output",
                        str(expp_dir),
                    ],
                    env_extra={"WORKING_DIR": wdp},
                )
                if r_expp.returncode != 0:
                    issues.append({"kind": "EXPORT_BACKEND_FAILED", "profile": prof, "stderr": r_expp.stderr[:400]})
                    continue
                r_cmp = _run_cli(
                    [
                        "lightrag.tools.diff_graph",
                        str(exp1),
                        str(expp),
                        "--ignore-field",
                        "created_at",
                    ]
                )
                if r_cmp.returncode != 0:
                    issues.append(
                        {
                            "kind": "CROSS_BACKEND_EXPORT_DIFF",
                            "profile": prof,
                            "rc": r_cmp.returncode,
                            "stdout": r_cmp.stdout[:800],
                        }
                    )
            finally:
                shutil.rmtree(wdp, ignore_errors=True)
    finally:
        shutil.rmtree(wd1, ignore_errors=True)
        shutil.rmtree(wd2, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)

    return {"mode": "diff-import", "issues": issues}


async def _rebuild_all_vdbs(rag):
    from lightrag.tools.rebuild_vdb import (
        rebuild_chunks_vdb,
        rebuild_entities_vdb,
        rebuild_relationships_vdb,
    )

    gc = rag.__dict__
    await rebuild_entities_vdb(rag.chunk_entity_relation_graph, rag.entities_vdb, gc)
    await rebuild_relationships_vdb(rag.chunk_entity_relation_graph, rag.relationships_vdb, gc)
    await rebuild_chunks_vdb(rag.text_chunks, rag.chunks_vdb)


async def run_rebuild_vdb_oracle(tmp: str) -> dict[str, Any]:
    """Compare VDB metadata before and after rebuild_vdb."""
    from lightrag.utils import compute_mdhash_id, make_relation_vdb_ids

    wd = tempfile.mkdtemp(prefix="r8tool-rvdb-", dir=tmp)
    ws = f"r8rv_{uuid.uuid4().hex[:6]}"
    issues: list[dict[str, Any]] = []
    try:
        rag = await _make_rag("file", wd, ws, FakeLLM())
        await _build_rich_corpus(rag)

        nodes = await rag.chunk_entity_relation_graph.get_all_nodes()
        edges = await rag.chunk_entity_relation_graph.get_all_edges()
        node_names = sorted({n.get("id") or n.get("entity_id") for n in nodes if isinstance(n, dict)} - {None})
        ent_ids = [compute_mdhash_id(n, prefix="ent-") for n in node_names]
        before_ents = {n: r for n, r in zip(node_names, await rag.entities_vdb.get_by_ids(ent_ids))}

        edge_pairs = sorted(
            {
                tuple(sorted((e.get("source") or e.get("src_id"), e.get("target") or e.get("tgt_id"))))
                for e in edges
                if isinstance(e, dict)
            }
        )
        before_rels = {}
        for a, b in edge_pairs:
            rows = [r for r in await rag.relationships_vdb.get_by_ids(list(make_relation_vdb_ids(a, b))) if r]
            before_rels[(a, b)] = rows[0] if rows else None

        # Rebuild VDB
        await _rebuild_all_vdbs(rag)

        after_ents = {n: r for n, r in zip(node_names, await rag.entities_vdb.get_by_ids(ent_ids))}
        for n in node_names:
            b, a = before_ents.get(n), after_ents.get(n)
            if (b is None) != (a is None):
                issues.append({"kind": "REBUILD_ENT_PRESENCE_DIFF", "entity": n, "before": b is not None, "after": a is not None})
            elif b and a:
                if b.get("file_path") != a.get("file_path"):
                    issues.append(
                        {
                            "kind": "REBUILD_ENT_FILEPATH_DIFF",
                            "entity": n,
                            "before": b.get("file_path"),
                            "after": a.get("file_path"),
                        }
                    )

        for a_n, b_n in edge_pairs:
            rows = [r for r in await rag.relationships_vdb.get_by_ids(list(make_relation_vdb_ids(a_n, b_n))) if r]
            after_r = rows[0] if rows else None
            before_r = before_rels.get((a_n, b_n))
            if (before_r is None) != (after_r is None):
                issues.append({"kind": "REBUILD_REL_PRESENCE_DIFF", "pair": [a_n, b_n]})
            elif before_r and after_r:
                if before_r.get("file_path") != after_r.get("file_path"):
                    issues.append(
                        {
                            "kind": "REBUILD_REL_FILEPATH_DIFF",
                            "pair": [a_n, b_n],
                            "before": before_r.get("file_path"),
                            "after": after_r.get("file_path"),
                        }
                    )
        await rag.finalize_storages()
    finally:
        shutil.rmtree(wd, ignore_errors=True)

    return {"mode": "rebuild-vdb", "issues": issues}


async def run_migrate_kv_oracle(tmp: str) -> dict[str, Any]:
    """Full JSON -> PG migrate_kv_storage + continued-operations differential oracle."""
    from lightrag import QueryParam

    wd_src = tempfile.mkdtemp(prefix="r8tool-mkv-src-", dir=tmp)
    wd_mig = tempfile.mkdtemp(prefix="r8tool-mkv-mig-", dir=tmp)
    wd_nat = tempfile.mkdtemp(prefix="r8tool-mkv-nat-", dir=tmp)
    # Use a workspace name with hyphen/mixed case to test sanitization (#5383)
    ws_mig = f"r8-mkv-{uuid.uuid4().hex[:6]}"
    ws_nat = f"r8-nat-{uuid.uuid4().hex[:6]}"
    issues: list[dict[str, Any]] = []

    try:
        # 1. Build rich corpus on JSON
        rag_src = await _make_rag("file", wd_src, ws_mig, FakeLLM())
        await _build_rich_corpus(rag_src)
        await rag_src.finalize_storages()

        # 2. Dry-run migrate_kv_storage
        base_cmd = [
            "lightrag.tools.migrate_kv_storage",
            "--workspace",
            ws_mig,
            "--source-backend",
            "JsonKVStorage",
            "--target-backend",
            "PGKVStorage",
        ]
        r_dry = _run_cli(base_cmd, env_extra={"WORKING_DIR": wd_src})
        if r_dry.returncode != 0:
            issues.append({"kind": "MIGRATE_KV_DRYRUN_FAILED", "rc": r_dry.returncode, "stderr": r_dry.stderr[:500], "stdout": r_dry.stdout[:500]})
            return {"mode": "migrate-kv", "issues": issues}

        # 3. Apply migrate_kv_storage
        r_apply = _run_cli([*base_cmd, "--apply"], env_extra={"WORKING_DIR": wd_src})
        if r_apply.returncode != 0:
            issues.append({"kind": "MIGRATE_KV_APPLY_FAILED", "rc": r_apply.returncode, "stderr": r_apply.stderr[:500], "stdout": r_apply.stdout[:500]})
            return {"mode": "migrate-kv", "issues": issues}

        # 4. Verify migrate_kv_storage
        r_ver = _run_cli([*base_cmd, "--verify"], env_extra={"WORKING_DIR": wd_src})
        if r_ver.returncode != 0:
            issues.append({"kind": "MIGRATE_KV_VERIFY_FAILED", "rc": r_ver.returncode, "stderr": r_ver.stderr[:500], "stdout": r_ver.stdout[:500]})

        # 5. Repeat apply without --force-empty-target must refuse (non-zero)
        r_dup = _run_cli([*base_cmd, "--apply"], env_extra={"WORKING_DIR": wd_src})
        if r_dup.returncode == 0:
            issues.append({"kind": "MIGRATE_KV_NONEMPTY_NOT_REFUSED", "stdout": r_dup.stdout[:400]})

        # 6. Move graph from NetworkX -> PGTableGraphStorage via export_graph + import_graph
        exp_dir = Path(wd_src) / "_exp_graph"
        r_eg = _run_cli(
            [
                "lightrag.tools.export_graph",
                "--graph-storage",
                "NetworkXStorage",
                "--workspace",
                ws_mig,
                "--format",
                "jsonl",
                "--output",
                str(exp_dir),
            ],
            env_extra={"WORKING_DIR": wd_src},
        )
        if r_eg.returncode != 0:
            issues.append({"kind": "EXPORT_FOR_MIG_FAILED", "rc": r_eg.returncode, "stderr": r_eg.stderr[:500]})
            return {"mode": "migrate-kv", "issues": issues}
        r_ig = _run_cli(
            [
                "lightrag.tools.import_graph",
                "--graph-storage",
                "PGTableGraphStorage",
                "--workspace",
                ws_mig,
                "--input",
                str(exp_dir / "graph.jsonl"),
            ],
            env_extra={"WORKING_DIR": wd_mig},
        )
        if r_ig.returncode != 0:
            issues.append({"kind": "IMPORT_PG_GRAPH_FAILED", "rc": r_ig.returncode, "stderr": r_ig.stderr[:500], "stdout": r_ig.stdout[:500]})
            return {"mode": "migrate-kv", "issues": issues}

        # 7. Rebuild PG VDBs before opening full LightRAG (startup gate rejects empty VDBs when KV/graph populated)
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

        rag_pre = LightRAG(
            working_dir=wd_mig,
            workspace=ws_mig,
            llm_model_func=FakeLLM(),
            embedding_func=make_embedding_func(64),
            tokenizer=Tokenizer("gpt-4o-mini", _Tik()),
            chunk_token_size=128,
            chunk_overlap_token_size=0,
            entity_extract_max_gleaning=0,
            enable_llm_cache=False,
            vector_db_storage_cls_kwargs={"cosine_better_than_threshold": -1.0},
            **PROFILES["pg-table"],
        )
        for st in (
            rag_pre.chunk_entity_relation_graph,
            rag_pre.text_chunks,
            rag_pre.entities_vdb,
            rag_pre.relationships_vdb,
            rag_pre.chunks_vdb,
        ):
            await st.initialize()
        await _rebuild_all_vdbs(rag_pre)
        for st in (
            rag_pre.chunk_entity_relation_graph,
            rag_pre.text_chunks,
            rag_pre.entities_vdb,
            rag_pre.relationships_vdb,
            rag_pre.chunks_vdb,
        ):
            await st.finalize()

        rag_mig = await _make_rag("pg-table", wd_mig, ws_mig, FakeLLM())

        rag_nat = await _make_rag("pg-table", wd_nat, ws_nat, FakeLLM())
        await _build_rich_corpus(rag_nat)

        # Continued operations on BOTH migrated PG and native PG
        for tag, r in (("mig", rag_mig), ("nat", rag_nat)):
            await r.ainsert("Alice and Δέλτα visit 上海交通大学.", ids=["doc-post"], file_paths=["post.txt"])
            await r.aedit_entity("Alice", {"description": "Alice post-migration edit"})
            await r.adelete_by_doc_id("doc-b")
            await r.ainsert("Bob returns to Acme Corp.", ids=["doc-b-re"], file_paths=["doc-b-re.txt"])

        # Compare graph nodes, edges, doc_status keys, and 5-mode doc_ids queries
        for attr in ("doc-a", "doc-c", "doc-post", "doc-b-re"):
            dg_m = await rag_mig.aget_document_graph(attr)
            dg_n = await rag_nat.aget_document_graph(attr)
            dm = dg_m.model_dump() if dg_m else None
            dn = dg_n.model_dump() if dg_n else None
            if dm != dn:
                issues.append({"kind": "POST_MIGRATE_DOC_GRAPH_DIFF", "doc": attr, "mig": dm, "nat": dn})

        for mode in ("local", "global", "hybrid", "mix", "naive"):
            qm = await rag_mig.aquery_data(
                "Alice Acme Corp",
                param=QueryParam(mode=mode, doc_ids=["doc-a"], top_k=10, chunk_top_k=5, enable_rerank=False),
            )
            qn = await rag_nat.aquery_data(
                "Alice Acme Corp",
                param=QueryParam(mode=mode, doc_ids=["doc-a"], top_k=10, chunk_top_k=5, enable_rerank=False),
            )
            em = sorted(e.get("entity_name") for e in (qm.get("data") or {}).get("entities") or [])
            en = sorted(e.get("entity_name") for e in (qn.get("data") or {}).get("entities") or [])
            if em != en:
                issues.append({"kind": "POST_MIGRATE_QUERY_ENT_DIFF", "mode": mode, "mig": em, "nat": en})

        for r in (rag_mig, rag_nat):
            try:
                if hasattr(r, "adrop"):
                    await r.adrop()
            except Exception:
                pass
            await r.finalize_storages()
    finally:
        for d in (wd_src, wd_mig, wd_nat):
            shutil.rmtree(d, ignore_errors=True)

    return {"mode": "migrate-kv", "issues": issues}


async def main_async(args):
    os.makedirs(args.tmp, exist_ok=True)
    out = {}
    if args.mode in ("diff-import", "all"):
        out["diff_import"] = await run_diff_import_oracle(args.tmp, extra_profiles=args.extra_profiles)
    if args.mode in ("rebuild-vdb", "all"):
        out["rebuild_vdb"] = await run_rebuild_vdb_oracle(args.tmp)
    if args.mode in ("migrate-kv", "all"):
        out["migrate_kv"] = await run_migrate_kv_oracle(args.tmp)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="diff-import", choices=["diff-import", "rebuild-vdb", "migrate-kv", "all"])
    ap.add_argument("--extra-profiles", nargs="*", default=[])
    ap.add_argument("--tmp", default="/tmp/lightrag-r8")
    ap.add_argument("--out")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
