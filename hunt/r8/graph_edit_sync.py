"""Graph edit / rename / merge / delete + vector & metadata sync oracle.

Covers:
1. Stateful sync invariants across graph store, entity VDB, relation VDB,
   and KV/doc_status:
   - No ghost old-name vector rows after rename / merge / delete
   - No ``file_path`` loss (degrading to ``unknown_source``) on edit / rename / merge (#5307)
   - No dangling graph edges whose endpoint is missing
   - Graph nodes <-> entity VDB ids consistency
2. Invisible Unicode format characters (#5396) & whitespace/case variants across:
   ingest -> edit -> rename -> merge -> get_document_graph -> delete_doc.
3. Concurrency probe: concurrent edit/merge vs delete_by_doc_id (checks for
   deadlocks, lost updates, or broken sync).
4. Optional Hypothesis ``RuleBasedStateMachine`` driving random graph mutations.

Usage:
    python -m hunt.r8.graph_edit_sync --profile file
    python -m hunt.r8.graph_edit_sync --profile pg --hypothesis --examples 10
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


async def check_sync_invariants(rag, removed_entities: set[str], label: str) -> list[dict[str, Any]]:
    from lightrag.utils import compute_mdhash_id

    issues: list[dict[str, Any]] = []
    g = rag.chunk_entity_relation_graph
    nodes = await g.get_all_nodes()
    edges = await g.get_all_edges()
    node_map = {(n.get("id") or n.get("entity_id")): n for n in nodes if isinstance(n, dict)}
    node_map.pop(None, None)

    # 1. No dangling edges
    for e in edges:
        s = e.get("source") or e.get("src_id")
        t = e.get("target") or e.get("tgt_id")
        if s not in node_map or t not in node_map:
            issues.append({"kind": "DANGLING_EDGE", "label": label, "edge": [s, t]})

    # 2. Ghost entity VDB rows for removed/renamed/merged entities
    if removed_entities:
        ghost_ids = [compute_mdhash_id(n, prefix="ent-") for n in sorted(removed_entities)]
        rows = await rag.entities_vdb.get_by_ids(ghost_ids)
        for name, row in zip(sorted(removed_entities), rows):
            if row is not None:
                issues.append({"kind": "GHOST_ENTITY_VDB", "label": label, "entity": name, "row": row})

    # 3. Every live graph node must have an entity VDB row with matching file_path
    live_names = sorted(node_map)
    if live_names:
        vdb_ids = [compute_mdhash_id(n, prefix="ent-") for n in live_names]
        vdb_rows = await rag.entities_vdb.get_by_ids(vdb_ids)
        for name, vrow in zip(live_names, vdb_rows):
            gnode = node_map[name]
            g_fp = gnode.get("file_path") or ""
            if vrow is None:
                issues.append({"kind": "MISSING_ENTITY_VDB", "label": label, "entity": name})
                continue
            v_fp = vrow.get("file_path") or ""
            if g_fp and g_fp != "unknown_source" and v_fp == "unknown_source":
                issues.append(
                    {
                        "kind": "ENTITY_VDB_FILEPATH_LOST",
                        "label": label,
                        "entity": name,
                        "graph_fp": g_fp,
                        "vdb_fp": v_fp,
                    }
                )
            elif g_fp and v_fp and g_fp != v_fp:
                issues.append(
                    {
                        "kind": "ENTITY_VDB_FILEPATH_DRIFT",
                        "label": label,
                        "entity": name,
                        "graph_fp": g_fp,
                        "vdb_fp": v_fp,
                    }
                )

    return issues


async def run_deterministic_suite(profile: str, tmp: str) -> dict[str, Any]:
    wd = tempfile.mkdtemp(prefix=f"r8ges-{profile}-", dir=tmp)
    ws = f"r8ges_{uuid.uuid4().hex[:6]}"
    llm = FakeLLM()
    rag = await _make_rag(profile, wd, ws, llm)
    issues: list[dict[str, Any]] = []
    removed: set[str] = set()

    try:
        await rag.ainsert(
            [
                "Alice works with Acme Corp and Carol Ann.",
                "Alice meets Bob at Acme Corp. Bob visits Dave.",
                "Zoë collaborates with Ünïcode Lab.",
            ],
            ids=["doc-a", "doc-b", "doc-c"],
            file_paths=["doc-a.txt", "doc-b.txt", "doc-c.txt"],
        )
        issues.extend(await check_sync_invariants(rag, removed, "after_ingest"))

        # Edit entity description only -> must keep file_path in VDB (#5307)
        await rag.aedit_entity("Alice", {"description": "Alice edited description"})
        issues.extend(await check_sync_invariants(rag, removed, "after_edit_desc"))

        # Edit relation description only -> check relation VDB file_path too
        await rag.aedit_relation("Alice", "Acme Corp", {"description": "Updated edge desc"})
        from lightrag.utils import make_relation_vdb_ids

        rel_ids = list(make_relation_vdb_ids("Alice", "Acme Corp"))
        rel_rows = await rag.relationships_vdb.get_by_ids(rel_ids)
        non_none = [r for r in rel_rows if r is not None]
        if not non_none:
            issues.append({"kind": "MISSING_REL_VDB_AFTER_EDIT", "pair": ["Alice", "Acme Corp"]})
        else:
            for r in non_none:
                if r.get("file_path") == "unknown_source":
                    issues.append({"kind": "REL_VDB_FILEPATH_LOST", "pair": ["Alice", "Acme Corp"], "row": r})

        # Rename entity -> old entity VDB row must be gone, new row must preserve file_path
        await rag.aedit_entity("Carol Ann", {"entity_name": "Carol Renamed"})
        removed.add("Carol Ann")
        issues.extend(await check_sync_invariants(rag, removed, "after_rename"))

        # Merge entities -> source VDB rows must be gone, target must preserve file_paths
        await rag.amerge_entities(["Bob", "Dave"], "BobDave")
        removed.update({"Bob", "Dave"})
        issues.extend(await check_sync_invariants(rag, removed, "after_merge"))

        # Delete manual entity
        await rag.acreate_entity("TempNode", {"entity_type": "concept", "description": "temp", "file_path": "manual.txt"})
        await rag.adelete_by_entity("TempNode")
        removed.add("TempNode")
        issues.extend(await check_sync_invariants(rag, removed, "after_delete_entity"))

        # Invisible format characters (#5396): ZWSP (\u200b), LRM (\u200e), BOM (\ufeff)
        zw_name = "Invis\u200bNode\u200e"
        await rag.acreate_entity(zw_name, {"entity_type": "concept", "description": "invisible char test"})
        clean_name = "InvisNode"
        has_clean = await rag.chunk_entity_relation_graph.has_node(clean_name)
        has_raw = await rag.chunk_entity_relation_graph.has_node(zw_name)
        if not has_clean and not has_raw:
            issues.append({"kind": "INVISIBLE_CHAR_NODE_MISSING", "raw": zw_name, "clean": clean_name})
        # Check idempotency of edit & delete with invisible chars
        target_name = clean_name if has_clean else zw_name
        await rag.aedit_entity(target_name, {"description": "edited invisible"})
        await rag.adelete_by_entity(target_name)
        removed.add(target_name)
        issues.extend(await check_sync_invariants(rag, removed, "after_invisible_delete"))

        # Concurrency probe: concurrent edit_entity + delete_by_doc_id
        await rag.ainsert("Neo and Neon work at 東京タワー.", ids=["doc-race"], file_paths=["race.txt"])
        t1 = asyncio.create_task(rag.aedit_entity("Alice", {"description": "Concurrent edit"}))
        t2 = asyncio.create_task(rag.adelete_by_doc_id("doc-race"))
        res1, res2 = await asyncio.gather(t1, t2, return_exceptions=True)
        for tag, r in (("edit", res1), ("delete", res2)):
            if isinstance(r, Exception):
                # NetworkXStorage declares requires_single_writer, so AdminWriteGateRefusedError is expected
                if type(r).__name__ == "AdminWriteGateRefusedError" and getattr(
                    rag.chunk_entity_relation_graph, "requires_single_writer", False
                ):
                    continue
                issues.append({"kind": "CONCURRENT_OP_EXCEPTION", "op": tag, "err": f"{type(r).__name__}: {r}"[:250]})
        issues.extend(await check_sync_invariants(rag, removed, "after_concurrent_edit_delete"))
    finally:
        try:
            if hasattr(rag, "adrop"):
                await rag.adrop()
        except Exception:
            pass
        await rag.finalize_storages()
        shutil.rmtree(wd, ignore_errors=True)

    return {"profile": profile, "issues": issues}


def run_hypothesis_sm(profile: str, examples: int = 8, steps: int = 12, tmp: str = "/tmp/lightrag-r8"):
    from hypothesis import settings
    from hypothesis import strategies as st
    from hypothesis.stateful import RuleBasedStateMachine, invariant, rule, run_state_machine_as_test

    os.makedirs(tmp, exist_ok=True)
    POOL = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]

    class GraphSyncMachine(RuleBasedStateMachine):
        def __init__(self):
            super().__init__()
            self.loop = asyncio.new_event_loop()
            self.wd = tempfile.mkdtemp(prefix=f"r8ges-hyp-{profile}-", dir=tmp)
            self.ws = f"r8gh_{uuid.uuid4().hex[:6]}"
            self.llm = FakeLLM()
            self.rag = self.loop.run_until_complete(_make_rag(profile, self.wd, self.ws, self.llm))
            self.live: set[str] = set()
            self.removed: set[str] = set()

        def teardown(self):
            try:
                if hasattr(self.rag, "adrop"):
                    self.loop.run_until_complete(self.rag.adrop())
                self.loop.run_until_complete(self.rag.finalize_storages())
            finally:
                self.loop.close()
                shutil.rmtree(self.wd, ignore_errors=True)

        @rule(name=st.sampled_from(POOL))
        def create_entity(self, name: str):
            if name in self.live:
                return
            self.loop.run_until_complete(
                self.rag.acreate_entity(name, {"entity_type": "concept", "description": f"desc {name}", "file_path": f"{name}.txt"})
            )
            self.live.add(name)
            self.removed.discard(name)

        @rule(name=st.sampled_from(POOL), desc=st.sampled_from(["d1", "d2", "d3"]))
        def edit_desc(self, name: str, desc: str):
            if name not in self.live:
                return
            self.loop.run_until_complete(self.rag.aedit_entity(name, {"description": desc}))

        @rule(src=st.sampled_from(POOL), dst=st.sampled_from(POOL))
        def rename(self, src: str, dst: str):
            if src not in self.live or dst in self.live or src == dst:
                return
            self.loop.run_until_complete(self.rag.aedit_entity(src, {"entity_name": dst}))
            self.live.discard(src)
            self.live.add(dst)
            self.removed.add(src)
            self.removed.discard(dst)

        @rule(a=st.sampled_from(POOL), b=st.sampled_from(POOL))
        def create_rel(self, a: str, b: str):
            if a not in self.live or b not in self.live or a == b:
                return
            try:
                self.loop.run_until_complete(
                    self.rag.acreate_relation(a, b, {"description": f"{a}-{b}", "keywords": "link"})
                )
            except ValueError:
                pass

        @rule(a=st.sampled_from(POOL), b=st.sampled_from(POOL), dst_name=st.sampled_from(POOL))
        def merge(self, a: str, b: str, dst_name: str):
            if a not in self.live or b not in self.live or a == b:
                return
            self.loop.run_until_complete(self.rag.amerge_entities([a, b], dst_name))
            for s in (a, b):
                if s != dst_name:
                    self.live.discard(s)
                    self.removed.add(s)
            self.live.add(dst_name)
            self.removed.discard(dst_name)

        @rule(name=st.sampled_from(POOL))
        def delete_entity(self, name: str):
            if name not in self.live:
                return
            self.loop.run_until_complete(self.rag.adelete_by_entity(name))
            self.live.discard(name)
            self.removed.add(name)

        @invariant()
        def sync_ok(self):
            issues = self.loop.run_until_complete(check_sync_invariants(self.rag, self.removed, "invariant"))
            assert not issues, f"Sync invariant violated: {issues}"

    run_state_machine_as_test(
        GraphSyncMachine,
        settings=settings(max_examples=examples, stateful_step_count=steps, deadline=None),
    )


async def main_async(args):
    os.makedirs(args.tmp, exist_ok=True)
    return await run_deterministic_suite(args.profile, args.tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="file", choices=sorted(PROFILES))
    ap.add_argument("--hypothesis", action="store_true")
    ap.add_argument("--examples", type=int, default=8)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--tmp", default="/tmp/lightrag-r8")
    ap.add_argument("--out")
    args = ap.parse_args()
    res = asyncio.run(main_async(args))
    if args.hypothesis:
        run_hypothesis_sm(args.profile, examples=args.examples, steps=args.steps, tmp=args.tmp)
        res["hypothesis"] = "PASSED"
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
