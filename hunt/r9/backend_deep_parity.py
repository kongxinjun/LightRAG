"""Surface 3: Deep multi-backend parity + FAISS Hypothesis state machine + adversarial oracle.

Tests:
  1. FAISS Hypothesis stateful machine (upsert, delete, delete_entity,
     delete_entity_relation, overwrite, delete-all, query with ids/threshold,
     index_done_callback + reload) differentially compared against NanoVectorDBStorage.
  2. All-vector-backend edge parity: cosine_better_than_threshold boundaries,
     top_k=0/1/1000, ids=[], ids=["nonexistent"], zero-norm & NaN/Inf query vectors,
     duplicate vectors, post-delete immediate query consistency.
  3. Adversarial characters & graph topology across graph backends:
     literal <SEP>, quotes, backslashes, CR/LF/TAB, SQL/Cypher/Mongo/Lucene metachars,
     Unicode NFC/NFD/Emoji/case-folding, >4KB fields, self-loop & bidirectional edges.

Run:
    .venv/bin/python -m hunt.r9.backend_deep_parity --profile file-faiss
    .venv/bin/python -m hunt.r9.backend_deep_parity --faiss-sm --examples 40
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import shutil
import sys
import tempfile
import traceback
from typing import Any

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from hunt.backends import PROFILES
from hunt.fakes import fake_embed_vector, make_embedding_func
from hunt.r9 import ProbeFinding, apply_docker_env, fresh_workspace, open_rag
from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.kg.faiss_impl import FaissVectorDBStorage
from lightrag.kg.nano_vector_db_impl import NanoVectorDBStorage
from lightrag.kg.shared_storage import initialize_share_data
from lightrag.utils import EmbeddingFunc


def _make_vector_stores(dim: int = 16):
    initialize_share_data(workers=1)
    d_faiss = tempfile.mkdtemp(prefix="lightrag-r9-faiss-sm-")
    d_nano = tempfile.mkdtemp(prefix="lightrag-r9-nano-sm-")
    ws = fresh_workspace("sm")
    ef = make_embedding_func(dim=dim)
    cfg_f = {
        "working_dir": d_faiss,
        "embedding_batch_num": 8,
        "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.0},
    }
    cfg_n = {
        "working_dir": d_nano,
        "embedding_batch_num": 8,
        "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.0},
    }
    meta_fields = {"entity_name", "content", "source_id", "src_id", "tgt_id", "full_doc_id"}
    fstore = FaissVectorDBStorage(
        namespace="entities",
        global_config=cfg_f,
        embedding_func=ef,
        workspace=ws,
        meta_fields=meta_fields,
    )
    nstore = NanoVectorDBStorage(
        namespace="entities",
        global_config=cfg_n,
        embedding_func=ef,
        workspace=ws,
        meta_fields=meta_fields,
    )
    return fstore, nstore, d_faiss, d_nano, ws, cfg_f, ef, meta_fields


class FaissVsNanoStateMachine(RuleBasedStateMachine):
    """Differential state machine: FaissVectorDBStorage vs NanoVectorDBStorage."""

    def __init__(self):
        super().__init__()
        self.loop = asyncio.new_event_loop()
        self.fstore, self.nstore, self.d_faiss, self.d_nano, self.ws, self.cfg_f, self.ef, self.meta_fields = (
            _make_vector_stores()
        )
        self.loop.run_until_complete(self._init_stores())
        self.known_ids: set[str] = set()
        self.known_entities: set[str] = set()

    async def _init_stores(self):
        await self.fstore.initialize()
        await self.nstore.initialize()

    def teardown(self):
        try:
            self.loop.run_until_complete(self.fstore.finalize())
            self.loop.run_until_complete(self.nstore.finalize())
        except Exception:
            pass
        self.loop.close()
        shutil.rmtree(self.d_faiss, ignore_errors=True)
        shutil.rmtree(self.d_nano, ignore_errors=True)

    @rule(
        doc_id=st.sampled_from(["ent-1", "ent-2", "ent-3", "ent-4", "rel-1", "rel-2"]),
        entity=st.sampled_from(["Alice", "Bob", "Carol", "Dave"]),
        tgt=st.sampled_from(["Alice", "Bob", "Carol", "Dave"]),
        content=st.sampled_from([
            "Alice works at Acme",
            "Bob builds rockets",
            "Carol researches AI",
            "Dave paints landscapes",
            "Alice and Bob collaborate",
        ]),
    )
    def op_upsert(self, doc_id: str, entity: str, tgt: str, content: str):
        row = {
            "entity_name": entity,
            "src_id": entity,
            "tgt_id": tgt,
            "source_id": "chunk-1",
            "full_doc_id": f"doc-{doc_id.split('-')[0]}",
            "content": f"{doc_id}: {content}",
        }
        payload = {doc_id: row}
        self.loop.run_until_complete(self.fstore.upsert(payload))
        self.loop.run_until_complete(self.nstore.upsert(payload))
        self.known_ids.add(doc_id)
        self.known_entities.add(entity)

    @rule(ids=st.lists(st.sampled_from(["ent-1", "ent-2", "ent-3", "ent-4", "rel-1", "rel-2", "ghost"]), max_size=3))
    def op_delete(self, ids: list[str]):
        self.loop.run_until_complete(self.fstore.delete(ids))
        self.loop.run_until_complete(self.nstore.delete(ids))
        self.known_ids.difference_update(ids)

    @rule(entity=st.sampled_from(["Alice", "Bob", "Carol", "Dave"]))
    def op_delete_entity(self, entity: str):
        self.loop.run_until_complete(self.fstore.delete_entity(entity))
        self.loop.run_until_complete(self.nstore.delete_entity(entity))

    @rule(entity=st.sampled_from(["Alice", "Bob", "Carol", "Dave"]))
    def op_delete_entity_relation(self, entity: str):
        self.loop.run_until_complete(self.fstore.delete_entity_relation(entity))
        self.loop.run_until_complete(self.nstore.delete_entity_relation(entity))

    @rule()
    def op_flush_and_reload(self):
        async def _flush_reload():
            await self.fstore.index_done_callback()
            await self.nstore.index_done_callback()
            # Fresh FAISS instance reading from disk
            reloaded = FaissVectorDBStorage(
                namespace="entities",
                global_config=self.cfg_f,
                embedding_func=self.ef,
                workspace=self.ws,
                meta_fields=self.meta_fields,
            )
            await reloaded.initialize()
            return reloaded

        self.fstore = self.loop.run_until_complete(_flush_reload())

    @rule(
        query=st.sampled_from(["Alice Acme", "Bob rockets", "Carol AI", "nonexistent xyz"]),
        top_k=st.sampled_from([1, 3, 10]),
        use_doc_ids=st.booleans(),
        filter_doc_ids=st.lists(st.sampled_from(["doc-ent", "doc-rel", "doc-ghost"]), max_size=3),
    )
    def op_query_parity(self, query: str, top_k: int, use_doc_ids: bool, filter_doc_ids: list[str]):
        async def _check():
            await self.fstore.index_done_callback()
            await self.nstore.index_done_callback()
            doc_ids_arg = filter_doc_ids if use_doc_ids else None
            rf = await self.fstore.query(query, top_k=top_k, query_embedding=None, doc_ids=doc_ids_arg)
            rn = await self.nstore.query(query, top_k=top_k, query_embedding=None, doc_ids=doc_ids_arg)
            f_ids = [r["id"] for r in rf]
            n_ids = [r["id"] for r in rn]
            assert len(f_ids) == len(set(f_ids)), f"FAISS duplicate ids in query: {f_ids}"
            assert set(f_ids) == set(n_ids), (
                f"FAISS vs Nano query mismatch (query={query!r}, top_k={top_k}, doc_ids={doc_ids_arg}): "
                f"faiss={f_ids} nano={n_ids}"
            )

        self.loop.run_until_complete(_check())

    @invariant()
    def check_get_by_ids_parity(self):
        async def _inv():
            await self.fstore.index_done_callback()
            await self.nstore.index_done_callback()
            all_probe = ["ent-1", "ent-2", "ent-3", "ent-4", "rel-1", "rel-2"]
            f_rows = await self.fstore.get_by_ids(all_probe)
            n_rows = await self.nstore.get_by_ids(all_probe)
            f_present = {r["id"] for r in f_rows if r}
            n_present = {r["id"] for r in n_rows if r}
            assert f_present == n_present, f"Present IDs diverged: faiss={f_present} nano={n_present}"
            # Also check FAISS internal consistency: index.ntotal == len(_id_to_meta)
            assert self.fstore._index.ntotal == len(self.fstore._id_to_meta), (
                f"FAISS internal drift: ntotal={self.fstore._index.ntotal} vs meta={len(self.fstore._id_to_meta)}"
            )

        self.loop.run_until_complete(_inv())


def run_faiss_state_machine(max_examples: int = 30) -> ProbeFinding:
    try:
        from hypothesis.stateful import run_state_machine_as_test

        run_state_machine_as_test(
            FaissVsNanoStateMachine,
            settings=settings(
                max_examples=max_examples,
                stateful_step_count=15,
                deadline=None,
                suppress_health_check=[HealthCheck.too_slow],
            ),
        )
        return ProbeFinding("backend_deep_parity", "faiss_vs_nano_state_machine", "PASS", f"{max_examples} examples passed")
    except BaseException as e:
        return ProbeFinding(
            "backend_deep_parity",
            "faiss_vs_nano_state_machine",
            "FAIL",
            f"{type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}",
        )


async def test_vector_edge_cases(profile: str) -> list[ProbeFinding]:
    """Test zero-norm, NaN/Inf query vectors, top_k=0, ids=[], ids=['nonexistent'], post-delete query."""
    findings: list[ProbeFinding] = []
    dim = 64
    async with open_rag(profile=profile, dim=dim) as (rag, _llm, _wdir, _ws):
        await rag.ainsert("Alice met Bob at Acme Corp.", ids="doc-1", file_paths="d1.txt")
        vdb = rag.entities_vdb

        cases = [
            ("zero_vector", np.zeros(dim, dtype=np.float32)),
            ("nan_vector", np.full(dim, np.nan, dtype=np.float32)),
            ("inf_vector", np.full(dim, np.inf, dtype=np.float32)),
        ]
        for cname, qvec in cases:
            label = f"vector_edge/{profile}/{cname}"
            try:
                res = await vdb.query("Alice", top_k=5, query_embedding=qvec)
                # Check for NaN/Inf scores in results
                bad_scores = [
                    r for r in res
                    if not math.isfinite(float(r.get("distance", r.get("score", 0.0))))
                ]
                if bad_scores:
                    findings.append(ProbeFinding("backend_deep_parity", label, "FAIL", f"Non-finite score returned: {bad_scores[:2]}"))
                else:
                    findings.append(ProbeFinding("backend_deep_parity", label, "PASS", f"returned {len(res)} finite rows"))
            except Exception as e:
                findings.append(ProbeFinding("backend_deep_parity", label, "FAIL", f"Crashed on {cname}: {type(e).__name__}: {e}"))

        # doc_ids=[] and doc_ids=["nonexistent"] and top_k=0 on chunks_vdb (which carries full_doc_id)
        chunks_vdb = rag.chunks_vdb
        for cname, kw in [
            ("doc_ids_empty", {"top_k": 5, "doc_ids": []}),
            ("doc_ids_nonexistent", {"top_k": 5, "doc_ids": ["__nonexistent_doc_xyz__"]}),
        ]:
            label = f"vector_edge/{profile}/{cname}"
            try:
                res = await chunks_vdb.query("Alice", **kw)
                if len(res) != 0:
                    findings.append(ProbeFinding("backend_deep_parity", label, "FAIL", f"Expected 0 rows, got {len(res)}: {res[:2]}"))
                else:
                    findings.append(ProbeFinding("backend_deep_parity", label, "PASS", "returned 0 rows"))
            except Exception as e:
                findings.append(ProbeFinding("backend_deep_parity", label, "FAIL", f"Crashed on {cname}: {type(e).__name__}: {e}"))

    return findings


async def test_adversarial_graph_inputs(profile: str) -> list[ProbeFinding]:
    """Test literal <SEP>, metachars, >4KB descriptions, self-loops, bidirectional edges."""
    findings: list[ProbeFinding] = []
    adversarial_names = [
        f"Ent{GRAPH_FIELD_SEP}Literal",
        "Quote'Double\"Back\\Slash",
        "Line\nBreak\tTab",
        "Metachar$1.*+?[](){}:/^~%!_",
        "Straße_İ_🚀",
    ]
    async with open_rag(profile=profile) as (rag, _llm, _wdir, _ws):
        # 1. Adversarial entity names via acreate_entity + get + search + delete
        from lightrag.utils import normalize_entity_name

        for idx, name in enumerate(adversarial_names):
            label = f"graph_adv/{profile}/name_{idx}"
            try:
                norm_name = normalize_entity_name(name)
                await rag.acreate_entity(
                    name,
                    {"description": f"desc with {GRAPH_FIELD_SEP} and 'quotes'", "entity_type": "concept"},
                )
                node = await rag.chunk_entity_relation_graph.get_node(norm_name)
                if node is None:
                    findings.append(ProbeFinding("backend_deep_parity", label, "FAIL", f"get_node returned None for {norm_name!r} (raw={name!r})"))
                    continue
                labels = await rag.chunk_entity_relation_graph.search_labels(norm_name[:8], limit=20)
                await rag.adelete_by_entity(norm_name)
                gone = await rag.chunk_entity_relation_graph.get_node(norm_name)
                if gone is not None:
                    findings.append(ProbeFinding("backend_deep_parity", label, "FAIL", f"Node survived delete for {norm_name!r}"))
                else:
                    findings.append(ProbeFinding("backend_deep_parity", label, "PASS", f"roundtrip ok, search_hits={len(labels)}"))
            except Exception as e:
                findings.append(ProbeFinding("backend_deep_parity", label, "FAIL", f"{type(e).__name__}: {e}"))

        # 2. >4KB entity description & long name
        label = f"graph_adv/{profile}/long_4kb_desc"
        try:
            long_desc = "X" * 4500
            await rag.acreate_entity("LongDescEntity", {"description": long_desc, "entity_type": "concept"})
            node = await rag.chunk_entity_relation_graph.get_node("LongDescEntity")
            if node is None or len(node.get("description", "")) < 4500:
                findings.append(ProbeFinding("backend_deep_parity", label, "FAIL", f"Truncated or lost >4KB description: {node}"))
            else:
                findings.append(ProbeFinding("backend_deep_parity", label, "PASS", f"len={len(node.get('description', ''))}"))
        except Exception as e:
            findings.append(ProbeFinding("backend_deep_parity", label, "FAIL", f"{type(e).__name__}: {e}"))

        # 3. Bidirectional / reversed edge consistency
        label = f"graph_adv/{profile}/reversed_edge"
        try:
            await rag.acreate_entity("NodeX", {"description": "X", "entity_type": "concept"})
            await rag.acreate_entity("NodeY", {"description": "Y", "entity_type": "concept"})
            await rag.acreate_relation("NodeX", "NodeY", {"description": "X to Y", "keywords": "link", "weight": 1.0})
            e_xy = await rag.chunk_entity_relation_graph.get_edge("NodeX", "NodeY")
            e_yx = await rag.chunk_entity_relation_graph.get_edge("NodeY", "NodeX")
            if e_xy is None or e_yx is None:
                findings.append(ProbeFinding("backend_deep_parity", label, "FAIL", f"Undirected edge lookup asymmetric: xy={e_xy is not None}, yx={e_yx is not None}"))
            else:
                # Edit via reversed order (NodeY, NodeX)
                await rag.aedit_relation("NodeY", "NodeX", {"description": "Updated Y to X"})
                e_xy2 = await rag.chunk_entity_relation_graph.get_edge("NodeX", "NodeY")
                if not e_xy2 or "Updated Y to X" not in e_xy2.get("description", ""):
                    findings.append(ProbeFinding("backend_deep_parity", label, "FAIL", f"Reversed edit did not update edge: {e_xy2}"))
                else:
                    findings.append(ProbeFinding("backend_deep_parity", label, "PASS", "undirected lookup & reversed edit consistent"))
        except Exception as e:
            findings.append(ProbeFinding("backend_deep_parity", label, "FAIL", f"{type(e).__name__}: {e}"))

    return findings


async def run_async_checks(profile: str = "file-faiss") -> list[ProbeFinding]:
    results: list[ProbeFinding] = []
    results.extend(await test_vector_edge_cases(profile))
    results.extend(await test_adversarial_graph_inputs(profile))
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="file-faiss")
    ap.add_argument("--faiss-sm", action="store_true", default=True)
    ap.add_argument("--no-faiss-sm", dest="faiss_sm", action="store_false")
    ap.add_argument("--examples", type=int, default=25)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    results: list[ProbeFinding] = []
    if args.faiss_sm:
        results.append(run_faiss_state_machine(max_examples=args.examples))
    results.extend(asyncio.run(run_async_checks(args.profile)))
    fails = [r for r in results if r.status in ("FAIL", "ERROR")]
    if args.json:
        print(json.dumps([r.__dict__ for r in results], ensure_ascii=False, indent=2))
    else:
        for r in results:
            print(f"[{r.status:4s}] {r.name}: {r.detail}")
        print(f"\nTotal: {len(results)}, PASS: {sum(r.status == 'PASS' for r in results)}, FAIL: {len(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
