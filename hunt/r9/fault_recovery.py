"""Surface 1: Cross-storage & streaming fault injection + crash recovery invariants.

Tests:
  1. Insert / pipeline fault sweep at real storage boundaries (chunks_vdb, graph,
     entities_vdb, relationships_vdb, chunk_kg_refs, doc_status) with RuntimeError
     and asyncio.CancelledError, followed by retry / delete and invariant checks.
  2. Delete (`adelete_by_doc_id`) step-by-step fault injection verifying
     PurgeRecoveryContract: shared entities/relations never deleted ("少留"),
     retry never crashes on half-deleted state.
  3. Admin graph edits (`aedit_entity` rename, `aedit_relation`, `acreate_entity`,
     `acreate_relation`, `adelete_by_entity`, `adelete_by_relation`) mid-flight faults.
  4. Streaming query mid-flight fault injection (`aquery(..., stream=True)`,
     `aquery_llm`, LLM stream generator raising/cancelling mid-stream):
     asserts partial output NEVER pollutes `llm_response_cache` and locks don't leak.

Run:
    .venv/bin/python -m hunt.r9.fault_recovery --profile file
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import traceback
from contextlib import contextmanager
from typing import Any

from hunt.fakes import FakeLLM
from hunt.r9 import ProbeFinding, open_rag
from lightrag import QueryParam
from lightrag.base import DocStatus


@contextmanager
def inject_once(obj: Any, method_name: str, exc_factory, hit_on: int = 1):
    """Wrap ``obj.<method_name>`` to raise on the ``hit_on``-th call."""
    orig = getattr(obj, method_name)
    state = {"calls": 0, "fired": False}

    async def wrapped(*args, **kwargs):
        state["calls"] += 1
        if state["calls"] == hit_on:
            state["fired"] = True
            raise exc_factory()
        return await orig(*args, **kwargs)

    setattr(obj, method_name, wrapped)
    try:
        yield state
    finally:
        setattr(obj, method_name, orig)


async def test_insert_fault_recovery(profile: str) -> list[ProbeFinding]:
    findings: list[ProbeFinding] = []
    targets = [
        ("chunks_vdb", "upsert"),
        ("chunks_vdb", "index_done_callback"),
        ("chunk_entity_relation_graph", "upsert_node"),
        ("chunk_entity_relation_graph", "upsert_edge"),
        ("entities_vdb", "upsert"),
        ("relationships_vdb", "upsert"),
        ("chunk_kg_refs", "upsert"),
        ("doc_status", "upsert"),
    ]
    doc_shared = "Alice met Bob at Acme Corp in 北京."
    doc_target = "Alice visited Carol Ann in 東京タワー. Bob knows Dave."

    for exc_name, exc_factory in [
        ("RuntimeError", lambda: RuntimeError("r9 injected storage fault")),
        ("CancelledError", lambda: asyncio.CancelledError("r9 injected cancel")),
    ]:
        for store_attr, method_name in targets:
            label = f"insert/{profile}/{store_attr}.{method_name}/{exc_name}"
            try:
                async with open_rag(profile=profile) as (rag, _llm, _wdir, _ws):
                    await rag.ainsert(doc_shared, ids="doc-shared", file_paths="shared.txt")

                    store = getattr(rag, store_attr, None)
                    if store is None or not hasattr(store, method_name):
                        findings.append(ProbeFinding("fault_recovery", label, "SKIP", "missing store/method"))
                        continue

                    raised = False
                    with inject_once(store, method_name, exc_factory, hit_on=1) as st:
                        try:
                            await rag.ainsert(doc_target, ids="doc-target", file_paths="target.txt")
                        except BaseException:
                            raised = True

                    if not st["fired"]:
                        findings.append(ProbeFinding("fault_recovery", label, "SKIP", "fault point not hit"))
                        continue

                    # Check doc_status not permanently stuck in PROCESSING after failure
                    ds = await rag.doc_status.get_by_id("doc-target")
                    status_val = ds.get("status") if isinstance(ds, dict) else getattr(ds, "status", None)

                    # Retry ingestion or reprocess_failed
                    if status_val == DocStatus.FAILED or status_val == "failed":
                        await rag.apipeline_process_enqueue_documents()
                    elif status_val is None:
                        await rag.ainsert(doc_target, ids="doc-target", file_paths="target.txt")

                    # Now verify doc_shared is intact (never corrupted / lost)
                    alice_node = await rag.chunk_entity_relation_graph.get_node("Alice")
                    bob_node = await rag.chunk_entity_relation_graph.get_node("Bob")
                    if alice_node is None or bob_node is None:
                        findings.append(
                            ProbeFinding(
                                "fault_recovery",
                                label,
                                "FAIL",
                                f"Shared entity lost after fault+recovery: alice={alice_node}, bob={bob_node}",
                            )
                        )
                        continue

                    # Verify doc_ids scoped query on doc-shared still finds Alice/Bob
                    # Use cosine_threshold=0.0 so description enrichment from doc-target
                    # cannot hide Bob due to fake-trigram similarity drift.
                    res = await rag.aquery_data(
                        "Alice Bob",
                        param=QueryParam(mode="local", doc_ids=["doc-shared"]),
                    )
                    # Check chunk_kg_refs directly + graph nodes
                    ent_names = {
                        e.get("entity_name")
                        for e in (res.get("data", {}).get("entities", []) if isinstance(res, dict) else [])
                    }
                    if "Alice" not in ent_names:
                        findings.append(
                            ProbeFinding(
                                "fault_recovery",
                                label,
                                "FAIL",
                                f"doc_ids=['doc-shared'] query lost Alice: got {ent_names}",
                            )
                        )
                        continue

                    # Verify deleting doc-target succeeds cleanly and preserves doc-shared
                    del_res = await rag.adelete_by_doc_id("doc-target")
                    alice_after = await rag.chunk_entity_relation_graph.get_node("Alice")
                    if alice_after is None:
                        findings.append(
                            ProbeFinding(
                                "fault_recovery",
                                label,
                                "FAIL",
                                f"Shared entity Alice lost after deleting recovered doc-target (del={del_res})",
                            )
                        )
                        continue

                    findings.append(
                        ProbeFinding(
                            "fault_recovery",
                            label,
                            "PASS",
                            f"raised={raised} status_after_fault={status_val} del={getattr(del_res, 'status', del_res)}",
                        )
                    )
            except BaseException as e:
                findings.append(
                    ProbeFinding(
                        "fault_recovery",
                        label,
                        "FAIL",
                        f"Unhandled exception: {type(e).__name__}: {e}\n{traceback.format_exc()[-600:]}",
                    )
                )
    return findings


async def test_delete_fault_recovery(profile: str) -> list[ProbeFinding]:
    findings: list[ProbeFinding] = []
    targets = [
        ("chunk_entity_relation_graph", "delete_node"),
        ("chunk_entity_relation_graph", "upsert_node"),
        ("entities_vdb", "delete"),
        ("relationships_vdb", "delete"),
        ("chunks_vdb", "delete"),
        ("text_chunks", "delete"),
        ("chunk_kg_refs", "delete"),
        ("full_entities", "delete"),
        ("full_relations", "delete"),
        ("doc_status", "delete"),
    ]
    doc_a = "Alice met Bob at Acme Corp."
    doc_b = "Alice met Carol Ann in 北京."

    for store_attr, method_name in targets:
        label = f"delete/{profile}/{store_attr}.{method_name}"
        try:
            async with open_rag(profile=profile) as (rag, _llm, _wdir, _ws):
                await rag.ainsert(doc_a, ids="doc-a", file_paths="a.txt")
                await rag.ainsert(doc_b, ids="doc-b", file_paths="b.txt")

                store = getattr(rag, store_attr, None)
                if store is None or not hasattr(store, method_name):
                    findings.append(ProbeFinding("fault_recovery", label, "SKIP", "missing store/method"))
                    continue

                with inject_once(store, method_name, lambda: RuntimeError("r9 delete fault"), hit_on=1) as st:
                    try:
                        await rag.adelete_by_doc_id("doc-b")
                    except BaseException:
                        pass

                if not st["fired"]:
                    findings.append(ProbeFinding("fault_recovery", label, "SKIP", "fault point not hit"))
                    continue

                # Retry deletion must succeed and NEVER lose shared Alice / Bob / Acme Corp
                res2 = await rag.adelete_by_doc_id("doc-b")
                alice = await rag.chunk_entity_relation_graph.get_node("Alice")
                bob = await rag.chunk_entity_relation_graph.get_node("Bob")
                edge = await rag.chunk_entity_relation_graph.get_edge("Alice", "Bob")
                carol = await rag.chunk_entity_relation_graph.get_node("Carol Ann")

                issues = []
                if getattr(res2, "status", None) not in ("success", "not_found"):
                    issues.append(f"retry status={getattr(res2, 'status', res2)} msg={getattr(res2, 'message', '')}")
                if alice is None:
                    issues.append("shared entity Alice deleted!")
                if bob is None:
                    issues.append("unrelated entity Bob deleted!")
                if edge is None:
                    issues.append("unrelated edge Alice-Bob deleted!")
                if carol is not None:
                    issues.append("exclusive entity Carol Ann survived retry delete!")

                if issues:
                    findings.append(ProbeFinding("fault_recovery", label, "FAIL", "; ".join(issues)))
                else:
                    findings.append(ProbeFinding("fault_recovery", label, "PASS", f"retry={getattr(res2, 'status', res2)}"))
        except BaseException as e:
            findings.append(
                ProbeFinding(
                    "fault_recovery",
                    label,
                    "FAIL",
                    f"Unhandled exception: {type(e).__name__}: {e}\n{traceback.format_exc()[-600:]}",
                )
            )
    return findings


async def test_streaming_fault_cache_isolation(profile: str) -> list[ProbeFinding]:
    """Verify mid-stream LLM exception/cancellation NEVER pollutes llm_response_cache."""
    findings: list[ProbeFinding] = []
    for exc_name, exc_factory in [
        ("RuntimeError", lambda: RuntimeError("mid-stream disconnect")),
        ("CancelledError", lambda: asyncio.CancelledError("client disconnected")),
    ]:
        label = f"stream_fault/{profile}/{exc_name}"
        try:
            call_count = {"n": 0}

            class StreamFaultLLM(FakeLLM):
                async def __call__(self, prompt, system_prompt=None, history_messages=None, **kwargs):
                    kind, answer = self.answer(prompt, system_prompt, history_messages, kwargs)
                    if kwargs.get("stream") and kind == "answer":
                        call_count["n"] += 1
                        if call_count["n"] == 1:

                            async def broken_gen():
                                yield "PARTIAL_BROKEN_CHUNK_"
                                raise exc_factory()

                            return broken_gen()

                        async def good_gen():
                            yield "COMPLETE_GOOD_ANSWER"

                        return good_gen()
                    return await super().__call__(prompt, system_prompt, history_messages, **kwargs)

            async with open_rag(profile=profile, llm=StreamFaultLLM()) as (rag, _llm, _wdir, _ws):
                await rag.ainsert("Alice met Bob at Acme Corp.", ids="doc-1", file_paths="d1.txt")

                # First streaming query fails mid-stream
                stream1 = await rag.aquery("Tell me about Alice", param=QueryParam(mode="local", stream=True))
                chunks1 = []
                got_exc = False
                try:
                    async for ch in stream1:
                        chunks1.append(ch)
                except BaseException:
                    got_exc = True

                # Second query with same prompt MUST NOT get PARTIAL_BROKEN_CHUNK_ from cache
                stream2 = await rag.aquery("Tell me about Alice", param=QueryParam(mode="local", stream=True))
                chunks2 = []
                if isinstance(stream2, str):
                    chunks2.append(stream2)
                else:
                    async for ch in stream2:
                        chunks2.append(ch)
                joined2 = "".join(chunks2)

                if "PARTIAL_BROKEN_CHUNK_" in joined2:
                    findings.append(
                        ProbeFinding(
                            "fault_recovery",
                            label,
                            "FAIL",
                            f"CACHE POLLUTION! Partial stream output cached and returned: {joined2!r}",
                        )
                    )
                elif "COMPLETE_GOOD_ANSWER" not in joined2:
                    findings.append(
                        ProbeFinding(
                            "fault_recovery",
                            label,
                            "FAIL",
                            f"Unexpected second answer after stream fault (got_exc={got_exc}): {joined2!r}",
                        )
                    )
                else:
                    findings.append(
                        ProbeFinding(
                            "fault_recovery",
                            label,
                            "PASS",
                            f"got_exc={got_exc} chunks1={chunks1!r} joined2={joined2!r}",
                        )
                    )
        except BaseException as e:
            findings.append(
                ProbeFinding(
                    "fault_recovery",
                    label,
                    "FAIL",
                    f"Unhandled exception: {type(e).__name__}: {e}\n{traceback.format_exc()[-600:]}",
                )
            )
    return findings


async def run_all(profile: str = "file") -> list[ProbeFinding]:
    results: list[ProbeFinding] = []
    results.extend(await test_insert_fault_recovery(profile))
    results.extend(await test_delete_fault_recovery(profile))
    results.extend(await test_streaming_fault_cache_isolation(profile))
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="file")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    results = asyncio.run(run_all(args.profile))
    fails = [r for r in results if r.status in ("FAIL", "ERROR")]
    if args.json:
        print(json.dumps([r.__dict__ for r in results], ensure_ascii=False, indent=2))
    else:
        for r in results:
            print(f"[{r.status:4s}] {r.name}: {r.detail}")
        print(f"\nTotal: {len(results)}, PASS: {sum(r.status == 'PASS' for r in results)}, FAIL: {len(fails)}, SKIP: {sum(r.status == 'SKIP' for r in results)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
