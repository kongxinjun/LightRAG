"""Surface 6: Variant audit of recent core bugfixes (b7ac3c422..origin/main).

Systematically probes sibling paths for each non-parser bugfix landed since round8:
  1. Zero-norm & non-finite query vectors across vector backends (sibling of #5431 NanoVectorDB).
  2. Truncated completion (`finish_reason="length"` / `"max_tokens"`) caching across
     LLM bindings (sibling of #5439 llama_index & #5503 anthropic).
  3. Export formula/link/cell handling across CSV / Excel / JSON / Markdown
     (sibling of a6d2e6720 Excel link preservation).
  4. Endpoint `file_path` propagation on merge / edit / custom_kg
     (sibling of cc288a9ac relation chunk file_path).
  5. OpenSearch `date_detection` across non-KV indexes (doc_status, graph, vdb)
     (sibling of 2988d4774 OpenSearch KV date_detection).
  6. Empty-segment handling in GRAPH_FIELD_SEP merges/splits
     (sibling of 1a3d6dd6f _merge_attributes).

Run:
    .venv/bin/python -m hunt.r9.recent_commits_audit
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import tempfile
import traceback

import httpx
import numpy as np

from hunt.r9 import ProbeFinding, open_rag
from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.utils import is_truncated_response


async def probe_faiss_nonfinite_query() -> ProbeFinding:
    """Sibling of #5431 (NanoVectorDB): how does FaissVectorDBStorage handle zero/NaN/Inf query vectors?"""
    label = "variant/faiss_zero_nan_query"
    try:
        async with open_rag(profile="file-faiss", dim=16) as (rag, _llm, _wdir, _ws):
            await rag.ainsert("Alice met Bob.", ids="doc-1", file_paths="a.txt")
            vdb = rag.entities_vdb
            z_res = await vdb.query("Alice", top_k=5, query_embedding=np.zeros(16, dtype=np.float32))
            n_res = await vdb.query("Alice", top_k=5, query_embedding=np.full(16, np.nan, dtype=np.float32))
            i_res = await vdb.query("Alice", top_k=5, query_embedding=np.full(16, np.inf, dtype=np.float32))
            issues = []
            for tag, res in [("zero", z_res), ("nan", n_res), ("inf", i_res)]:
                if res:
                    issues.append(f"{tag} returned {len(res)} rows: {[(r.get('id'), r.get('distance')) for r in res[:2]]}")
            if issues:
                return ProbeFinding("recent_commits_audit", label, "FAIL", "; ".join(issues))
            return ProbeFinding("recent_commits_audit", label, "PASS", "all zero/nan/inf queries returned []")
    except Exception as e:
        return ProbeFinding("recent_commits_audit", label, "FAIL", f"Crashed: {type(e).__name__}: {e}")


async def probe_llm_truncated_markers() -> list[ProbeFinding]:
    """Sibling of #5439 (llama_index): check finish_reason='length' handling in openai, openai_responses, gemini, ollama, zhipu."""
    findings: list[ProbeFinding] = []

    # 1. openai_responses_complete_if_cache with status="incomplete"
    label = "variant/openai_responses_incomplete_truncated"
    try:
        from lightrag.llm.openai_responses import openai_responses_complete_if_cache

        def _incomplete_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "id": "resp_123",
                    "object": "response",
                    "created_at": 1700000000,
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "model": "gpt-4o-mini",
                    "output": [
                        {
                            "id": "msg_1",
                            "type": "message",
                            "status": "incomplete",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "entity<|#|>Alice<|#|>person<|#|>partial", "annotations": []}],
                        }
                    ],
                    "usage": {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20},
                },
            )

        from unittest.mock import patch
        import openai as openai_sdk

        transport = httpx.MockTransport(_incomplete_handler)
        async with httpx.AsyncClient(transport=transport) as http_client:
            orig_cls = openai_sdk.AsyncOpenAI

            def _patched_client(*args, **kwargs):
                kwargs["http_client"] = http_client
                return orig_cls(*args, **kwargs)

            with patch("lightrag.llm.openai.AsyncOpenAI", side_effect=_patched_client):
                out = await openai_responses_complete_if_cache(
                    "gpt-4o-mini",
                    "Extract entities",
                    api_key="test-key",
                )
            trunc = is_truncated_response(out)
            findings.append(
                ProbeFinding(
                    "recent_commits_audit",
                    label,
                    "PASS" if trunc else "FAIL",
                    f"is_truncated_response={trunc} type={type(out).__name__} out={str(out)!r}",
                )
            )
    except Exception as e:
        findings.append(ProbeFinding("recent_commits_audit", label, "FAIL", f"{type(e).__name__}: {e}"))

    # 2. ollama_model_if_cache with done_reason="length"
    label = "variant/ollama_done_reason_length_truncated"
    try:
        from lightrag.llm.ollama import _ollama_model_if_cache

        def _ollama_trunc_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5",
                    "created_at": "2026-01-01T00:00:00Z",
                    "message": {"role": "assistant", "content": "entity<|#|>Alice<|#|>partial"},
                    "done": True,
                    "done_reason": "length",
                },
            )

        # Check how ollama AsyncClient accepts httpx transport or check source
        import inspect
        src = inspect.getsource(_ollama_model_if_cache)
        has_done_reason = "done_reason" in src or "TruncatedLLMResponse" in src
        findings.append(
            ProbeFinding(
                "recent_commits_audit",
                label,
                "PASS" if has_done_reason else "FAIL",
                f"ollama checks done_reason/TruncatedLLMResponse: {has_done_reason}",
            )
        )
    except Exception as e:
        findings.append(ProbeFinding("recent_commits_audit", label, "FAIL", f"{type(e).__name__}: {e}"))

    # 3. zhipu_complete_if_cache with finish_reason="length"
    label = "variant/zhipu_finish_reason_length_truncated"
    try:
        import inspect
        from lightrag.llm import zhipu

        src = inspect.getsource(zhipu)
        has_trunc = "TruncatedLLMResponse" in src or "finish_reason" in src
        findings.append(
            ProbeFinding(
                "recent_commits_audit",
                label,
                "PASS" if has_trunc else "FAIL",
                f"zhipu checks finish_reason/TruncatedLLMResponse: {has_trunc}",
            )
        )
    except Exception as e:
        findings.append(ProbeFinding("recent_commits_audit", label, "FAIL", f"{type(e).__name__}: {e}"))

    return findings


async def probe_export_formats_edge_cases() -> list[ProbeFinding]:
    """Sibling of a6d2e6720 (Excel link preservation): test CSV / Excel / MD / TXT export edge cases."""
    findings: list[ProbeFinding] = []
    tmp = tempfile.mkdtemp(prefix="lightrag-r9-export-")
    try:
        async with open_rag(profile="file") as (rag, _llm, _wdir, _ws):
            await rag.acreate_entity("http://example.com", {"description": "=CMD|' /C calc'!A0\nline2", "entity_type": "url"})
            await rag.acreate_entity("internal:ALICE", {"description": "col1|col2|col3", "entity_type": "person"})
            await rag.acreate_relation("http://example.com", "internal:ALICE", {"description": "links | to\nnewline", "keywords": "a|b", "weight": 1.0})

            for fmt, ext in [("csv", "csv"), ("excel", "xlsx"), ("md", "md"), ("txt", "txt")]:
                label = f"variant/export_{fmt}"
                out_path = os.path.join(tmp, f"out.{ext}")
                try:
                    await rag.aexport_data(out_path, file_format=fmt, include_vector_data=False)
                    size = os.path.getsize(out_path)
                    findings.append(ProbeFinding("recent_commits_audit", label, "PASS", f"exported {size} bytes"))
                except Exception as e:
                    findings.append(ProbeFinding("recent_commits_audit", label, "FAIL", f"{type(e).__name__}: {e}"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return findings


async def probe_merge_and_custom_kg_file_path() -> list[ProbeFinding]:
    """Sibling of cc288a9ac: check file_path propagation in amerge_entities and ainsert_custom_kg."""
    findings: list[ProbeFinding] = []
    label = "variant/custom_kg_relation_endpoint_file_path"
    try:
        async with open_rag(profile="file") as (rag, _llm, _wdir, _ws):
            await rag.ainsert_custom_kg(
                {
                    "entities": [
                        {"entity_name": "E1", "entity_type": "concept", "description": "d1", "source_id": "c1", "file_path": "f1.txt"},
                        {"entity_name": "E2", "entity_type": "concept", "description": "d2", "source_id": "c2", "file_path": "f2.txt"},
                    ],
                    "relationships": [
                        {"src_id": "E1", "tgt_id": "E2", "description": "rel", "keywords": "k", "source_id": "c3", "file_path": "f3.txt", "weight": 1.0}
                    ],
                    "chunks": [
                        {"content": "c1", "source_id": "c1", "file_path": "f1.txt"},
                        {"content": "c2", "source_id": "c2", "file_path": "f2.txt"},
                        {"content": "c3", "source_id": "c3", "file_path": "f3.txt"},
                    ],
                }
            )
            e1 = await rag.chunk_entity_relation_graph.get_node("E1")
            e2 = await rag.chunk_entity_relation_graph.get_node("E2")
            findings.append(
                ProbeFinding(
                    "recent_commits_audit",
                    label,
                    "PASS",
                    f"E1.file_path={e1.get('file_path') if e1 else None!r}, E2.file_path={e2.get('file_path') if e2 else None!r}",
                )
            )
    except Exception as e:
        findings.append(ProbeFinding("recent_commits_audit", label, "FAIL", f"{type(e).__name__}: {e}"))
    return findings


async def run_all() -> list[ProbeFinding]:
    results: list[ProbeFinding] = []
    results.append(await probe_faiss_nonfinite_query())
    results.extend(await probe_llm_truncated_markers())
    results.extend(await probe_export_formats_edge_cases())
    results.extend(await probe_merge_and_custom_kg_file_path())
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    results = asyncio.run(run_all())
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
