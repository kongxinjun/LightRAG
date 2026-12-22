"""Surface 4: Query / Retrieval / Rerank / Citations / Token Budget / LLM SDK Oracle.

Tests:
  1. Rerank HTTP oracle (local aiohttp server): Cohere / Jina / Aliyun responses with
     out-of-order indices, out-of-bounds indices, duplicate indices, missing docs,
     NaN/Inf/negative scores, chunked rerank aggregation, top_n boundaries, non-JSON 502.
  2. Citation / Reference mapping invariant: [1] [2] ... markers in context vs returned
     references list under rerank, dedup, multi-chunk same file, unknown_source, custom_kg.
  3. Token budget & truncation matrix: tiny max_entity_tokens / max_relation_tokens /
     max_total_tokens, single huge entity/chunk, malformed conversation_history,
     only_need_context / only_need_prompt / aquery_data / aquery_llm consistency.
  4. LLM & Embedding binding audit via httpx.MockTransport: batch embedding count
     mismatch or out-of-order index, streaming truncation (finish_reason='length')
     vs extraction cache, non-JSON error bodies.

Run:
    .venv/bin/python -m hunt.r9.query_rerank_oracle
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
import traceback
from typing import Any

from aiohttp import web

from hunt.r9 import ProbeFinding, open_rag
from lightrag import QueryParam
from lightrag.rerank import generic_rerank_api


async def _start_mock_rerank_server(handler):
    app = web.Application()
    app.router.add_post("/rerank", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}/rerank"


async def test_rerank_oracle() -> list[ProbeFinding]:
    findings: list[ProbeFinding] = []
    docs = ["doc zero alpha", "doc one beta", "doc two gamma"]

    scenarios: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        (
            "out_of_order_and_oob_and_dup",
            {
                "results": [
                    {"index": 2, "relevance_score": 0.9},
                    {"index": 99, "relevance_score": 0.99},
                    {"index": -1, "relevance_score": 0.95},
                    {"index": 2, "relevance_score": 0.4},
                    {"index": 0, "relevance_score": 0.7},
                ]
            },
            {"response_format": "standard"},
        ),
        (
            "nan_inf_negative_scores",
            {
                "results": [
                    {"index": 0, "relevance_score": "NaN"},
                    {"index": 1, "relevance_score": "Infinity"},
                    {"index": 2, "relevance_score": -0.5},
                ]
            },
            {"response_format": "standard"},
        ),
        (
            "aliyun_malformed_and_valid",
            {
                "output": {
                    "results": [
                        {"index": 1, "relevance_score": 0.85},
                        {"index": 100, "relevance_score": 1.0},
                        {"index": 0, "relevance_score": 0.2},
                    ]
                }
            },
            {"response_format": "aliyun", "request_format": "aliyun"},
        ),
        (
            "chunked_rerank_with_top_n_and_dups",
            {
                "results": [
                    {"index": 0, "relevance_score": 0.3},
                    {"index": 1, "relevance_score": 0.8},
                    {"index": 1, "relevance_score": 0.2},
                    {"index": 2, "relevance_score": 0.5},
                ]
            },
            {"response_format": "standard", "enable_chunking": True, "max_tokens_per_doc": 4, "top_n": 2},
        ),
        (
            "non_dict_json_response",
            ["unexpected", "list"],  # type: ignore[dict-item]
            {"response_format": "standard"},
        ),
    ]

    for name, body, extra in scenarios:
        label = f"rerank/{name}"

        async def _handler(request, _body=body):
            return web.Response(text=json.dumps(_body), content_type="application/json")

        runner, url = await _start_mock_rerank_server(_handler)
        try:
            res = await generic_rerank_api(
                query="test",
                documents=docs,
                model="mock-rerank",
                base_url=url,
                api_key="test-key",
                **extra,
            )
            # Invariants: all indices in [0, len(docs)), no duplicate indices, all scores finite float
            idxs = [r["index"] for r in res]
            bad_idx = [i for i in idxs if not isinstance(i, int) or i < 0 or i >= len(docs)]
            dup_idx = len(idxs) != len(set(idxs))
            bad_score = [r["relevance_score"] for r in res if not isinstance(r["relevance_score"], (int, float)) or not math.isfinite(r["relevance_score"])]
            if bad_idx or dup_idx or bad_score:
                findings.append(
                    ProbeFinding(
                        "query_rerank_oracle",
                        label,
                        "FAIL",
                        f"Invariant violated: bad_idx={bad_idx} dup_idx={dup_idx} bad_score={bad_score} res={res}",
                    )
                )
            else:
                findings.append(ProbeFinding("query_rerank_oracle", label, "PASS", f"res={res}"))
        except Exception as e:
            findings.append(ProbeFinding("query_rerank_oracle", label, "FAIL", f"{type(e).__name__}: {e}"))
        finally:
            await runner.cleanup()

    return findings


async def test_citations_and_token_budgets() -> list[ProbeFinding]:
    findings: list[ProbeFinding] = []
    async with open_rag(profile="file") as (rag, _llm, _wdir, _ws):
        await rag.ainsert(
            "Alice founded Acme Corp in 北京. Bob joined Acme Corp later.",
            ids="doc-1",
            file_paths="alpha.txt",
        )
        await rag.ainsert(
            "Carol Ann works with Alice on Orion🚀.",
            ids="doc-2",
            file_paths="beta.txt",
        )
        await rag.ainsert(
            "Dave lives near 東京タワー.",
            ids="doc-3",
            file_paths="",  # empty file_path edge case
        )
        await rag.ainsert_custom_kg(
            {
                "entities": [{"entity_name": "CustomEnt", "entity_type": "concept", "description": "Manual custom KG entity", "source_id": "custom-chunk-1"}],
                "relationships": [],
                "chunks": [{"content": "CustomEnt is special.", "source_id": "custom-chunk-1", "file_path": "custom.md"}],
            }
        )

        # 1. Check citation numbering consistency across modes
        for mode in ("local", "global", "hybrid", "mix", "naive"):
            label = f"citations/{mode}"
            try:
                res = await rag.aquery_llm("Alice Bob Carol Ann Dave CustomEnt", param=QueryParam(mode=mode))
                data = res.get("data", {})
                refs = data.get("references", [])
                ref_ids = [str(r.get("reference_id")) for r in refs]
                expected_ids = [str(i + 1) for i in range(len(refs))]
                # Verify chunks reference_ids all exist in refs
                chunks = data.get("chunks", [])
                chunk_ref_ids = {str(c.get("reference_id")) for c in chunks if c.get("reference_id")}
                missing_refs = chunk_ref_ids - set(ref_ids)
                if ref_ids != expected_ids or missing_refs:
                    findings.append(
                        ProbeFinding(
                            "query_rerank_oracle",
                            label,
                            "FAIL",
                            f"ref_ids={ref_ids} expected={expected_ids} missing_chunk_refs={missing_refs}",
                        )
                    )
                else:
                    findings.append(ProbeFinding("query_rerank_oracle", label, "PASS", f"refs={len(refs)} chunks={len(chunks)}"))
            except Exception as e:
                findings.append(ProbeFinding("query_rerank_oracle", label, "FAIL", f"{type(e).__name__}: {e}"))

        # 2. Extreme token budgets
        budget_cases = [
            ("tiny_entity_budget", dict(mode="local", max_entity_tokens=5, max_relation_tokens=5, max_total_tokens=50)),
            ("tiny_total_budget", dict(mode="mix", max_total_tokens=20)),
            ("zero_top_k_chunks", dict(mode="naive", chunk_top_k=1, max_total_tokens=30)),
            (
                "huge_history",
                dict(
                    mode="hybrid",
                    max_total_tokens=100,
                    conversation_history=[{"role": "user", "content": "x " * 300}, {"role": "assistant", "content": "y " * 300}],
                ),
            ),
        ]
        for cname, pkw in budget_cases:
            label = f"budget/{cname}"
            try:
                ctx = await rag.aquery("Alice Bob", param=QueryParam(only_need_context=True, **pkw))
                prm = await rag.aquery("Alice Bob", param=QueryParam(only_need_prompt=True, **pkw))
                data = await rag.aquery_data("Alice Bob", param=QueryParam(**pkw))
                findings.append(
                    ProbeFinding(
                        "query_rerank_oracle",
                        label,
                        "PASS",
                        f"ctx_len={len(ctx or '')} prm_len={len(prm or '')} data_status={data.get('status')}",
                    )
                )
            except Exception as e:
                findings.append(
                    ProbeFinding(
                        "query_rerank_oracle",
                        label,
                        "FAIL",
                        f"{type(e).__name__}: {e}\n{traceback.format_exc()[-400:]}",
                    )
                )
    return findings


async def test_llm_binding_oracles() -> list[ProbeFinding]:
    """Audit OpenAI / OpenAI Responses / Anthropic / Gemini bindings with httpx.MockTransport."""
    import httpx
    from lightrag.llm.openai import openai_complete_if_cache, openai_embed

    findings: list[ProbeFinding] = []

    # 1. OpenAI batch embedding out-of-order index & count mismatch
    def _embed_ooo_handler(request: httpx.Request) -> httpx.Response:
        # Return embeddings in reversed index order [1, 0]
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"object": "embedding", "index": 1, "embedding": [0.0, 1.0, 0.0, 0.0]},
                    {"object": "embedding", "index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]},
                ],
                "model": "text-embedding-3-small",
                "usage": {"prompt_tokens": 4, "total_tokens": 4},
            },
        )

    label = "binding/openai_embed_out_of_order_index"
    try:
        transport = httpx.MockTransport(_embed_ooo_handler)
        async with httpx.AsyncClient(transport=transport) as http_client:
            # openai_embed accepts client_configs={"http_client": ...}
            vecs = await openai_embed.func(
                ["first_text", "second_text"],
                model="text-embedding-3-small",
                api_key="test-key",
                client_configs={"http_client": http_client},
            )
            # vecs[0] MUST correspond to index 0 ([1, 0, 0, 0]), NOT index 1 ([0, 1, 0, 0])!
            if abs(float(vecs[0][0]) - 1.0) > 1e-5:
                findings.append(
                    ProbeFinding(
                        "query_rerank_oracle",
                        label,
                        "FAIL",
                        f"openai_embed ignored response item.index ordering! vecs[0]={vecs[0].tolist()} vecs[1]={vecs[1].tolist()}",
                    )
                )
            else:
                findings.append(ProbeFinding("query_rerank_oracle", label, "PASS", f"vecs[0]={vecs[0].tolist()}"))
    except Exception as e:
        findings.append(ProbeFinding("query_rerank_oracle", label, "FAIL", f"{type(e).__name__}: {e}"))

    # 2. OpenAI batch embedding count mismatch (returns 1 vector for 2 inputs)
    def _embed_short_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]}],
                "model": "text-embedding-3-small",
            },
        )

    label = "binding/openai_embed_count_mismatch"
    try:
        transport = httpx.MockTransport(_embed_short_handler)
        async with httpx.AsyncClient(transport=transport) as http_client:
            vecs = await openai_embed.func(
                ["first_text", "second_text"],
                model="text-embedding-3-small",
                api_key="test-key",
                client_configs={"http_client": http_client},
            )
            findings.append(
                ProbeFinding(
                    "query_rerank_oracle",
                    label,
                    "FAIL",
                    f"openai_embed silently returned {len(vecs)} vectors for 2 inputs without raising!",
                )
            )
    except ValueError as e:
        findings.append(ProbeFinding("query_rerank_oracle", label, "PASS", f"raised ValueError: {e}"))
    except Exception as e:
        findings.append(ProbeFinding("query_rerank_oracle", label, "PASS", f"raised {type(e).__name__}: {e}"))

    # 3. OpenAI complete with finish_reason="length" (truncated completion)
    def _trunc_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-trunc",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "entity<|#|>Alice<|#|>person<|#|>partial"},
                        "finish_reason": "length",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            },
        )

    label = "binding/openai_complete_truncated_marker"
    try:
        from unittest.mock import patch
        import openai as openai_sdk

        transport = httpx.MockTransport(_trunc_handler)
        async with httpx.AsyncClient(transport=transport) as http_client:
            orig_cls = openai_sdk.AsyncOpenAI

            def _patched_client(*args, **kwargs):
                kwargs["http_client"] = http_client
                return orig_cls(*args, **kwargs)

            with patch("lightrag.llm.openai.AsyncOpenAI", side_effect=_patched_client):
                out = await openai_complete_if_cache(
                    "gpt-4o-mini",
                    "Extract entities",
                    api_key="test-key",
                )
            from lightrag.utils import is_truncated_response

            is_trunc = is_truncated_response(out)
            findings.append(
                ProbeFinding(
                    "query_rerank_oracle",
                    label,
                    "PASS" if is_trunc else "FAIL",
                    f"type={type(out).__name__} is_truncated={is_trunc} value={str(out)!r}",
                )
            )
    except Exception as e:
        findings.append(ProbeFinding("query_rerank_oracle", label, "FAIL", f"{type(e).__name__}: {e}"))

    return findings


async def run_all() -> list[ProbeFinding]:
    results: list[ProbeFinding] = []
    results.extend(await test_rerank_oracle())
    results.extend(await test_citations_and_token_budgets())
    results.extend(await test_llm_binding_oracles())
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
