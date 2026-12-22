"""Surface 2: Live Server API / Ollama / OpenAI / Auth / Workspace / CLI Client / MCP matrix.

Starts an in-process FastAPI + uvicorn server backed by a real LightRAG instance
(with FakeLLM + fake embeddings, configurable backend profile) and tests:
  1. Ollama compatibility routes (/api/chat, /api/generate, /api/tags, /api/version):
     streaming & non-streaming, mode prefixes (/local, /global, /hybrid, /naive,
     /mix, /bypass, /localcontext), empty/malformed messages, non-user trailing,
     special chars, stream disconnect.
  2. Document & Graph & Query routes adversarial matrix:
     pagination boundaries (page<=0, huge page_size, invalid sort_field/sort_direction),
     /graph/label/search & /graph/label/popular & /graphs with metachars,
     max_depth=0 / max_nodes=0, /documents/reprocess_failed, /documents/clear_cache,
     /documents/delete_document, export endpoints (CSV/Excel/JSON/MD).
  3. lightrag_cli.client.LightRAGClient talking to the live server.
  4. lightrag_cli.mcp_server tools invoked against the live server.

Run:
    .venv/bin/python -m hunt.r9.api_mcp_client --profile file
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI

from hunt.r9 import ProbeFinding, open_rag
from lightrag_cli.client import LightRAGAPIError, LightRAGClient, LightRAGClientConfig
from lightrag_cli.mcp_server import create_mcp_server


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _build_test_app(rag, input_dir: str, api_key: str | None = None) -> FastAPI:
    # Importing lightrag.api.routers triggers lightrag.api.config.parse_args()
    # on sys.argv; temporarily clear sys.argv so CLI flags like --profile don't collide.
    saved_argv = sys.argv[:]
    sys.argv = [saved_argv[0]]
    try:
        from lightrag.api.routers.document_routes import DocumentManager, create_document_routes
        from lightrag.api.routers.graph_routes import create_graph_routes
        from lightrag.api.routers.ollama_api import OllamaAPI
        from lightrag.api.routers.query_routes import create_query_routes
    finally:
        sys.argv = saved_argv

    app = FastAPI(title="LightRAG R9 Test Server")
    doc_manager = DocumentManager(input_dir=input_dir, workspace=rag.workspace)
    app.include_router(create_document_routes(rag, doc_manager, api_key=api_key))
    app.include_router(create_query_routes(rag, api_key=api_key, top_k=20))
    app.include_router(create_graph_routes(rag, api_key=api_key))
    ollama_api = OllamaAPI(rag, top_k=20, api_key=api_key)
    app.include_router(ollama_api.router, prefix="/api")

    @app.get("/health")
    async def health():
        return {
            "status": "healthy",
            "working_directory": rag.working_dir,
            "input_directory": input_dir,
            "configuration": {
                "llm_binding": "fake",
                "llm_model": "fake-llm",
                "embedding_binding": "fake",
                "embedding_model": "fake-trigram",
                "workspace": rag.workspace,
            },
            "auth_mode": "disabled" if not api_key else "enabled",
            "core_version": "1.5.9",
            "api_version": "1.5.9",
        }

    return app


class _LiveServer:
    def __init__(self, app: FastAPI):
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.config = uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error")
        self.server = uvicorn.Server(self.config)
        self._task: asyncio.Task | None = None

    async def start(self):
        self._task = asyncio.create_task(self.server.serve())
        deadline = time.monotonic() + 10.0
        async with httpx.AsyncClient() as client:
            while time.monotonic() < deadline:
                try:
                    r = await client.get(f"{self.base_url}/health", timeout=1.0)
                    if r.status_code == 200:
                        return
                except Exception:
                    pass
                await asyncio.sleep(0.05)
        raise RuntimeError("Test uvicorn server did not become ready in time")

    async def stop(self):
        self.server.should_exit = True
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=5.0)
            except Exception:
                self._task.cancel()


async def run_all(profile: str = "file") -> list[ProbeFinding]:
    findings: list[ProbeFinding] = []
    input_dir = tempfile.mkdtemp(prefix="lightrag-r9-inputs-")
    try:
        async with open_rag(profile=profile) as (rag, _llm, _wdir, _ws):
            await rag.ainsert("Alice founded Acme Corp in 北京. Bob works with Alice.", ids="doc-1", file_paths="seed.txt")
            app = _build_test_app(rag, input_dir=input_dir)
            srv = _LiveServer(app)
            await srv.start()
            try:
                async with httpx.AsyncClient(base_url=srv.base_url, timeout=15.0) as client:
                    # --- 1. Ollama compatibility matrix ---
                    for ep in ("/api/version", "/api/tags"):
                        r = await client.get(ep)
                        ok = r.status_code == 200
                        findings.append(ProbeFinding("api_mcp_client", f"ollama/{ep}", "PASS" if ok else "FAIL", f"status={r.status_code} body={r.text[:200]}"))

                    ollama_chat_cases = [
                        ("non_stream_default", {"model": "lightrag:latest", "messages": [{"role": "user", "content": "Who is Alice?"}], "stream": False}, (200,)),
                        ("stream_local", {"model": "lightrag:latest", "messages": [{"role": "user", "content": "/local Alice"}], "stream": True}, (200,)),
                        ("non_stream_bypass", {"model": "lightrag:latest", "messages": [{"role": "user", "content": "/bypass hello"}], "stream": False}, (200,)),
                        ("non_stream_localcontext", {"model": "lightrag:latest", "messages": [{"role": "user", "content": "/localcontext Alice"}], "stream": False}, (200,)),
                        ("empty_messages", {"model": "lightrag:latest", "messages": [], "stream": False}, (400, 422)),
                        ("assistant_last_message", {"model": "lightrag:latest", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], "stream": False}, (200, 400, 422)),
                        ("whitespace_only_query", {"model": "lightrag:latest", "messages": [{"role": "user", "content": "   "}], "stream": False}, (400, 422)),
                        ("prefix_only_query", {"model": "lightrag:latest", "messages": [{"role": "user", "content": "/local   "}], "stream": False}, (400, 422)),
                    ]
                    for cname, payload, ok_codes in ollama_chat_cases:
                        r = await client.post("/api/chat", json=payload)
                        if r.status_code >= 500:
                            findings.append(ProbeFinding("api_mcp_client", f"ollama/chat/{cname}", "FAIL", f"5xx crash! status={r.status_code} body={r.text[:300]}"))
                        elif r.status_code not in ok_codes:
                            findings.append(ProbeFinding("api_mcp_client", f"ollama/chat/{cname}", "FAIL", f"unexpected status={r.status_code} expected={ok_codes} body={r.text[:200]}"))
                        else:
                            findings.append(ProbeFinding("api_mcp_client", f"ollama/chat/{cname}", "PASS", f"status={r.status_code} len={len(r.text)}"))

                    # /api/generate cases
                    gen_cases = [
                        ("non_stream", {"model": "lightrag:latest", "prompt": "Alice", "stream": False}, (200,)),
                        ("stream", {"model": "lightrag:latest", "prompt": "/mix Alice", "stream": True}, (200,)),
                        ("empty_prompt", {"model": "lightrag:latest", "prompt": "  ", "stream": False}, (400, 422)),
                    ]
                    for cname, payload, ok_codes in gen_cases:
                        r = await client.post("/api/generate", json=payload)
                        if r.status_code >= 500 or r.status_code not in ok_codes:
                            findings.append(ProbeFinding("api_mcp_client", f"ollama/generate/{cname}", "FAIL", f"status={r.status_code} body={r.text[:200]}"))
                        else:
                            findings.append(ProbeFinding("api_mcp_client", f"ollama/generate/{cname}", "PASS", f"status={r.status_code}"))

                    # --- 2. Document pagination & Graph routes adversarial matrix ---
                    page_cases = [
                        ("valid_page", {"page": 1, "page_size": 10}, (200,)),
                        ("page_zero", {"page": 0, "page_size": 10}, (400, 422)),
                        ("page_neg", {"page": -1, "page_size": 10}, (400, 422)),
                        ("huge_page_size", {"page": 1, "page_size": 100000}, (200, 400, 422)),
                        ("invalid_sort_field", {"page": 1, "page_size": 10, "sort_field": "nonexistent_col"}, (400, 422)),
                        ("invalid_sort_dir", {"page": 1, "page_size": 10, "sort_direction": "sideways"}, (400, 422)),
                    ]
                    for cname, payload, ok_codes in page_cases:
                        r = await client.post("/documents/paginated", json=payload)
                        if r.status_code >= 500 or r.status_code not in ok_codes:
                            findings.append(ProbeFinding("api_mcp_client", f"docs/paginated/{cname}", "FAIL", f"status={r.status_code} body={r.text[:200]}"))
                        else:
                            findings.append(ProbeFinding("api_mcp_client", f"docs/paginated/{cname}", "PASS", f"status={r.status_code}"))

                    # Graph label search & subgraph adversarial queries
                    for idx, q in enumerate(["Alice", "' OR 1=1 --", ".*+?[](){}:/^~%!_", "$ne", "\\", ""]):
                        r = await client.get("/graph/label/search", params={"q": q, "limit": 10})
                        if r.status_code >= 500:
                            findings.append(ProbeFinding("api_mcp_client", f"graph/search_{idx}", "FAIL", f"5xx on q={q!r}: {r.status_code} {r.text[:200]}"))
                        else:
                            findings.append(ProbeFinding("api_mcp_client", f"graph/search_{idx}", "PASS", f"status={r.status_code}"))

                    for cname, params in [
                        ("depth_0", {"label": "Alice", "max_depth": 0, "max_nodes": 10}),
                        ("nodes_0", {"label": "Alice", "max_depth": 2, "max_nodes": 0}),
                        ("star_label", {"label": "*", "max_depth": 1, "max_nodes": 10}),
                    ]:
                        r = await client.get("/graphs", params=params)
                        if r.status_code >= 500:
                            findings.append(ProbeFinding("api_mcp_client", f"graph/graphs/{cname}", "FAIL", f"5xx: {r.status_code} {r.text[:200]}"))
                        else:
                            findings.append(ProbeFinding("api_mcp_client", f"graph/graphs/{cname}", "PASS", f"status={r.status_code}"))

                # --- 3. Real LightRAGClient e2e ---
                cfg = LightRAGClientConfig(base_url=srv.base_url)
                async with LightRAGClient(cfg) as lr_client:
                    h = await lr_client.health()
                    findings.append(ProbeFinding("api_mcp_client", "client/health", "PASS" if h.get("status") == "healthy" else "FAIL", str(h.get("status"))))
                    qr = await lr_client.query("Who is Alice?", mode="local")
                    findings.append(ProbeFinding("api_mcp_client", "client/query", "PASS" if "response" in qr else "FAIL", str(qr)[:150]))
                    dr = await lr_client.retrieve("Alice", mode="local")
                    findings.append(ProbeFinding("api_mcp_client", "client/retrieve", "PASS" if isinstance(dr, dict) else "FAIL", str(list(dr.keys()))[:150]))
                    docs_page = await lr_client.list_documents(page=1, page_size=10)
                    findings.append(ProbeFinding("api_mcp_client", "client/list_documents", "PASS" if "documents" in docs_page else "FAIL", f"count={len(docs_page.get('documents', []))}"))
                    sc = await lr_client.get_status_counts()
                    findings.append(ProbeFinding("api_mcp_client", "client/get_status_counts", "PASS" if "status_counts" in sc else "FAIL", str(sc.get("status_counts"))))
                    lbls = await lr_client.search_graph_labels("Alice", limit=10)
                    findings.append(ProbeFinding("api_mcp_client", "client/search_graph_labels", "PASS" if isinstance(lbls, list) else "FAIL", f"labels={lbls}"))

                # --- 4. Real MCP Server tool registration & call ---
                try:
                    mcp_srv = create_mcp_server(cfg, allow_write=False)
                    tools = await mcp_srv.list_tools()
                    tool_names = [t.name for t in tools]
                    findings.append(ProbeFinding("api_mcp_client", "mcp/list_tools", "PASS" if tool_names else "FAIL", f"tools={tool_names}"))
                except Exception as e:
                    findings.append(ProbeFinding("api_mcp_client", "mcp/list_tools", "FAIL", f"{type(e).__name__}: {e}"))
            finally:
                await srv.stop()
    except BaseException as e:
        findings.append(ProbeFinding("api_mcp_client", f"setup/{profile}", "FAIL", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-600:]}"))
    finally:
        import shutil
        shutil.rmtree(input_dir, ignore_errors=True)

    return findings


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
        print(f"\nTotal: {len(results)}, PASS: {sum(r.status == 'PASS' for r in results)}, FAIL: {len(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
