"""Round 9 deep bug-hunting harness for LightRAG.

Six new fine-grained test surfaces:
  1. fault_recovery.py        - Cross-storage & streaming fault injection + recovery invariants
  2. api_mcp_client.py        - Live server API / Ollama / Auth / Workspace / CLI Client / MCP matrix
  3. backend_deep_parity.py   - FAISS Hypothesis state machine + all-vector & 7-graph adversarial parity
  4. query_rerank_oracle.py   - Rerank HTTP oracle, citations invariant, token budgets, LLM/embed bindings
  5. concurrency_multiprocess.py - Real multi-process duplicate ingest, mixed R/W/D, cold-start races
  6. recent_commits_audit.py  - Variant audit of b7ac3c422..origin/main core bugfixes
"""

from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from hunt.backends import DOCKER_ENV, PROFILES
from hunt.fakes import FakeLLM, make_embedding_func


@dataclass
class ProbeFinding:
    surface: str
    name: str
    status: str  # "PASS" | "FAIL" | "ERROR" | "SKIP"
    detail: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def apply_docker_env(profile: str) -> None:
    if profile not in ("file", "file-faiss"):
        for k, v in DOCKER_ENV.items():
            os.environ.setdefault(k, v)


def fresh_workspace(prefix: str = "r9") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@asynccontextmanager
async def open_rag(
    profile: str = "file",
    workspace: str | None = None,
    working_dir: str | None = None,
    llm: FakeLLM | None = None,
    dim: int = 64,
    extra_kwargs: dict[str, Any] | None = None,
    cleanup_dir: bool = True,
):
    """Create, initialize, yield, and finalize a LightRAG instance."""
    from lightrag import LightRAG
    from lightrag.kg.shared_storage import initialize_pipeline_status

    apply_docker_env(profile)
    storage_cfg = dict(PROFILES[profile])
    ws = workspace or fresh_workspace(f"r9_{profile.replace('-', '_')}")
    owns_dir = working_dir is None
    wdir = working_dir or tempfile.mkdtemp(prefix=f"lightrag-r9-{profile}-")
    fake_llm = llm or FakeLLM()
    embed_func = make_embedding_func(dim=dim)

    kwargs: dict[str, Any] = dict(
        working_dir=wdir,
        workspace=ws,
        llm_model_func=fake_llm,
        llm_model_name="fake-llm",
        embedding_func=embed_func,
        chunk_token_size=64,
        chunk_overlap_token_size=10,
        enable_llm_cache=True,
        enable_llm_cache_for_entity_extract=True,
        **storage_cfg,
    )
    if extra_kwargs:
        kwargs.update(extra_kwargs)

    rag = LightRAG(**kwargs)
    await rag.initialize_storages()
    await initialize_pipeline_status(workspace=ws)
    try:
        yield rag, fake_llm, wdir, ws
    finally:
        try:
            await rag.finalize_storages()
        except Exception:
            pass
        if owns_dir and cleanup_dir and os.path.exists(wdir):
            shutil.rmtree(wdir, ignore_errors=True)
