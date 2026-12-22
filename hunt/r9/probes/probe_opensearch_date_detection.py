"""Minimal repro: OpenSearch date_detection bricks DocStatus / Graph / VDB indexes."""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import tempfile
import uuid

from hunt.backends import DOCKER_ENV, PROFILES
from hunt.fakes import FakeLLM, make_embedding_func
from lightrag import LightRAG
from lightrag.kg.shared_storage import initialize_pipeline_status


async def main() -> int:
    for k, v in DOCKER_ENV.items():
        os.environ.setdefault(k, v)
    wdir = tempfile.mkdtemp(prefix="lightrag-r9-osdate-")
    ws = f"r9date_{uuid.uuid4().hex[:8]}"
    rag = LightRAG(
        working_dir=wdir,
        workspace=ws,
        llm_model_func=FakeLLM(),
        llm_model_name="fake-llm",
        embedding_func=make_embedding_func(64),
        **PROFILES["opensearch"],
    )
    await rag.initialize_storages()
    await initialize_pipeline_status(workspace=ws)
    failures = 0
    try:
        # 1. DocStatus: first doc has date-like content_summary -> bricks workspace!
        try:
            await rag.ainsert("2024-01-15", ids="doc-date-1", file_paths="2024-01-15")
            await rag.ainsert("Alice met Bob at Acme Corp.", ids="doc-norm-2", file_paths="normal.txt")
            print("[PASS] DocStatus date_detection")
        except Exception as e:
            failures += 1
            print(f"[FAIL] DocStatus date_detection: {type(e).__name__}: {e}")

        # 2. VectorDB: unmapped meta_field or content with date string
        try:
            await rag.entities_vdb.upsert(
                {"ent-date": {"content": "2024-01-15", "entity_name": "2024-01-15", "source_id": "2024-01-15"}}
            )
            await rag.entities_vdb.index_done_callback()
            await rag.entities_vdb.upsert(
                {"ent-norm": {"content": "Normal entity text", "entity_name": "Alice", "source_id": "chunk-1"}}
            )
            await rag.entities_vdb.index_done_callback()
            print("[PASS] VectorDB date_detection")
        except Exception as e:
            failures += 1
            print(f"[FAIL] VectorDB date_detection: {type(e).__name__}: {e}")

        # 3. Graph edges: unmapped fields (keywords, source_id, file_path) with date string
        try:
            await rag.acreate_entity("2024-01-15", {"description": "2024-01-15", "entity_type": "2024-01-15", "source_id": "2024-01-15", "file_path": "2024-01-15"})
            await rag.acreate_entity("2024-01-16", {"description": "2024-01-16", "entity_type": "2024-01-16", "source_id": "2024-01-16", "file_path": "2024-01-16"})
            await rag.acreate_relation("2024-01-15", "2024-01-16", {"description": "2024-01-15", "keywords": "2024-01-15", "source_id": "2024-01-15", "file_path": "2024-01-15", "weight": 1.0})
            await rag.acreate_entity("NormalA", {"description": "normal desc", "entity_type": "person", "source_id": "chunk-a", "file_path": "a.txt"})
            await rag.acreate_entity("NormalB", {"description": "normal desc", "entity_type": "person", "source_id": "chunk-b", "file_path": "b.txt"})
            await rag.acreate_relation("NormalA", "NormalB", {"description": "normal rel", "keywords": "works_with", "source_id": "chunk-ab", "file_path": "ab.txt", "weight": 1.0})
            print("[PASS] Graph nodes/edges date_detection")
        except Exception as e:
            failures += 1
            print(f"[FAIL] Graph nodes/edges date_detection: {type(e).__name__}: {e}")
    finally:
        await rag.finalize_storages()
        shutil.rmtree(wdir, ignore_errors=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
