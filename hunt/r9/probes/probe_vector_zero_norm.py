"""Minimal repro: OpenSearchVectorDBStorage and MongoVectorDBStorage crash on zero-norm query vectors."""

from __future__ import annotations

import asyncio
import sys
import numpy as np

from hunt.r9 import open_rag


async def _check_profile(profile: str, wait_mongo_ready: bool = False) -> bool:
    async with open_rag(profile=profile, dim=64) as (rag, _llm, _wdir, _ws):
        await rag.ainsert("Alice met Bob at Acme Corp.", ids="doc-1", file_paths="a.txt")
        if wait_mongo_ready:
            for _ in range(25):
                try:
                    await rag.entities_vdb.query("Alice", top_k=5)
                    break
                except Exception as e:
                    if "INITIAL_SYNC" in str(e) or "NOT_STARTED" in str(e):
                        await asyncio.sleep(1)
                    else:
                        raise
        try:
            res = await rag.entities_vdb.query("Alice", top_k=5, query_embedding=np.zeros(64, dtype=np.float32))
            print(f"[PASS] {profile:20s} zero_vector returned {res}")
            return True
        except Exception as e:
            print(f"[FAIL] {profile:20s} zero_vector CRASHED: {type(e).__name__}: {e}")
            return False


async def main() -> int:
    failures = 0
    for profile, wait_ready in [
        ("file", False),
        ("file-faiss", False),
        ("pg", False),
        ("neo4j-redis-qdrant", False),
        ("opensearch", False),
        ("mongo", True),
    ]:
        ok = await _check_profile(profile, wait_mongo_ready=wait_ready)
        if not ok:
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
