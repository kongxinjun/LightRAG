"""How long is the shared internal_lock held? (Linux, multiprocess mode)

    python hunt/r6/probes/internal_lock_hold.py [WORKERS]

Builds the update-flag state of WORKERS gunicorn workers x the 13 storage
namespaces of one workspace, then times the critical sections that run under
get_internal_lock(): set_all_update_flags (every file-backed commit) and
get_all_update_flags_status (every GET /documents/pipeline_status).
"""
import asyncio
import multiprocessing as mp
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
from lightrag.kg import shared_storage as ss  # noqa: E402

NS = ["full_docs", "text_chunks", "full_entities", "full_relations", "entity_chunks", "relation_chunks",
      "entities", "relationships", "chunks", "chunk_entity_relation", "llm_response_cache", "doc_status", "config"]
W = int(sys.argv[1]) if len(sys.argv) > 1 else 3


def register():
    async def run():
        for n in NS:
            await ss.get_update_flag(n, workspace="w")
    asyncio.run(run())


async def main():
    for _ in range(W):  # one flag per worker per namespace, as each worker's storages do
        p = mp.Process(target=register)
        p.start()
        p.join()
    lock = ss._internal_lock
    orig_acquire, orig_release = lock.acquire, lock.release
    holds = []
    state = {}

    def acquire(*a, **k):
        r = orig_acquire(*a, **k)
        state["t"] = time.perf_counter()
        return r

    def release(*a, **k):
        holds.append(time.perf_counter() - state["t"])
        return orig_release(*a, **k)

    lock.acquire, lock.release = acquire, release
    for label, fn in (("set_all_update_flags", lambda: ss.set_all_update_flags("chunk_entity_relation", workspace="w")),
                      ("get_all_update_flags_status", lambda: ss.get_all_update_flags_status(workspace="w"))):
        holds.clear()
        for _ in range(200):
            await fn()
        ms = sorted(h * 1000 for h in holds)
        print(f"{label:28s} workers={W}: internal_lock held median {statistics.median(ms):.2f} ms, p95 {ms[int(len(ms)*0.95)]:.2f} ms, max {ms[-1]:.2f} ms", flush=True)


if __name__ == "__main__":
    mp.set_start_method("fork")
    ss.initialize_share_data(workers=W)
    asyncio.run(main())
    os._exit(0)
