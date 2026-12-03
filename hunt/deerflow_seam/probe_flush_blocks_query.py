"""Observation repro: a NanoVectorDB flush holds _storage_lock while it embeds,
so query() on the same namespace waits for every pending embedding batch.

    .venv/bin/python hunt/deerflow_seam/probe_flush_blocks_query.py [--pending 200] [--batch 10] [--delay 1.5]

The embedding function sleeps ``--delay`` seconds per call and is limited to one
concurrent call (EMBEDDING_FUNC_MAX_ASYNC=1, what operators set for
rate-limited providers). ``--pending`` rows are upserted, then
``index_done_callback`` (the flush) runs while a query is issued 0.2 s later.
Prints the query latency next to the flush duration. The contract
(docs/design/FileBackedSnapshotContract.md, *Deferred-embedding protocol*)
chooses embedding inside the lock on purpose; this only measures its cost for
readers such as DeerFlow's 30 s /query/data client.
"""

import argparse
import asyncio
import tempfile
import time

import numpy as np

from lightrag.kg.nano_vector_db_impl import NanoVectorDBStorage
from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data
from lightrag.utils import EmbeddingFunc

DIM = 8


async def main(pending: int, batch: int, delay: float) -> None:
    initialize_share_data()
    gate = asyncio.Semaphore(1)

    async def embed(texts, **kwargs):
        async with gate:
            await asyncio.sleep(delay)
        return np.array([np.full(DIM, (abs(hash(t)) % 97) + 1, dtype=np.float32) for t in texts])

    with tempfile.TemporaryDirectory() as tmp:
        store = NanoVectorDBStorage(
            namespace="chunks",
            workspace="ws",
            global_config={"working_dir": tmp, "embedding_batch_num": batch, "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.0}},
            embedding_func=EmbeddingFunc(embedding_dim=DIM, max_token_size=512, func=embed),
            meta_fields={"content"},
        )
        await store.initialize()
        await store.upsert({"seed": {"content": "seed row"}})
        await store.index_done_callback()
        await store.upsert({f"row-{i}": {"content": f"row {i}"} for i in range(pending)})
        t0 = time.monotonic()
        flush = asyncio.create_task(store.index_done_callback())
        await asyncio.sleep(0.2)
        q0 = time.monotonic()
        await store.query("seed row", top_k=1)
        q_latency = time.monotonic() - q0
        await flush
        print({"pending_rows": pending, "batches": -(-pending // batch), "embed_delay_s": delay, "flush_s": round(time.monotonic() - t0, 2), "query_latency_s": round(q_latency, 2)})
        await store.finalize()
    finalize_share_data()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pending", type=int, default=200)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--delay", type=float, default=1.5)
    a = ap.parse_args()
    asyncio.run(main(a.pending, a.batch, a.delay))
