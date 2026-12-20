"""Minimal multi-process reproducer for Qdrant concurrent collection creation race (409 Conflict).

Two (or more) LightRAG server processes serving DIFFERENT workspaces (the exact
multi-instance deployment allowed by ServerInstanceContract) share the same
model-scoped Qdrant collection (e.g. ``lightrag_vdb_entities_<model>_<dim>d``).
When they start concurrently against a fresh Qdrant server (or after an embedding
model change), both observe ``collection_exists() == False`` and call
``client.create_collection()``; the second process crashes during
``initialize_storages()`` with HTTP 409 Conflict:
``Collection '...' already exists!``.

Usage:
    python -m hunt.r8.probes.qdrant_init_race
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid

from qdrant_client import QdrantClient

from hunt.backends import DOCKER_ENV


async def _worker(ws: str, workdir: str, dim: int, model_name: str):
    import numpy as np
    import tiktoken

    from hunt.fakes import FakeLLM, fake_embed_vector
    from lightrag import LightRAG
    from lightrag.utils import EmbeddingFunc, Tokenizer

    os.environ.update(DOCKER_ENV)

    class _Tik:
        def __init__(self):
            self.e = tiktoken.encoding_for_model("gpt-4o-mini")

        def encode(self, s):
            return self.e.encode(s)

        def decode(self, t):
            return self.e.decode(t)

    async def _embed(texts, **_):
        return np.stack([fake_embed_vector(t, dim) for t in texts])

    rag = LightRAG(
        working_dir=workdir,
        workspace=ws,
        llm_model_func=FakeLLM(),
        embedding_func=EmbeddingFunc(
            embedding_dim=dim, max_token_size=8192, func=_embed, model_name=model_name
        ),
        tokenizer=Tokenizer("gpt-4o-mini", _Tik()),
        kv_storage="JsonKVStorage",
        doc_status_storage="JsonDocStatusStorage",
        graph_storage="NetworkXStorage",
        vector_storage="QdrantVectorDBStorage",
    )
    try:
        await rag.initialize_storages()
        print(json.dumps({"status": "OK", "ws": ws}))
    except Exception as e:
        print(json.dumps({"status": "FAIL", "ws": ws, "exc": type(e).__name__, "err": str(e)[:300]}))
    finally:
        try:
            await rag.finalize_storages()
        except Exception:
            pass


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        asyncio.run(_worker(sys.argv[2], sys.argv[3], 64, sys.argv[4]))
        return

    os.environ.update(DOCKER_ENV)
    model_name = f"race-model-{uuid.uuid4().hex[:6]}"
    tmp = "/tmp/lightrag-r8"
    os.makedirs(tmp, exist_ok=True)
    n = 4
    wds = [tempfile.mkdtemp(prefix=f"r8qrace-{i}-", dir=tmp) for i in range(n)]
    wss = [f"qrace_{i}_{uuid.uuid4().hex[:4]}" for i in range(n)]
    try:
        procs = [
            subprocess.Popen(
                [sys.executable, "-m", "hunt.r8.probes.qdrant_init_race", "--worker", wss[i], wds[i], model_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for i in range(n)
        ]
        for i, p in enumerate(procs):
            out, err = p.communicate(timeout=60)
            lines = [l for l in out.splitlines() if l.startswith("{")]
            print(f"worker {i} (rc={p.returncode}):", lines[-1] if lines else err[-300:])
    finally:
        client = QdrantClient(url=DOCKER_ENV["QDRANT_URL"])
        for c in client.get_collections().collections:
            if model_name.replace("-", "_") in c.name:
                client.delete_collection(c.name)
        for wd in wds:
            shutil.rmtree(wd, ignore_errors=True)


if __name__ == "__main__":
    main()
