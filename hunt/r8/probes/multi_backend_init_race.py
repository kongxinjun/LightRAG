"""Multi-process concurrent cold-start probe across Mongo, OpenSearch, Neo4j, Memgraph.

Simulates ``lightrag-gunicorn --workers 4`` starting 4 worker processes against
the SAME fresh workspace simultaneously.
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

from hunt.backends import DOCKER_ENV, PROFILES


async def _worker(profile: str, ws: str, workdir: str):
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
        return np.stack([fake_embed_vector(t, 64) for t in texts])

    storages = dict(PROFILES[profile])
    # For neo4j/memgraph, keep KV on PG or Redis so config_storage isn't fighting over Json working_dir lock
    if storages["kv_storage"] == "JsonKVStorage":
        storages["kv_storage"] = "PGKVStorage"
        storages["doc_status_storage"] = "PGDocStatusStorage"
        storages["vector_storage"] = "PGVectorStorage"

    rag = LightRAG(
        working_dir=workdir,
        workspace=ws,
        llm_model_func=FakeLLM(),
        embedding_func=EmbeddingFunc(
            embedding_dim=64, max_token_size=8192, func=_embed, model_name="fake-trigram"
        ),
        tokenizer=Tokenizer("gpt-4o-mini", _Tik()),
        **storages,
    )
    try:
        await rag.initialize_storages()
        print(json.dumps({"status": "OK", "profile": profile, "ws": ws}))
    except Exception as e:
        print(json.dumps({"status": "FAIL", "profile": profile, "ws": ws, "exc": type(e).__name__, "err": str(e)[:300]}))
    finally:
        try:
            await rag.finalize_storages()
        except Exception:
            pass


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        asyncio.run(_worker(sys.argv[2], sys.argv[3], sys.argv[4]))
        return

    tmp = "/tmp/lightrag-r8"
    os.makedirs(tmp, exist_ok=True)
    for profile in ("mongo", "opensearch", "memgraph", "pg-table"):
        ws = f"mp_{profile.replace('-', '_')}_{uuid.uuid4().hex[:5]}"
        wds = [tempfile.mkdtemp(prefix=f"r8mp-{profile}-{i}-", dir=tmp) for i in range(4)]
        try:
            procs = [
                subprocess.Popen(
                    [sys.executable, "-m", "hunt.r8.probes.multi_backend_init_race", "--worker", profile, ws, wds[i]],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for i in range(4)
            ]
            print(f"=== {profile} (ws={ws}) ===")
            for i, p in enumerate(procs):
                out, err = p.communicate(timeout=90)
                lines = [l for l in out.splitlines() if l.startswith("{")]
                print(f"  w{i}:", lines[-1] if lines else err[-250:])
        finally:
            for wd in wds:
                shutil.rmtree(wd, ignore_errors=True)


if __name__ == "__main__":
    main()
