"""Minimal repro: PostgreSQL cold-start CREATE INDEX CONCURRENTLY deadlock across processes."""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
import traceback
import uuid

from hunt.backends import DOCKER_ENV, PROFILES
from hunt.fakes import FakeLLM, make_embedding_func


def _worker(profile: str, ws: str, wdir: str, wid: int, barrier: str, q):
    async def _run():
        from lightrag import LightRAG

        for k, v in DOCKER_ENV.items():
            os.environ.setdefault(k, v)
        while not os.path.exists(barrier):
            await asyncio.sleep(0.01)
        rag = LightRAG(
            working_dir=wdir,
            workspace=ws,
            llm_model_func=FakeLLM(),
            llm_model_name="fake-llm",
            embedding_func=make_embedding_func(64),
            **PROFILES[profile],
        )
        try:
            await rag.initialize_storages()
            return ("ok", wid, "")
        except Exception:
            return ("err", wid, traceback.format_exc())
        finally:
            try:
                await rag.finalize_storages()
            except Exception:
                pass

    q.put(asyncio.run(_run()))


def main():
    profile = sys.argv[1] if len(sys.argv) > 1 else "pg"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    ctx = mp.get_context("spawn")
    ws = f"r9cold_{profile.replace('-', '_')}_{uuid.uuid4().hex[:8]}"
    tmp = tempfile.mkdtemp(prefix=f"lightrag-r9-cold-{profile}-")
    barrier = os.path.join(tmp, "go")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(profile, ws, os.path.join(tmp, f"w{i}"), i, barrier, q))
        for i in range(workers)
    ]
    try:
        for p in procs:
            p.start()
        time.sleep(0.4)
        with open(barrier, "w") as f:
            f.write("go")
        for p in procs:
            p.join(timeout=45)
        errs = 0
        while not q.empty():
            st, wid, tb = q.get_nowait()
            print(f"=== worker {wid}: {st} ===")
            if tb:
                errs += 1
                print(tb)
        sys.exit(1 if errs else 0)
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
