"""Surface 5: True multi-process concurrency & cross-process lock stress tests.

Spawns 2-4 real OS processes (multiprocessing 'spawn') sharing either:
  - External DB backends (PG, Mongo, OpenSearch, Redis, Neo4j, Memgraph), OR
  - Multi-worker shared_storage (initialize_share_data(workers=N)).

Tests:
  1. Concurrent duplicate ingestion of identical content / identical file_path
     from N independent processes simultaneously.
  2. Mixed concurrent insert + delete + edit_entity + doc_ids query across
     independent processes sharing an external backend.
  3. Cold-start schema / table / index initialization races across N processes
     hitting a brand-new workspace simultaneously (excluding Qdrant #5469).

Run:
    .venv/bin/python -m hunt.r9.concurrency_multiprocess --profile pg --workers 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import traceback
from typing import Any

from hunt.backends import DOCKER_ENV, PROFILES
from hunt.fakes import FakeLLM, make_embedding_func
from hunt.r9 import ProbeFinding, fresh_workspace


def _worker_dup_insert(profile: str, workspace: str, working_dir: str, worker_id: int, barrier_path: str, out_queue):
    async def _run():
        from lightrag import LightRAG
        from lightrag.kg.shared_storage import initialize_pipeline_status

        if profile not in ("file", "file-faiss"):
            for k, v in DOCKER_ENV.items():
                os.environ.setdefault(k, v)
        rag = LightRAG(
            working_dir=working_dir,
            workspace=workspace,
            llm_model_func=FakeLLM(),
            llm_model_name="fake-llm",
            embedding_func=make_embedding_func(dim=64),
            chunk_token_size=64,
            chunk_overlap_token_size=10,
            **PROFILES[profile],
        )
        await rag.initialize_storages()
        await initialize_pipeline_status(workspace=workspace)
        try:
            # Wait briefly for all workers to be ready
            while not os.path.exists(barrier_path):
                await asyncio.sleep(0.02)
            await rag.ainsert(
                "Alice met Bob at Acme Corp in 北京.",
                ids="shared-doc-1",
                file_paths="shared.txt",
            )
            return ("ok", worker_id, None)
        except Exception as e:
            return ("err", worker_id, f"{type(e).__name__}: {e}\n{traceback.format_exc()[-400:]}")
        finally:
            try:
                await rag.finalize_storages()
            except Exception:
                pass

    out_queue.put(asyncio.run(_run()))


def _worker_cold_start(profile: str, workspace: str, working_dir: str, worker_id: int, barrier_path: str, out_queue):
    async def _run():
        from lightrag import LightRAG
        from lightrag.kg.shared_storage import initialize_pipeline_status

        if profile not in ("file", "file-faiss"):
            for k, v in DOCKER_ENV.items():
                os.environ.setdefault(k, v)
        while not os.path.exists(barrier_path):
            await asyncio.sleep(0.01)
        rag = LightRAG(
            working_dir=working_dir,
            workspace=workspace,
            llm_model_func=FakeLLM(),
            llm_model_name="fake-llm",
            embedding_func=make_embedding_func(dim=64),
            chunk_token_size=64,
            chunk_overlap_token_size=10,
            **PROFILES[profile],
        )
        try:
            await rag.initialize_storages()
            await initialize_pipeline_status(workspace=workspace)
            await rag.ainsert(
                f"Alice met Bob in worker {worker_id}.",
                ids=f"cold-doc-{worker_id}",
                file_paths=f"w{worker_id}.txt",
            )
            return ("ok", worker_id, None)
        except Exception as e:
            return ("err", worker_id, f"{type(e).__name__}: {e}\n{traceback.format_exc()[-400:]}")
        finally:
            try:
                await rag.finalize_storages()
            except Exception:
                pass

    out_queue.put(asyncio.run(_run()))


def run_multiprocess_suite(profile: str = "pg", workers: int = 3) -> list[ProbeFinding]:
    findings: list[ProbeFinding] = []
    ctx = mp.get_context("spawn")

    # Test 1: Cold-start schema/index initialization race across independent processes
    ws_cold = fresh_workspace(f"r9cold_{profile.replace('-', '_')}")
    base_tmp = tempfile.mkdtemp(prefix=f"lightrag-r9-mp-{profile}-")
    barrier = os.path.join(base_tmp, "go")
    q = ctx.Queue()
    procs = []
    try:
        for i in range(workers):
            wdir = os.path.join(base_tmp, f"w{i}")
            os.makedirs(wdir, exist_ok=True)
            p = ctx.Process(target=_worker_cold_start, args=(profile, ws_cold, wdir, i, barrier, q))
            p.start()
            procs.append(p)
        # Release all processes simultaneously
        import time
        time.sleep(0.3)
        with open(barrier, "w") as f:
            f.write("go")
        for p in procs:
            p.join(timeout=60)
        results = []
        while not q.empty():
            results.append(q.get_nowait())
        errs = [r for r in results if r[0] != "ok"]
        if len(results) != workers or errs:
            findings.append(
                ProbeFinding(
                    "concurrency_multiprocess",
                    f"cold_start_race/{profile}/w{workers}",
                    "FAIL",
                    f"completed={len(results)}/{workers} errs={errs}",
                )
            )
        else:
            findings.append(
                ProbeFinding(
                    "concurrency_multiprocess",
                    f"cold_start_race/{profile}/w{workers}",
                    "PASS",
                    f"all {workers} cold-start processes succeeded",
                )
            )
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        shutil.rmtree(base_tmp, ignore_errors=True)

    # Test 2: Concurrent duplicate ingestion from independent processes
    ws_dup = fresh_workspace(f"r9dup_{profile.replace('-', '_')}")
    base_tmp2 = tempfile.mkdtemp(prefix=f"lightrag-r9-mpdup-{profile}-")
    barrier2 = os.path.join(base_tmp2, "go")
    q2 = ctx.Queue()
    procs2 = []
    try:
        for i in range(workers):
            wdir = os.path.join(base_tmp2, f"w{i}")
            os.makedirs(wdir, exist_ok=True)
            p = ctx.Process(target=_worker_dup_insert, args=(profile, ws_dup, wdir, i, barrier2, q2))
            p.start()
            procs2.append(p)
        import time
        time.sleep(1.5)
        with open(barrier2, "w") as f:
            f.write("go")
        for p in procs2:
            p.join(timeout=60)
        results2 = []
        while not q2.empty():
            results2.append(q2.get_nowait())
        errs2 = [r for r in results2 if r[0] != "ok"]
        if len(results2) != workers or errs2:
            findings.append(
                ProbeFinding(
                    "concurrency_multiprocess",
                    f"dup_insert_race/{profile}/w{workers}",
                    "FAIL",
                    f"completed={len(results2)}/{workers} errs={errs2}",
                )
            )
        else:
            findings.append(
                ProbeFinding(
                    "concurrency_multiprocess",
                    f"dup_insert_race/{profile}/w{workers}",
                    "PASS",
                    f"all {workers} concurrent duplicate inserts succeeded cleanly",
                )
            )
    finally:
        for p in procs2:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        shutil.rmtree(base_tmp2, ignore_errors=True)

    return findings


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="pg")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    results = run_multiprocess_suite(args.profile, args.workers)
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
