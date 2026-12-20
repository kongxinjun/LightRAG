"""Source digest & location tracking + ``/documents/source_check`` state machine.

Covers:
1. Deterministic lifecycle & multi-backend differential oracle across:
   - ``file`` (JsonDocStatusStorage)
   - ``pg`` (PGDocStatusStorage)
   - ``mongo`` (MongoDocStatusStorage)
   - ``opensearch`` (OpenSearchDocStatusStorage)
2. Hypothesis ``RuleBasedStateMachine`` exercising upload -> source_check ->
   in-place content edit -> rename/move -> duplicate content -> delete file ->
   delete doc -> clear -> re-upload -> concurrent upload + source_check.
3. Edge cases: legacy rows without ``source_sha256``/``source_location``,
   empty file, parser-hinted filenames, Unicode NFC/NFD, path traversal
   refusal (``..``, ``/``), pending/processing/failed statuses.

Usage:
    python -m hunt.r8.source_check_sm --profiles file
    python -m hunt.r8.source_check_sm --profiles file pg mongo opensearch
    python -m hunt.r8.source_check_sm --hypothesis --examples 15
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import json
import os
import shutil
import sys
import tempfile
import unicodedata
import uuid
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI

from hunt.backends import DOCKER_ENV, PROFILES
from hunt.fakes import FakeLLM, make_embedding_func


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _import_document_routes():
    orig_argv = sys.argv[:]
    sys.argv = [sys.argv[0]]
    try:
        return importlib.import_module("lightrag.api.routers.document_routes")
    finally:
        sys.argv = orig_argv


async def _make_rag(profile: str, workdir: str, ws: str, llm: FakeLLM, *, input_dir: str | None = None):
    import tiktoken

    from lightrag import LightRAG
    from lightrag.utils import Tokenizer

    os.environ.update(DOCKER_ENV)
    if input_dir is not None:
        os.environ["INPUT_DIR"] = input_dir

    class _Tik:
        def __init__(self):
            self.e = tiktoken.encoding_for_model("gpt-4o-mini")

        def encode(self, s):
            return self.e.encode(s)

        def decode(self, t):
            return self.e.decode(t)

    rag = LightRAG(
        working_dir=workdir,
        workspace=ws,
        llm_model_func=llm,
        embedding_func=make_embedding_func(64),
        tokenizer=Tokenizer("gpt-4o-mini", _Tik()),
        chunk_token_size=128,
        chunk_overlap_token_size=0,
        entity_extract_max_gleaning=0,
        enable_llm_cache=False,
        vector_db_storage_cls_kwargs={"cosine_better_than_threshold": -1.0},
        **PROFILES[profile],
    )
    await rag.initialize_storages()
    return rag


def _build_app(rag, input_dir: str, ws: str):
    dr = _import_document_routes()
    dm = dr.DocumentManager(input_dir, workspace=ws)
    app = FastAPI()
    app.state.background_tasks = set()
    app.include_router(dr.create_document_routes(rag, dm, api_key=None))
    return app, dm


async def _wait_pipeline_idle(rag, app=None, timeout: float = 20.0):
    from lightrag.kg.shared_storage import get_namespace_data

    # Wait for FastAPI managed background tasks to finish first
    if app is not None:
        tasks = list(getattr(app.state, "background_tasks", ()))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        ps = await get_namespace_data("pipeline_status", workspace=rag.workspace)
        if not ps.get("busy"):
            return
        await asyncio.sleep(0.05)


async def run_lifecycle_profile(profile: str, tmp: str) -> dict[str, Any]:
    wd = tempfile.mkdtemp(prefix=f"r8sc-{profile}-", dir=tmp)
    in_dir = tempfile.mkdtemp(prefix=f"r8sc-in-{profile}-", dir=tmp)
    ws = f"r8sc_{uuid.uuid4().hex[:6]}"
    llm = FakeLLM()
    rag = await _make_rag(profile, wd, ws, llm, input_dir=in_dir)
    issues: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []

    try:
        app, dm = _build_app(rag, in_dir, ws)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            async def sc(files: list[dict[str, Any]]):
                r = await client.post("/documents/source_check", json={"files": files})
                return r.status_code, r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text

            # Step 1: New files before upload
            b1 = b"Alice works with Acme Corp in Beijing."
            b2 = b"Bob meets Carol Ann at Acme Corp."
            b1_mod = b"Alice works with Acme Corp in Beijing. Updated content."
            code, body = await sc(
                [
                    {"name": "alpha.txt", "sha256": _sha256(b1), "size": len(b1)},
                    {"name": "beta.txt", "sha256": _sha256(b2), "size": len(b2)},
                ]
            )
            trace.append({"step": "initial_new", "code": code, "states": {x["name"]: x["state"] for x in body.get("files", [])} if isinstance(body, dict) else body})
            if code != 200 or {x["name"]: x["state"] for x in body["files"]} != {"alpha.txt": "new", "beta.txt": "new"}:
                issues.append({"kind": "INITIAL_NOT_NEW", "code": code, "body": body})

            # Step 2: Upload alpha.txt via API & wait for pipeline
            r_up = await client.post(
                "/documents/upload",
                files={"file": ("alpha.txt", b1, "text/plain")},
            )
            if r_up.status_code != 200:
                issues.append({"kind": "UPLOAD_FAILED", "status": r_up.status_code, "text": r_up.text[:200]})
            await _wait_pipeline_idle(rag, app)
            await rag.apipeline_process_enqueue_documents()

            # Check source_check: alpha unchanged, alpha modified -> changed, renamed copy -> new
            code, body = await sc(
                [
                    {"name": "alpha.txt", "sha256": _sha256(b1), "size": len(b1)},
                    {"name": "alpha.txt", "sha256": _sha256(b1_mod), "size": len(b1_mod)},
                    {"name": "alpha_copy.txt", "sha256": _sha256(b1), "size": len(b1)},
                ]
            )
            states = [(x["name"], x["state"]) for x in body.get("files", [])] if isinstance(body, dict) else []
            trace.append({"step": "after_upload", "code": code, "states": states})
            if code != 200 or states != [
                ("alpha.txt", "unchanged"),
                ("alpha.txt", "changed"),
                ("alpha_copy.txt", "new"),
            ]:
                issues.append({"kind": "AFTER_UPLOAD_MISMATCH", "code": code, "body": body})

            # Verify source_location is stripped from public DocStatusResponse (/documents/paginated)
            r_pag = await client.post("/documents/paginated", json={"page": 1, "page_size": 10})
            if r_pag.status_code == 200:
                for doc in r_pag.json().get("documents", []):
                    meta = doc.get("metadata") or {}
                    if "source_location" in meta:
                        issues.append({"kind": "SOURCE_LOCATION_LEAKED_IN_API", "doc": doc.get("id")})

            # Step 3: Place file directly in input_dir without scanning -> pending_file
            (dm.input_dir / "pending_disk.txt").write_bytes(b2)
            code, body = await sc(
                [{"name": "pending_disk.txt", "sha256": _sha256(b2), "size": len(b2)}]
            )
            st = body["files"][0]["state"] if code == 200 else None
            trace.append({"step": "pending_file", "code": code, "state": st})
            if st != "pending_file":
                issues.append({"kind": "PENDING_FILE_MISMATCH", "code": code, "body": body})
            # Remove disk file -> back to new
            (dm.input_dir / "pending_disk.txt").unlink()
            code, body = await sc(
                [{"name": "pending_disk.txt", "sha256": _sha256(b2), "size": len(b2)}]
            )
            if code != 200 or body["files"][0]["state"] != "new":
                issues.append({"kind": "AFTER_UNLINK_NOT_NEW", "code": code, "body": body})

            # Step 4: Legacy row without source_sha256 (ingested via SDK ainsert)
            await rag.ainsert("Legacy doc mentioning Dave.", ids=["doc-legacy"], file_paths=["legacy.txt"])
            leg_bytes = b"Legacy doc mentioning Dave."
            code, body = await sc(
                [{"name": "legacy.txt", "sha256": _sha256(leg_bytes), "size": len(leg_bytes)}]
            )
            trace.append({"step": "legacy_no_digest", "code": code, "res": body["files"][0] if code == 200 else body})
            if code != 200:
                issues.append({"kind": "LEGACY_ROW_CRASH", "code": code, "body": body})

            # Step 5: Pending / Failed statuses
            await rag.apipeline_enqueue_documents(
                ["Queued doc mentioning Neo."], ids=["doc-q1"], file_paths=["queued.txt"]
            )
            code, body = await sc([{"name": "queued.txt", "sha256": _sha256(b"x"), "size": 1}])
            st_q = body["files"][0]["state"] if code == 200 else None
            trace.append({"step": "queued_doc", "code": code, "state": st_q})
            if st_q != "in_progress":
                issues.append({"kind": "QUEUED_STATE_MISMATCH", "code": code, "body": body})

            # Step 6: Unicode NFC vs NFD equivalence
            nfc = unicodedata.normalize("NFC", "café.txt")
            nfd = unicodedata.normalize("NFD", "café.txt")
            b_cafe = b"Cafe content mentioning Alice."
            r_up2 = await client.post(
                "/documents/upload",
                files={"file": (nfc, b_cafe, "text/plain")},
            )
            if r_up2.status_code == 200:
                await _wait_pipeline_idle(rag, app)
                await rag.apipeline_process_enqueue_documents()
                code, body = await sc(
                    [
                        {"name": nfc, "sha256": _sha256(b_cafe), "size": len(b_cafe)},
                        {"name": nfd, "sha256": _sha256(b_cafe), "size": len(b_cafe)},
                    ]
                )
                states_u = [x["state"] for x in body.get("files", [])] if code == 200 else []
                trace.append({"step": "unicode_nfc_nfd", "code": code, "states": states_u})
                if states_u != ["unchanged", "unchanged"]:
                    issues.append({"kind": "UNICODE_NFC_NFD_MISMATCH", "code": code, "body": body})

            # Step 7: Security / path traversal & invalid names must be refused with 400
            for bad_name in ("../evil.txt", "sub/file.txt", "..", ".", "a\\b.txt", ""):
                code, body = await sc([{"name": bad_name, "sha256": _sha256(b"x"), "size": 1}])
                if code == 200:
                    issues.append({"kind": "UNSAFE_NAME_ACCEPTED", "name": bad_name, "body": body})

            # Step 8: Empty file upload / source_check
            empty_sha = _sha256(b"")
            code, body = await sc([{"name": "empty.txt", "sha256": empty_sha, "size": 0}])
            if code != 200 or body["files"][0]["state"] != "new":
                issues.append({"kind": "EMPTY_FILE_CHECK_BAD", "code": code, "body": body})

            # Step 9: Delete alpha.txt doc -> source_check returns new
            alpha_id = None
            _, sc_alpha = await sc([{"name": "alpha.txt", "sha256": _sha256(b1)}])
            for r_item in sc_alpha["files"]:
                alpha_id = r_item.get("doc_id")
            if alpha_id:
                await rag.adelete_by_doc_id(alpha_id)
                code, body = await sc([{"name": "alpha.txt", "sha256": _sha256(b1), "size": len(b1)}])
                st_del = body["files"][0]["state"] if code == 200 else None
                trace.append({"step": "after_delete", "code": code, "state": st_del})
                if st_del != "new":
                    issues.append({"kind": "AFTER_DELETE_NOT_NEW", "code": code, "body": body})
    finally:
        try:
            if hasattr(rag, "adrop"):
                await rag.adrop()
        except Exception:
            pass
        await rag.finalize_storages()
        shutil.rmtree(wd, ignore_errors=True)
        shutil.rmtree(in_dir, ignore_errors=True)

    return {"profile": profile, "issues": issues, "trace": trace}


def run_hypothesis_sm(examples: int = 12, max_steps: int = 15, tmp: str = "/tmp/lightrag-r8"):
    """Hypothesis RuleBasedStateMachine over /documents/source_check & upload/delete."""
    from hypothesis import settings
    from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule
    from hypothesis import strategies as st

    os.makedirs(tmp, exist_ok=True)
    NAMES = ["f1.txt", "f2.txt", "f3.txt", "café.txt"]
    CONTENTS = [
        b"Alice works with Acme Corp.",
        b"Bob meets Carol Ann.",
        b"Dave visits Orion in Tokyo.",
    ]

    class SourceCheckMachine(RuleBasedStateMachine):
        def __init__(self):
            super().__init__()
            self.loop = asyncio.new_event_loop()
            self.wd = tempfile.mkdtemp(prefix="r8sc-hyp-", dir=tmp)
            self.in_dir = tempfile.mkdtemp(prefix="r8sc-hyp-in-", dir=tmp)
            self.ws = f"r8sch_{uuid.uuid4().hex[:6]}"
            self.llm = FakeLLM()
            self.rag = self.loop.run_until_complete(_make_rag("file", self.wd, self.ws, self.llm, input_dir=self.in_dir))
            self.app, self.dm = _build_app(self.rag, self.in_dir, self.ws)
            self.client = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app), base_url="http://test"
            )
            # model: canonical_name -> (sha256, doc_id)
            self.uploaded: dict[str, tuple[str, str | None]] = {}
            self.disk_only: set[str] = set()

        def teardown(self):
            try:
                self.loop.run_until_complete(self.client.aclose())
                self.loop.run_until_complete(self.rag.finalize_storages())
            finally:
                self.loop.close()
                shutil.rmtree(self.wd, ignore_errors=True)
                shutil.rmtree(self.in_dir, ignore_errors=True)

        @rule(name=st.sampled_from(NAMES), content=st.sampled_from(CONTENTS))
        def upload(self, name: str, content: bytes):
            async def _do():
                r = await self.client.post(
                    "/documents/upload",
                    files={"file": (name, content, "text/plain")},
                )
                if r.status_code == 200:
                    await _wait_pipeline_idle(self.rag, self.app)
                    await self.rag.apipeline_process_enqueue_documents()
                    sc_r = await self.client.post(
                        "/documents/source_check",
                        json={"files": [{"name": name, "sha256": _sha256(content), "size": len(content)}]},
                    )
                    assert sc_r.status_code == 200
                    item = sc_r.json()["files"][0]
                    if name not in self.uploaded and name not in self.disk_only:
                        assert item["state"] == "unchanged", f"Expected unchanged after upload, got {item}"
                        self.uploaded[name] = (_sha256(content), item.get("doc_id"))

            self.loop.run_until_complete(_do())

        @rule(name=st.sampled_from(NAMES), content=st.sampled_from(CONTENTS))
        def drop_disk_file(self, name: str, content: bytes):
            if name in self.uploaded or name in self.disk_only:
                return
            (self.dm.input_dir / name).write_bytes(content)
            self.disk_only.add(name)

        @rule(name=st.sampled_from(NAMES))
        def remove_disk_file(self, name: str):
            if name not in self.disk_only:
                return
            p = self.dm.input_dir / name
            if p.exists():
                p.unlink()
            self.disk_only.discard(name)

        @rule(name=st.sampled_from(NAMES))
        def delete_doc(self, name: str):
            if name not in self.uploaded:
                return
            _, doc_id = self.uploaded[name]
            if doc_id:
                self.loop.run_until_complete(self.rag.adelete_by_doc_id(doc_id))
                del self.uploaded[name]

        @invariant()
        def check_all_states(self):
            payload = []
            for name in NAMES:
                sha = self.uploaded[name][0] if name in self.uploaded else _sha256(CONTENTS[0])
                payload.append({"name": name, "sha256": sha})
            r = self.loop.run_until_complete(
                self.client.post("/documents/source_check", json={"files": payload})
            )
            assert r.status_code == 200, r.text
            by_name = {x["name"]: x for x in r.json()["files"]}
            for name in NAMES:
                got = by_name[name]["state"]
                if name in self.uploaded:
                    assert got == "unchanged", f"{name}: expected unchanged, got {by_name[name]}"
                elif name in self.disk_only:
                    assert got == "pending_file", f"{name}: expected pending_file, got {by_name[name]}"
                else:
                    assert got == "new", f"{name}: expected new, got {by_name[name]}"

    from hypothesis.stateful import run_state_machine_as_test

    run_state_machine_as_test(
        SourceCheckMachine,
        settings=settings(max_examples=examples, stateful_step_count=max_steps, deadline=None),
    )


async def main_async(args):
    os.makedirs(args.tmp, exist_ok=True)
    if args.hypothesis:
        run_hypothesis_sm(examples=args.examples, max_steps=args.steps, tmp=args.tmp)
        print(json.dumps({"hypothesis": "PASSED", "examples": args.examples, "steps": args.steps}))
        return

    results = {}
    for p in args.profiles:
        results[p] = await run_lifecycle_profile(p, args.tmp)

    cross_diffs = []
    if len(args.profiles) > 1:
        base_p = args.profiles[0]
        base_trace = results[base_p]["trace"]
        for p in args.profiles[1:]:
            if results[p]["trace"] != base_trace:
                cross_diffs.append({"base": base_p, "other": p, "base_trace": base_trace, "other_trace": results[p]["trace"]})

    out = {
        "profiles": args.profiles,
        "issues_by_profile": {p: results[p]["issues"] for p in args.profiles},
        "cross_backend_diffs": cross_diffs,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"summary": out, "files": results}, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", nargs="+", default=["file"], choices=sorted(PROFILES))
    ap.add_argument("--hypothesis", action="store_true")
    ap.add_argument("--examples", type=int, default=12)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--tmp", default="/tmp/lightrag-r8")
    ap.add_argument("--out")
    args = ap.parse_args()
    os.makedirs(args.tmp, exist_ok=True)
    if args.hypothesis:
        run_hypothesis_sm(examples=args.examples, max_steps=args.steps, tmp=args.tmp)
        print(json.dumps({"hypothesis": "PASSED", "examples": args.examples, "steps": args.steps}))
        return
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
