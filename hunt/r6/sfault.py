"""Round 6: storage-layer fault injection at every await point.

    python -m hunt.r6.sfault --scenario ingest --mode raise [--profile file]
    python -m hunt.r6.sfault --scenario all --mode all --out /tmp/lightrag-r6/sf

Every coroutine method of every storage the ``LightRAG`` instance holds (KV,
doc_status, graph, the three vector stores, the configuration store) is wrapped
-- reads included, since a read is an await point too. For each scenario:

1. a reference run (no fault) counts the storage calls N of the operation and
   records the end state after the documented recovery;
2. for every k in 1..N a fresh workspace is built, the k-th call fails, the
   documented recovery for that operation is applied, and the end state is
   compared with the reference.

Modes: ``raise`` (RuntimeError), ``enospc`` (OSError ENOSPC, what a full disk
raises), ``cancel`` (the task running the storage call is cancelled at that
await -- what a shutdown or a client disconnect delivers), ``cancelroot`` (the
operation's own task is cancelled instead).

Problems reported per fault point:

* HANG: an operation or a recovery step did not return within the timeout;
* SWALLOWED: the operation reported success although the fault fired AND the
  state right after it differs from the reference's state right after it;
* STATE: after recovery the logical state differs from the reference;
* INVARIANT: a cross-store invariant (``hunt.state``) the reference keeps is
  broken;
* STUCK: ``pipeline_status`` still busy / fenced, or a document left in a
  non-terminal status after recovery.

Recovery is the documented path, through the real REST route functions where
one exists (``/documents/reprocess_failed``, ``/documents/scan``,
``DELETE /documents``, ``/documents/delete_document``):

* ingest / reprocess / scan  -> ``reprocess_failed`` (twice), then ``scan``;
* delete                     -> re-issue the deletion (journal resumes);
* rename/merge/edit/create   -> retry the same call;
* custom_chunks (forward)    -> repeat the same call (SDK roll-forward);
* custom_chunks (back)       -> ``/documents/scan`` (rollback);
* custom_kg                  -> retry the same call;
* clear                      -> run clear again.
"""

from __future__ import annotations

import argparse
import asyncio
import errno
import inspect
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
import uuid
from pathlib import Path
from types import SimpleNamespace

from hunt.backends import DOCKER_ENV
from hunt.state import check_invariants, diff, snapshot

OP_TIMEOUT = float(os.environ.get("HUNT_OP_TIMEOUT", "60"))
POST = os.environ.get("HUNT_POST", "1") == "1"
POST_DOC = "Dave met Carol Ann. Δέλτα visited 北京."

DOCS = {
    "d1": "Alice met Bob in 北京. Bob works at Acme Corp. Zoë visited Dave.",
    "d2": "Bob met Dave. Dave studies at 上海交通大学. Alice knows Zoë.",
    "d3": "Carol Ann met Alice. Neo met Orion🚀 in 東京タワー.",
}
NEW = "Alice met Neo. Neo founded Acme Corp in 東京タワー. Zoë and Dave joined."
CC_TEXT = "Δέλτα met Neon. Neon joined Acme Corp. Carol Ann knows Δέλτα."
CC_CHUNKS = ["Δέλτα met Neon.", "Neon joined Acme Corp.", "Carol Ann knows Δέλτα."]
CC_PATCH = ["Bob met Neon in 北京.", "Zoë knows Δέλτα."]
CUSTOM_KG = {
    "chunks": [
        {"content": "Bob and Orion🚀 founded Ünïcode Lab.", "source_id": "ckg-1", "file_path": "kg.txt"},
    ],
    "entities": [
        {"entity_name": "Ünïcode Lab", "entity_type": "org", "description": "lab", "source_id": "ckg-1"},
        {"entity_name": "Bob", "entity_type": "person", "description": "Bob curated", "source_id": "ckg-1"},
    ],
    "relationships": [
        {"src_id": "Bob", "tgt_id": "Ünïcode Lab", "description": "founded", "keywords": "found",
         "weight": 2.0, "source_id": "ckg-1"},
    ],
}

SKIP_METHODS = {"initialize", "finalize"}


class Injector:
    """Count every storage coroutine call; fail the k-th one."""

    def __init__(self):
        self.armed = False
        self.k: int | None = None
        self.n = 0
        self.mode = "raise"
        self.fired: str | None = None
        self.trace: list[str] = []
        self.root: asyncio.Task | None = None

    def wrap(self, rag):
        from lightrag.base import StorageNameSpace

        for attr, st in list(vars(rag).items()):
            if not isinstance(st, StorageNameSpace):
                continue
            for name in dir(type(st)):
                if name.startswith("__") or name in SKIP_METHODS:
                    continue
                fn = getattr(st, name, None)
                if fn is None or not inspect.iscoroutinefunction(fn):
                    continue
                setattr(st, name, self._mk(attr, name, fn))

    def _mk(self, store, m, fn):
        async def w(*a, **kw):
            if self.armed:
                self.n += 1
                self.trace.append(f"{store}.{m}")
                if self.n == self.k:
                    self.fired = f"{store}.{m}#{self.n}"
                    if self.mode == "raise":
                        raise RuntimeError(f"injected fault at {self.fired}")
                    if self.mode == "enospc":
                        raise OSError(errno.ENOSPC, "No space left on device (injected)")
                    task = self.root if self.mode == "cancelroot" else asyncio.current_task()
                    if task is not None:
                        task.cancel()
                    await asyncio.sleep(0)
            return await fn(*a, **kw)

        w.__wrapped_storage_method__ = True
        return w


# --------------------------------------------------------------------- helpers


class Ctx:
    def __init__(self, rag, input_dir: Path):
        self.rag = rag
        self.input_dir = input_dir
        self.routes = None
        self.endpoints = {}
        self.tasks: set = set()
        self.log: list[str] = []

    def route(self, name):
        if self.routes is None:
            from lightrag.api.routers import document_routes as routes

            routes.global_args = SimpleNamespace(
                scan_enqueue_batch_size=50, max_upload_size=None, max_texts_per_request=None
            )
            router = routes.create_document_routes(
                self.rag, routes.DocumentManager(str(self.input_base), workspace=self.rag.workspace)
            )
            self.routes = routes
            for r in router.routes:
                self.endpoints[getattr(r, "name", "")] = r.endpoint
        return self.endpoints[name]

    async def drain(self):
        while self.tasks:
            done = list(self.tasks)
            await asyncio.gather(*done, return_exceptions=True)
            for t in done:
                self.tasks.discard(t)


async def reprocess(ctx: Ctx):
    r = await ctx.route("reprocess_failed_documents")(ctx.tasks)
    await ctx.drain()
    return f"reprocess:{getattr(r, 'status', r)}"


async def scan(ctx: Ctx):
    r = await ctx.route("scan_for_new_documents")(ctx.tasks)
    await ctx.drain()
    return f"scan:{getattr(r, 'status', r)}"


async def clear(ctx: Ctx):
    r = await ctx.route("clear_documents")(False, False)
    await ctx.drain()
    return f"clear:{getattr(r, 'status', r)}:{(getattr(r, 'message', '') or '')[:120]}"


async def delete_route(ctx: Ctx, doc_id, cache=False):
    from lightrag.api.routers.document_routes import DeleteDocRequest

    r = await ctx.route("delete_document")(
        DeleteDocRequest(doc_ids=[doc_id], delete_file=False, delete_llm_cache=cache), ctx.tasks
    )
    await ctx.drain()
    return f"delete:{getattr(r, 'status', r)}"


async def pstatus(rag):
    from lightrag.kg.shared_storage import get_namespace_data

    ps = await get_namespace_data("pipeline_status", workspace=rag.workspace)
    return {k: ps.get(k) for k in ("busy", "destructive_busy", "scanning", "scanning_exclusive",
                                   "recovery_required", "recovery_kind", "manual_freeze_requested")}


def logical(s):
    return {
        "nodes": {n: sorted(d["source_id"]) for n, d in s["nodes"].items()},
        "edges": {k: sorted(d["source_id"]) for k, d in s["edges"].items()},
        "chunks": sorted(s["kv"]["text_chunks"]),
        "full_docs": sorted(s["kv"]["full_docs"]),
        "doc_status": {d: v["status"] for d, v in s["doc_status"].items()},
        "anchors_e": sorted(s["kv"].get("full_entities", {})),
        "anchors_r": sorted(s["kv"].get("full_relations", {})),
        "vec": {k: (v["present"], v["exact_count"]) for k, v in s["vectors"].items()},
    }


def disk_logical(workdir, ws):
    """Logical state as a restarted process would load it (file profile only)."""
    import networkx as nx

    from lightrag.constants import GRAPH_FIELD_SEP

    base = Path(workdir) / ws
    if not (base / "kv_store_doc_status.json").exists() and not (base / "graph_chunk_entity_relation.graphml").exists():
        return None

    def kv(name):
        p = base / f"kv_store_{name}.json"
        if not p.exists():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            return {"__unreadable__": str(e)[:80]}

    def vdb(name):
        p = base / f"vdb_{name}.json"
        if not p.exists():
            return 0
        try:
            return len(json.loads(p.read_text(encoding="utf-8")).get("data", []))
        except Exception as e:  # noqa: BLE001
            return f"unreadable:{str(e)[:60]}"

    gp = base / "graph_chunk_entity_relation.graphml"
    nodes, edges = {}, {}
    if gp.exists():
        try:
            g = nx.read_graphml(gp)
            for n, d in g.nodes(data=True):
                nodes[n] = sorted(x for x in str(d.get("source_id", "")).split(GRAPH_FIELD_SEP) if x)
            for a, b, d in g.edges(data=True):
                edges[GRAPH_FIELD_SEP.join(sorted((a, b)))] = sorted(
                    x for x in str(d.get("source_id", "")).split(GRAPH_FIELD_SEP) if x
                )
        except Exception as e:  # noqa: BLE001
            nodes = {"__unreadable__": str(e)[:80]}
    return {
        "nodes": dict(sorted(nodes.items())),
        "edges": dict(sorted(edges.items())),
        "chunks": sorted(kv("text_chunks")),
        "full_docs": sorted(kv("full_docs")),
        "doc_status": {k: (v or {}).get("status") for k, v in sorted(kv("doc_status").items())},
        "anchors_e": sorted(kv("full_entities")),
        "anchors_r": sorted(kv("full_relations")),
        "tracking_e": sorted(kv("entity_chunks")),
        "tracking_r": sorted(kv("relation_chunks")),
        "vec": {n: vdb(n) for n in ("entities", "relationships", "chunks")},
    }


# ------------------------------------------------------------------- scenarios
# Each: setup(ctx) (no fault), op(ctx) (armed), recover(ctx) -> list[str].


async def _ins(ctx, ids):
    await ctx.rag.ainsert([DOCS[i] for i in ids], ids=list(ids), file_paths=[f"{i}.txt" for i in ids])


async def _base(ctx):
    await _ins(ctx, ["d1", "d2"])


async def _recover_pipeline(ctx):
    out = [await reprocess(ctx), await reprocess(ctx), await scan(ctx)]
    return out


def _del_result(r):
    return f"{r.status}:{r.status_code}:{(r.message or '')[:100]}"


async def _cc(ctx, text, chunks, doc_id):
    await ctx.rag.ainsert_custom_chunks(text, chunks, doc_id=doc_id)
    return "returned"


async def _setup_failed_doc(ctx):
    await _base(ctx)
    llm = ctx.rag.llm_model_func
    # one extraction failure for d3 -> FAILED, then heal the LLM
    llm_obj = ctx.llm
    llm_obj.fail_on = lambda kind, prompt: kind == "extract" and "Carol Ann" in prompt
    await _ins(ctx, ["d3"])
    llm_obj.fail_on = None
    del llm


async def _setup_failed_cc(ctx):
    await _base(ctx)
    ctx.llm.fail_on = lambda kind, prompt: kind == "extract" and "Neon joined" in prompt
    try:
        await ctx.rag.ainsert_custom_chunks(CC_TEXT, CC_CHUNKS, doc_id="cc1")
    except Exception as e:  # expected
        ctx.log.append(f"setup cc failed as intended: {type(e).__name__}")
    ctx.llm.fail_on = None


async def _setup_scan(ctx):
    await _base(ctx)
    (ctx.input_dir / "s1.txt").write_text(NEW, encoding="utf-8")


async def _setup_renamed(ctx):
    await _base(ctx)


SCENARIOS = {
    "ingest": dict(
        claims=False,setup=_base, op=lambda c: _ins(c, ["d3"]), recover=_recover_pipeline),
    "ingest2": dict(
        claims=False,  # two docs in one batch: a failure must not take the sibling with it silently
        setup=lambda c: _ins(c, ["d1"]), op=lambda c: _ins(c, ["d2", "d3"]), recover=_recover_pipeline
    ),
    "delete": dict(
        setup=_base,
        op=lambda c: c.rag.adelete_by_doc_id("d1"),
        recover=lambda c: _retry(c, lambda: c.rag.adelete_by_doc_id("d1"), _del_result),
    ),
    "delete_cache": dict(
        setup=_base,
        op=lambda c: c.rag.adelete_by_doc_id("d1", delete_llm_cache=True),
        recover=lambda c: _retry(c, lambda: c.rag.adelete_by_doc_id("d1", delete_llm_cache=True), _del_result),
    ),
    "delete_route": dict(
        claims=False,
        setup=_base,
        op=lambda c: delete_route(c, "d1"),
        recover=lambda c: _retry(c, lambda: delete_route(c, "d1"), force=True),
    ),
    "rename": dict(
        setup=_base,
        op=lambda c: c.rag.aedit_entity("Alice", {"entity_name": "Alicia"}),
        recover=lambda c: _retry(c, lambda: c.rag.aedit_entity("Alice", {"entity_name": "Alicia"})),
    ),
    "merge": dict(
        setup=_base,
        op=lambda c: c.rag.amerge_entities(["Alice", "Zoë"], "Bob"),
        recover=lambda c: _retry(c, lambda: c.rag.amerge_entities(["Alice", "Zoë"], "Bob")),
    ),
    "delete_entity": dict(
        setup=_base,
        op=lambda c: c.rag.adelete_by_entity("Bob"),
        recover=lambda c: _retry(c, lambda: c.rag.adelete_by_entity("Bob"), _del_result),
    ),
    "cc_create_fwd": dict(
        setup=_base,
        op=lambda c: _cc(c, CC_TEXT, CC_CHUNKS, "cc1"),
        recover=lambda c: _retry(c, lambda: _cc(c, CC_TEXT, CC_CHUNKS, "cc1")),
    ),
    "cc_create_back": dict(
        claims=False,
        setup=_base,
        op=lambda c: _cc(c, CC_TEXT, CC_CHUNKS, "cc1"),
        recover=lambda c: _scan_only(c),
        reference_op=False,  # reference = op never happened (or committed: see below)
    ),
    "cc_patch_fwd": dict(
        setup=_base,
        op=lambda c: _cc(c, "", CC_PATCH, "d1"),
        recover=lambda c: _retry(c, lambda: _cc(c, "", CC_PATCH, "d1")),
    ),
    "cc_patch_back": dict(
        claims=False,
        setup=_base,
        op=lambda c: _cc(c, "", CC_PATCH, "d1"),
        recover=lambda c: _scan_only(c),
        reference_op=False,
    ),
    "custom_kg": dict(
        setup=_base,
        op=lambda c: c.rag.ainsert_custom_kg(CUSTOM_KG),
        recover=lambda c: _retry(c, lambda: c.rag.ainsert_custom_kg(CUSTOM_KG)),
    ),
    "clear": dict(setup=_base, op=lambda c: clear(c), recover=lambda c: _retry(c, lambda: clear(c), force=True)),
    "reprocess": dict(
        claims=False,setup=_setup_failed_doc, op=lambda c: reprocess(c), recover=_recover_pipeline),
    "scan": dict(
        claims=False,setup=_setup_scan, op=lambda c: scan(c), recover=_recover_pipeline),
    "rollback": dict(
        claims=False,setup=_setup_failed_cc, op=lambda c: scan(c), recover=lambda c: _scan_only(c)),
}


async def _retry(ctx, fn, fmt=None, force=False):
    if getattr(ctx, "op_ok", False) and not force:
        return ["skip: op succeeded"]
    try:
        r = await asyncio.wait_for(fn(), OP_TIMEOUT)
        return [fmt(r) if fmt else f"ok:{str(r)[:100]}"]
    except asyncio.TimeoutError:
        return ["HANG retry"]
    except BaseException as e:  # noqa: BLE001
        return [f"retry raised {type(e).__name__}: {str(e)[:200]}"]


async def _scan_only(ctx):
    # A scan cancelled mid-way leaves its manual retry request queued, and
    # /scan then refuses until it is served ("retry once it has been
    # served"); /reprocess_failed serves it. Documented, so recover that way.
    return [await reprocess(ctx), await scan(ctx), await scan(ctx)]


# ------------------------------------------------------------------ one run


async def build(profile, scen, inj, workdir):
    from hunt.run_scenario import make_rag

    rag, llm = await make_rag(profile, workdir, f"s6_{uuid.uuid4().hex[:8]}")
    input_base = Path(workdir) / "inputs"
    os.environ["INPUT_DIR"] = str(input_base)
    input_dir = input_base / rag.workspace
    input_dir.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(rag, input_dir)
    ctx.input_base = input_base
    ctx.llm = llm
    await scen["setup"](ctx)
    await ctx.drain()
    inj.wrap(rag)
    return ctx


async def teardown(ctx, profile, workdir):
    rag = ctx.rag
    try:
        await asyncio.wait_for(ctx.drain(), 30)
    except Exception:
        pass
    if profile not in ("file", "file-faiss"):
        from lightrag.base import StorageNameSpace

        for attr, st in vars(rag).items():
            # never drop the configuration store: it is container-wide
            # (workspace "_lightrag_config"), so drop() would wipe every
            # other workspace's records -- /documents/clear deletes only
            # this workspace's (delete_workspace_configuration)
            if isinstance(st, StorageNameSpace) and attr != "configuration_storage":
                try:
                    await st.drop()
                except Exception:
                    pass
    try:
        await rag.finalize_storages()
    except Exception:
        pass
    shutil.rmtree(workdir, ignore_errors=True)


async def one(profile, name, k, mode, skip_op=False):
    scen = SCENARIOS[name]
    inj = Injector()
    workdir = tempfile.mkdtemp(prefix="s6-", dir=os.environ.get("HUNT_TMP", "/tmp/lightrag-r6"))
    ctx = await build(profile, scen, inj, workdir)
    rec = {"k": k, "mode": mode}
    try:
        if not skip_op:
            inj.k, inj.mode, inj.armed = k, mode, True
            t0 = time.time()
            task = asyncio.ensure_future(scen["op"](ctx))
            inj.root = task
            try:
                r = await asyncio.wait_for(asyncio.shield(task), OP_TIMEOUT)
                rec["op"] = "ok " + (_del_result(r) if hasattr(r, "status_code") else str(r)[:120])
                ctx.op_ok = True
                if any(x in rec["op"] for x in ("partial_success", ":fail", ":busy")):
                    rec["op"] = "fail " + rec["op"][3:]
                if hasattr(r, "status") and getattr(r, "status", None) not in ("success", None) and hasattr(r, "status_code"):
                    rec["op"] = "fail " + _del_result(r)
                    ctx.op_ok = False
            except asyncio.TimeoutError:
                rec["op"] = "HANG"
                task.cancel()
            except BaseException as e:  # noqa: BLE001
                rec["op"] = f"raised {type(e).__name__}: {str(e)[:200]}"
            # let background work spawned by the op settle (still armed: the
            # count keeps going, but k already passed)
            try:
                await asyncio.wait_for(ctx.drain(), OP_TIMEOUT)
            except asyncio.TimeoutError:
                rec["op"] += " | HANG drain"
            inj.armed = False
            rec["op_secs"] = round(time.time() - t0, 2)
        rec["fired"], rec["calls"] = inj.fired, inj.n
        rec["after_op"] = logical(await snapshot(ctx.rag))
        rec["ps_after_op"] = await pstatus(ctx.rag)
        rec["recover"] = await scen["recover"](ctx)
        await ctx.drain()
        s = await snapshot(ctx.rag)
        rec["violations"] = check_invariants(s)
        rec["final"] = logical(s)
        rec["ps"] = await pstatus(ctx.rag)
        rec["log"] = ctx.log
        if profile in ("file", "file-faiss"):
            rec["disk"] = disk_logical(workdir, ctx.rag.workspace)
        if POST:
            # an unrelated later write: does whatever the recovery left pending
            # heal once the stores flush again?
            try:
                await asyncio.wait_for(ctx.rag.ainsert(POST_DOC, ids=["d9"], file_paths=["d9.txt"]), OP_TIMEOUT)
            except BaseException as e:  # noqa: BLE001
                rec["post_err"] = f"{type(e).__name__}: {str(e)[:200]}"
            s2 = await snapshot(ctx.rag)
            rec["post"] = logical(s2)
            rec["post_violations"] = check_invariants(s2)
            if profile in ("file", "file-faiss"):
                rec["post_disk"] = disk_logical(workdir, ctx.rag.workspace)
    except BaseException as e:  # noqa: BLE001
        rec["harness_error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
    finally:
        await teardown(ctx, profile, workdir)
    return rec, inj.trace


TERMINAL = {"processed"}


def judge(ref, rec, name):
    problems = []
    if "harness_error" in rec:
        return [f"HARNESS {rec['harness_error'][:600]}"]
    if "HANG" in rec.get("op", "") or any("HANG" in x for x in rec.get("recover", [])):
        problems.append(f"HANG op={rec.get('op')} recover={rec.get('recover')}")
    claims = SCENARIOS[name].get("claims", True)
    if claims and rec["fired"] and rec.get("op", "").startswith("ok") and rec["after_op"] != ref["after_op"]:
        problems.append("SWALLOWED: op reported success, state differs: "
                        + "; ".join(diff(ref["after_op"], rec["after_op"])[:4]))
    if rec["final"] != ref["final"]:
        problems.append("STATE: " + "; ".join(diff(ref["final"], rec["final"])[:6]))
    if ref.get("disk") is not None and rec.get("disk") != ref.get("disk"):
        problems.append("DISK: " + "; ".join(diff(ref["disk"], rec.get("disk"))[:6]))
    new_v = [v for v in rec["violations"] if v not in ref["violations"]]
    if new_v:
        problems.append(f"INVARIANT: {new_v[:4]}")
    if POST and ref.get("post") is not None:
        if rec.get("post") != ref["post"]:
            problems.append("POST: " + "; ".join(diff(ref["post"], rec.get("post"))[:6]))
        if ref.get("post_disk") is not None and rec.get("post_disk") != ref["post_disk"]:
            problems.append("POSTDISK: " + "; ".join(diff(ref["post_disk"], rec.get("post_disk"))[:6]))
        new_pv = [v for v in rec.get("post_violations", []) if v not in ref.get("post_violations", [])]
        if new_pv:
            problems.append(f"POSTINV: {new_pv[:4]}")
    ps = rec["ps"]
    if any(ps.get(x) for x in ("busy", "destructive_busy", "scanning", "recovery_required")):
        problems.append(f"STUCK pipeline_status={ps}")
    bad_docs = {d: s for d, s in rec["final"]["doc_status"].items() if s not in TERMINAL}
    ref_bad = {d: s for d, s in ref["final"]["doc_status"].items() if s not in TERMINAL}
    if bad_docs != ref_bad:
        problems.append(f"STUCK docs={bad_docs}")
    return problems


async def run_scenario(profile, name, modes, kmax, stride, out_dir):
    ref, trace = await one(profile, name, 10**9, "raise")
    if "harness_error" in ref:
        print(f"[{name}] reference failed: {ref['harness_error']}")
        return {"name": name, "ref": ref}
    if SCENARIOS[name].get("reference_op") is False:
        # rollback scenarios: the reference is "the op never happened"
        noop, _ = await one(profile, name, 10**9, "raise", skip_op=True)
        ref_final = noop["final"]
        ref_disk = noop.get("disk")
        ref_post = {k: noop.get(k) for k in ("post", "post_disk", "post_violations")}
    else:
        ref_final = ref["final"]
        ref_disk = ref.get("disk")
        ref_post = {k: ref.get(k) for k in ("post", "post_disk", "post_violations")}
    n = ref["calls"]
    ref_j = dict(ref, final=ref_final, disk=ref_disk, **ref_post)
    print(f"[{name}] reference: {n} storage calls op={ref['op'][:80]} recover={ref['recover']} "
          f"violations={ref['violations'][:3]}", flush=True)
    res = {"name": name, "profile": profile, "n": n, "trace": trace, "ref": ref_j, "ref_committed": ref, "runs": []}
    for mode in modes:
        bad = 0
        ks = list(range(1, min(n, kmax) + 1, stride))
        for k in ks:
            rec, _ = await one(profile, name, k, mode)
            # A rollback scenario whose op committed before the fault is
            # judged against the committed reference instead.
            if SCENARIOS[name].get("reference_op") is False and rec.get("final") == ref["final"]:
                probs = judge(ref, rec, name)
            else:
                probs = judge(ref_j, rec, name)
            rec["problems"] = probs
            rec["trace_at_k"] = trace[k - 1] if k - 1 < len(trace) else None
            res["runs"].append(rec)
            if probs:
                bad += 1
                print(f"  [{name}/{mode}] k={k} at={rec.get('fired')} op={rec.get('op','')[:110]!r}", flush=True)
                for p in probs:
                    print(f"      - {p[:500]}", flush=True)
        print(f"[{name}/{mode}] {bad}/{len(ks)} fault points left a problem", flush=True)
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(out_dir) / f"{profile}-{name}-{'_'.join(modes)}.json", "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="file")
    ap.add_argument("--scenario", default="ingest")
    ap.add_argument("--mode", default="raise")
    ap.add_argument("--kmax", type=int, default=100000)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.profile not in ("file", "file-faiss"):
        for k, v in DOCKER_ENV.items():
            os.environ.setdefault(k, v)
    os.makedirs(os.environ.get("HUNT_TMP", "/tmp/lightrag-r6"), exist_ok=True)
    import logging

    logging.getLogger("lightrag").setLevel(logging.CRITICAL)
    sys.argv = sys.argv[:1]  # the API config proxy parses argv
    names = list(SCENARIOS) if a.scenario == "all" else a.scenario.split(",")
    modes = ["raise", "cancel", "cancelroot", "enospc"] if a.mode == "all" else a.mode.split(",")

    async def go():
        for n in names:
            await run_scenario(a.profile, n, modes, a.kmax, a.stride, a.out)

    asyncio.run(go())


if __name__ == "__main__":
    sys.exit(main())
