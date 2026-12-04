"""Round 6: a real full disk under WORKING_DIR (macOS disk image).

    python -m hunt.r6.diskfull --mount /Volumes/hunt6df [--free 0,4096,...] [--op ingest|delete]

The caller creates and attaches a small HFS+ image (``hdiutil``) and passes its
mount point. For every ``free`` value: a fresh working dir on the volume gets
the base documents, a filler file then eats the volume down to ``free`` bytes,
the operation runs, the filler is removed, the documented recovery runs
(``reprocess_failed`` + ``scan`` for ingest, re-issue for delete), and the
end state -- in memory, on disk, and after a cold reload in a fresh process --
is compared with a clean run on the same volume.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from hunt.r6 import sfault
from hunt.state import check_invariants, diff, snapshot


def fill(mount: Path, leave: int) -> Path | None:
    filler = mount / "filler.bin"
    st = os.statvfs(mount)
    free = st.f_bavail * st.f_frsize
    size = free - leave
    if size <= 0:
        return None
    with open(filler, "wb") as f:
        chunk = b"\0" * (1 << 20)
        remaining = size
        try:
            while remaining > 0:
                n = min(remaining, len(chunk))
                f.write(chunk[:n])
                remaining -= n
        except OSError:
            pass
    return filler


def free_bytes(mount: Path) -> int:
    st = os.statvfs(mount)
    return st.f_bavail * st.f_frsize


COLD = r'''
import asyncio, json, sys, logging
sys.argv = sys.argv[:1]
logging.getLogger("lightrag").setLevel(logging.CRITICAL)
from hunt.run_scenario import make_rag
from hunt.state import snapshot, check_invariants
from hunt.r6.sfault import logical
async def main(wd, ws):
    try:
        rag, _ = await make_rag("file", wd, ws)
    except Exception as e:
        print(json.dumps({"load_error": f"{type(e).__name__}: {e}"[:400]})); return
    s = await snapshot(rag)
    print(json.dumps({"logical": logical(s), "violations": check_invariants(s)}, default=str))
asyncio.run(main(%r, %r))
'''


def cold_load(wd: str, ws: str) -> dict:
    """Snapshot a byte copy of the working dir from a fresh process: what a
    restart right now (a crash) would load. A copy, because the live process
    still holds the working-directory claim."""
    import tempfile

    copy = Path(tempfile.mkdtemp(prefix="dfcold-", dir="/tmp/lightrag-r6")) / "wd"
    shutil.copytree(wd, copy, ignore=shutil.ignore_patterns("filler.bin", "*.lock"))
    try:
        out = subprocess.run([sys.executable, "-c", COLD % (str(copy), ws)], capture_output=True, text=True,
                             cwd=str(Path(__file__).resolve().parents[2]), timeout=300,
                             env=dict(os.environ, INPUT_DIR=str(copy / "inputs")))
    finally:
        shutil.rmtree(copy.parent, ignore_errors=True)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
    if not lines:
        return {"load_error": "no output: " + out.stderr[-400:]}
    return json.loads(lines[-1])


async def one(mount: Path, op: str, leave: int | None):
    wd = mount / f"wd_{uuid.uuid4().hex[:6]}"
    wd.mkdir()
    ws = f"df_{uuid.uuid4().hex[:6]}"
    from hunt.run_scenario import make_rag

    os.environ["INPUT_DIR"] = str(wd / "inputs")
    rag, llm = await make_rag("file", str(wd), ws)
    (wd / "inputs" / ws).mkdir(parents=True, exist_ok=True)
    ctx = sfault.Ctx(rag, wd / "inputs" / ws)
    ctx.input_base = wd / "inputs"
    ctx.llm = llm
    rec = {"leave": leave}
    filler = None
    try:
        await sfault._ins(ctx, ["d1", "d2"])
        if leave is not None:
            filler = fill(mount, leave)
        rec["free_before_op"] = free_bytes(mount)
        try:
            if op == "ingest":
                await rag.ainsert([sfault.DOCS["d3"], sfault.NEW], ids=["d3", "d4"], file_paths=["d3.txt", "d4.txt"])
                rec["op"] = "returned"
            elif op == "delete":
                r = await rag.adelete_by_doc_id("d1")
                rec["op"] = sfault._del_result(r)
            elif op == "rename":
                await rag.aedit_entity("Alice", {"entity_name": "Alicia"})
                rec["op"] = "returned"
        except BaseException as e:  # noqa: BLE001
            rec["op"] = f"raised {type(e).__name__}: {str(e)[:200]}"
        s = await snapshot(rag)
        rec["after_op"] = sfault.logical(s)
        if filler is not None:
            filler.unlink()
        rec["disk_after_op"] = sfault.disk_logical(str(wd), ws)
        rec["cold_after_op"] = cold_load(str(wd), ws)  # crash right after the failure
        # documented recovery
        if op == "ingest":
            rec["recover"] = await sfault._recover_pipeline(ctx)
        elif op == "delete":
            r = await rag.adelete_by_doc_id("d1")
            rec["recover"] = [sfault._del_result(r)]
        elif op == "rename" and not rec["op"].startswith("returned"):
            try:
                await rag.aedit_entity("Alice", {"entity_name": "Alicia"})
                rec["recover"] = ["ok"]
            except Exception as e:  # noqa: BLE001
                rec["recover"] = [f"retry raised {type(e).__name__}: {str(e)[:160]}"]
        await ctx.drain()
        s = await snapshot(rag)
        rec["final"] = sfault.logical(s)
        rec["violations"] = check_invariants(s)
        rec["ps"] = await sfault.pstatus(rag)
        rec["disk"] = sfault.disk_logical(str(wd), ws)
        rec["cold"] = cold_load(str(wd), ws)
    finally:
        if filler is not None and filler.exists():
            filler.unlink()
        try:
            await rag.finalize_storages()
        except Exception:
            pass
        shutil.rmtree(wd, ignore_errors=True)
    return rec


def judge(ref, rec):
    p = []
    if rec["final"] != ref["final"]:
        p.append("STATE: " + "; ".join(diff(ref["final"], rec["final"])[:5]))
    if rec["disk"] != ref["disk"]:
        p.append("DISK: " + "; ".join(diff(ref["disk"], rec["disk"])[:5]))
    c, rc = rec["cold"], ref["cold"]
    if "load_error" in c:
        p.append("COLD LOAD ERROR after recovery: " + c["load_error"])
    elif c.get("logical") != rc.get("logical"):
        p.append("COLD: " + "; ".join(diff(rc.get("logical"), c.get("logical"))[:5]))
    ca = rec["cold_after_op"]
    if "load_error" in ca:
        p.append("COLD LOAD ERROR right after the failure (crash then): " + ca["load_error"])
    new_v = [v for v in rec["violations"] if v not in ref["violations"]]
    if new_v:
        p.append(f"INVARIANT {new_v[:4]}")
    if any(rec["ps"].get(x) for x in ("busy", "destructive_busy", "recovery_required")):
        p.append(f"STUCK {rec['ps']}")
    return p


async def main_async(mount, op, frees):
    ref = await one(mount, op, None)
    print(f"[{op}] reference op={ref['op'][:100]} recover={ref.get('recover')}", flush=True)
    out = {"op": op, "ref": ref, "runs": []}
    for leave in frees:
        rec = await one(mount, op, leave)
        rec["problems"] = judge(ref, rec)
        out["runs"].append(rec)
        print(f"  leave={leave} free_before_op={rec.get('free_before_op')} op={rec['op'][:150]!r} recover={str(rec.get('recover'))[:200]}", flush=True)
        for pr in rec["problems"]:
            print("     -", pr[:600], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mount", required=True)
    ap.add_argument("--op", default="ingest")
    ap.add_argument("--free", default="0,1024,4096,8192,16384,32768,65536,131072,262144")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sys.argv = sys.argv[:1]
    import logging

    logging.getLogger("lightrag").setLevel(logging.CRITICAL)
    os.environ.setdefault("HUNT_POST", "0")
    res = asyncio.run(main_async(Path(a.mount), a.op, [int(x) for x in a.free.split(",")]))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
