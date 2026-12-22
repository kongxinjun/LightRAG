"""Round 6: Linux multi-worker (gunicorn) dead-owner recovery.

Runs INSIDE a Linux container (``hunt/r6/linux/``), where
``_reservation_recovery_enabled()`` is true:

    python hunt/r6/mw.py --rounds 12 --workers 3 --out /work/mw.jsonl

Each round starts from a cleared workspace, then SIGKILLs ONE gunicorn worker
(the one holding a connection to the fake LLM / embedding service, i.e. the one
running the work) in the middle of:

* ``proc``   -- pipeline processing (rerunnable: no fence expected; the next
  reservation reclaims the dead owner and re-runs);
* ``delete`` -- a document deletion (fenced: ``recovery_required``, writes 503;
  documented recovery is stop -> kg_integrity_repair -> start -> re-delete);
* ``clear``  -- ``DELETE /documents`` (fenced; recovery: stop, start, re-clear);
* ``admin``  -- an entity rename/merge (rerunnable kind ``admin``).

While the dead owner's reservation is still recorded the OTHER workers are
probed (pipeline_status, a scan, a text insert); after the documented recovery
the state is compared with the model (``hunt/r5/crash.check``).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "r5"))
from api_model import Api  # noqa: E402
from corpus import make_doc  # noqa: E402
from crash import check  # noqa: E402

WORK = Path(os.environ.get("MW_WORK", "/work"))
PORT = 9621
FAKE = 18950


def server_env(workers: int) -> dict:
    env = dict(os.environ)
    env.update(
        {
            "HOST": "127.0.0.1",
            "PORT": str(PORT),
            "WORKERS": str(workers),
            "WORKING_DIR": str(WORK / "rag_storage"),
            "INPUT_DIR": str(WORK / "inputs"),
            "LLM_BINDING": "openai",
            "LLM_BINDING_HOST": f"http://127.0.0.1:{FAKE}/v1",
            "LLM_BINDING_API_KEY": "fake-key",
            "LLM_MODEL": "fake-llm",
            "EMBEDDING_BINDING": "openai",
            "EMBEDDING_BINDING_HOST": f"http://127.0.0.1:{FAKE}/v1",
            "EMBEDDING_BINDING_API_KEY": "fake-key",
            "EMBEDDING_MODEL": "fake-trigram",
            "EMBEDDING_DIM": "256",
            "EMBEDDING_SEND_DIM": "false",
            "MAX_ASYNC": "4",
            "ENABLE_LLM_CACHE_FOR_EXTRACT": "true",
            "LOG_LEVEL": "INFO",
            "SUMMARY_LANGUAGE": "English",
            "TIMEOUT": "600",
        }
    )
    return env


class Server:
    def __init__(self, workers: int):
        self.workers = workers
        self.proc = None

    def start(self):
        (WORK / "rag_storage").mkdir(parents=True, exist_ok=True)
        (WORK / "inputs").mkdir(parents=True, exist_ok=True)
        log = open(WORK / "server.log", "ab")
        self.proc = subprocess.Popen(
            ["lightrag-gunicorn", "--workers", str(self.workers)],
            cwd=WORK, env=server_env(self.workers), stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + 180
        while time.time() < deadline:
            try:
                if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                    # wait for every worker to be up
                    if len(self.worker_pids()) >= self.workers:
                        return
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError("gunicorn did not come up")

    def worker_pids(self) -> list[int]:
        try:
            master = psutil.Process(self.proc.pid)
            return [c.pid for c in master.children(recursive=False) if "gunicorn" in " ".join(c.cmdline()) or True]
        except psutil.Error:
            return []

    def stop(self, sig=signal.SIGTERM):
        if self.proc is None:
            return
        try:
            os.killpg(self.proc.pid, sig)
            self.proc.wait(60)
        except Exception:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(30)
            except Exception:
                pass
        self.proc = None


def worker_talking_to_fake(srv: Server) -> list[int]:
    """Worker pids with an open TCP connection to the fake LLM/embedding port."""
    out = []
    for pid in srv.worker_pids():
        try:
            for c in psutil.Process(pid).net_connections(kind="tcp"):
                if c.raddr and c.raddr.port == FAKE and c.status == psutil.CONN_ESTABLISHED:
                    out.append(pid)
                    break
        except psutil.Error:
            pass
    return out


def wait_settled(api: Api, timeout: float = 300) -> None:
    """Like Api.wait_idle, but a DELETING row is not "moving": after a fenced
    deletion it waits for the operator's re-issued delete, not for the pipeline."""
    deadline = time.time() + timeout
    stable = 0
    while time.time() < deadline:
        p = api.pipeline()
        c = api.counts()
        busy = p.get("busy") or p.get("request_pending") or p.get("scanning")
        moving = any(c.get(k) for k in ("pending", "parsing", "analyzing", "processing", "preprocessed"))
        stable = stable + 1 if not busy and not moving else 0
        if stable >= 2:
            return
        time.sleep(0.3)
    raise AssertionError(f"not settled after {timeout}s: {p.get('latest_message')} counts={c}")


def probe_others(api: Api) -> dict:
    """What the surviving workers say while the dead owner is still recorded."""
    out = {}
    try:
        out["pipeline_status"] = {k: v for k, v in api.pipeline().items()
                                  if k in ("busy", "scanning", "destructive_busy", "recovery_required", "recovery_kind", "job_name")}
    except Exception as e:
        out["pipeline_status"] = repr(e)[:200]
    raw = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=60)
    r = raw.post("/documents/scan")
    out["scan"] = (r.status_code, r.text[:160])
    r = raw.post("/documents/text", json={"text": "Probe doc Alice Chen hired Bob Rivera to lead Project Atlas. The internal reference code is mkprobex.", "file_source": f"probe_{time.time()}.txt"})
    out["insert"] = (r.status_code, r.text[:200])
    t0 = time.time()
    try:
        r = raw.get("/health")
        out["health"] = r.status_code
    except httpx.TimeoutException:
        out["health"] = "TIMEOUT"
    out["health_s"] = round(time.time() - t0, 1)
    if out["health"] == "TIMEOUT" or out["health_s"] > 20:
        dump_stacks(out)
    return out


def dump_stacks(out: dict, srv: "Server | None" = None) -> None:
    """py-spy every gunicorn process (needs --cap-add SYS_PTRACE)."""
    pids = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        if "gunicorn" in " ".join(p.info.get("cmdline") or []) or "lightrag" in " ".join(p.info.get("cmdline") or []):
            pids.append(p.info["pid"])
    path = WORK / f"stacks_{int(time.time())}.txt"
    with open(path, "w") as fh:
        for pid in pids:
            r = subprocess.run(["py-spy", "dump", "--pid", str(pid)], capture_output=True, text=True, timeout=60)
            fh.write(f"===== pid {pid}\n{r.stdout}{r.stderr}\n")
    out["stacks"] = str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--docs", type=int, default=6)
    ap.add_argument("--kinds", default="proc,delete,clear,admin")
    ap.add_argument("--out", default=str(WORK / "mw.jsonl"))
    ap.add_argument("--seed", type=int, default=6)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    kinds = a.kinds.split(",")
    fake = httpx.Client(base_url=f"http://127.0.0.1:{FAKE}", timeout=30)
    srv = Server(a.workers)
    srv.start()
    base = f"http://127.0.0.1:{PORT}"
    for rnd in range(a.rounds):
        kind = kinds[rnd % len(kinds)]
        api = Api(base)
        row: dict = {"round": rnd, "kind": kind}
        fake.post("/admin/config", json={"delay": {}})
        api.wait_idle(300)
        api.retry_busy(lambda: api.req("DELETE", "/documents"), "clear")
        api.wait_idle(300)
        batch = [make_doc(70000 + rnd * 100 + i, n_sent=5) for i in range(a.docs)]
        srcs = [f"m{rnd}_{i}.txt" for i in range(a.docs)]
        texts, markers = {}, {}
        if kind != "proc":
            r = api.req("POST", "/documents/texts", json={"texts": [b[0] for b in batch], "file_sources": srcs})
            api.wait_idle(300)
        delays = {"proc": {"extract": 0.8, "glean": 0.3, "summary": 0.3, "embed": 0.2},
                  "delete": {"embed": 1.0, "summary": 0.6, "extract": 0.6},
                  "clear": {},
                  "admin": {"embed": 1.5}}[kind]
        fake.post("/admin/config", json={"delay": delays})
        if kind == "proc":
            r = api.req("POST", "/documents/texts", json={"texts": [b[0] for b in batch], "file_sources": srcs})
        track = r.json()["track_id"]
        listed = []
        for _ in range(200):
            listed = api.req("GET", f"/documents/track_status/{track}").json()["documents"]
            if len(listed) >= a.docs:
                break
            time.sleep(0.05)
        for d in listed:
            k = srcs.index(d["file_path"])
            texts[d["id"]], markers[d["id"]] = batch[k]
        deleted = []
        t_op = time.time()
        if kind == "delete":
            deleted = rng.sample(sorted(texts), 2)
            row["delete_resp"] = api.req("DELETE", "/documents/delete_document",
                                         json={"doc_ids": deleted, "delete_file": False, "delete_llm_cache": False}).json().get("status")
        elif kind == "clear":
            # clear is fast: fire it from a thread and kill all workers a few ms later
            import threading

            th = threading.Thread(target=lambda: row.__setitem__("clear_resp", api.req("DELETE", "/documents").status_code))
            th.start()
        elif kind == "admin":
            g = api.graph()
            names = sorted(n["id"] for n in g["nodes"])
            src = rng.choice(names)
            row["admin"] = f"rename {src}"
            import threading

            th = threading.Thread(target=lambda: row.__setitem__(
                "admin_resp", api.req("POST", "/graph/entity/edit", json={"entity_name": src, "updated_data": {"entity_name": src + " Renamed"}, "allow_rename": True}).status_code))
            th.start()
        # find the worker doing the work and SIGKILL it
        victim = None
        deadline = time.time() + (0.05 + rng.random() * 0.3 if kind == "clear" else 6 + rng.random() * 6)
        if kind in ("proc", "delete", "admin"):
            time.sleep(rng.uniform(0.5, 3.0))
            while time.time() < deadline and victim is None:
                busy = worker_talking_to_fake(srv)
                if busy:
                    victim = busy[0]
                    break
                time.sleep(0.05)
        else:
            time.sleep(max(0.0, deadline - time.time()))
            victim = rng.choice(srv.worker_pids())
        row["victim"] = victim
        row["kill_after_s"] = round(time.time() - t_op, 2)
        if victim is None:
            row["note"] = "no worker talking to the fake: work already finished"
        else:
            os.kill(victim, signal.SIGKILL)
        fake.post("/admin/config", json={"delay": {}})
        time.sleep(3)  # gunicorn respawns the worker
        api = Api(base)
        row["others"] = probe_others(api)
        if row["others"].get("health") == "TIMEOUT":
            row["note"] = "HANG: /health timed out after the kill; stacks dumped"
            with open(a.out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            print(json.dumps(row, ensure_ascii=False, default=str), flush=True)
            if os.environ.get("MW_STOP_ON_HANG", "1") == "1":
                return
            # restart the whole service (the only way out) and check it heals
            srv.stop(signal.SIGKILL)
            srv.start()
            api = Api(base)
            try:
                wait_settled(api, 300)
                row["after_restart"] = "settled"
            except AssertionError as e:
                row["after_restart"] = str(e)[:200]
            hangs = int(os.environ.get("MW_HANGS", "0")) + 1
            os.environ["MW_HANGS"] = str(hangs)
            print(json.dumps({"hang_round": rnd, "after_restart": row["after_restart"], "hangs_so_far": hangs}), flush=True)
            continue
        # documented recovery
        ps = api.pipeline()
        row["fenced"] = bool(ps.get("recovery_required"))
        if row["fenced"]:
            # FileProcessingPipeline.md 8.5 cause 1: stop, repair report, start, re-run
            srv.stop()
            rep = subprocess.run([sys.executable, "-m", "lightrag.tools.kg_integrity_repair", "--verbose"], capture_output=True, text=True,
                                 env=server_env(a.workers), cwd=WORK)
            row["repair_report_rc"] = rep.returncode
            row["repair_report_tail"] = (rep.stdout + rep.stderr)[-600:]
            srv.start()
            api = Api(base)
        try:
            wait_settled(api, 300)
        except AssertionError as e:
            row["stuck"] = str(e)[:300]
        if kind == "delete":
            docs, _ = api.all_docs()
            remaining = [i for i in deleted if any(d["id"] == i for d in docs)]
            row["delete_survivors"] = [(i, next(d["status"] for d in docs if d["id"] == i)) for i in remaining]
            if remaining:
                rr = api.retry_busy(lambda: api.req("DELETE", "/documents/delete_document", json={"doc_ids": remaining, "delete_file": False, "delete_llm_cache": False}), "delete")
                row["redelete"] = rr.status_code
                api.wait_idle(300)
            for i in deleted:
                texts.pop(i, None)
        if kind == "clear":
            r = api.retry_busy(lambda: api.req("DELETE", "/documents"), "clear")
            row["reclear"] = r.status_code
            api.wait_idle(300)
            texts, markers = {}, {}
        sc = api.retry_busy(lambda: api.req("POST", "/documents/scan"), "scan")
        row["scan"] = sc.json().get("status")
        api.wait_idle(300)
        rr = api.retry_busy(lambda: api.req("POST", "/documents/reprocess_failed"), "reprocess")
        api.wait_idle(300)
        # the probe doc of probe_others is part of the model when it landed
        docs, _ = api.all_docs()
        for d in docs:
            if (d.get("file_path") or "").startswith("probe_"):
                texts[d["id"]] = "Probe doc Alice Chen hired Bob Rivera to lead Project Atlas. The internal reference code is mkprobex."
                markers[d["id"]] = "mkprobex"
        if kind == "admin":
            row["final"] = {"note": "admin round: graph model not tracked across a rename",
                            "status": sorted(d["status"] for d in docs)}
            g = api.graph()
            nodes = {n["id"] for n in g["nodes"]}
            row["final"]["dangling"] = [(e["source"], e["target"]) for e in g["edges"] if e["source"] not in nodes or e["target"] not in nodes]
        else:
            row["final"] = check(api, texts, markers)
        flags = [k for k in ("missing_nodes", "missing_edges", "extra_nodes", "extra_edges", "dangling", "chunk_missing", "unknown_docs") if row["final"].get(k)]
        if any(s != "processed" for s in row["final"]["status"]):
            flags.append("not_all_processed")
        row["flags"] = flags
        with open(a.out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        print(json.dumps({k: row.get(k) for k in ("round", "kind", "victim", "kill_after_s", "others", "fenced", "stuck", "delete_survivors", "flags")}, ensure_ascii=False, default=str), flush=True)
    srv.stop()


if __name__ == "__main__":
    main()
