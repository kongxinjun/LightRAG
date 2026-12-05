"""Start and stop a real ``lightrag-server`` (file storage) wired to the fakes.

    python hunt/lrserver.py start --name p1 --port 19621 --lightrag /path/to/LightRAG [--real-embedding] [--max-async 4]
    python hunt/lrserver.py stop --name p1

Runs entirely under ``$HUNT_TMP`` (default ``/tmp/lrseam``): ``<name>/rag_storage``,
``<name>/inputs`` and ``<name>/server.log``; the server's cwd is that directory,
so no ``.env`` from a checkout is picked up. The chat model is the fake
OpenAI service (``hunt/fake_openai.py``) unless ``--real-llm`` is given, which
reads ``LLM_*`` from the same file the same way. Embeddings come from the fake service
unless ``--real-embedding`` is given; then the embedding settings are read from
``~/.config/lightrag/ark.env`` at runtime and passed to the child through its
environment only. Nothing from that file is written to disk or printed.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import urllib.request

HUNT_TMP = Path(os.environ.get("HUNT_TMP", "/tmp/lightrag-r5"))
ARK_ENV = Path.home() / ".config/lightrag/ark.env"


def _ark_env(prefix: str = "EMBEDDING_") -> dict[str, str]:
    env = {}
    for line in ARK_ENV.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.startswith(prefix):
            env[key] = value.strip().strip('"').strip("'")
    return env


def wait_http(url: str, timeout: float = 120) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status < 500:
                    return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(url)


def start(args: argparse.Namespace) -> None:
    base = HUNT_TMP / args.name
    (base / "rag_storage").mkdir(parents=True, exist_ok=True)
    (base / "inputs").mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "EMBEDDING_", "OPENAI_"))}
    env.update(
        {
            "HOST": "127.0.0.1",
            "PORT": str(args.port),
            "WORKING_DIR": args.working_dir or str(base / "rag_storage"),
            "INPUT_DIR": args.input_dir or str(base / "inputs"),
            "LLM_BINDING": "openai",
            "LLM_BINDING_HOST": f"http://127.0.0.1:{args.fake_port}/v1",
            "LLM_BINDING_API_KEY": "fake-key",
            "LLM_MODEL": "fake-llm",
            "MAX_ASYNC": str(args.max_async),
            "ENABLE_LLM_CACHE": "true" if args.llm_cache else "false",
            "ENABLE_LLM_CACHE_FOR_EXTRACT": "true",
            "LOG_LEVEL": "INFO",
            "TIMEOUT": "600",
            "LLM_TIMEOUT": "600",
            "SUMMARY_LANGUAGE": "English",
        }
    )
    if args.real_llm:
        # Real chat model for extraction, keywords and summaries (phase 2).
        # Thinking is turned off: extraction does not need it and it multiplies cost.
        env.update(_ark_env("LLM_"))
        env["OPENAI_LLM_EXTRA_BODY"] = '{"thinking": {"type": "disabled"}}'
    if args.real_embedding:
        env.update(_ark_env("EMBEDDING_"))
        env.setdefault("EMBEDDING_FUNC_MAX_ASYNC", "1")
        env["EMBEDDING_BATCH_NUM"] = "10"
    else:
        env.update(
            {
                "EMBEDDING_BINDING": "openai",
                "EMBEDDING_BINDING_HOST": f"http://127.0.0.1:{args.fake_port}/v1",
                "EMBEDDING_BINDING_API_KEY": "fake-key",
                "EMBEDDING_MODEL": "fake-trigram",
                "EMBEDDING_DIM": "256",
                "EMBEDDING_SEND_DIM": "false",
            }
        )
    for item in args.env or []:
        key, value = item.split("=", 1)
        env[key] = value
    if args.workspace:
        env["WORKSPACE"] = args.workspace
    exe = Path(args.lightrag) / ".venv/bin/lightrag-server"
    cmd = [str(exe)]
    if args.exe:
        cmd = [args.exe]
    if args.coverage:
        # One data file per server (parallel mode); never `coverage combine`
        # over pytest-cov data -- combine these files explicitly by path.
        py = Path(args.lightrag) / ".venv/bin/python"
        rc = base / "coveragerc"
        rc.write_text(
            "[run]\nbranch = true\nparallel = true\nsigterm = true\n"
            f"source = {Path(args.lightrag) / 'lightrag'}\n"
            f"data_file = {HUNT_TMP / 'cov' / '.coverage'}\n"
        )
        (HUNT_TMP / "cov").mkdir(parents=True, exist_ok=True)
        cmd = [str(py), "-m", "coverage", "run", f"--rcfile={rc}", "-m", "lightrag.api.lightrag_server"]
    log = open(base / "server.log", "ab")
    proc = subprocess.Popen(cmd, cwd=base, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (base / "server.pid").write_text(str(proc.pid))
    (base / "server.json").write_text(json.dumps({"port": args.port, "real_embedding": args.real_embedding, "real_llm": args.real_llm, "max_async": args.max_async}))
    wait_http(f"http://127.0.0.1:{args.port}/health", timeout=args.wait)
    print(json.dumps({"pid": proc.pid, "port": args.port, "base": str(base)}))


def stop(args: argparse.Namespace) -> None:
    sig = signal.SIGKILL if getattr(args, "kill", False) else signal.SIGTERM
    pid_file = HUNT_TMP / args.name / "server.pid"
    if not pid_file.exists():
        print("not running")
        return
    pid = int(pid_file.read_text())
    try:
        os.killpg(pid, sig)
        for _ in range(100):
            os.kill(pid, 0)
            time.sleep(0.2)
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    pid_file.unlink()
    print(f"stopped {pid}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--name", required=True)
    s.add_argument("--port", type=int, default=19621)
    s.add_argument("--fake-port", type=int, default=18900)
    s.add_argument("--lightrag", default=os.environ.get("LIGHTRAG_DIR", str(Path(__file__).resolve().parents[2])))
    s.add_argument("--exe", default=None, help="lightrag-server executable of another install (P5)")
    s.add_argument("--real-embedding", action="store_true")
    s.add_argument("--real-llm", action="store_true", help="chat model from ark.env LLM_* instead of the fake")
    s.add_argument("--max-async", type=int, default=4)
    s.add_argument("--llm-cache", action=argparse.BooleanOptionalAction, default=True)
    s.add_argument("--env", action="append", help="extra KEY=VALUE for the server")
    s.add_argument("--wait", type=float, default=180)
    s.add_argument("--coverage", action="store_true")
    s.add_argument("--workspace", default=None)
    s.add_argument("--working-dir", default=None)
    s.add_argument("--input-dir", default=None)
    t = sub.add_parser("stop")
    t.add_argument("--name", required=True)
    t.add_argument("--kill", action="store_true", help="SIGKILL (crash) instead of SIGTERM")
    args = ap.parse_args()
    {"start": start, "stop": stop}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
