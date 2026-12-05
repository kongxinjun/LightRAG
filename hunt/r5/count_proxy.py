"""Counting pass-through proxy: forwards every request unchanged, never throttles or retries.

    <lightrag-venv>/bin/python hunt/r5/count_proxy.py --upstream https://ark.cn-beijing.volces.com/api/plan/v3 \
        --port 18980 --log /tmp/lr4892/ark/proxy.jsonl

Point ``EMBEDDING_BINDING_HOST`` (and optionally ``LLM_BINDING_HOST``) here to
see what the provider answered LightRAG: one JSON line per request with the
time, path, number of embedding inputs, status, ``Retry-After`` /
``retry-after-ms`` / ``x-ratelimit-*`` response headers and, on an error, the
first 300 characters of the body. Request headers (the caller's
Authorization included) are forwarded but never logged.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response

STATS: Counter = Counter()


def build(upstream: str, log_path: str) -> FastAPI:
    app = FastAPI()
    client = httpx.AsyncClient(base_url=upstream.rstrip("/"), timeout=httpx.Timeout(900.0))
    log = open(log_path, "a", encoding="utf-8")

    @app.get("/_proxy/stats")
    async def stats() -> dict:
        return dict(STATS)

    @app.api_route("/{path:path}", methods=["GET", "POST"])
    async def forward(path: str, request: Request) -> Response:
        body = await request.body()
        headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length", "accept-encoding")}
        kind = "embed" if path.endswith("embeddings") else "chat" if "chat" in path else "other"
        items = 0
        if kind == "embed":
            try:
                inp = json.loads(body).get("input")
                items = 1 if isinstance(inp, str) else len(inp or [])
            except ValueError:
                pass
        start = time.time()
        r = await client.request(request.method, "/" + path, content=body, headers=headers)
        STATS[f"{kind}:{r.status_code}"] += 1
        if kind == "embed":
            STATS[f"embed_items:{r.status_code}"] += items
        rec = {"t": round(start, 2), "dt": round(time.time() - start, 2), "kind": kind, "items": items, "status": r.status_code}
        rec["hdr"] = {k: v for k, v in r.headers.items() if k.lower() in ("retry-after", "retry-after-ms") or k.lower().startswith("x-ratelimit")}
        if r.status_code != 200:
            rec["body"] = r.text[:300]
        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log.flush()
        out_headers = {k: v for k, v in r.headers.items() if k.lower() not in ("content-length", "content-encoding", "transfer-encoding", "connection")}
        return Response(content=r.content, status_code=r.status_code, headers=out_headers)

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--port", type=int, default=18980)
    ap.add_argument("--log", required=True)
    args = ap.parse_args()
    uvicorn.run(build(args.upstream, args.log), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
