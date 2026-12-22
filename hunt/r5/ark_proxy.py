"""Throttling pass-through proxy for a rate-limited OpenAI-compatible provider.

    <lightrag-venv>/bin/python hunt/phase2/ark_proxy.py --upstream https://ark.cn-beijing.volces.com/api/plan/v3 \
        --port 18950 [--embed-concurrency 1] [--chat-concurrency 12]

The Ark account behind the phase 2 runs answers bursts with HTTP 429 on both
chat and embeddings, and a single 429 during a file-backend vector flush halts
LightRAG's whole pipeline. Pointing ``LLM_BINDING_HOST`` and
``EMBEDDING_BINDING_HOST`` here serializes embeddings, caps chat concurrency
and retries 429/5xx with backoff, so a rate limit costs time instead of failing
documents. Request headers (including the caller's Authorization) are passed
through unchanged; the proxy holds no credentials and logs only counts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from collections import Counter

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response

STATS: Counter = Counter()


class ItemBucket:
    """Token bucket counted in embedding inputs: the account limits inputs per minute, not requests.

    Small requests (queries) may use a reserve that bulk index flushes leave
    free, so a running ingestion cannot starve a query past its timeout.
    """

    def __init__(self, per_minute: float, reserve: int = 8):
        self.rate = per_minute / 60.0
        # Room for one full split part plus the reserve kept for small requests.
        self.capacity = max(per_minute / 2, reserve + 8)
        self.tokens = self.capacity
        self.reserve = reserve
        self.stamp = time.monotonic()

    async def take(self, items: int, *, small: bool) -> None:
        while True:
            now = time.monotonic()
            self.tokens = min(self.capacity, self.tokens + (now - self.stamp) * self.rate)
            self.stamp = now
            if self.tokens >= items + (0 if small else self.reserve):
                self.tokens -= items
                return
            await asyncio.sleep(0.2)


def _tokens(text: str) -> int:
    """Rough token estimate: one per CJK character, one per four other characters."""
    cjk = sum(1 for char in text if "\u3400" <= char <= "\u9fff")
    return cjk + (len(text) - cjk) // 4 + 1


def split_inputs(inputs: list[str], budget: int, max_items: int = 5) -> list[list[int]]:
    """Group input indexes so each group stays under ``budget`` estimated tokens and ``max_items`` inputs."""
    groups: list[list[int]] = [[]]
    used = 0
    for index, text in enumerate(inputs):
        cost = _tokens(text)
        if groups[-1] and (used + cost > budget or len(groups[-1]) >= max_items):
            groups.append([])
            used = 0
        groups[-1].append(index)
        used += cost
    return groups


def build(upstream: str, embed_concurrency: int, chat_concurrency: int, max_wait: float, embed_budget: int, items_per_minute: float) -> FastAPI:
    app = FastAPI()
    bucket = ItemBucket(items_per_minute)
    client = httpx.AsyncClient(base_url=upstream.rstrip("/"), timeout=900)
    sems = {"embeddings": asyncio.Semaphore(embed_concurrency), "chat": asyncio.Semaphore(chat_concurrency)}

    @app.get("/_stats")
    async def stats() -> dict:
        return dict(STATS)

    @app.api_route("/{path:path}", methods=["POST", "GET"])
    async def forward(path: str, request: Request) -> Response:
        kind = "embeddings" if path.endswith("embeddings") else "chat"
        body = await request.body()
        headers = {k: v for k, v in request.headers.items() if k.lower() in {"authorization", "content-type", "accept"}}
        if kind == "embeddings":
            payload = json.loads(body)
            inputs = payload.get("input")
            if isinstance(inputs, list) and len(inputs) > 1:
                groups = split_inputs(inputs, embed_budget)
                if len(groups) > 1:
                    # The account limit is per token window: one large batch can
                    # never pass, so send token-bounded parts and merge them.
                    STATS["embeddings:split"] += 1
                    merged, usage = [], Counter()
                    for group in groups:
                        part = json.dumps({**payload, "input": [inputs[i] for i in group]}).encode()
                        r = await send(kind, request.method, path, part, headers, items=len(group))
                        if r.status_code != 200:
                            return Response(r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))
                        data = r.json()
                        for item in data["data"]:
                            merged.append({**item, "index": group[item["index"]]})
                        usage.update(data.get("usage") or {})
                    out = {**data, "data": sorted(merged, key=lambda item: item["index"]), "usage": dict(usage)}
                    return Response(json.dumps(out).encode(), status_code=200, media_type="application/json")
        items = 0
        if kind == "embeddings":
            inputs = json.loads(body).get("input")
            items = len(inputs) if isinstance(inputs, list) else 1
        r = await send(kind, request.method, path, body, headers, items=items)
        return Response(r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))

    async def send(kind: str, method: str, path: str, body: bytes, headers: dict, items: int = 0) -> httpx.Response:
        deadline = time.monotonic() + max_wait
        delay = 2.0
        async with sems[kind]:
            while True:
                if items:
                    await bucket.take(items, small=items <= 3)
                STATS[f"{kind}:sent"] += 1
                try:
                    r = await client.request(method, "/" + path, content=body, headers=headers)
                except httpx.HTTPError:
                    STATS[f"{kind}:neterr"] += 1
                    r = None
                if r is not None and r.status_code not in (429, 500, 502, 503, 504):
                    STATS[f"{kind}:{r.status_code}"] += 1
                    return r
                if r is not None:
                    STATS[f"{kind}:retry{r.status_code}"] += 1
                if time.monotonic() + delay > deadline:
                    STATS[f"{kind}:gaveup"] += 1
                    return r if r is not None else httpx.Response(502, json={"error": "upstream unreachable"})
                await asyncio.sleep(delay + random.random())
                delay = min(delay * 1.6, 10.0)

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--port", type=int, default=18950)
    ap.add_argument("--embed-concurrency", type=int, default=1)
    ap.add_argument("--chat-concurrency", type=int, default=12)
    ap.add_argument("--max-wait", type=float, default=900)
    ap.add_argument("--embed-budget", type=int, default=2500, help="estimated tokens per upstream embedding request")
    ap.add_argument("--items-per-minute", type=float, default=50, help="embedding inputs per minute across all callers")
    args = ap.parse_args()
    uvicorn.run(build(args.upstream, args.embed_concurrency, args.chat_concurrency, args.max_wait, args.embed_budget, args.items_per_minute), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
