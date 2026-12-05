"""Small synchronous/async helpers around the LightRAG REST API used by the probes.

Only management calls the probes need to set up state (insert, delete, wait
for the pipeline, list documents, edit the graph) and the raw ``/query/data``
call. Works in either venv: it needs only ``httpx``.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx


class LR:
    def __init__(self, base_url: str, timeout: float = 600):
        self.base = base_url.rstrip("/")
        self.http = httpx.Client(base_url=self.base, timeout=timeout)

    def close(self) -> None:
        self.http.close()

    def insert_texts(self, texts: list[str], sources: list[str]) -> dict:
        r = self.http.post("/documents/texts", json={"texts": texts, "file_sources": sources})
        r.raise_for_status()
        return r.json()

    def insert_text(self, text: str, source: str) -> dict:
        r = self.http.post("/documents/text", json={"text": text, "file_source": source})
        r.raise_for_status()
        return r.json()

    def upload(self, name: str, data: bytes) -> httpx.Response:
        return self.http.post("/documents/upload", files={"file": (name, data, "text/plain")})

    def pipeline(self) -> dict:
        r = self.http.get("/documents/pipeline_status")
        r.raise_for_status()
        return r.json()

    def wait_idle(self, timeout: float = 3600, poll: float = 0.5) -> float:
        start = time.time()
        time.sleep(poll)
        while time.time() - start < timeout:
            p = self.pipeline()
            if not p.get("busy") and not p.get("request_pending"):
                counts = self.status_counts()
                if not counts.get("pending") and not counts.get("processing") and not counts.get("preprocessed"):
                    return time.time() - start
            time.sleep(poll)
        raise TimeoutError("pipeline not idle")

    def status_counts(self) -> dict:
        r = self.http.get("/documents/status_counts")
        r.raise_for_status()
        return r.json().get("status_counts", {})

    def docs(self, status: str | None = None) -> list[dict]:
        out, page = [], 1
        while True:
            body: dict[str, Any] = {"page": page, "page_size": 200, "sort_field": "created_at", "sort_direction": "asc"}
            if status:
                body["status_filter"] = status
            r = self.http.post("/documents/paginated", json=body)
            r.raise_for_status()
            data = r.json()
            out.extend(data.get("documents", []))
            if page >= data.get("pagination", {}).get("total_pages", 1):
                return out
            page += 1

    def delete(self, doc_ids: list[str], delete_file: bool = False, delete_llm_cache: bool = False) -> dict:
        r = self.http.request("DELETE", "/documents/delete_document", json={"doc_ids": doc_ids, "delete_file": delete_file, "delete_llm_cache": delete_llm_cache})
        return {"status_code": r.status_code, **(r.json() if r.headers.get("content-type", "").startswith("application/json") else {})}

    def clear(self) -> dict:
        r = self.http.delete("/documents")
        return r.json()

    def query_data(self, query: str, **params) -> dict:
        r = self.http.post("/query/data", json={"query": query, **params})
        return {"http": r.status_code, **r.json()}

    def post(self, path: str, body: dict) -> httpx.Response:
        return self.http.post(path, json=body)


async def aquery_data(client: httpx.AsyncClient, query: str, **params) -> tuple[int, dict, float]:
    start = time.perf_counter()
    r = await client.post("/query/data", json={"query": query, **params})
    return r.status_code, r.json(), time.perf_counter() - start


def run(coro):
    return asyncio.run(coro)
