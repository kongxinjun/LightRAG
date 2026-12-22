"""Minimal repro: PGGraphStorage & PGTableGraphStorage search_labels miss exact Turkish İ / Greek Σ names."""

from __future__ import annotations

import asyncio
import sys

from hunt.r9 import open_rag


async def main() -> int:
    failures = 0
    for profile in ("file", "pg", "pg-table"):
        async with open_rag(profile=profile) as (rag, _llm, _wdir, _ws):
            await rag.acreate_entity("İstanbul", {"description": "Turkish city", "entity_type": "geo"})
            await rag.acreate_entity("ΝΙΚΟΣ", {"description": "Greek name", "entity_type": "person"})
            r_tr = await rag.chunk_entity_relation_graph.search_labels("İstanbul", limit=10)
            r_gr = await rag.chunk_entity_relation_graph.search_labels("ΝΙΚΟΣ", limit=10)
            ok = ("İstanbul" in r_tr) and ("ΝΙΚΟΣ" in r_gr)
            status = "PASS" if ok else "FAIL"
            if not ok:
                failures += 1
            print(f"[{status}] {profile:10s} İstanbul={r_tr} ΝΙΚΟΣ={r_gr}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
