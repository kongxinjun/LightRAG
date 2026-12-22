"""Minimal reproducer for C2: lightrag-diff-graph false-positive diff across Mongo/OpenSearch.

Exports a graph from NetworkX, imports it into each DB backend via
``lightrag-import-graph``, re-exports it, and runs ``lightrag-diff-graph
--ignore-field created_at``. PG/Neo4j/Memgraph return identical=true (exit 0),
while MongoGraphStorage and OpenSearchGraphStorage report 100% of nodes and
edges as changed due to backend-managed fields (_id, source_ids,
source_node_id, target_node_id, edge_lo, edge_hi, endpoints).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path

from hunt.fakes import FakeLLM
from hunt.r8.tools_oracle import _build_rich_corpus, _make_rag, _run_cli


async def main():
    tmp = "/tmp/lightrag-r8"
    os.makedirs(tmp, exist_ok=True)
    wd_src = tempfile.mkdtemp(prefix="r8c2-src-", dir=tmp)
    ws_src = f"r8c2_{uuid.uuid4().hex[:6]}"
    exp_dir = Path(tmp) / f"exp_{ws_src}"
    try:
        rag = await _make_rag("file", wd_src, ws_src, FakeLLM())
        await _build_rich_corpus(rag)
        await rag.finalize_storages()
        r = _run_cli(
            [
                "lightrag.tools.export_graph",
                "--graph-storage",
                "NetworkXStorage",
                "--workspace",
                ws_src,
                "--format",
                "jsonl",
                "--output",
                str(exp_dir),
            ],
            env_extra={"WORKING_DIR": wd_src},
        )
        assert r.returncode == 0, r.stderr
        src_jsonl = exp_dir / "graph.jsonl"
        for backend in ("PGTableGraphStorage", "MongoGraphStorage", "OpenSearchGraphStorage"):
            ws_t = f"r8c2t_{uuid.uuid4().hex[:6]}"
            wd_t = tempfile.mkdtemp(prefix=f"r8c2-{backend}-", dir=tmp)
            out_t = Path(tmp) / f"exp_{ws_t}"
            try:
                ri = _run_cli(
                    [
                        "lightrag.tools.import_graph",
                        "--graph-storage",
                        backend,
                        "--workspace",
                        ws_t,
                        "--input",
                        str(src_jsonl),
                    ],
                    env_extra={"WORKING_DIR": wd_t},
                )
                assert ri.returncode == 0, ri.stderr
                re = _run_cli(
                    [
                        "lightrag.tools.export_graph",
                        "--graph-storage",
                        backend,
                        "--workspace",
                        ws_t,
                        "--format",
                        "jsonl",
                        "--output",
                        str(out_t),
                    ],
                    env_extra={"WORKING_DIR": wd_t},
                )
                assert re.returncode == 0, re.stderr
                rd = _run_cli(
                    [
                        "lightrag.tools.diff_graph",
                        str(src_jsonl),
                        str(out_t / "graph.jsonl"),
                        "--ignore-field",
                        "created_at",
                    ]
                )
                summary = json.loads(rd.stdout)
                print(
                    backend,
                    "rc=",
                    rd.returncode,
                    "identical=",
                    summary["identical"],
                    "changed_fields=",
                    summary["changed_fields"],
                )
            finally:
                shutil.rmtree(wd_t, ignore_errors=True)
                shutil.rmtree(out_t, ignore_errors=True)
    finally:
        shutil.rmtree(wd_src, ignore_errors=True)
        shutil.rmtree(exp_dir, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
