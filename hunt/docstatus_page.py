"""Round 3: doc_status pagination / filter / file-path lookup differential.

    python -m hunt.docstatus_page --profile pg

Seeds N doc_status rows with heavy timestamp ties and mixed statuses, then
walks every page for each (sort_field, direction, page_size, status filter):
pages must partition the filtered set (no dups, no gaps), be sorted, and
agree with get_all_status_counts / get_docs_by_statuses.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import tempfile
import uuid

import hunt  # noqa: F401
from hunt.backends import DOCKER_ENV

for _k, _v in DOCKER_ENV.items():
    os.environ.setdefault(_k, _v)

from hunt.run_scenario import make_rag  # noqa: E402


def _val(v, f):
    return v.get(f) if isinstance(v, dict) else getattr(v, f, None)


async def main(profile, n):
    from lightrag.base import DocStatus

    rag, _ = await make_rag(profile, tempfile.mkdtemp(), f"p_{uuid.uuid4().hex[:6]}")
    ds = rag.doc_status
    rnd = random.Random(5)
    statuses = [DocStatus.PENDING, DocStatus.PROCESSING, DocStatus.PROCESSED, DocStatus.FAILED]
    stamps = ["2026-11-01T10:00:00+00:00", "2026-11-01T10:00:00+00:00", "2026-11-02T00:00:00+00:00",
              "2026-11-01T10:00:00.500000+00:00", "2026-10-31T23:59:59+00:00"]
    rows = {}
    ids = [f"doc-{i:03d}" for i in range(n)] + ["doc-Z", "doc-a", "doc-_", "doc-é", "doc-10", "doc-9"]
    for i, d in enumerate(ids):
        rows[d] = {
            "status": rnd.choice(statuses).value,
            "content_summary": f"s{i}",
            "content_length": 10 + i,
            "chunks_count": 1,
            "chunks_list": [f"{d}-chunk-000"],
            "file_path": f"f{i % 7}.txt" if i % 3 else f"dir/f_{i}.txt",
            "track_id": "t",
            "created_at": rnd.choice(stamps),
            "updated_at": rnd.choice(stamps),
            "metadata": {},
        }
    await ds.upsert(rows)
    await ds.index_done_callback()
    probs = []
    counts = await ds.get_all_status_counts()
    by_status = {}
    for d, r in rows.items():
        by_status.setdefault(r["status"], set()).add(d)
    for st, s in by_status.items():
        if counts.get(st) != len(s):
            probs.append(f"status count {st}: {counts.get(st)} != {len(s)}")
    filters = [None, [DocStatus.PROCESSED], [DocStatus.FAILED, DocStatus.PENDING]]
    for sort_field in ("created_at", "updated_at", "id", "file_path"):
        for direction in ("asc", "desc"):
            for page_size in (1, 3, 7, 10, 50):
                for flt in filters:
                    expect = set(rows) if flt is None else set().union(*(by_status.get(f.value, set()) for f in flt))
                    seen = []
                    page = 1
                    total = None
                    while True:
                        try:
                            docs, total = await ds.get_docs_paginated(
                                status_filters=flt, page=page, page_size=page_size,
                                sort_field=sort_field, sort_direction=direction,
                            )
                        except Exception as e:
                            probs.append(f"{sort_field}/{direction}/ps{page_size}/{flt}: raised {type(e).__name__}: {str(e)[:150]}")
                            break
                        seen.extend(docs)
                        if not docs or page * page_size >= (total or 0) or page > 200:
                            break
                        page += 1
                    else:
                        pass
                    got = [d for d, _ in seen]
                    tag = f"{sort_field}/{direction}/ps{page_size}/{[f.value for f in flt] if flt else 'all'}"
                    if total is not None and total != len(expect):
                        probs.append(f"{tag}: total={total} expected {len(expect)}")
                    if len(got) != len(set(got)):
                        dup = sorted({g for g in got if got.count(g) > 1})
                        probs.append(f"{tag}: duplicates across pages {dup[:5]}")
                    if set(got) != expect:
                        probs.append(f"{tag}: missing={sorted(expect - set(got))[:5]} extra={sorted(set(got) - expect)[:5]}")
                    # order check
                    keyf = (lambda d, v: d) if sort_field == "id" else (lambda d, v: str(_val(v, sort_field)))
                    keys = [keyf(d, v) for d, v in seen]
                    srt = sorted(keys, reverse=(direction == "desc"))
                    if sort_field in ("created_at", "updated_at"):
                        # compare as instants, tolerant of formatting
                        from datetime import datetime

                        def ts(x):
                            try:
                                return datetime.fromisoformat(x.replace("Z", "+00:00")).timestamp()
                            except Exception:
                                return x
                        k2 = [ts(k) for k in keys]
                        if k2 != sorted(k2, reverse=(direction == "desc")):
                            probs.append(f"{tag}: not sorted")
                    elif keys != srt and sort_field == "id":
                        probs.append(f"{tag}: not sorted by id: {keys[:8]}")
    # file path lookup
    for d, r in list(rows.items())[:12]:
        try:
            got = await ds.get_doc_by_file_path(r["file_path"])
        except Exception as e:
            probs.append(f"get_doc_by_file_path raised {type(e).__name__}")
            continue
        if got is None:
            probs.append(f"get_doc_by_file_path({r['file_path']!r}) -> None")
    await ds.drop()
    await rag.finalize_storages()
    uniq = []
    for p in probs:
        if p not in uniq:
            uniq.append(p)
    print(f"[{profile}] {len(uniq)} problems")
    for p in uniq[:40]:
        print("  ", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="file")
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    asyncio.run(main(a.profile, a.n))
