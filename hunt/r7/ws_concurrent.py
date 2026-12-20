"""Concurrent multi-workspace isolation (one process, shared working_dir).

Three LightRAG instances, workspaces chosen to collide on naive prefixing
("w", "w_1", "w_1_2"), each running its own script concurrently with the
others. Each final snapshot must equal the snapshot of the same script run
alone (fresh workspace, same backend).

    python -m hunt.r7.ws_concurrent --profile file --rounds 3
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import shutil
import tempfile
import uuid

import hunt  # noqa: F401
from hunt.backends import DOCKER_ENV
from hunt.fakes import VOCAB
from hunt.state import diff, snapshot

for _k, _v in DOCKER_ENV.items():
    os.environ.setdefault(_k, _v)
from hunt.run_scenario import make_rag  # noqa: E402


def script(seed: int):
    rng = random.Random(seed)
    docs = {}
    for i in range(6):
        names = rng.sample(VOCAB, 4)
        docs[f"d{seed}-{i}"] = f"{names[0]} met {names[1]}. {names[2]} joined {names[3]}. {names[1]} met {names[3]}."
    ops = [("insert", list(docs)[:3])]
    ops.append(("insert", list(docs)[3:]))
    ops.append(("delete", list(docs)[1]))
    ops.append(("create", f"Manual{seed}"))
    ops.append(("delete", list(docs)[4]))
    if seed % 3 == 0:
        ops.append(("clear", None))
        ops.append(("insert", list(docs)[:2]))
    ops.append(("insert", [list(docs)[1]]))
    return docs, ops


async def run_script(rag, docs, ops, jitter: random.Random | None):
    for op, arg in ops:
        if jitter:
            await asyncio.sleep(jitter.uniform(0, 0.05))
        if op == "insert":
            await rag.ainsert([docs[d] for d in arg], ids=list(arg), file_paths=[f"{d}.txt" for d in arg])
        elif op == "delete":
            await rag.adelete_by_doc_id(arg)
        elif op == "create":
            await rag.acreate_entity(arg, {"description": f"{arg} hand made", "entity_type": "thing"})
        elif op == "clear":
            for st in (rag.full_docs, rag.text_chunks, rag.doc_status, rag.entities_vdb, rag.relationships_vdb,
                       rag.chunks_vdb, rag.chunk_entity_relation_graph, rag.full_entities, rag.full_relations,
                       rag.entity_chunks, rag.relation_chunks):
                await st.drop()


def norm(s):
    s = dict(s)
    ds = s.get("doc_status")
    if isinstance(ds, dict):
        dup = sorted(v.get("status") for k, v in ds.items() if k.startswith("dup-"))
        s["doc_status"] = {k: v for k, v in ds.items() if not k.startswith("dup-")}
        s["doc_status"]["dup-*"] = dup
    return s


async def main(a):
    tmp = tempfile.mkdtemp(prefix="r7wsc-", dir=a.tmp)
    problems = 0
    try:
        for rnd in range(a.rounds):
            tag = uuid.uuid4().hex[:5]
            wss = [f"w{tag}", f"w{tag}_1", f"w{tag}_1_2"]
            seeds = [rnd * 10 + 1, rnd * 10 + 2, rnd * 10 + 3]
            # solo references
            refs = []
            for ws, sd in zip(wss, seeds):
                wd = os.path.join(tmp, f"solo{rnd}{sd}")
                rag, _ = await make_rag(a.profile, wd, ws + "s")
                docs, ops = script(sd)
                await run_script(rag, docs, ops, None)
                refs.append(await snapshot(rag))
                await rag.finalize_storages()
            # concurrent
            wd = os.path.join(tmp, f"shared{rnd}")
            rags = [(await make_rag(a.profile, wd, ws))[0] for ws in wss]
            jit = random.Random(rnd)
            await asyncio.gather(*(run_script(r, *script(sd), random.Random(jit.random())) for r, sd in zip(rags, seeds)))
            for ws, r, ref in zip(wss, rags, refs):
                got = await snapshot(r)
                d = diff(norm(ref), norm(got))
                d = [x for x in d if "llm_response_cache" not in x]
                if d:
                    problems += 1
                    print(f"round {rnd} {ws}: {len(d)} diffs", *d[:8], sep="\n  ")
            for r in rags:
                await r.finalize_storages()
            print(f"round {rnd} done")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("problems:", problems)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="file")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tmp", default="/tmp/lightrag-r7")
    asyncio.run(main(ap.parse_args()))
