"""Round 3: scale benchmark with a large synthetic vocabulary (fake LLM).

    python -m hunt.scale --profile pg --docs 200 --vocab 3000 [--delete 10]

Names are tokens ``E0000``..; sentences pick names with a Zipf skew so a few
hub entities collect hundreds of chunks. Prints wall time per phase.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import tempfile
import time
import uuid

import hunt  # noqa: F401
from hunt.backends import DOCKER_ENV
from hunt.fakes import DESC_LIST_RE, DONE, INPUT_RE, QUERY_RE, TD

for _k, _v in DOCKER_ENV.items():
    os.environ.setdefault(_k, _v)

from hunt.run_scenario import make_rag  # noqa: E402

NAME_RE = re.compile(r"\bE\d{4}\b")
SENT = re.compile(r"(?<=[.])\s+")


class ScaleLLM:
    def __init__(self):
        self.calls = {}

    async def __call__(self, prompt, system_prompt=None, history_messages=None, **kw):
        prompt = prompt or ""
        kind, ans = self.answer(prompt, system_prompt, history_messages)
        self.calls[kind] = self.calls.get(kind, 0) + 1
        if kw.get("stream"):
            async def gen():
                yield ans
            return gen()
        return ans

    def answer(self, prompt, sp, hist):
        if hist and "Based on the last extraction task" in prompt:
            return "glean", DONE
        m = INPUT_RE.search(prompt)
        if m and "Extract entities and relationships" in prompt:
            rows, ents, seen = [], [], set()
            for s in SENT.split(m.group(1)):
                names = list(dict.fromkeys(NAME_RE.findall(s)))
                for n in names:
                    if n not in ents:
                        ents.append(n)
                for a, b in zip(names, names[1:]):
                    k = tuple(sorted((a, b)))
                    if k not in seen:
                        seen.add(k)
                        rows.append(f"relation{TD}{a}{TD}{b}{TD}linked{TD}{a} linked to {b}: {s[:60]}")
            return "extract", "\n".join([f"entity{TD}{n}{TD}thing{TD}{n} seen in text {hash(m.group(1)) % 9973}." for n in ents] + rows + [DONE])
        if "high_level_keywords" in prompt and "User Query:" in prompt:
            q = QUERY_RE.search(prompt)
            return "keywords", json.dumps({"high_level_keywords": ["topic"], "low_level_keywords": NAME_RE.findall(q.group(1) if q else prompt)})
        if "Description List:" in prompt:
            dl = DESC_LIST_RE.search(prompt)
            descs = sorted({line.strip() for line in (dl.group(1) if dl else "").splitlines() if line.strip()})
            return "summary", " | ".join(descs)[:2000]
        return "answer", "ANSWER"


def corpus(n_docs, vocab, rnd):
    weights = [1.0 / (i + 1) ** 1.1 for i in range(vocab)]
    names = [f"E{i:04d}" for i in range(vocab)]
    docs = []
    for _ in range(n_docs):
        sents = []
        for _ in range(rnd.randint(6, 14)):
            picks = rnd.choices(names, weights=weights, k=rnd.randint(2, 4))
            sents.append(" met ".join(picks) + " today.")
        docs.append(" ".join(sents))
    return docs


async def main(a):
    rnd = random.Random(a.seed)
    llm = ScaleLLM()
    rag, _ = await make_rag(a.profile, tempfile.mkdtemp(), f"sc_{uuid.uuid4().hex[:6]}", llm=llm,
                            max_parallel_insert=a.parallel, chunk_token_size=200,
                            force_llm_summary_on_merge=a.summary_after)
    docs = corpus(a.docs, a.vocab, rnd)
    ids = [f"s{i:05d}" for i in range(len(docs))]
    t0 = time.perf_counter()
    await rag.ainsert(docs, ids=ids, file_paths=[f"{i}.txt" for i in ids])
    t1 = time.perf_counter()
    g = rag.chunk_entity_relation_graph
    nodes = await g.get_all_labels()
    print(f"[{a.profile}] insert {len(docs)} docs: {t1 - t0:.1f}s  nodes={len(nodes)}  llm={llm.calls}")
    hub = await g.get_node("E0000")
    print(f"  hub E0000 sources: {len((hub or {}).get('source_id', '').split('<SEP>'))}")
    from lightrag import QueryParam

    t2 = time.perf_counter()
    for q in ["E0000 E0001", "E0005 and E0100", "E2999 E0003"]:
        for mode in ["local", "global", "mix", "naive"]:
            await rag.aquery_data(q, param=QueryParam(mode=mode, enable_rerank=False))
    t3 = time.perf_counter()
    print(f"  12 queries: {t3 - t2:.2f}s")
    llm.calls.clear()
    per = []
    for d in ids[: a.delete]:
        s = time.perf_counter()
        r = await rag.adelete_by_doc_id(d)
        per.append(time.perf_counter() - s)
        if r.status != "success":
            print("  delete", d, r.status, r.message[:200])
    if per:
        print(f"  delete {len(per)} docs: total {sum(per):.1f}s, per-doc min/med/max {min(per):.2f}/{sorted(per)[len(per)//2]:.2f}/{max(per):.2f}s  llm={llm.calls}")
    if not a.keep:
        await g.drop()
    await rag.finalize_storages()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="file")
    ap.add_argument("--docs", type=int, default=100)
    ap.add_argument("--vocab", type=int, default=2000)
    ap.add_argument("--delete", type=int, default=5)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--summary-after", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--keep", action="store_true")
    asyncio.run(main(ap.parse_args()))
