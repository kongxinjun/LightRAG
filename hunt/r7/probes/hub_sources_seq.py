"""Hub entity source_id across: ingest -> delete -> rename & back -> ingest more.

    python hunt/r7/probes/hub_sources_seq.py PROFILE [skip_delete] [skip_rename]
"""
import asyncio, os, random, sys, tempfile, uuid, shutil
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
import hunt  # noqa
from hunt.backends import DOCKER_ENV
for k, v in DOCKER_ENV.items(): os.environ.setdefault(k, v)
from hunt.run_scenario import make_rag
from hunt.r7.perf import doc
from lightrag.constants import GRAPH_FIELD_SEP

async def main(profile, flags):
    rng = random.Random(1)
    wd = tempfile.mkdtemp(prefix="r7hs-", dir="/tmp/lightrag-r7")
    rag, _ = await make_rag(profile, wd, f"hs_{uuid.uuid4().hex[:6]}", max_parallel_insert=4, enable_llm_cache=False)
    g = rag.chunk_entity_relation_graph
    n = 0
    async def show(label):
        node = await g.get_node("Alice")
        src = [x for x in (node or {}).get("source_id", "").split(GRAPH_FIELD_SEP) if x]
        tr = await rag.entity_chunks.get_by_id("Alice")
        tch = (tr or {}).get("chunk_ids") or []
        # how many live chunks mention Alice
        print(f"{label:34s} source_id={len(src):4d} tracking={len(tch):4d} keys={sorted((tr or {}).keys())}")
    async def ins(k):
        nonlocal n
        ids = [f"p{n+j:05d}" for j in range(k)]
        await rag.ainsert([doc(rng, n + j) for j in range(k)], ids=ids)
        n += k
    try:
        for _ in range(5): await ins(20)
        await show("N=100")
        if "skip_delete" not in flags:
            await rag.adelete_by_doc_id("p00003")
            await show("after delete p00003")
        if "skip_rename" not in flags:
            await rag.aedit_entity("Alice", {"entity_name": "Alice2"})
            await show("after rename (Alice gone)")
            await rag.aedit_entity("Alice2", {"entity_name": "Alice"})
            await show("after rename back")
        for _ in range(3):
            await ins(20)
            await show(f"N={n}")
    finally:
        await rag.finalize_storages(); shutil.rmtree(wd, ignore_errors=True)

asyncio.run(main(sys.argv[1], sys.argv[2:]))
