"""Does a rename (and rename back) keep an entity's source_id and chunk tracking?

    python hunt/r7/probes/rename_sources.py PROFILE NDOCS
"""
import asyncio, os, random, sys, tempfile, uuid, shutil
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
import hunt  # noqa
from hunt.backends import DOCKER_ENV
for k, v in DOCKER_ENV.items(): os.environ.setdefault(k, v)
from hunt.run_scenario import make_rag
from hunt.r7.perf import doc
from lightrag.constants import GRAPH_FIELD_SEP

async def main(profile, n):
    rng = random.Random(1)
    wd = tempfile.mkdtemp(prefix="r7rs-", dir="/tmp/lightrag-r7")
    rag, _ = await make_rag(profile, wd, f"rs_{uuid.uuid4().hex[:6]}", max_parallel_insert=4, enable_llm_cache=False)
    try:
        for s in range(0, n, 20):
            ids = [f"p{s+j:05d}" for j in range(min(20, n - s))]
            await rag.ainsert([doc(rng, s + j) for j in range(len(ids))], ids=ids)
        g = rag.chunk_entity_relation_graph
        async def show(name, label):
            node = await g.get_node(name)
            src = [x for x in (node or {}).get("source_id", "").split(GRAPH_FIELD_SEP) if x]
            tr = await rag.entity_chunks.get_by_id(name)
            tchunks = (tr or {}).get("chunk_ids") or []
            deg = await g.node_degree(name) if node else None
            print(f"{label:28s} node={'yes' if node else 'no'} source_id={len(src)} tracking={len(tchunks)} degree={deg}")
            return node
        await show("Alice", "after ingest Alice")
        if os.environ.get("DEL"):
            ds = await rag.doc_status.get_by_id(os.environ["DEL"])
            print("delete", os.environ["DEL"], "chunks", ds.get("chunks_list"))
            ck = await rag.text_chunks.get_by_ids(ds.get("chunks_list"))
            print("  mentions Alice:", any("Alice" in (c or {}).get("content", "") for c in ck))
            r = await rag.adelete_by_doc_id(os.environ["DEL"])
            print("  ->", r.status)
            await show("Alice", "after delete")
            return
        await rag.aedit_entity("Alice", {"entity_name": "Alice2"})
        await show("Alice2", "after rename -> Alice2")
        await rag.aedit_entity("Alice2", {"entity_name": "Alice"})
        await show("Alice", "after rename back -> Alice")
    finally:
        await rag.finalize_storages(); shutil.rmtree(wd, ignore_errors=True)

asyncio.run(main(sys.argv[1], int(sys.argv[2])))
