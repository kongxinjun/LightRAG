"""Does a source-less custom-KG relation keep a document's provenance?

    python hunt/r6/probes/ckg_sourceless_provenance.py [file|pg|...]

d0 extracts Alice~Bob. ainsert_custom_kg then writes Alice~Bob WITHOUT a
source_id (a curated, source-less relation). A custom-chunk document cc0 that
also mentions Alice and Bob is inserted and deleted. Prints the edge's
source_id / weight and the relation_chunks row after every step.
"""
import asyncio, logging, os, sys, tempfile, uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
prof = sys.argv[1] if len(sys.argv) > 1 else "file"
sys.argv = sys.argv[:1]
logging.getLogger("lightrag").setLevel(logging.CRITICAL)
from hunt.backends import DOCKER_ENV  # noqa: E402

if prof not in ("file", "file-faiss"):
    for k, v in DOCKER_ENV.items():
        os.environ.setdefault(k, v)
from hunt.run_scenario import make_rag  # noqa: E402


async def main():
    rag, _ = await make_rag(prof, tempfile.mkdtemp(), f"cp_{uuid.uuid4().hex[:6]}")
    g = rag.chunk_entity_relation_graph

    async def show(tag):
        e = await g.get_edge("Alice", "Bob")
        row = await rag.relation_chunks.get_by_id("Alice<SEP>Bob")
        print(f"[{tag}] edge={'-' if e is None else (e.get('source_id'), e.get('weight'), (e.get('description') or '')[:40])}")
        print(f"        relation_chunks={None if row is None else row.get('chunk_ids')}")

    await rag.ainsert("Alice met Bob in 北京.", ids=["d0"], file_paths=["d0.txt"])
    await show("after d0")
    kg = {"chunks": [{"content": "Alice Bob Orion🚀 custom.", "source_id": "ckg0-chunk", "file_path": "ckg0.txt"}],
          "entities": [{"entity_name": n, "entity_type": "custom", "description": f"custom {n}", "source_id": "ckg0-chunk"} for n in ("Alice", "Bob")],
          "relationships": [{"src_id": "Alice", "tgt_id": "Bob", "description": "custom Alice-Bob", "keywords": "ck", "weight": 0.5}]}
    await rag.ainsert_custom_kg(kg, full_doc_id="ckg0")
    await show("after source-less custom_kg")
    await rag.ainsert_custom_chunks("Alice met Bob again.", ["Alice met Bob again."], doc_id="cc0")
    await show("after cc0")
    r = await rag.adelete_by_doc_id("cc0")
    print("delete cc0:", r.status)
    await show("after delete cc0")
    r = await rag.adelete_by_doc_id("d0")
    print("delete d0:", r.status)
    await show("after delete d0")
    await rag.finalize_storages()


asyncio.run(main())
