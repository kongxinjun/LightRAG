"""A curated description is replaced when another document's deletion rebuilds the object.

    python hunt/r6/probes/curated_description_rebuild.py [file|pg|...]

d0 and d1 both mention Bob. Bob's description is then curated (a) through
aedit_entity, (b) through ainsert_custom_kg with a source_id. d1 is deleted.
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


async def run(variant):
    rag, _ = await make_rag(prof, tempfile.mkdtemp(), f"cd_{uuid.uuid4().hex[:6]}")
    g = rag.chunk_entity_relation_graph
    await rag.ainsert(["Alice met Bob in 北京.", "Bob met Dave at Acme Corp."], ids=["d0", "d1"], file_paths=["d0.txt", "d1.txt"])
    if variant == "aedit_entity":
        await rag.aedit_entity("Bob", {"description": "CURATED: Bob is our CTO."})
        await rag.aedit_relation("Alice", "Bob", {"description": "CURATED: Alice reports to Bob."})
    else:
        await rag.ainsert_custom_kg({
            "chunks": [{"content": "Bob is our CTO. Alice reports to Bob.", "source_id": "ckg-1", "file_path": "kg.txt"}],
            "entities": [{"entity_name": "Bob", "entity_type": "person", "description": "CURATED: Bob is our CTO.", "source_id": "ckg-1"}],
            "relationships": [{"src_id": "Alice", "tgt_id": "Bob", "description": "CURATED: Alice reports to Bob.", "keywords": "reports", "weight": 1.0, "source_id": "ckg-1"}],
        })
    before = (await g.get_node("Bob"))["description"], (await g.get_edge("Alice", "Bob"))["description"]
    r = await rag.adelete_by_doc_id("d1")
    after_n, after_e = await g.get_node("Bob"), await g.get_edge("Alice", "Bob")
    print(f"[{variant}] before delete d1: node={before[0]!r} edge={before[1]!r}")
    print(f"[{variant}] delete d1 -> {r.status}")
    print(f"[{variant}] after : node={after_n and after_n['description']!r} src={after_n and after_n['source_id']!r}")
    print(f"[{variant}]         edge={after_e and after_e['description']!r} src={after_e and after_e['source_id']!r}")
    await rag.finalize_storages()


async def main():
    for v in ("aedit_entity", "custom_kg"):
        await run(v)


asyncio.run(main())
