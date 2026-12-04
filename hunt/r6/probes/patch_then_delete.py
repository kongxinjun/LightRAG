"""Replays the SDKMachine counterexample (round 6): after patching d0 with
custom chunks and deleting an unrelated custom-chunk document cc0, the
relation Alice~Bob -- still supported by d0 -- disappears.

    python hunt/r6/probes/patch_then_delete.py [file|pg|...] [--no-ckg] [--no-patch]
"""
import asyncio, logging, os, sys, tempfile, uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
args = sys.argv[1:]
prof = args[0] if args and not args[0].startswith("--") else "file"
NO_CKG, NO_PATCH = "--no-ckg" in args, "--no-patch" in args
sys.argv = sys.argv[:1]
logging.getLogger("lightrag").setLevel(logging.CRITICAL)
from hunt.backends import DOCKER_ENV  # noqa: E402

if prof not in ("file", "file-faiss"):
    for k, v in DOCKER_ENV.items():
        os.environ.setdefault(k, v)
from hunt.run_scenario import make_rag  # noqa: E402

D0 = ("Alice Alice Alice Alice Alice Alice Alice Alice. Alice. Alice Alice Alice Alice Alice. Alice Alice Alice Alice Alice Alice Alice Alice. "
      "Alice Alice Alice Alice Alice Alice Alice Alice. Alice Alice. Alice Alice. Orion🚀 Alice Alice Alice Alice Alice Alice Alice. "
      "Alice Alice Alice Acme Corp Alice. Alice Alice Δέλτα Alice Alice Bob Alice Alice. Orion🚀.")
CC0 = ['Alice Bob xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx Acme Corp Orion🚀 🙂 the 🙂.. Δέλτα lorem ipsum dolor and..',
       'Bob 🙂 visited Neon..', 'Zoë xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx visited 上海交通大学..']


async def main():
    rag, _ = await make_rag(prof, tempfile.mkdtemp(), f"pd_{uuid.uuid4().hex[:6]}")
    g = rag.chunk_entity_relation_graph

    async def show(tag):
        e = await g.get_edge("Alice", "Bob")
        row = await rag.relation_chunks.get_by_id("Alice<SEP>Bob")
        st = await rag.doc_status.get_by_id("d0")
        print(f"[{tag}] edge={'-' if e is None else (e.get('source_id'), e.get('weight'))}")
        print(f"        relation_chunks={None if row is None else row.get('chunk_ids')}  d0.chunks_list={(st or {}).get('chunks_list')}")

    await rag.ainsert(D0, ids=["d0"], file_paths=["d0.txt"])
    await show("d0")
    if not NO_CKG:
        kg = {"chunks": [{"content": "Alice Bob Orion🚀 custom.", "source_id": "ckg0-chunk", "file_path": "ckg0.txt"}],
              "entities": [{"entity_name": n, "entity_type": "custom", "description": f"custom {n}", "source_id": "ckg0-chunk"} for n in ("Alice", "Bob", "Orion🚀")],
              "relationships": [{"src_id": a, "tgt_id": b, "description": f"custom {a}-{b}", "keywords": "ck", "weight": 0.5}
                                for a, b in (("Alice", "Bob"), ("Bob", "Orion🚀"))]}
        await rag.ainsert_custom_kg(kg, full_doc_id="ckg0")
        await show("ckg0 (source-less relations)")
    if not NO_PATCH:
        for chunks in (['Neo Alice..'], ['Alice Alice 東京タワー Alice Alice..', 'Alice Neon Alice Alice Alice Alice.. Alice..'], ['Alice Alice.. Alice..']):
            await rag.ainsert_custom_chunks("", chunks, doc_id="d0")
            await show(f"patch d0 {chunks[0][:20]}")
    await rag.ainsert_custom_chunks(" ".join(CC0), CC0, doc_id="cc0")
    await show("cc0")
    r = await rag.adelete_by_doc_id("cc0")
    print("delete cc0:", r.status, r.message[:120])
    await show("after delete cc0")
    await rag.finalize_storages()


asyncio.run(main())
