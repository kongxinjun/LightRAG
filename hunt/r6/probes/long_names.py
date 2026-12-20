"""Entity names at the documented cap break chunk-tracking writes on some KV backends.

    python hunt/r6/probes/long_names.py PROFILE [N_CHARS] [ascii|cjk]

Two entities whose names are N chars long (default 256 = DEFAULT_ENTITY_NAME_MAX_LENGTH)
and a relation between them, written through ainsert_custom_kg, then through
document ingestion (fake LLM extracting those names), then acreate_relation.
Prints what each path did and what the stores hold.
"""
import asyncio, logging, os, sys, tempfile, uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
prof = sys.argv[1] if len(sys.argv) > 1 else "pg"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 256
kind = sys.argv[3] if len(sys.argv) > 3 else "ascii"
sys.argv = sys.argv[:1]
logging.getLogger("lightrag").setLevel(logging.CRITICAL if not os.environ.get("V") else logging.ERROR)
from hunt.backends import DOCKER_ENV  # noqa: E402

if prof not in ("file", "file-faiss"):
    for k, v in DOCKER_ENV.items():
        os.environ.setdefault(k, v)
from hunt import fakes  # noqa: E402
from hunt.run_scenario import make_rag  # noqa: E402

base = "N" if kind == "ascii" else "名"
A = ("Alpha" + base * n)[:n]
B = ("Bravo" + base * n)[:n]
fakes.VOCAB.extend([A, B])


async def main():
    rag, _ = await make_rag(prof, tempfile.mkdtemp(), f"ln_{uuid.uuid4().hex[:6]}", **({"chunk_token_size": 1200, "chunk_overlap_token_size": 50} if os.environ.get("BIG") else {}))
    print(f"profile={prof} name chars={len(A)} bytes={len(A.encode())}")
    from lightrag.utils import normalize_entity_name

    print("normalized length:", len(normalize_entity_name(A)))
    try:
        await rag.ainsert([f"{A} met {B}. The end.", "Alice met Bob in 北京. Zoë visited Dave."],
                          ids=["doc-long", "doc-normal"], file_paths=["long.txt", "normal.txt"])
        for d in ("doc-long", "doc-normal"):
            st = await rag.doc_status.get_by_id(d)
            print(f"ingest {d} ->", st and st.get("status"), ((st or {}).get("error_msg") or "")[:200])
    except Exception as e:
        print("ingest raised", type(e).__name__, str(e)[:300]); import traceback; traceback.print_exc() if os.environ.get("TB") else None
    g = rag.chunk_entity_relation_graph
    print("graph has A:", await g.has_node(normalize_entity_name(A)), "edge:", await g.has_edge(normalize_entity_name(A), normalize_entity_name(B)))
    kg = {"chunks": [{"content": f"{A} and {B}.", "source_id": "ckg-long", "file_path": "kg.txt"}],
          "entities": [{"entity_name": A, "entity_type": "t", "description": "a", "source_id": "ckg-long"},
                       {"entity_name": B, "entity_type": "t", "description": "b", "source_id": "ckg-long"}],
          "relationships": [{"src_id": A, "tgt_id": B, "description": "r", "keywords": "k", "weight": 1.0, "source_id": "ckg-long"}]}
    try:
        await rag.ainsert_custom_kg(kg)
        print("custom_kg -> ok")
    except Exception as e:
        print("custom_kg raised", type(e).__name__, str(e)[:300])
    print("graph has A:", await g.has_node(normalize_entity_name(A)), "edge:", await g.has_edge(normalize_entity_name(A), normalize_entity_name(B)))
    if prof not in ("file", "file-faiss"):
        from lightrag.base import StorageNameSpace
        for st in vars(rag).values():
            if isinstance(st, StorageNameSpace):
                try:
                    await st.drop()
                except Exception:
                    pass
    await rag.finalize_storages()


asyncio.run(main())
