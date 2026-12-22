"""Round 3: a stored entity name that is not a fixed point of normalize_entity_name.

    python hunt/probes/probe_name_fixpoint.py [profile]
"""
import asyncio, os, sys, tempfile, uuid
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from hunt.backends import DOCKER_ENV
for k, v in DOCKER_ENV.items(): os.environ.setdefault(k, v)
from hunt.run_scenario import make_rag

RAW = "'\"Apple\"'"   # LLM wrote the name inside two quote layers

class OneShotLLM:
    """Extraction returns one entity with RAW as its name, related to Bob."""
    def __init__(self, inner): self.inner = inner
    async def __call__(self, prompt, system_prompt=None, history_messages=None, **kw):
        if "Extract entities and relationships" in (prompt or "") and not history_messages:
            return (f"entity<|#|>{RAW}<|#|>organization<|#|>A fruit company.\n"
                    f"entity<|#|>Bob<|#|>person<|#|>Bob works there.\n"
                    f"relation<|#|>{RAW}<|#|>Bob<|#|>employment<|#|>Bob works at Apple.\n<|COMPLETE|>")
        return await self.inner(prompt, system_prompt=system_prompt, history_messages=history_messages, **kw)

async def main(profile):
    from hunt.fakes import FakeLLM
    rag, _ = await make_rag(profile, tempfile.mkdtemp(), f"fp_{uuid.uuid4().hex[:6]}", llm=OneShotLLM(FakeLLM()))
    g = rag.chunk_entity_relation_graph
    await rag.ainsert("Bob works at Apple.", ids=["d1"])
    labels = sorted(await g.get_all_labels())
    print("stored labels:", labels)
    stored = [l for l in labels if "Apple" in l][0]
    from lightrag.utils import normalize_entity_name as N
    print(f"stored={stored!r} normalize(stored)={N(stored)!r}")
    async def t(label, coro):
        try:
            r = await coro
            print(f"  {label}: OK", str(r)[:160] if r is not None else "")
        except Exception as e:
            print(f"  {label}: {type(e).__name__}: {str(e)[:200]}")
    await t("aedit_entity(stored, description)", rag.aedit_entity(stored, {"description": "edited"}))
    await t("aedit_relation(stored, Bob)", rag.aedit_relation(stored, "Bob", {"description": "edited rel"}))
    await t("acreate_relation(stored, Carol)", rag.acreate_entity("Carol", {"description": "c", "entity_type": "person"}))
    await t("acreate_relation(stored, Carol)", rag.acreate_relation(stored, "Carol", {"description": "x", "keywords": "k", "weight": 1.0}))
    print("  labels now:", sorted(await g.get_all_labels()))
    print("  edges now:", sorted(tuple(sorted((e['source'], e['target']))) for e in await g.get_all_edges()))
    await t("aentity exists via API name", g.has_node(stored))
    await t("adelete_by_entity(stored)", rag.adelete_by_entity(stored))
    print("  labels after delete:", sorted(await g.get_all_labels()))
    await t("delete doc d1", rag.adelete_by_doc_id("d1"))
    print("  labels after doc delete:", sorted(await g.get_all_labels()))
    await rag.finalize_storages()

asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "file"))
