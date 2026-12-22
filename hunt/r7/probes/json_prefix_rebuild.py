"""JSON extraction mode: an extraction answer the ingest parser reads, but the
deletion rebuild does not.

Ingest (entity_extraction_use_json=True) always parses with
_process_json_extraction_result -> tolerant_load_json_dict, which accepts
leading prose. The rebuild (_rebuild_from_extraction_result) only tries JSON
when the cached text *starts* with '{' / '[' / a fence, otherwise it uses the
delimiter parser, which reads nothing from JSON and does not raise.

Three documents mention Alice; doc A's extraction answer carries a prefix.
Delete doc B, look at Alice; then delete doc C, look again.

    python hunt/r7/probes/json_prefix_rebuild.py "Here is the result:\n"
"""

import asyncio
import json
import os
import shutil
import sys
import tempfile
import uuid

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
import hunt  # noqa: E402,F401
from hunt.run_scenario import make_rag  # noqa: E402

DOCS = {
    "doc-A": "Alice flies planes for Acme Corp.",
    "doc-B": "Alice lives in Paris with Bob.",
    "doc-C": "Alice likes green tea with Dave.",
}
FACT = {
    "doc-A": ("Alice is a pilot at Acme Corp.", "Acme Corp", "Alice flies for Acme Corp."),
    "doc-B": ("Alice lives in Paris.", "Bob", "Alice lives with Bob."),
    "doc-C": ("Alice likes green tea.", "Dave", "Alice drinks tea with Dave."),
}


def make_llm(prefix):
    calls = []

    async def llm(prompt, system_prompt=None, history_messages=None, **kw):
        p = (prompt or "") + (system_prompt or "")
        calls.append(p[:40])
        if history_messages and ("Based on the last extraction" in p or "continue" in p.lower()):
            return json.dumps({"entities": [], "relationships": []})
        for d, text in DOCS.items():
            if text in p and ("entities" in p.lower()):
                desc, other, rel = FACT[d]
                payload = {
                    "entities": [
                        {"name": "Alice", "type": "person", "description": desc},
                        {"name": other, "type": "thing", "description": f"{other} appears in {d}."},
                    ],
                    "relationships": [
                        {"source": "Alice", "target": other, "keywords": "k", "description": rel, "weight": 1}
                    ],
                }
                body = json.dumps(payload)
                return (prefix if d == "doc-A" else "") + body
        if "high_level_keywords" in p:
            return json.dumps({"high_level_keywords": [], "low_level_keywords": ["Alice"]})
        return "summary: " + " | ".join(sorted(set(x for x in p.split("\n") if "Alice" in x)))[:500]

    return llm, calls


async def main(prefix: str):
    wd = tempfile.mkdtemp(prefix="r7jp-", dir="/tmp/lightrag-r7")
    llm, calls = make_llm(prefix)
    rag, _ = await make_rag(
        "file", wd, f"jp_{uuid.uuid4().hex[:6]}", llm=llm, entity_extraction_use_json=True,
        enable_llm_cache_for_entity_extract=True, entity_extract_max_gleaning=0,
    )
    try:
        for d, t in DOCS.items():
            await rag.ainsert(t, ids=[d], file_paths=[f"{d}.txt"])
        g = rag.chunk_entity_relation_graph

        async def show(label):
            n = await g.get_node("Alice")
            e = await g.get_edge("Alice", "Acme Corp") if await g.has_edge("Alice", "Acme Corp") else None
            print(f"[{label}] Alice: {None if n is None else n.get('description')!r}")
            print(f"[{label}]   source_id={None if n is None else n.get('source_id')}")
            print(f"[{label}] Alice~Acme Corp: {None if e is None else (e.get('description'), e.get('source_id'))}")

        await show("after ingest")
        r = await rag.adelete_by_doc_id("doc-B")
        print("delete doc-B:", r.status, (r.message or "")[:200])
        await show("after delete B")
        r = await rag.adelete_by_doc_id("doc-C")
        print("delete doc-C:", r.status, (r.message or "")[:200])
        await show("after delete C")
        st = await rag.doc_status.get_by_id("doc-A")
        print("doc-A status:", st.get("status") if st else None)
    finally:
        await rag.finalize_storages()
        shutil.rmtree(wd, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1].encode().decode("unicode_escape") if len(sys.argv) > 1 else ""))
