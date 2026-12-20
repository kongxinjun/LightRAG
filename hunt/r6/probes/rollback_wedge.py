"""A transient storage error during scan's custom-chunk rollback wedges /scan.

    python hunt/r6/probes/rollback_wedge.py [K]

A custom-chunk create fails (LLM error) -> cc1 FAILED with its journal. The
first /documents/scan rolls it back; we make storage call K of that scan raise
once (default 1: the rollback's first doc_status page read). Then every later
/documents/scan, /documents/reprocess_failed and a fresh insert is tried, and
the pipeline/ingress state printed.
"""
import asyncio
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.argv, K = sys.argv[:1], int(sys.argv[1]) if len(sys.argv) > 1 else 1
logging.getLogger("lightrag").setLevel(logging.ERROR)

from hunt.r6 import sfault  # noqa: E402


async def main():
    import tempfile

    inj = sfault.Injector()
    wd = tempfile.mkdtemp(prefix="wedge-")
    ctx = await sfault.build("file", sfault.SCENARIOS["rollback"], inj, wd)
    rag = ctx.rag
    from lightrag.kg.shared_storage import get_pipeline_ingress

    async def show(tag):
        ps = await sfault.pstatus(rag)
        ing = await get_pipeline_ingress(rag.workspace)
        st = await rag.doc_status.get_by_id("cc1")
        pend = {k: v for k, v in vars(ing).items()}
        print(f"[{tag}] cc1={st and st.get('status')} journal={bool(st and (st.get('metadata') or {}).get('custom_chunk_patch'))}")
        print(f"     ps={ps}")
        print(f"     ingress={ {k: (v if not isinstance(v, (list, dict, set)) else len(v)) for k, v in pend.items()} }")

    await show("before")
    inj.k, inj.mode, inj.armed = K, os.environ.get("MODE", "raise"), True
    r = await ctx.route("scan_for_new_documents")(ctx.tasks)
    await ctx.drain()
    inj.armed = False
    print("scan#1 (faulted):", r.status, "| fired:", inj.fired)
    await show("after scan#1")
    for i in range(2, 5):
        r = await ctx.route("scan_for_new_documents")(ctx.tasks)
        await ctx.drain()
        print(f"scan#{i}:", r.status, "|", (r.message or "")[:200])
    r = await ctx.route("reprocess_failed_documents")(ctx.tasks)
    await ctx.drain()
    print("reprocess_failed:", r.status, "|", (r.message or "")[:200])
    await show("after reprocess")
    await rag.ainsert("Dave met Carol Ann.", ids=["d9"], file_paths=["d9.txt"])
    print("insert d9 ->", (await rag.doc_status.get_by_id("d9") or {}).get("status"))
    r = await ctx.route("scan_for_new_documents")(ctx.tasks)
    await ctx.drain()
    print("scan after insert:", r.status, "|", (r.message or "")[:200])
    await show("end")


asyncio.run(main())
