"""OpenSearch: does reprocess_failed ever recover the innocent batch-mate?

    python hunt/r6/probes/long_names_reprocess.py [N_CJK_CHARS]
"""
import asyncio, logging, os, sys, tempfile, uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 90
sys.argv = sys.argv[:1]
logging.getLogger("lightrag").setLevel(logging.CRITICAL)
from hunt.backends import DOCKER_ENV  # noqa: E402
for k, v in DOCKER_ENV.items():
    os.environ.setdefault(k, v)
from hunt import fakes  # noqa: E402
from hunt.r6 import sfault  # noqa: E402

A = ("Alpha" + "名" * n)[:n]
B = ("Bravo" + "名" * n)[:n]
fakes.VOCAB.extend([A, B])


async def main():
    from pathlib import Path
    from hunt.run_scenario import make_rag
    wd = tempfile.mkdtemp()
    rag, llm = await make_rag("opensearch", wd, f"lr_{uuid.uuid4().hex[:6]}", chunk_token_size=1200, chunk_overlap_token_size=50)
    os.environ["INPUT_DIR"] = str(Path(wd) / "inputs")
    ctx = sfault.Ctx(rag, Path(wd) / "inputs" / rag.workspace)
    ctx.input_base = Path(wd) / "inputs"
    ctx.input_dir.mkdir(parents=True, exist_ok=True)
    await rag.ainsert([f"{A} met {B}. The end.", "Alice met Bob in 北京. Zoë visited Dave.", "Carol Ann met Neo."],
                      ids=["doc-long", "doc-normal", "doc-normal2"], file_paths=["long.txt", "normal.txt", "normal2.txt"])

    async def show(tag):
        out = []
        for d in ("doc-long", "doc-normal", "doc-normal2"):
            st = await rag.doc_status.get_by_id(d)
            s = st and st.get("status")
            out.append(f"{d}={getattr(s, 'value', s)}")
        print(f"[{tag}] " + " ".join(out), flush=True)

    await show("initial")
    for i in range(3):
        print("  ", await sfault.reprocess(ctx))
        await show(f"reprocess_failed #{i+1}")
    from lightrag.base import StorageNameSpace
    for st in vars(rag).values():
        if isinstance(st, StorageNameSpace):
            try:
                await st.drop()
            except Exception:
                pass
    await rag.finalize_storages()

asyncio.run(main())
