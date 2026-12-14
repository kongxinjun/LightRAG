"""cProfile one document deletion at N documents.

    python hunt/r7/probes/delete_profile.py PROFILE N
"""
import asyncio, cProfile, io, os, pstats, random, shutil, sys, tempfile, time, uuid
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
import hunt  # noqa
from hunt.backends import DOCKER_ENV
for k, v in DOCKER_ENV.items(): os.environ.setdefault(k, v)
from hunt.run_scenario import make_rag
from hunt.r7.perf import doc, BoundedLLM

async def main(profile, n):
    rng = random.Random(1)
    wd = tempfile.mkdtemp(prefix="r7dp-", dir="/tmp/lightrag-r7")
    rag, _ = await make_rag(profile, wd, f"dp_{uuid.uuid4().hex[:6]}", llm=BoundedLLM(), max_parallel_insert=4, enable_llm_cache=False)
    try:
        for s in range(0, n, 50):
            ids = [f"p{s+j:05d}" for j in range(50)]
            await rag.ainsert([doc(rng, s + j) for j in range(50)], ids=ids)
        pr = cProfile.Profile()
        for d in ("p00011", "p00222", "p00333"):
            t = time.time(); pr.enable(); await rag.adelete_by_doc_id(d); pr.disable(); print(d, round(time.time() - t, 3), "s")
        s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(40); print(s.getvalue()[:9000])
    finally:
        await rag.finalize_storages(); shutil.rmtree(wd, ignore_errors=True)

asyncio.run(main(sys.argv[1], int(sys.argv[2])))
