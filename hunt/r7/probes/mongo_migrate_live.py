"""Live doc_ids queries while lightrag-migrate-mongo-doc-filter runs in another process.

    python hunt/r7/probes/mongo_migrate_live.py WORKDIR WORKSPACE
"""
import asyncio, os, subprocess, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
import hunt  # noqa
from hunt.backends import DOCKER_ENV
os.environ.update(DOCKER_ENV)
from hunt.run_scenario import make_rag
from hunt.r7.upgrade_old7 import DOCS
from lightrag import QueryParam

async def main(wd, ws):
    rag, _ = await make_rag("mongo", wd, ws)
    for d in ("u2", "u3"):
        await rag.ainsert(DOCS[d], ids=[d], file_paths=[f"{d}.txt"])
    await asyncio.sleep(20)
    env = dict(os.environ, WORKSPACE=ws, MONGO_URI=DOCKER_ENV["MONGO_URI"], MONGO_DATABASE=DOCKER_ENV["MONGO_DATABASE"])
    proc = subprocess.Popen([sys.executable, "-m", "lightrag.tools.migrate_mongo_doc_filter", "--workspace", ws, "--timeout", "300", "--recreate", "--yes"],
                            env=env, cwd="/tmp/lightrag-r7/runcwd", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time(); last = None
    while time.time() - t0 < 200:
        res = []
        for d in ("u1", "u2"):
            try:
                r = await rag.aquery_data(DOCS[d][:60], param=QueryParam(mode="naive", doc_ids=[d], chunk_top_k=10, enable_rerank=False))
                res.append(f"{d}:{len(r['data']['chunks'])}")
            except Exception as e:
                res.append(f"{d}:REFUSED" if "QueryDocFilterError" in type(e).__name__ else f"{d}:EXC {type(e).__name__} {str(e)[:80]}")
        try:
            r = await rag.aquery_data("Alice Acme", param=QueryParam(mode="naive", chunk_top_k=10, enable_rerank=False))
            res.append(f"nofilter:{len(r['data']['chunks'])}")
        except Exception as e:
            res.append(f"nofilter:EXC {type(e).__name__} {str(e)[:80]}")
        cur = " ".join(res)
        if cur != last:
            print(f"t={time.time()-t0:6.1f} {cur} tool_rc={proc.poll()}", flush=True); last = cur
        if proc.poll() is not None and "REFUSED" not in cur and "EXC" not in cur:
            break
        await asyncio.sleep(0.2)
    print("tool output:", (proc.stdout.read() if proc.poll() is not None else "running")[-800:])
    await rag.finalize_storages()

asyncio.run(main(*sys.argv[1:3]))
