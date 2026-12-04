import asyncio, os, sys, tempfile, logging
sys.argv=sys.argv[:1]
logging.getLogger("lightrag").setLevel(logging.CRITICAL)
from hunt.backends import DOCKER_ENV
for k,v in DOCKER_ENV.items(): os.environ.setdefault(k,v)
from hunt.run_scenario import make_rag
async def main():
    try:
        rag,_ = await make_rag(os.environ["PROF"], os.environ.get("WD") or tempfile.mkdtemp(), os.environ["WS"])
        print("OK"); await rag.finalize_storages()
    except Exception as e:
        print("FAIL", type(e).__name__, str(e)[:160])
asyncio.run(main())
