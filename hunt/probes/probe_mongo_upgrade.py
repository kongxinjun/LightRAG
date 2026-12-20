"""Round 3: query after opening a mongo workspace written by an old release.

    OLD=/tmp/r3_old_1.5.5 python hunt/probes/probe_mongo_upgrade.py
"""
import asyncio, os, subprocess, sys, tempfile, uuid
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from hunt.backends import DOCKER_ENV
for k, v in DOCKER_ENV.items(): os.environ.setdefault(k, v)
from hunt.run_scenario import make_rag
from hunt.state import snapshot

async def main():
    ws = f"mu_{uuid.uuid4().hex[:6]}"
    wd = tempfile.mkdtemp()
    old = os.environ.get("OLD", "/tmp/r3_old_1.5.5")
    subprocess.run([f"{old}/bin/python", f"{REPO}/hunt/upgrade_old.py", "mongo", wd, ws, f"{wd}/old.json"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    from pymongo import MongoClient
    db = MongoClient(os.environ["MONGO_URI"])[os.environ["MONGO_DATABASE"]]
    print("collections before open:", sorted(c for c in db.list_collection_names() if c.startswith(ws)))
    for c in sorted(c for c in db.list_collection_names() if c.startswith(ws) and ("entities" in c or "chunks" in c or "relationships" in c)):
        print("  ", c, db[c].count_documents({}), [i["name"] for i in db[c].list_search_indexes()])
    rag, _ = await make_rag("mongo", wd, ws)
    from lightrag import QueryParam
    print("collections after open:", sorted(c for c in db.list_collection_names() if c.startswith(ws)))
    for c in sorted(c for c in db.list_collection_names() if c.startswith(ws) and ("entities" in c or "chunks" in c or "relationships" in c)):
        print("  ", c, db[c].count_documents({}), [(i["name"], i.get("status")) for i in db[c].list_search_indexes()])
    for wait in (0, 10, 30, 60):
        await asyncio.sleep(wait)
        r = await rag.aquery_data("Alice Bob", param=QueryParam(mode="naive", enable_rerank=False))
        print(f"t+{wait}s naive:", r.get("status"), r.get("message"), len(r.get("data", {}).get("chunks", [])))
        if r.get("status") == "success":
            break
    s = await snapshot(rag)
    print("vectors:", {k: (v["expected"], v["present"], v["exact_count"]) for k, v in s["vectors"].items()})
    await rag.finalize_storages()

asyncio.run(main())
