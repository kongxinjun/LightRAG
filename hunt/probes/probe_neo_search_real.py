"""Round 3: graph label search with real-world entity names, across backends.

    python hunt/probes/probe_neo_search_real.py neo4j-redis-qdrant
"""
import asyncio, os, sys, tempfile, uuid
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from hunt.backends import DOCKER_ENV
for k, v in DOCKER_ENV.items(): os.environ.setdefault(k, v)
from hunt.run_scenario import make_rag
NAMES = ["AT&T", "IT", "The Who", "C#", "F#", "S&P 500", "Yahoo!", "E*TRADE", "Q&A", "I/O", "No. 5",
         "A", "It Department", "Be Here Now", "Will Smith", "Stand by Me", "Toys\"R\"Us", "Procter & Gamble",
         "U.S. Army", "O'Reilly Media", "C++", ".NET", "Node.js", "3M", "7-Eleven", "AC/DC", "Guns N' Roses",
         "Apple", "Microsoft Research", "東京タワー", "R&D部门"]
async def main(profile):
    rag, _ = await make_rag(profile, tempfile.mkdtemp(), f"sr_{uuid.uuid4().hex[:6]}")
    g = rag.chunk_entity_relation_graph
    for n in NAMES:
        await rag.acreate_entity(n, {"description": "d", "entity_type": "t"})
    await asyncio.sleep(3)
    stored = set(await g.get_all_labels())
    miss = []
    for n in NAMES:
        if n not in stored:
            print("  not stored as-is:", repr(n)); continue
        r = await g.search_labels(n, limit=50)
        if n not in r:
            miss.append(n)
    print(f"[{profile}] full-name search misses {len(miss)}/{len(NAMES)}: {miss}")
    await g.drop(); await rag.finalize_storages()
asyncio.run(main(sys.argv[1]))
