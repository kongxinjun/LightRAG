import sys, time, json, subprocess, httpx
sys.path.insert(0, "" + __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))) + "")
from api_model import Api, expected_graph
from corpus import make_doc
PY = "/Users/zwx/orca/workspaces/LightRAG/lightrag-round5/.venv/bin/python"; LR = "" + __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))) + "/lrserver.py"
start = [PY, LR, "start", "--name", "kd", "--port", "19666", "--fake-port", "18955"]
subprocess.run(start, check=True, capture_output=True)
fake = httpx.Client(base_url="http://127.0.0.1:18955")
for rnd, kill_after in enumerate([0.5, 1.0, 2.0, 3.0, 5.0]):
    api = Api("http://127.0.0.1:19666")
    fake.post("/admin/config", json={"delay": {}, "faults": []})
    api.wait_idle(); api.retry_busy(lambda: api.req("DELETE", "/documents"), "clear"); api.wait_idle()
    docs = [make_doc(90000 + rnd * 50 + i, n_sent=6) for i in range(8)]
    r = api.req("POST", "/documents/texts", json={"texts": [d[0] for d in docs], "file_sources": [f"k{i}.txt" for i in range(8)]})
    api.wait_idle()
    listed, _ = api.all_docs()
    by_src = {d["file_path"]: d["id"] for d in listed}
    victims = [by_src[f"k{i}.txt"] for i in range(3)]
    fake.post("/admin/config", json={"delay": {"embed": 1.5, "extract": 1.0, "summary": 1.0}})
    api.req("DELETE", "/documents/delete_document", json={"doc_ids": victims, "delete_file": False, "delete_llm_cache": False})
    time.sleep(kill_after)
    before = api.counts()
    subprocess.run([PY, LR, "stop", "--name", "kd", "--kill"], check=True, capture_output=True)
    fake.post("/admin/config", json={"delay": {}})
    subprocess.run(start, check=True, capture_output=True)
    api = Api("http://127.0.0.1:19666")
    after = api.counts()
    api.retry_busy(lambda: api.req("POST", "/documents/scan"), "scan"); time.sleep(3)
    listed, _ = api.all_docs()
    left = [(d["file_path"], d["status"], (d.get("error_msg") or "")[:120]) for d in listed if d["id"] in victims]
    redo = None
    remaining = [d["id"] for d in listed if d["id"] in victims]
    if remaining:
        redo = api.retry_busy(lambda: api.req("DELETE", "/documents/delete_document", json={"doc_ids": remaining, "delete_file": False, "delete_llm_cache": False}), "delete").json().get("status")
        api.wait_idle()
    listed, _ = api.all_docs()
    live = [docs[int(d["file_path"][1:-4])][0] for d in listed if d["status"] == "processed"]
    ents, rels = expected_graph(live)
    g = api.graph(); nodes = {n["id"] for n in g["nodes"]}; edges = {frozenset((e["source"], e["target"])) for e in g["edges"]}
    print(json.dumps({"kill_after": kill_after, "deleting_before": before.get("deleting"), "after_restart": {k: v for k, v in after.items() if v}, "victims_left": left, "redelete": redo,
        "final": sorted(d["status"] for d in listed), "missing_nodes": sorted(ents - nodes), "missing_edges": len(rels - edges), "extra_nodes": sorted(nodes - expected_graph([d[0] for d in docs])[0]), "extra_vs_live": sorted(nodes - ents)}, ensure_ascii=False), flush=True)
subprocess.run([PY, LR, "stop", "--name", "kd"], capture_output=True)
