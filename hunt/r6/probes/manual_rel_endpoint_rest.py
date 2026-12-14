"""REST: a manual relation to an extracted entity, then delete the document.

    python hunt/r6/probes/manual_rel_endpoint_rest.py BASE_URL

Same steps on every backend; prints whether the extracted endpoint and the
manual relation survive, plus their stored source_id.
"""
import sys
import time

import httpx

base = sys.argv[1]
c = httpx.Client(base_url=base, timeout=120)


def idle():
    for _ in range(600):
        p = c.get("/documents/pipeline_status").json()
        cnt = c.get("/documents/status_counts").json()["status_counts"]
        if not p.get("busy") and not any(cnt.get(k) for k in ("pending", "processing", "parsing", "analyzing", "deleting")):
            return
        time.sleep(0.3)


idle()
c.delete("/documents"); idle()
r = c.post("/graph/entity/create", json={"entity_name": "Manual Probe", "entity_data": {"description": "manual", "entity_type": "thing"}})
print("create entity", r.status_code)
tag = str(int(time.time() * 1000))
r = c.post("/documents/text", json={"text": f"Alice Chen hired Bob Rivera to lead Project Atlas. The internal reference code is mk{tag}x.", "file_source": f"probe{tag}.txt"})
track = r.json()["track_id"]
docs = []
for _ in range(100):
    docs = c.get("/documents/track_status/" + track).json()["documents"]
    if docs and docs[0]["status"] == "processed":
        break
    time.sleep(0.3)
doc = docs[0]["id"]
idle()
r = c.post("/graph/relation/create", json={"source_entity": "Manual Probe", "target_entity": "Alice Chen", "relation_data": {"description": "manual link", "keywords": "manual", "weight": 1.0}})
print("create relation", r.status_code)


def show(tag):
    g = c.get("/graphs", params={"label": "*", "max_nodes": 1000, "max_depth": 6}).json()
    names = {n["id"]: (n.get("properties") or {}).get("entity_id", n["id"]) for n in g["nodes"]}
    props = {names[n["id"]]: (n.get("properties") or {}) for n in g["nodes"]}
    edges = {frozenset((names.get(e["source"]), names.get(e["target"]))): e.get("properties") or {} for e in g["edges"]}
    e = edges.get(frozenset(("Manual Probe", "Alice Chen")))
    print(f"[{tag}] Alice Chen node: {'Alice Chen' in props} src={props.get('Alice Chen', {}).get('source_id')!r}; "
          f"manual edge: {e is not None} src={(e or {}).get('source_id')!r}")


show("before delete")
c.request("DELETE", "/documents/delete_document", json={"doc_ids": [doc], "delete_file": False, "delete_llm_cache": False})
time.sleep(1)
idle()
show("after delete")
