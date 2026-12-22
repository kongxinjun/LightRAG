import sys, json, httpx
sys.path.insert(0, "" + __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))) + "")
from api_model import Api
api = Api("http://127.0.0.1:19655"); fake = httpx.Client(base_url="http://127.0.0.1:18953")
api.wait_idle(); fake.post("/admin/config", json={"faults": []})
api.retry_busy(lambda: api.req("DELETE", "/documents"), "clear"); api.wait_idle()
fake.post("/admin/config", json={"faults": [{"kind": "embed", "mode": "nan", "match": "nanmark"}]})
api.req("POST", "/documents/texts", json={"texts": ["Alice Chen hired Bob Rivera in Osaka. Code nanmark1.", "Carol Diaz moved to Quito. Code okmark2."], "file_sources": ["nan.txt", "ok.txt"]})
api.wait_idle(60)
fake.post("/admin/config", json={"faults": []})
docs, _ = api.all_docs()
print([(d["file_path"], d["status"], d.get("error_msg")) for d in docs])
for q in ["Code nanmark1.", "Code okmark2.", "Alice Chen hired Bob Rivera in Osaka"]:
    for m in ["naive", "mix"]:
        data = api.query_data(q, m)
        print(q, m, [c["file_path"] for c in (data.get("data") or {}).get("chunks", [])])
