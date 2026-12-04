import sys, json, httpx
sys.path.insert(0, "" + __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))) + "")
from api_model import Api
from corpus import make_doc
api = Api("http://127.0.0.1:19655"); fake = httpx.Client(base_url="http://127.0.0.1:18953")
api.wait_idle(); fake.post("/admin/config", json={"faults": []})
api.retry_busy(lambda: api.req("DELETE", "/documents"), "clear"); api.wait_idle()
docs = [make_doc(i) for i in range(60000, 60008)]
api.req("POST", "/documents/texts", json={"texts": [d[0] for d in docs], "file_sources": [f"ok{i}.txt" for i in range(8)]}); api.wait_idle()
fake.post("/admin/config", json={"faults": [{"kind": "embed", "mode": "nan", "match": "nanmark"}]})
api.req("POST", "/documents/text", json={"text": "Zebra crossings in Quito. Code nanmark1.", "file_source": "nan.txt"}); api.wait_idle(60)
fake.post("/admin/config", json={"faults": []})
for q in [f"The internal reference code is {docs[3][1]}.", "completely unrelated question about weather"]:
    for m in ["naive", "mix"]:
        data = api.query_data(q, m)
        print(q[:40], m, [c["file_path"] for c in (data.get("data") or {}).get("chunks", [])][:10])
