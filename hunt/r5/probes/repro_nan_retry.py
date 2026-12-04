import sys, httpx
sys.path.insert(0, "" + __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))) + "")
from api_model import Api
from corpus import make_doc
api = Api("http://127.0.0.1:19671"); fake = httpx.Client(base_url="http://127.0.0.1:18971")
api.wait_idle()
fake.post("/admin/config", json={"faults": [{"kind": "embed", "mode": "nan", "match": "nanmark"}]})
docs = [make_doc(i) for i in range(60000, 60006)]
texts = [d[0] for d in docs] + ["Zebra crossings in Quito. Code nanmark1."]
srcs = [f"ok{i}.txt" for i in range(6)] + ["nan.txt"]
api.req("POST", "/documents/texts", json={"texts": texts, "file_sources": srcs}); api.wait_idle(120)
def show(tag):
    r = api.req("POST", "/documents/paginated", json={"page": 1, "page_size": 50}).json()
    print(tag, sorted((d["file_path"], d["status"]) for d in r["documents"]))
show("after insert:")
q = f"The internal reference code is {docs[3][1]}."
for qq in [q, "completely unrelated question about weather"]:
    data = api.query_data(qq, "naive")
    print("  naive", qq[:45], [c["file_path"] for c in (data.get("data") or {}).get("chunks", [])][:5])
api.req("POST", "/documents/reprocess_failed"); api.wait_idle(120)
show("after reprocess_failed:")
r = api.req("POST", "/documents/paginated", json={"page": 1, "page_size": 50, "status_filter": "failed"}).json()
print("  error:", [d.get("error_msg", "")[:110] for d in r["documents"]])
data = api.query_data(q, "naive"); print("  naive", q[:45], [c["file_path"] for c in (data.get("data") or {}).get("chunks", [])][:5])
