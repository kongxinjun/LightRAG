import sys, time, json, httpx
sys.path.insert(0, "" + __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))) + "")
from api_model import Api
mode = sys.argv[1] if len(sys.argv) > 1 else "timeout"
kind = sys.argv[2] if len(sys.argv) > 2 else "extract"
api = Api("http://127.0.0.1:19655"); fake = httpx.Client(base_url="http://127.0.0.1:18953")
TEXTS = ["Alice Chen hired Bob Rivera in Osaka. Code zzleak1.", "Carol Diaz moved to Quito. Code okdoc2."][: int(sys.argv[3]) if len(sys.argv) > 3 else 2]; SRCS = ["bad.txt", "good.txt"][:len(TEXTS)]
api.wait_idle(); fake.post("/admin/config", json={"faults": []})
api.retry_busy(lambda: api.req("DELETE", "/documents"), "clear"); api.wait_idle()
fake.post("/admin/config", json={"faults": [{"kind": kind, "mode": mode, "match": "zzleak", "seconds": 60}]})
r = api.req("POST", "/documents/texts", json={"texts": TEXTS, "file_sources": SRCS})
api.wait_idle(200)
docs, _ = api.all_docs()
for d in docs: print(d["file_path"], d["status"], (d.get("error_msg") or "")[:120], d.get("chunks_count"))
for m in ["naive", "mix", "local"]:
    data = api.query_data("Code zzleak1.", m)
    ch = (data.get("data") or {}).get("chunks") or []
    print(m, [(c["file_path"], c["content"][:40]) for c in ch])
