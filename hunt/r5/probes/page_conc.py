import sys, threading, time, collections
sys.path.insert(0, "" + __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))) + "")
from api_model import Api
from corpus import make_doc
api = Api("http://127.0.0.1:19651")
api.wait_idle(); api.retry_busy(lambda: api.req("DELETE", "/documents"), "clear"); api.wait_idle()
base = [make_doc(95000 + i) for i in range(40)]
api.req("POST", "/documents/texts", json={"texts": [d[0] for d in base], "file_sources": [f"p{i}.txt" for i in range(40)]}); api.wait_idle()
stable = {d["id"] for d in api.all_docs()[0]}
stop = False
def writer():
    i = 0
    while not stop:
        t, _ = make_doc(96000 + i); api2 = Api("http://127.0.0.1:19651")
        api2.req("POST", "/documents/text", json={"text": t, "file_source": f"w{i}.txt"}); i += 1; time.sleep(0.05)
th = threading.Thread(target=writer); th.start()
bad = collections.Counter(); runs = 0
t0 = time.time()
while time.time() - t0 < 60:
    for sf, dirn in [("created_at", "asc"), ("id", "asc"), ("file_path", "asc")]:
        seen = collections.Counter(); page = 1
        while True:
            r = api.req("POST", "/documents/paginated", json={"page": page, "page_size": 10, "sort_field": sf, "sort_direction": dirn}).json()
            for d in r["documents"]: seen[d["id"]] += 1
            if not r["pagination"]["has_next"]: break
            page += 1
        runs += 1
        miss = [i for i in stable if seen[i] == 0]; dup = [i for i in stable if seen[i] > 1]
        if miss or dup: bad[(sf, "miss" if miss else "dup")] += 1
stop = True; th.join()
print("runs", runs, "stable-doc anomalies", dict(bad))
