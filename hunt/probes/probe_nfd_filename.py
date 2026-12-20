"""Round 3: a file name's Unicode normalization form bypasses the same-name rule.

    python hunt/probes/probe_nfd_filename.py [profile]
"""
import asyncio, os, sys, tempfile, unicodedata, uuid
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from hunt.backends import DOCKER_ENV
for k, v in DOCKER_ENV.items(): os.environ.setdefault(k, v)
from hunt.run_scenario import make_rag

NFC = unicodedata.normalize("NFC", "école.txt")   # Windows / Linux clients
NFD = unicodedata.normalize("NFD", "école.txt")   # macOS clients (HFS+ legacy names)

async def run(profile, second):
    rag, _ = await make_rag(profile, tempfile.mkdtemp(), f"nf_{uuid.uuid4().hex[:6]}")
    await rag.ainsert("Alice met Bob at the school.", file_paths=[NFC])
    await rag.ainsert("Carol met Dave at the school.", file_paths=[second])
    from lightrag.base import DocStatus
    ds = await rag.doc_status.get_docs_by_statuses(list(DocStatus))
    rows = []
    for k, v in sorted(ds.items()):
        g = (lambda f: v.get(f)) if isinstance(v, dict) else (lambda f: getattr(v, f, None))
        fp = g("file_path")
        rows.append((getattr(g("status"), "value", g("status")), fp, "NFC" if fp == unicodedata.normalize("NFC", fp) else "NFD", (g("error_msg") or "")[:60]))
    await rag.finalize_storages()
    return rows

async def main(profile):
    for label, second in (("NFC then NFC", NFC), ("NFC then NFD", NFD)):
        print(f"[{profile}] {label}:")
        for r in await run(profile, second):
            print("   ", r)

asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "file"))
