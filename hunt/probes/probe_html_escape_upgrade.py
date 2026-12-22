"""Round 3: re-inserting the same SDK text across the HTML-escape change.

OLD side (1.5.5 venv) inserts texts containing HTML entities with ainsert(),
NEW side (this checkout) inserts the same strings again.

    python hunt/probes/probe_html_escape_upgrade.py /tmp/r3_old_1.5.5
"""
import asyncio, json, os, subprocess, sys, tempfile, uuid
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEXTS = ["AT&amp;T met Bob. Bob met Alice.", "Alice said 5 &lt; 7 and Bob agreed.", "Plain text: Alice met Dave."]
OLD_SCRIPT = r'''
import asyncio, json, sys, os
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != REPO]
sys.path.insert(0, REPO + "/hunt")
import fakes
from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc
async def m():
    async def embed(texts, **kw):
        import numpy as np
        return np.array([fakes.fake_embed_vector(t, 64) for t in texts])
    rag = LightRAG(working_dir=WD, workspace="he", llm_model_func=fakes.FakeLLM(),
                   embedding_func=EmbeddingFunc(embedding_dim=64, max_token_size=8192, func=embed),
                   vector_db_storage_cls_kwargs={"cosine_better_than_threshold": 0.0})
    await rag.initialize_storages()
    await rag.ainsert(TEXTS)
    from lightrag.base import DocStatus
    ds = await rag.doc_status.get_docs_by_status(DocStatus.PROCESSED)
    print(json.dumps(sorted(ds)))
    await rag.finalize_storages()
asyncio.run(m())
'''
async def main(old):
    wd = tempfile.mkdtemp()
    code = f"REPO={REPO!r}\nWD={wd!r}\nTEXTS={TEXTS!r}\n" + OLD_SCRIPT
    out = subprocess.run([f"{old}/bin/python", "-c", code], capture_output=True, text=True, cwd="/tmp")
    old_ids = json.loads(out.stdout.strip().splitlines()[-1])
    print("old release processed:", old_ids)
    sys.path.insert(0, REPO)
    import hunt  # noqa
    from hunt.fakes import FakeLLM, make_embedding_func
    from lightrag import LightRAG
    rag = LightRAG(working_dir=wd, workspace="he", llm_model_func=FakeLLM(), embedding_func=make_embedding_func(64),
                   vector_db_storage_cls_kwargs={"cosine_better_than_threshold": 0.0})
    await rag.initialize_storages()
    await rag.ainsert(TEXTS)
    from lightrag.base import DocStatus
    ds = await rag.doc_status.get_docs_by_statuses(list(DocStatus))
    for k, v in sorted(ds.items()):
        g = (lambda f: v.get(f)) if isinstance(v, dict) else (lambda f: getattr(v, f, None))
        print(f"  {k} {getattr(g('status'),'value',g('status'))} {(g('content_summary') or '')[:50]!r} {(g('error_msg') or '')[:80]}")
    await rag.finalize_storages()
asyncio.run(main(sys.argv[1]))
