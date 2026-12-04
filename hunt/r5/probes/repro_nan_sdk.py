"""Minimal repro: an embedding endpoint returns NaN for one document."""
import asyncio, hashlib, logging, sys, tempfile
import numpy as np
from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc

logging.getLogger("lightrag").setLevel(logging.CRITICAL)
DIM = 64
NAN_QUERY = "--nan-query" in sys.argv

async def fake_embed(texts, **kwargs):
    rows = []
    for t in texts:
        if "nanmark" in t or (NAN_QUERY and "weather" in t):
            rows.append(np.full(DIM, np.nan, dtype=np.float32))  # e.g. fp16 overflow
        else:  # bag-of-words feature hashing, so similar texts score high
            v = np.zeros(DIM, dtype=np.float32)
            for w in t.lower().replace(".", " ").split():
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
            rows.append(v)
    return np.array(rows)

async def fake_llm(prompt, system_prompt=None, history_messages=None, **kwargs):
    return "<|COMPLETE|>"  # extract nothing; naive mode only needs chunks

async def main():
    rag = LightRAG(working_dir=tempfile.mkdtemp(), llm_model_func=fake_llm,
                   embedding_func=EmbeddingFunc(embedding_dim=DIM, func=fake_embed))
    await rag.initialize_storages()
    docs = {f"ok{i}.txt": f"Document {i}. The internal reference code is mk6000{i}x." for i in range(1, 6)}
    docs["bad.txt"] = "This document trips the embedding model: nanmark."
    await rag.ainsert(list(docs.values()), file_paths=list(docs.keys()))
    for doc_id, st in (await rag.doc_status.get_docs_paginated(page=1, page_size=50))[0]:
        print(f"  {st.file_path:8s} {st.status.value:10s} {(st.error_msg or '')[:70]}")
    for q in ["The internal reference code is mk60003x.", "A question about the weather"]:
        try:
            data = await rag.aquery_data(q, param=QueryParam(mode="naive", chunk_top_k=3))
            refs = [r["file_path"] for r in data["data"].get("references", [])] if data.get("status") == "success" else data.get("message")
            print(f"  naive {q!r} -> {refs}")
        except Exception as e:
            print(f"  naive {q!r} -> {type(e).__name__}: {e}")
    await rag.finalize_storages()

asyncio.run(main())
