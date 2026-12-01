"""Real LLM / embedding wiring for round 3 (keys read at runtime only).

Reads ~/.config/lightrag/ark.env (never copied anywhere). Nothing here logs a
key. HUNT_LLM_MODEL overrides the chat model.
"""

from __future__ import annotations

import os

import numpy as np

ENV_PATH = os.path.expanduser("~/.config/lightrag/ark.env")


def _load():
    cfg = {}
    with open(ENV_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()
    return cfg


def real_funcs():
    from lightrag.llm.openai import openai_complete_if_cache, openai_embed
    from lightrag.utils import EmbeddingFunc

    cfg = _load()
    model = os.environ.get("HUNT_LLM_MODEL", cfg["LLM_MODEL"])
    host, key = cfg["LLM_BINDING_HOST"], cfg["LLM_BINDING_API_KEY"]
    ehost, ekey = cfg["EMBEDDING_BINDING_HOST"], cfg["EMBEDDING_BINDING_API_KEY"]
    emodel, edim = cfg["EMBEDDING_MODEL"], int(cfg["EMBEDDING_DIM"])

    import asyncio
    import random

    async def _retry(fn):
        for attempt in range(8):
            try:
                return await fn()
            except Exception as e:  # rate limits only
                if "429" not in str(e) and "RateLimit" not in type(e).__name__:
                    raise
                await asyncio.sleep(min(30, 2 ** attempt) + random.random())
        return await fn()

    async def llm(prompt, system_prompt=None, history_messages=None, **kw):
        kw.pop("hashing_kv", None)
        return await _retry(lambda: openai_complete_if_cache(
            model, prompt, system_prompt=system_prompt,
            history_messages=history_messages or [], base_url=host, api_key=key, **kw,
        ))

    async def embed(texts, **kw):
        return await _retry(lambda: openai_embed.func(texts, model=emodel, base_url=ehost, api_key=ekey))

    return llm, EmbeddingFunc(embedding_dim=edim, max_token_size=8192, func=embed, model_name=emodel), model
