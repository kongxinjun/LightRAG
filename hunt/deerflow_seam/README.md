# DeerFlow seam probes (LightRAG side)

Single-side repros for the 2026-12-02 DeerFlow × LightRAG seam hunt. The
cross-project harness (fake OpenAI service, server launcher, DeerFlow chain)
lives in `kongxinjun/deer-flow` branch `hunt/lightrag-seam`, directory `hunt/`.

| Probe | What it shows |
| --- | --- |
| `probe_flush_blocks_query.py` | Observation, not a bug report: a NanoVectorDB flush embeds every pending batch while holding `_storage_lock`, so `query()` on that namespace waits for the whole flush (contract: *Deferred-embedding protocol*). With 20 batches × 1.5 s and one embedding slot, a query waits ~31 s. |

Run with the checkout's venv: `.venv/bin/python hunt/deerflow_seam/<probe>.py --help`.
