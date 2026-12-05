# Round 5: REST-level harness

Everything here drives a real `lightrag-server` over HTTP; the LLM and the
embedding model are `fake_openai.py` (deterministic, fault-injectable).

| file | what |
|---|---|
| `fake_openai.py` | OpenAI-compatible chat + embeddings. Fault rules per prompt kind (`extract`, `glean`, `summary`, `keywords`, `answer`, `embed`): 429/500/503/timeout/badjson/truncate/empty/short/nan, rate/count/after/match; an item-counted embedding window (`embed_rpm_items`, Ark-like); slow streaming (`stream_pieces`, `stream_delay`); `/admin/embed_log` traces retries by input hash. |
| `lrserver.py` | start/stop a server under `$HUNT_TMP` (default `/tmp/lightrag-r5`); `--coverage` (parallel data files under `$HUNT_TMP/cov`, never combined into pytest-cov data), `--workspace`, `--working-dir`, `--input-dir`, `--env`, `stop --kill` (SIGKILL). |
| `corpus.py` | tiny deterministic documents over a fixed vocabulary, each with a marker token. |
| `api_model.py` | hypothesis `RuleBasedStateMachine` over HTTP. `StrictMachine`: graph must equal the model; `FullMachine`: + rename/merge/delete of extracted entities, weaker invariants. |
| `faults.py` | fault sweep: arm a fault, insert, wait, check, disarm, reprocess, check healed. |
| `crash.py` | SIGKILL mid-pipeline / mid-delete, restart, scan, reprocess, compare with the model. |
| `stream_disconnect.py` | cut `/query/stream`, `/api/chat`, `/api/generate` streams at random points; leak checks. |
| `ws.py` | two instances, one WORKING_DIR, different WORKSPACE: isolation and the header. |
| `uploads.py` | good and broken pdf/docx/pptx/xlsx/txt uploads; RSS, fds, temp files. |
| `o10.py` | rate-limited embeddings (item window or random 429) and `reprocess_failed` convergence. |
| `ark_proxy.py`, `lrapi.py` | carried over from the DeerFlow seam round. |
| `count_proxy.py` | pass-through proxy for a real provider (no throttling, no retry): logs each request's status, inputs and `Retry-After` / `x-ratelimit-*` headers, never the caller's headers. |

Issue #4892 retest additions: `fake_openai.py` takes `embed_retry_after`
(`"1"` default as before, `"none"`, `"window"` = seconds until the window admits
the request, or a number); `o10.py --retry-after` sets it and records the
pipeline's in-place re-flushes and what each failed flush kept.

Example:

    .venv/bin/python hunt/r5/fake_openai.py --port 18950 --vocab <(python hunt/r5/corpus.py) &
    .venv/bin/python hunt/r5/lrserver.py start --name m1 --port 19651 --fake-port 18950 --coverage
    HUNT_BASE=http://127.0.0.1:19651 HUNT_INPUT_DIR=/tmp/lightrag-r5/m1/inputs \
        .venv/bin/python -m pytest hunt/r5/api_model.py -q -p no:cacheprovider -o addopts=""

`probes/`: one-off reproductions from round 5 (`repro_nan2.py`: a NaN embedding
ranked first for every query on NanoVectorDB; `repro_timeout_leak.py`: a failed
document's chunk published by a sibling's flush; `kill_delete.py`: SIGKILL during
a deletion, then re-issue it; `page_conc.py`: paging under concurrent inserts;
`cov_funcs.py`: per-function coverage from `coverage json`; for the C1 fix on
`fix/embedding-reject-nonfinite`: `prop_nonfinite.py`, a hypothesis property over
`EmbeddingFunc` (non-finite rejected, finite returned unchanged), `repro_nan_sdk.py`,
the SDK before/after repro, `repro_nan_retry.py`, the REST flow showing that a
retried NaN document takes its batch-mates down again). Ports are hard-coded.
