# Round 6: storage faults, multi-worker, multi-backend, SDK-only paths

| file | what |
|---|---|
| `sfault.py` | Fault at every storage await point (reads too) of 17 scenarios (ingest, delete x3, rename, merge, delete_entity, custom_chunks create/patch x forward/rollback, custom_kg, clear, reprocess, scan, scan rollback); modes `raise`, `enospc`, `cancel` (the task making the call), `cancelroot` (the operation's task). Documented recovery through the real REST route functions, then memory / disk / after-a-later-write comparison with a clean run. `--profile pg` etc. for DB backends. Never drops the configuration store (it is container-wide). |
| `triage.py` | Group a sweep's problems by (scenario, mode, signature). |
| `diskfull.py` | Real ENOSPC: a small `hdiutil` volume as WORKING_DIR; memory / disk / cold reload of a byte copy (= crash now). |
| `mw.py`, `linux/` | gunicorn multi-worker in a Linux container: SIGKILL the busy worker mid processing / delete / clear / rename; probe the others; documented recovery; py-spy on a hang. `docker build -t hunt6-lightrag linux/` (context: `linux/` + a `git archive` of the tree as `linux/src`), then `run_mw.sh` (needs `--cap-add SYS_PTRACE` for py-spy). |
| `test_sdk_paths.py` | hypothesis state machine: round 2's machine + `ainsert_custom_chunks` create/patch/repeat, `ainsert_custom_kg` repeat and on document entities. |
| `probes/` | `pg_concurrent_init.py` (C1), `long_names.py` + `long_names_reprocess.py` (C2), `curated_description_rebuild.py` (C3), `dead_holder_internal_lock.py` + `internal_lock_hold.py` (C4), `manual_rel_endpoint_rest.py`, `patch_then_delete.py`, `ckg_sourceless_provenance.py`, `rollback_wedge.py` (ruled out). |

Report: `memory/scans/2026-12-04-lightrag-round6.md` (owner's notes, not in this repo).
