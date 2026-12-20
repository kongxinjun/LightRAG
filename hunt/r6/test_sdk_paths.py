"""Round 6: the SDK-only write paths inside the round-2 state machine.

    HUNT_EXAMPLES=60 HUNT_STEPS=15 .venv/bin/python -m pytest hunt/r6/test_sdk_paths.py -p no:cacheprovider -q

REST has no route for ``ainsert_custom_chunks`` or ``ainsert_custom_kg``, so
the round-5 API state machine never reached them. This machine adds, on top of
``hunt.test_stateful.LightRAGMachine`` (document insert/delete, rename, merge,
relation edit, manual create, entity/relation delete, custom KG):

* ``custom_chunks_create``  -- a new document from caller chunks;
* ``custom_chunks_patch``   -- extra chunks on an existing PROCESSED document
  (patch mode; also on a custom-chunk document);
* ``repeat_custom_chunks``  -- the same call again: must be a no-op
  ("committed -> no-op", ``ainsert_custom_chunks`` docstring);
* ``repeat_custom_kg``      -- the same custom KG payload again: provenance
  merged, never duplicated, weight stable;
* ``custom_kg_on_doc_entity`` -- custom KG naming an entity a document
  extracted (``_merge_existing_provenance``): deleting that document must not
  delete the curated object (*Insert Custom KG* in ProgramingWithCore.md).

Invariants: the base machine's (cross-store, manual ledger, query) plus, for
custom-chunk documents, ``doc_status.chunks_list`` == the document's chunks in
``text_chunks`` and every chunk of a deleted document gone everywhere.
"""

from __future__ import annotations

import os

from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import invariant, rule

from hunt.state import diff, snapshot
from hunt.test_props import SAFE_VOCAB, sentence
from hunt.test_stateful import LightRAGMachine, run


def _logical(s):
    return (
        {n: (sorted(d["source_id"]), d["description"]) for n, d in s["nodes"].items()},
        {k: (sorted(d["source_id"]), d["weight"], d["description"]) for k, d in s["edges"].items()},
        sorted(s["kv"]["text_chunks"]),
        {k: sorted((v or {}).get("chunk_ids") or []) for k, v in s["kv"].get("entity_chunks", {}).items()},
        {k: sorted((v or {}).get("chunk_ids") or []) for k, v in s["kv"].get("relation_chunks", {}).items()},
        {d: (v["status"], v["chunks_list"]) for d, v in s["doc_status"].items()},
    )


def _st(row):
    v = (row or {}).get("status")
    return getattr(v, "value", v)


chunk_text = st.lists(sentence, min_size=1, max_size=2).map(lambda xs: ". ".join(xs) + ".")


class SDKMachine(LightRAGMachine):
    def __init__(self):
        super().__init__()
        self.cc_calls: list[tuple[str, str, list[str]]] = []  # (doc_id, full_text, chunks)
        self.ckg_payloads: list[dict] = []
        self.n_cc = 0

    # ------------------------------------------------------------ rules
    @rule(chunks=st.lists(chunk_text, min_size=1, max_size=3, unique=True))
    def custom_chunks_create(self, chunks):
        did = f"cc{self.n_cc}"
        self.n_cc += 1
        full = " ".join(chunks)
        self.log.append(f"custom_chunks_create {did} {chunks}")
        run(self.rag.ainsert_custom_chunks(full, chunks, doc_id=did))
        st_ = run(self.rag.doc_status.get_by_id(did))
        assert _st(st_) == "processed", f"{did} not processed: {st_}"
        self.docs[did] = full
        self.cc_calls.append((did, full, chunks))

    @rule(data=st.data(), chunks=st.lists(chunk_text, min_size=1, max_size=2, unique=True))
    def custom_chunks_patch(self, data, chunks):
        if not self.docs:
            return
        did = data.draw(st.sampled_from(sorted(self.docs)))
        before = run(self.rag.doc_status.get_by_id(did)) or {}
        self.log.append(f"custom_chunks_patch {did} {chunks}")
        try:
            run(self.rag.ainsert_custom_chunks("", chunks, doc_id=did))
        except Exception as e:  # a refusal must be typed and leave no trace
            self.log.append(f"  refused: {type(e).__name__}: {str(e)[:120]}")
            after = run(self.rag.doc_status.get_by_id(did)) or {}
            assert _st(after) == _st(before), (before.get("status"), after.get("status"))
            return
        after = run(self.rag.doc_status.get_by_id(did)) or {}
        assert _st(after) == "processed", after
        old = set(before.get("chunks_list") or [])
        new = set(after.get("chunks_list") or [])
        assert old <= new, f"patch dropped chunks from chunks_list: {sorted(old - new)}"
        self.cc_calls.append((did, "", chunks))

    @rule(data=st.data())
    def repeat_custom_chunks(self, data):
        live = [c for c in self.cc_calls if c[0] in self.docs]
        if not live:
            return
        did, full, chunks = data.draw(st.sampled_from(live))
        # only the latest operation on a document is "the same operation";
        # an earlier patch repeated after a later one is a new patch of
        # already-present chunks, also expected to change nothing
        self.log.append(f"repeat_custom_chunks {did} {chunks}")
        pre = _logical(run(snapshot(self.rag)))
        calls_before = len(self.llm.calls)
        run(self.rag.ainsert_custom_chunks(full, chunks, doc_id=did))
        post = _logical(run(snapshot(self.rag)))
        d = diff(pre, post)
        assert not d, "repeating a committed custom-chunk call changed state:\n" + "\n".join(d[:8])
        extra = [k for k in self.llm.calls[calls_before:] if k in ("extract", "glean")]
        assert not extra, f"repeat re-ran extraction: {extra}"

    @rule(data=st.data())
    def repeat_custom_kg(self, data):
        if not self.ckg_payloads:
            return
        kg = data.draw(st.sampled_from(self.ckg_payloads))
        names = [e["entity_name"] for e in kg["entities"]]
        if any(n not in run(self._nodes()) for n in names):
            return  # an entity was deleted/renamed since: not a pure repeat
        self.log.append(f"repeat_custom_kg {names}")
        pre = run(snapshot(self.rag))
        run(self.rag.ainsert_custom_kg(kg))
        post = run(snapshot(self.rag))
        errs = []
        for n in names:
            a, b = pre["nodes"][n]["source_id"], post["nodes"][n]["source_id"]
            if sorted(a) != sorted(b) or len(b) != len(set(b)):
                errs.append(f"node {n!r} source_id {a} -> {b}")
            ra = (pre["kv"]["entity_chunks"].get(n) or {}).get("chunk_ids") or []
            rb = (post["kv"]["entity_chunks"].get(n) or {}).get("chunk_ids") or []
            if sorted(set(ra)) != sorted(set(rb)) or len(rb) != len(set(rb)):
                errs.append(f"entity_chunks {n!r} {ra} -> {rb}")
        for r in kg["relationships"]:
            k = "<SEP>".join(sorted((r["src_id"], r["tgt_id"])))
            if k in pre["edges"]:
                a, b = pre["edges"][k], post["edges"][k]
                # weight: max(custom, stored, evidence) -- an edit in between
                # may have lowered the stored weight below the custom one
                real = [c for c in b["source_id"] if c not in ("", "UNKNOWN", "manual_creation")]
                want = max(float(r.get("weight", 1.0)), a["weight"], float(len(set(real))))
                if sorted(a["source_id"]) != sorted(b["source_id"]) or abs(b["weight"] - want) > 1e-9:
                    errs.append(f"edge {k!r} {a['source_id']},{a['weight']} -> {b['source_id']},{b['weight']}")
        assert not errs, "repeating a custom KG insert is not idempotent:\n" + "\n".join(errs)

    @rule(data=st.data())
    def custom_kg_on_doc_entity(self, data):
        nodes = [n for n in run(self._nodes()) if n in SAFE_VOCAB]
        if not nodes:
            return
        n = data.draw(st.sampled_from(nodes))
        cid = f"ckgx{self.n_ckg}"
        self.n_ckg += 1
        chunk = f"{cid}-chunk"
        kg = {
            "chunks": [{"content": f"{n} curated.", "source_id": chunk, "file_path": f"{cid}.txt"}],
            "entities": [{"entity_name": n, "entity_type": "curated", "description": f"curated {n}", "source_id": chunk}],
            "relationships": [],
        }
        self.log.append(f"custom_kg_on_doc_entity {n!r} ({cid})")
        run(self.rag.ainsert_custom_kg(kg, full_doc_id=cid))
        self.manual.add_entity(n)
        self.ckg_payloads.append(kg)

    def custom_kg(self, names, with_src):  # keep the payload for repeats
        before = self.n_ckg
        super().custom_kg(names, with_src)
        # rebuild the same payload the base rule sent
        cid = f"ckg{before}"
        chunk = f"{cid}-chunk"
        kg = {
            "chunks": [{"content": " ".join(names) + " custom.", "source_id": chunk, "file_path": f"{cid}.txt"}],
            "entities": [{"entity_name": x, "entity_type": "custom", "description": f"custom {x}", "source_id": chunk} for x in names],
            "relationships": [],
        }
        for a, b in zip(names, names[1:]):
            rel = {"src_id": a, "tgt_id": b, "description": f"custom {a}-{b}", "keywords": "ck", "weight": 1.0}
            if with_src:
                rel["source_id"] = chunk
            else:
                rel["weight"] = 0.5
            kg["relationships"].append(rel)
        self.ckg_payloads.append(kg)

    # the base class registers ``custom_kg`` as a rule through its decorator;
    # re-decorate the override so hypothesis calls this version
    custom_kg = rule(
        names=st.lists(st.sampled_from(SAFE_VOCAB + ["Custom K", "定制"]), min_size=1, max_size=3, unique=True),
        with_src=st.booleans(),
    )(custom_kg)

    # ------------------------------------------------------------ invariants
    @invariant()
    def custom_chunk_docs_consistent(self):
        s = run(snapshot(self.rag))
        chunks = s["kv"]["text_chunks"]
        errs = []
        for did in sorted(self.docs):
            row = s["doc_status"].get(did)
            if row is None:
                errs.append(f"live doc {did} has no doc_status row")
                continue
            if row["status"] != "processed":
                errs.append(f"live doc {did} is {row['status']}")
            owned = sorted(c for c, r in chunks.items() if r.get("full_doc_id") == did)
            if sorted(row["chunks_list"]) != owned:
                errs.append(f"{did}: chunks_list {row['chunks_list']} != owned chunks {owned}")
        for did, row in s["doc_status"].items():
            if did not in self.docs and not did.startswith("ckg"):
                errs.append(f"doc_status has {did} ({row['status']}) the model deleted")
        meta_journal = []
        for did in self.docs:
            st_ = run(self.rag.doc_status.get_by_id(did)) or {}
            if (st_.get("metadata") or {}).get("custom_chunk_patch"):
                meta_journal.append(did)
        if meta_journal:
            errs.append(f"committed docs still carry a custom_chunk_patch journal: {meta_journal}")
        assert not errs, "\n".join(self.log[-12:] + ["--"] + errs)


SDKMachine.TestCase.settings = settings(
    max_examples=int(os.environ.get("HUNT_EXAMPLES", "30")),
    stateful_step_count=int(os.environ.get("HUNT_STEPS", "12")),
    deadline=None,
    suppress_health_check=list(HealthCheck),
)
TestSDK = SDKMachine.TestCase
