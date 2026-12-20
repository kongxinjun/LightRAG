"""Stateful REST model test: hypothesis drives a live ``lightrag-server``.

    HUNT_BASE=http://127.0.0.1:19650 HUNT_INPUT_DIR=/tmp/lightrag-r5/m1/inputs \
        .venv/bin/python -m pytest hunt/r5/api_model.py -x -q -p no:cacheprovider \
        --hypothesis-seed=1 -o addopts=""

The server must use the fake OpenAI service (``fake_openai.py``) with the
vocabulary from ``corpus.py``: extraction is then a pure function of the text,
so the model can say exactly which entities and relations the user should see.

Two machines:

* ``StrictMachine`` -- documents (text, batch, upload, scan, re-insert of a
  deleted document, delete with/without file and cache, clear), manual
  entities/relations on names the extractor never produces, queries, cache
  clear, cancel + reprocess. The graph must EQUAL the model.
* ``FullMachine`` -- adds edit/rename/merge/delete of extracted entities and
  relations; checks the weaker invariants (no dangling edge, label list /
  search / exists / subgraph agree, manual objects survive, deleted text is
  not retrievable, counts and pages agree, nothing stuck).

Every invariant runs after the pipeline is idle. Violations are raised with
enough context to replay (hypothesis prints the step list).
"""

from __future__ import annotations

import hashlib
import os
import random
import time
from pathlib import Path

import httpx
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
)

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import VOCAB, make_doc  # noqa: E402
import fake_openai  # noqa: E402

fake_openai.STATE["vocab"] = list(VOCAB)

BASE = os.environ.get("HUNT_BASE", "http://127.0.0.1:19650")
INPUT_DIR = Path(os.environ.get("HUNT_INPUT_DIR", "/tmp/lightrag-r5/m1/inputs"))
MODES = ["naive", "local", "global", "hybrid", "mix"]
LOG = Path(os.environ.get("HUNT_LOG", "/tmp/lightrag-r5/api_model.log"))


def log(msg: str) -> None:
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


class Api:
    def __init__(self, base: str = BASE):
        self.http = httpx.Client(base_url=base, timeout=300)

    def req(self, method: str, path: str, **kw) -> httpx.Response:
        r = self.http.request(method, path, **kw)
        if r.status_code >= 500:
            raise AssertionError(f"5xx {method} {path} {kw.get('json') or kw.get('params')}: {r.status_code} {r.text[:800]}")
        return r

    def pipeline(self) -> dict:
        return self.req("GET", "/documents/pipeline_status").json()

    def counts(self) -> dict:
        return self.req("GET", "/documents/status_counts").json()["status_counts"]

    def wait_idle(self, timeout: float = 240) -> None:
        deadline = time.time() + timeout
        time.sleep(0.3)
        stable = 0
        while time.time() < deadline:
            p = self.pipeline()
            c = self.counts()
            busy = p.get("busy") or p.get("request_pending") or p.get("scanning")
            moving = any(c.get(k) for k in ("pending", "parsing", "analyzing", "processing", "preprocessed", "deleting"))
            if not busy and not moving:
                stable += 1
                if stable >= 2:
                    return
            else:
                stable = 0
            time.sleep(0.3)
        raise AssertionError(f"pipeline not idle after {timeout}s: {self.pipeline().get('latest_message')} counts={self.counts()}")

    def retry_busy(self, fn, what: str, tries: int = 40):
        """Run ``fn`` until it is not refused for a busy pipeline."""
        last = None
        for _ in range(tries):
            r = fn()
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            status = body.get("status") if isinstance(body, dict) else None
            if r.status_code in (409, 423, 429, 503) or status == "busy":
                last = (r.status_code, r.text[:300])
                time.sleep(0.5)
                continue
            return r
        raise AssertionError(f"{what}: still busy after {tries} tries: {last}")

    def all_docs(self, page_size: int = 200, sort_field: str = "created_at", direction: str = "asc", status: str | None = None) -> tuple[list[dict], dict]:
        out, page, total = [], 1, None
        while True:
            body = {"page": page, "page_size": page_size, "sort_field": sort_field, "sort_direction": direction}
            if status:
                body["status_filter"] = status
            r = self.req("POST", "/documents/paginated", json=body)
            assert r.status_code == 200, r.text
            data = r.json()
            out.extend(data["documents"])
            pg = data["pagination"]
            total = pg["total_count"]
            if not pg["has_next"]:
                return out, {"total": total, "status_counts": data.get("status_counts")}
            page += 1

    def graph(self) -> dict:
        r = self.req("GET", "/graphs", params={"label": "*", "max_nodes": 5000, "max_depth": 6})
        assert r.status_code == 200, r.text
        g = r.json()
        # Node ids are opaque (Neo4j/Memgraph/PG-AGE return internal ids); the
        # entity name is properties.entity_id (or the first label). Normalize
        # so every backend is compared by entity name (round 6).
        names = {}
        for n in g.get("nodes", []):
            props = n.get("properties") or {}
            names[n["id"]] = props.get("entity_id") or (n.get("labels") or [n["id"]])[0]
            n["id"] = names[n["id"]]
        for e in g.get("edges", []):
            e["source"] = names.get(e["source"], e["source"])
            e["target"] = names.get(e["target"], e["target"])
        return g

    def query_data(self, query: str, mode: str) -> dict:
        r = self.req("POST", "/query/data", json={"query": query, "mode": mode, "top_k": 60, "chunk_top_k": 60, "enable_rerank": False})
        assert r.status_code == 200, (mode, r.text[:500])
        return r.json()


def expected_graph(texts: list[str]) -> tuple[set[str], set[frozenset]]:
    ents: set[str] = set()
    rels: set[frozenset] = set()
    for text in texts:
        for sent in fake_openai.SENTENCE_SPLIT.split(text):
            names = fake_openai.find_names(sent.strip())
            ents.update(names)
            for a, b in zip(names, names[1:]):
                if a != b:
                    rels.add(frozenset((a, b)))
    return ents, rels


class Base(RuleBasedStateMachine):
    FULL = False

    def __init__(self):
        super().__init__()
        self.api = Api()
        self.rng = random.Random()
        self.live: dict[str, dict] = {}  # doc_id -> {"text","marker","src","via"}
        self.deleted: dict[str, dict] = {}  # marker -> doc info (no longer live)
        self.deleted_pending_check: list[str] = []
        self.manual_ents: dict[str, str] = {}  # name -> description
        self.manual_rels: set[frozenset] = set()
        self.renamed_away: set[str] = set()  # names that must no longer exist
        self.seed_counter = 0
        self.step = 0
        self.dirty_graph = False  # FullMachine: extracted objects were edited

    # ---------- setup ----------
    @initialize()
    def reset(self):
        self.api.wait_idle()
        r = self.api.retry_busy(lambda: self.api.req("DELETE", "/documents"), "clear")
        assert r.status_code == 200, r.text
        self.api.wait_idle()
        for p in INPUT_DIR.glob("*"):
            if p.is_file():
                p.unlink()
        self.seed_counter = random.randrange(10**6)
        log(f"=== new example ({type(self).__name__}) seed base {self.seed_counter}")

    def _new_doc(self) -> tuple[str, str, str]:
        self.seed_counter += 1
        text, marker = make_doc(self.seed_counter)
        src = f"d{self.seed_counter}.txt"
        return text, marker, src

    def _resolve(self, track_id: str, expect: int) -> list[dict]:
        for _ in range(200):
            r = self.api.req("GET", f"/documents/track_status/{track_id}")
            docs = r.json().get("documents", [])
            if len(docs) >= expect:
                return docs
            time.sleep(0.1)
        raise AssertionError(f"track {track_id} never listed {expect} docs")

    def _register(self, docs: list[dict], infos: list[tuple[str, str, str]], via: str):
        by_src = {i[2]: i for i in infos}
        for d in docs:
            info = by_src.get(d.get("file_path"))
            assert info, f"unexpected doc in track: {d.get('file_path')} {list(by_src)}"
            self.live[d["id"]] = {"text": info[0], "marker": info[1], "src": info[2], "via": via}
            self.deleted.pop(info[1], None)
            ents, _ = expected_graph([info[0]])
            self.renamed_away -= ents

    # ---------- document rules ----------
    @rule()
    def insert_text(self):
        text, marker, src = self._new_doc()
        r = self.api.req("POST", "/documents/text", json={"text": text, "file_source": src})
        assert r.status_code == 200 and r.json()["status"] == "success", r.text
        self._register(self._resolve(r.json()["track_id"], 1), [(text, marker, src)], "text")
        log(f"insert_text {src}")

    @rule(n=st.integers(2, 8))
    def insert_texts(self, n):
        infos = [self._new_doc() for _ in range(n)]
        r = self.api.req("POST", "/documents/texts", json={"texts": [i[0] for i in infos], "file_sources": [i[2] for i in infos]})
        assert r.status_code == 200 and r.json()["status"] == "success", r.text
        self._register(self._resolve(r.json()["track_id"], n), infos, "texts")
        log(f"insert_texts {[i[2] for i in infos]}")

    @rule()
    def upload(self):
        text, marker, src = self._new_doc()
        r = self.api.retry_busy(lambda: self.api.req("POST", "/documents/upload", files={"file": (src, text.encode(), "text/plain")}), "upload")
        assert r.status_code == 200 and r.json()["status"] == "success", r.text
        self._register(self._resolve(r.json()["track_id"], 1), [(text, marker, src)], "upload")
        log(f"upload {src}")

    @rule()
    def scan(self):
        text, marker, src = self._new_doc()
        INPUT_DIR.mkdir(parents=True, exist_ok=True)
        (INPUT_DIR / src).write_text(text, encoding="utf-8")
        r = self.api.retry_busy(lambda: self.api.req("POST", "/documents/scan"), "scan")
        assert r.status_code == 200, r.text
        self.api.wait_idle()
        docs, _ = self.api.all_docs()
        mine = [d for d in docs if d.get("file_path") == src]
        assert len(mine) == 1, f"scan of {src} produced {len(mine)} docs: {[(d['id'], d['status']) for d in mine]}"
        self._register(mine, [(text, marker, src)], "scan")
        log(f"scan {src}")

    @precondition(lambda self: self.deleted)
    @rule(data=st.data())
    def reinsert_deleted(self, data):
        marker = data.draw(st.sampled_from(sorted(self.deleted)))
        info = self.deleted[marker]
        self.api.wait_idle()
        r = self.api.req("POST", "/documents/text", json={"text": info["text"], "file_source": info["src"]})
        assert r.status_code == 200 and r.json()["status"] == "success", f"re-insert of deleted {info['src']} refused: {r.text}"
        docs = self._resolve(r.json()["track_id"], 1)
        self._register(docs, [(info["text"], marker, info["src"])], "reinsert")
        log(f"reinsert {info['src']}")

    @precondition(lambda self: self.live)
    @rule(data=st.data(), delete_file=st.booleans(), delete_cache=st.booleans(), k=st.integers(1, 2))
    def delete_docs(self, data, delete_file, delete_cache, k):
        ids = data.draw(st.lists(st.sampled_from(sorted(self.live)), min_size=1, max_size=k, unique=True))
        self.api.wait_idle()
        r = self.api.retry_busy(
            lambda: self.api.req("DELETE", "/documents/delete_document", json={"doc_ids": ids, "delete_file": delete_file, "delete_llm_cache": delete_cache}),
            "delete",
        )
        assert r.status_code == 200 and r.json()["status"] == "deletion_started", r.text
        self.api.wait_idle()
        docs, _ = self.api.all_docs()
        present = {d["id"]: d for d in docs}
        for i in ids:
            assert i not in present, f"deleted doc {i} still listed: status={present[i]['status']} err={present[i].get('error_msg')}"
            info = self.live.pop(i)
            self.deleted[info["marker"]] = info
            self.deleted_pending_check.append(info["marker"])
            if delete_file and info["via"] in ("upload", "scan"):
                assert not (INPUT_DIR / info["src"]).exists(), f"delete_file left {info['src']}"
        log(f"delete {ids} file={delete_file} cache={delete_cache}")
        # Documented: a hand-made relation goes with an endpoint the purge
        # deletes ("A kept relation still goes when the purge deletes one of
        # its endpoints", PurgeRecoveryContract). Forget those (round 6).
        ents, _ = self._expected()
        keep = ents | set(self.manual_ents)
        self.manual_rels = {r for r in self.manual_rels if set(r) <= keep}

    @rule()
    def clear_query_cache(self):
        r = self.api.req("DELETE", "/documents/query_cache")
        assert r.status_code == 200, r.text

    @rule()
    def cancel_then_reprocess(self):
        infos = [self._new_doc() for _ in range(3)]
        r = self.api.req("POST", "/documents/texts", json={"texts": [i[0] for i in infos], "file_sources": [i[2] for i in infos]})
        assert r.status_code == 200, r.text
        docs = self._resolve(r.json()["track_id"], 3)
        self._register(docs, infos, "texts")
        c = self.api.req("POST", "/documents/cancel_pipeline")
        assert c.status_code == 200, c.text
        self.api.wait_idle()
        r = self.api.retry_busy(lambda: self.api.req("POST", "/documents/reprocess_failed"), "reprocess")
        assert r.status_code == 200, r.text
        self.api.wait_idle()
        log(f"cancel+reprocess {[i[2] for i in infos]} cancel={c.json().get('status')}")

    # ---------- manual graph objects ----------
    def _manual_name(self) -> str:
        self.seed_counter += 1
        return f"Manual Thing {self.seed_counter}"

    @rule()
    def create_manual_entity(self):
        name = self._manual_name()
        desc = f"hand-made description {name}"
        self.api.wait_idle()
        r = self.api.retry_busy(lambda: self.api.req("POST", "/graph/entity/create", json={"entity_name": name, "entity_data": {"description": desc, "entity_type": "manual"}}), "create entity")
        assert r.status_code == 200, r.text
        self.manual_ents[name] = desc
        log(f"create entity {name}")

    @precondition(lambda self: self.manual_ents)
    @rule(data=st.data(), to_extracted=st.booleans())
    def create_manual_relation(self, data, to_extracted):
        a = data.draw(st.sampled_from(sorted(self.manual_ents)))
        if to_extracted:
            if self.FULL and self.dirty_graph:
                pool = sorted(n["id"] for n in self.api.graph()["nodes"] if n["id"] not in self.manual_ents)
            else:
                ents, _ = self._expected()
                pool = sorted(ents)
        else:
            pool = sorted(set(self.manual_ents) - {a})
        if not pool:
            return
        b = data.draw(st.sampled_from(pool))
        if frozenset((a, b)) in self.manual_rels:
            return
        self.api.wait_idle()
        r = self.api.retry_busy(lambda: self.api.req("POST", "/graph/relation/create", json={"source_entity": a, "target_entity": b, "relation_data": {"description": f"{a} links {b}", "keywords": "manual", "weight": 1.0}}), "create relation")
        assert r.status_code == 200, r.text
        self.manual_rels.add(frozenset((a, b)))
        log(f"create relation {a} -- {b}")

    @precondition(lambda self: self.manual_ents)
    @rule(data=st.data())
    def edit_manual_entity(self, data):
        name = data.draw(st.sampled_from(sorted(self.manual_ents)))
        desc = f"edited {self.step} {name}"
        self.api.wait_idle()
        r = self.api.retry_busy(lambda: self.api.req("POST", "/graph/entity/edit", json={"entity_name": name, "updated_data": {"description": desc}}), "edit")
        assert r.status_code == 200, r.text
        self.manual_ents[name] = desc

    @precondition(lambda self: self.manual_ents)
    @rule(data=st.data())
    def rename_manual_entity(self, data):
        old = data.draw(st.sampled_from(sorted(self.manual_ents)))
        new = self._manual_name()
        self.api.wait_idle()
        r = self.api.retry_busy(lambda: self.api.req("POST", "/graph/entity/edit", json={"entity_name": old, "updated_data": {"entity_name": new}, "allow_rename": True}), "rename")
        assert r.status_code == 200, r.text
        self.manual_ents[new] = self.manual_ents.pop(old)
        self.manual_rels = {frozenset(new if x == old else x for x in rel) for rel in self.manual_rels}
        self.renamed_away.add(old)
        log(f"rename manual {old} -> {new}")

    @precondition(lambda self: self.manual_ents)
    @rule(data=st.data())
    def delete_manual_entity(self, data):
        name = data.draw(st.sampled_from(sorted(self.manual_ents)))
        self.api.wait_idle()
        r = self.api.retry_busy(lambda: self.api.req("DELETE", "/graph/entity/delete", json={"entity_name": name}), "delete entity")
        assert r.status_code == 200, r.text
        self.manual_ents.pop(name)
        self.manual_rels = {rel for rel in self.manual_rels if name not in rel}
        self.renamed_away.add(name)
        log(f"delete manual {name}")

    @precondition(lambda self: self.manual_rels)
    @rule(data=st.data())
    def delete_manual_relation(self, data):
        rel = data.draw(st.sampled_from(sorted(self.manual_rels, key=sorted)))
        a, b = sorted(rel)
        self.api.wait_idle()
        r = self.api.retry_busy(lambda: self.api.req("DELETE", "/graph/relation/delete", json={"source_entity": a, "target_entity": b}), "delete relation")
        assert r.status_code == 200, r.text
        self.manual_rels.discard(rel)
        log(f"delete manual relation {a} -- {b}")

    # ---------- queries ----------
    @rule(mode=st.sampled_from(MODES), stream=st.booleans())
    def plain_query(self, mode, stream):
        path = "/query/stream" if stream else "/query"
        r = self.api.req("POST", path, json={"query": "Who signed a contract with Acme Corp?", "mode": mode})
        assert r.status_code == 200, r.text

    # ---------- model ----------
    def _expected(self) -> tuple[set[str], set[frozenset]]:
        return expected_graph([d["text"] for d in self.live.values()])

    # ---------- invariants ----------
    @invariant()
    def check(self):
        self.step += 1
        self.api.wait_idle()
        self._check_docs()
        self._check_graph()
        self._check_retrieval()

    def _check_docs(self):
        docs, meta = self.api.all_docs()
        counts = self.api.counts()
        ids = [d["id"] for d in docs]
        assert len(ids) == len(set(ids)), "duplicate doc in listing"
        assert meta["total"] == len(docs), (meta, len(docs))
        assert counts.get("all") == len(docs), f"status_counts.all={counts.get('all')} listing={len(docs)}"
        by_status: dict[str, int] = {}
        for d in docs:
            by_status[d["status"]] = by_status.get(d["status"], 0) + 1
        for s, n in by_status.items():
            assert counts.get(s) == n, f"status_counts[{s}]={counts.get(s)} listing={n}"
        stuck = [(d["id"], d["status"]) for d in docs if d["status"] not in ("processed", "failed")]
        assert not stuck, f"docs not settled while idle: {stuck}"
        failed = [(d["id"], d.get("file_path"), d.get("error_msg")) for d in docs if d["status"] == "failed"]
        assert not failed, f"failed docs without injected faults: {failed}"
        listed = {d["id"] for d in docs}
        assert listed == set(self.live), f"listing != model: extra={listed - set(self.live)} missing={set(self.live) - listed}"
        # paging: every sort field, small pages, both directions
        sf = self.rng.choice(["created_at", "updated_at", "id", "file_path"])
        direction = self.rng.choice(["asc", "desc"])
        paged, _ = self.api.all_docs(page_size=self.rng.choice([10, 11, 13]), sort_field=sf, direction=direction)
        pids = [d["id"] for d in paged]
        assert len(pids) == len(set(pids)) and set(pids) == listed, f"paging {sf}/{direction} dup/miss"
        processed, _ = self.api.all_docs(status="processed", page_size=10)
        assert len(processed) == by_status.get("processed", 0)

    def _check_graph(self):
        g = self.api.graph()
        nodes = {n["id"] for n in g["nodes"]}
        edges = [(e["source"], e["target"]) for e in g["edges"]]
        dangling = [e for e in edges if e[0] not in nodes or e[1] not in nodes]
        assert not dangling, f"dangling edges: {dangling[:5]}"
        assert not g.get("is_truncated"), "graph truncated; raise max_nodes"
        labels = set(self.api.req("GET", "/graph/label/list").json())
        assert labels == nodes, f"label list != graph nodes: only-labels={labels - nodes} only-graph={nodes - labels}"
        for name in self.manual_ents:
            assert name in nodes, f"manual entity {name} vanished without an explicit delete"
        for rel in self.manual_rels:
            a, b = sorted(rel)
            assert (a, b) in edges or (b, a) in edges, f"manual relation {a}--{b} vanished without an explicit delete"
        for name in self.renamed_away:
            if name in self.manual_ents:
                continue
            assert name not in nodes, f"{name} was renamed/deleted but is still in the graph"
            ex = self.api.req("GET", "/graph/entity/exists", params={"name": name}).json()
            assert not ex.get("exists"), f"entity/exists says {name} exists after rename/delete"
        for name in list(self.manual_ents)[:3]:
            ex = self.api.req("GET", "/graph/entity/exists", params={"name": name}).json()
            assert ex.get("exists"), f"entity/exists misses manual {name}"
            deadline = time.time() + float(os.environ.get("HUNT_EVENTUAL", "0"))
            while True:
                found = self.api.req("GET", "/graph/label/search", params={"q": name, "limit": 50}).json()
                if name in found or time.time() >= deadline:
                    break
                time.sleep(1)
            assert name in found, f"label search misses {name}: {found[:5]}"
        if self.FULL and self.dirty_graph:
            return
        ents, rels = self._expected()
        want_nodes = ents | set(self.manual_ents)
        want_edges = rels | self.manual_rels
        got_edges = {frozenset(e) for e in edges}
        assert nodes == want_nodes, f"graph nodes != model: extra={sorted(nodes - want_nodes)} missing={sorted(want_nodes - nodes)}"
        assert got_edges == want_edges, f"graph edges != model: extra={[sorted(x) for x in got_edges - want_edges]} missing={[sorted(x) for x in want_edges - got_edges]}"

    def _check_retrieval(self):
        markers = list(dict.fromkeys(self.deleted_pending_check))[-4:]
        if self.deleted and self.rng.random() < 0.3:
            markers.append(self.rng.choice(sorted(self.deleted)))
        for marker in markers:
            if marker not in self.deleted:
                continue
            for mode in MODES:
                data = self.api.query_data(f"The internal reference code is {marker}.", mode)
                chunks = (data.get("data") or {}).get("chunks") or []
                hit = [c.get("file_path") for c in chunks if marker in (c.get("content") or "")]
                assert not hit, f"deleted doc text {marker} retrievable in {mode}: {hit}"
                refs = [r.get("file_path") for r in (data.get("data") or {}).get("references") or []]
                src = self.deleted[marker]["src"]
                if not any(src == i["src"] for i in self.live.values()):
                    assert src not in refs, f"deleted source {src} still referenced in {mode}"
        self.deleted_pending_check.clear()
        # positive control: a live doc's text is retrievable by naive search
        if self.live:
            info = self.live[self.rng.choice(sorted(self.live))]
            # Atlas Search (Mongo) and similar indexes are eventually
            # consistent: allow HUNT_EVENTUAL seconds before failing (round 6).
            deadline = time.time() + float(os.environ.get("HUNT_EVENTUAL", "0"))
            while True:
                data = self.api.query_data(f"The internal reference code is {info['marker']}.", "naive")
                chunks = (data.get("data") or {}).get("chunks") or []
                found = any(info["marker"] in (c.get("content") or "") for c in chunks)
                if found or time.time() >= deadline:
                    break
                time.sleep(1)
            assert found, f"live doc {info['src']} not retrievable (naive)"


class StrictMachine(Base):
    pass


class FullMachine(Base):
    FULL = True

    def _pick_extracted(self, data) -> str | None:
        g = self.api.graph()
        names = sorted(n["id"] for n in g["nodes"] if n["id"] not in self.manual_ents)
        if not names:
            return None
        return data.draw(st.sampled_from(names))

    @rule(data=st.data())
    def rename_extracted(self, data):
        old = self._pick_extracted(data)
        if old is None:
            return
        new = f"{old} Renamed {self.step}"
        self.api.wait_idle()
        r = self.api.retry_busy(lambda: self.api.req("POST", "/graph/entity/edit", json={"entity_name": old, "updated_data": {"entity_name": new}, "allow_rename": True}), "rename extracted")
        assert r.status_code == 200, r.text
        self.dirty_graph = True
        self.renamed_away.add(old)
        self.manual_rels = {frozenset(new if x == old else x for x in rel) for rel in self.manual_rels}
        log(f"rename extracted {old} -> {new}")

    @rule(data=st.data())
    def merge_extracted(self, data):
        g = self.api.graph()
        names = sorted(n["id"] for n in g["nodes"])
        if len(names) < 2:
            return
        pair = data.draw(st.lists(st.sampled_from(names), min_size=2, max_size=2, unique=True))
        src, dst = pair
        self.api.wait_idle()
        r = self.api.retry_busy(lambda: self.api.req("POST", "/graph/entities/merge", json={"entities_to_change": [src], "entity_to_change_into": dst}), "merge")
        assert r.status_code == 200, r.text
        self.dirty_graph = True
        if src in self.manual_ents:
            self.manual_ents.pop(src)
        self.manual_rels = {frozenset(dst if x == src else x for x in rel) for rel in self.manual_rels}
        self.manual_rels = {rel for rel in self.manual_rels if len(rel) == 2}
        self.renamed_away.add(src)
        log(f"merge {src} -> {dst}")

    @rule(data=st.data())
    def delete_extracted_entity(self, data):
        name = self._pick_extracted(data)
        if name is None:
            return
        self.api.wait_idle()
        r = self.api.retry_busy(lambda: self.api.req("DELETE", "/graph/entity/delete", json={"entity_name": name}), "delete extracted")
        assert r.status_code == 200, r.text
        self.dirty_graph = True
        self.manual_rels = {rel for rel in self.manual_rels if name not in rel}
        self.renamed_away.add(name)
        log(f"delete extracted {name}")


def _settings():
    return settings(
        max_examples=int(os.environ.get("HUNT_EXAMPLES", "10")),
        stateful_step_count=int(os.environ.get("HUNT_STEPS", "12")),
        deadline=None,
        suppress_health_check=list(HealthCheck),
        print_blob=True,
    )


StrictMachine.TestCase.settings = _settings()
FullMachine.TestCase.settings = _settings()
TestStrict = StrictMachine.TestCase
TestFull = FullMachine.TestCase
