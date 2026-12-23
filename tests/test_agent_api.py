"""Opt-in local integration tests against a disposable PostgreSQL schema.

Set PAPERLENS_TEST_PG=1 after starting the local DB and fetching the public
ACL examples listed in docs/agent-literature.md. No GPU or Internet required.
"""
from hashlib import sha256
import os
from pathlib import Path
import sys
import tempfile
from threading import Event
import time
from uuid import uuid4

import pytest

if os.getenv("PAPERLENS_TEST_PG") != "1":
    pytest.skip("opt-in local PostgreSQL tests", allow_module_level=True)

from fastapi.testclient import TestClient
import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
from langgraph.checkpoint.postgres import PostgresSaver

from paperlens.app import create_app
from research import ROOT, documents
from research.store import SCHEMA, Store, dsn


PROJECTS = "/api/research/projects"
DEMOS = ROOT / ".local" / "agent-demos"


@pytest.fixture
def api(monkeypatch):
    original = dsn()
    schema = "api_test_" + uuid4().hex
    ident = sql.Identifier(schema)
    with psycopg.connect(original) as db:
        # Never let test cleanup cascade through the database's shared extension.
        assert db.execute("SELECT to_regtype('public.vector') IS NOT NULL").fetchone()[0]
        db.execute(sql.SQL("CREATE SCHEMA {}").format(ident))
    try:
        private = make_conninfo(original, options=f"-csearch_path={schema}")
        with PostgresSaver.from_conn_string(private) as saver:
            saver.setup()
        url = make_conninfo(original, options=f"-csearch_path={schema},public")
        with psycopg.connect(url) as db:
            assert db.execute("SELECT current_schema()").fetchone()[0] == schema
            db.execute(SCHEMA)
            for name in ("research_project", "research_chunk", "research_revision", "checkpoints"):
                assert db.execute("SELECT to_regclass(%s)=to_regclass(%s)", (name, f"{schema}.{name}")).fetchone()[0]
        monkeypatch.setenv("PAPERLENS_DSN", url)
        with tempfile.TemporaryDirectory(prefix=schema, dir=ROOT / ".local") as folder:
            base = Path(folder)
            monkeypatch.setattr(documents, "HOME", base / "research")
            options = dict(directory=base / "library", tier="native", parser_python=Path(sys.executable),
                           cache_root=base / "cache", parser_device="cpu")
            app = create_app(options, research=True, serve_ui=False)
            with TestClient(app, base_url="http://127.0.0.1") as client:
                assert client.get(PROJECTS).json() == []
                yield client
    finally:
        # The identifier is generated above, never provided by the environment.
        with psycopg.connect(original) as db:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(ident))


def new(api, topic="dense passage retrieval"):
    row = api.post(PROJECTS, json={"topic": topic}).raise_for_status().json()
    return PROJECTS + "/" + row["id"]


def upload(api, route, name, replace=None):
    path = DEMOS / name
    assert path.exists(), "Fetch the public examples from docs/agent-literature.md"
    method = api.put if replace else api.post
    dest = route + "/papers" + ("/" + replace if replace else "")
    with path.open("rb") as pdf:
        return method(dest, files={"file": pdf}).raise_for_status().json()


def wait(api, route, status="completed"):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        row = api.get(route).raise_for_status().json()
        if row["status"] == status:
            return row
        assert row["status"] in {"queued", "running", "pausing"}, (row["status"], row["error"])
        time.sleep(0.04)
    pytest.fail(f"Run did not reach {status}")


def run(api, route, **kwargs):
    start = api.post(route + "/run", json={"ranker": "bm25", **kwargs}).raise_for_status().json()
    row = wait(api, route)
    assert start["run_id"] == row["run_id"] and row["budget"]["tokens"] == 0
    return row


def test_only_one_worker_per_project_table(api):
    assert api.get("/api/health").json()["managed_db"] is False
    store = Store()
    try:
        with pytest.raises(RuntimeError, match="已有运行"):
            store.acquire_worker()
    finally:
        store.pool.close()


def test_inputs_and_empty_project(api):
    for invalid in ({"topic": " "}, {"topic": "a" * 513}, {"topic": "ok", "path": "not-a-field"}):
        assert api.post(PROJECTS, json=invalid).status_code == 422
    p = new(api)
    assert api.post(p + "/run", json={"online": True, "sources": []}).status_code == 422
    assert api.post(p + "/run", json={"ranker": "unknown"}).status_code == 422
    assert api.post(p + "/run", json={"section": "absent"}).status_code == 404
    assert api.post(p + "/resume", json={}).status_code == 409
    assert api.post(p + "/papers", files={"file": ("x.pdf", b"broken")}).status_code == 422
    assert api.get(p + "/export/unknown").status_code == 422
    data = run(api, p)
    assert data["synthesis"] and not any(data[k] for k in ("evidence", "charts", "claims", "papers"))


def test_project_and_revision_isolation(api):
    a, b = new(api), new(api)
    doc, = upload(api, a, "DPR.pdf")["papers"]
    assert "blocks" not in doc and doc["version"] == 1
    assert upload(api, a, "DPR.pdf")["paper_count"] == 1
    src = "/papers/" + doc["id"]
    assert sha256(api.get(a + src + "/pdf").content).hexdigest() == doc["digest"]
    assert api.get(b + src + "/pdf").status_code == 404
    assert api.delete(b + src).status_code == 404
    before = run(api, a)
    rev = "/revisions/" + before["run_id"]
    assert api.get(b + rev).status_code == 404
    assert not api.get(b).json()["papers"]
    update = upload(api, a, "ColBERTv2.pdf", replace=doc["id"])
    changed, = update["papers"]
    assert changed["version"] == 2 and changed["id"] == doc["id"] and changed["digest"] != doc["digest"]
    assert not update["claims"] and not update["evidence"]
    assert api.get(a+"/export/md").status_code==409
    assert sha256(api.get(a+rev+src+"/pdf").raise_for_status().content).hexdigest()==doc["digest"]
    assert api.get(a + rev).json()["papers"][0]["digest"] == doc["digest"]
    assert sha256(api.get(a + src + "/pdf").content).hexdigest() == changed["digest"]
    current = run(api, a)
    assert current["evidence"] and all(e["version"] == 2 for e in current["evidence"])
    assert not api.delete(a + src).raise_for_status().json()["sections"]
    assert api.get(a + src + "/pdf").status_code == 404
    assert api.get("/api/research/library").json() == []
    assert api.get(a + rev).json()["claims"] == before["claims"]
    with psycopg.connect(dsn()) as db:
        thread = before["id"] + ":" + before["run_id"]
        assert db.execute("SELECT count(*) FROM checkpoints WHERE thread_id=%s", (thread,)).fetchone()[0] > 1


def test_edit_and_partial_rebuild(api):
    p = new(api)
    upload(api, p, "DPR.pdf")
    upload(api, p, "ColBERTv2.pdf")
    original = run(api, p)
    assert original["charts"] and len(original["sections"]) == 2
    assert len({c["id"] for c in original["claims"]}) == len(original["claims"])
    claim = next(c for c in original["claims"] if c["status"] == "supported")
    path = p + "/claims/" + claim["id"]
    assert api.patch(path, json={"text": " "}).status_code == 422
    edited = api.patch(path, json={"text": "An unrelated user annotation."}).raise_for_status().json()
    changed = next(c for c in edited["claims"] if c["id"] == claim["id"])
    assert changed["version"] == claim["version"] + 1 and changed["status"] == "insufficient"
    assert api.get(p + "/revisions/" + original["run_id"]).json()["claims"] == original["claims"]
    edited_section = next(s for s in edited["sections"] if claim["id"] in s["claim_ids"])
    other = next(s for s in edited["sections"] if claim["id"] not in s["claim_ids"])
    rerun = run(api, p, section=edited_section["id"])
    assert other in rerun["sections"]
    assert next(c for c in rerun["claims"] if c["id"] == claim["id"])["text"] == claim["text"]
    for fmt in ("md", "pdf", "docx", "csv"):
        response = api.get(p + "/export/" + fmt).raise_for_status()
        assert response.content and f"PaperLens.{fmt}" in response.headers["content-disposition"]
    result = api.delete(p + "/papers/" + claim["paper_id"]).raise_for_status().json()
    assert result["sections"] == [other] and not result["charts"]
    assert all(e["paper_id"] != claim["paper_id"] for e in result["evidence"])


def test_queue_control(api):
    # Hold the sole worker before dispatch to make the queued-state assertions
    # deterministic. No injected sleep or fake node progress in the graph.
    p = new(api)
    gate = Event()
    api.app.state.research.executor.submit(gate.wait, 10)
    try:
        start = api.post(p + "/run", json={"ranker": "bm25"}).raise_for_status().json()
        assert api.post(p + "/run", json={"ranker": "bm25"}).status_code == 409
        api.post(p + "/pause", json={}).raise_for_status()
    finally:
        gate.set()
    wait(api, p, "paused")
    api.post(p + "/resume", json={}).raise_for_status()
    completed = wait(api, p)
    assert completed["run_id"] == start["run_id"] and len(completed["history"]) == 1
    gate = Event()
    api.app.state.research.executor.submit(gate.wait, 10)
    try:
        api.post(p + "/run", json={"ranker": "bm25"}).raise_for_status()
        api.post(p + "/cancel", json={}).raise_for_status()
    finally:
        gate.set()
    api.app.state.research.executor.submit(lambda: None).result(timeout=10)
    assert api.get(p).json()["status"] == "cancelled"


def test_provider_failure_and_bounded_retry(api, monkeypatch):
    # Missing model configuration must fail before making a network request.
    monkeypatch.setenv("PAPERLENS_LLM_BASE", "http://127.0.0.1:1")
    monkeypatch.delenv("PAPERLENS_LLM_MODEL", raising=False)
    monkeypatch.delenv("PAPERLENS_LLM_KEY", raising=False)
    p = new(api)
    first = api.post(p + "/run", json={"ranker": "bm25", "model": True}).raise_for_status().json()
    failed = wait(api, p, "failed")
    assert "planner" in failed["error"] and not failed["claims"]
    for i in (1, 2):
        api.post(p + "/retry", json={}).raise_for_status()
        failed = wait(api, p, "failed")
        assert failed["run_id"] == first["run_id"] and failed["attempts"] == i
    assert api.post(p + "/retry", json={}).status_code == 409
    assert run(api, p)["run_id"] != first["run_id"]


def test_network_failure_is_visible(api, monkeypatch):
    from research.literature.transport import Fetcher

    async def unavailable(*args, **kwargs):
        raise TimeoutError("deliberately unavailable in this test")

    monkeypatch.setattr(Fetcher, "get", unavailable)
    data = run(api, new(api), online=True, sources=["arxiv"], adaptive=True)
    assert any("TimeoutError" in s for s in data["warnings"])
    assert not data["papers"] and not data["claims"] and not data["charts"]
    assert data["budget"]["retries"] <= 1


@pytest.mark.skipif(os.getenv("PAPERLENS_SYNTHESIS_E2E") != "1", reason="requires local Qwen, NLI and PDF inputs")
def test_live_cross_paper_edit_and_reuse(api):
    """A deliberately unsupported edit must not inherit the original verdict or alter history."""
    route = new(api, "How do BLEURT and COMET use pretraining and human judgments to evaluate machine translation?")
    for name in ("BLEURT.pdf", "COMET.pdf"):
        upload(api, route, name)
    settings = {"ranker": "paperrank", "generative": True, "review": True}
    api.post(route + "/run", json=settings).raise_for_status()
    first = wait(api, route)
    assert first["budget"]["completion_tokens"] > 0
    model = [i for i in first["insights"] if i["origin"] == "model"]
    assert len(model) > 1 and not first["warnings"]
    joint = next(i for i in model if len(i["dependencies"]) == 2)
    path = route + "/insights/" + joint["id"]
    edited_text = joint["text"] + " The methods achieved exactly 987654321% accuracy."
    for invalid in ({"text": "   "}, {"text": "x" * 651}, {"text": edited_text, "evidence_ids": []}):
        assert api.patch(path, json=invalid).status_code == 422
    edited = api.patch(path, json={"text": edited_text}).raise_for_status().json()

    def find(project):
        return next(i for i in project["insights"] if i["id"] == joint["id"])

    current = find(edited)
    assert current["locator"] and current["edited"] and current["status"] == "conflict"
    assert current["version"] == joint["version"] + 1 and current["evidence_ids"] == joint["evidence_ids"]
    archive = api.get(route + "/revisions/" + first["run_id"]).raise_for_status().json()
    assert find(archive)["text"] == joint["text"] and "edited" not in find(archive)
    api.post(route + "/run", json=settings).raise_for_status()
    again = wait(api, route)
    assert again["budget"]["tokens"] == 0
    assert find(again)["text"] == edited_text and find(again)["status"] == "conflict"
    assert find(again)["version"] == current["version"]


def test_incompatible_writing_modes(api):
    route = new(api)
    for payload in ({"quality": True}, {"quality": True, "generative": True, "review": True}):
        assert api.post(route + "/run", json=payload).status_code == 422


@pytest.mark.skipif(os.getenv("PAPERLENS_SYNTHESIS_E2E") != "1", reason="requires local Qwen, NLI and PDF inputs")
def test_live_atomic_edit_reuse_and_delete(api):
    route = new(api, "How do BLEURT and COMET use pretraining and human judgments to evaluate machine translation?")
    for name in ("BLEURT.pdf", "COMET.pdf"):
        upload(api, route, name)
    settings = {"ranker": "paperrank", "generative": True, "quality": True}
    api.post(route + "/run", json=settings).raise_for_status()
    first = wait(api, route)
    assert first["budget"]["completion_tokens"] and first["coverage"]["sources"] == 2
    rows = [r for r in first["insights"] if r["origin"] == "model"]
    assert rows and all(len(r["dependencies"]) == len(r["evidence_ids"]) == 1 for r in rows)
    atom = rows[0]
    changed = api.patch(route + "/insights/" + atom["id"],
                        json={"text": atom["text"] + " Performance increased by 124566%."}).raise_for_status().json()
    assert next(r for r in changed["insights"] if r["id"] == atom["id"])["status"] != "supported"
    assert changed["coverage"]["supported"] < first["coverage"]["supported"]
    api.post(route + "/run", json=settings).raise_for_status()
    second = wait(api, route)
    assert second["budget"]["tokens"] == 0
    assert next(r for r in second["insights"] if r["id"] == atom["id"])["status"] != "supported"
    old = api.get(route + "/revisions/" + first["run_id"]).raise_for_status().json()
    assert next(r for r in old["insights"] if r["id"] == atom["id"])["text"] == atom["text"]
    pid = atom["dependencies"][0]
    removed = api.delete(route + "/papers/" + pid).raise_for_status().json()
    assert all(pid not in r["dependencies"] for r in removed["insights"])
    assert all(pid != r["paper_id"] for r in removed["chosen_pointers"])
    assert "rounds" not in removed and "coverage" not in removed


@pytest.mark.skipif(os.getenv("PAPERLENS_SYNTHESIS_E2E") != "1", reason="requires local Qwen, NLI and PDF inputs")
def test_live_enhanced_fallback(api, monkeypatch):
    monkeypatch.setenv("PAPERLENS_STRONG", "off")
    setup = api.get("/api/research/strong").raise_for_status().json()
    assert not setup["available"] and not setup["default"]
    path = new(api, "How do dense retrieval methods represent passages?")
    assert api.post(path + "/run", json={"strong": True}).status_code == 422
    upload(api, path, "DPR.pdf")
    payload = dict(ranker="bm25", generative=True, quality=True, matrix=True, strong=True)
    api.post(path + "/run", json=payload).raise_for_status()
    data = wait(api, path)
    assert data["strong"]["status"] == "fallback"
    assert data["strong"]["model"] != setup["model"] and data["warnings"]
    assert data["strong"]["info"] in data["warnings"] and data["matrix"]["cells"]
    assert any(r["node"]=="writing" and "回退" in r["detail"] for r in data["trace"])
    ordinary = run(api, path)
    assert "strong" not in ordinary
    archived = api.get(path + "/revisions/" + data["run_id"]).raise_for_status().json()
    assert archived["strong"] == data["strong"]
