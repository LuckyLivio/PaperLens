"""Standalone contract checks against a loopback HTTP receiver, no Langfuse account."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from queue import Queue
import re
from threading import Event, Thread, current_thread
from uuid import uuid4

import pytest

from research import observability as obs


@pytest.fixture
def example(monkeypatch):
    for name in ("PAPERLENS_LANGFUSE", "PAPERLENS_LANGFUSE_SECRET_KEY",
                 "PAPERLENS_LANGFUSE_PROJECT_ID", "PAPERLENS_LANGFUSE_PORT"):
        monkeypatch.delenv(name, raising=False)
    project = dict(id=uuid4().hex, run_id=uuid4().hex, status="running", topic="private-topic",
                   papers=[{"abstract":"private-doc"}], error="private-error", provider="private-model")
    entry = dict(node="planner", run_id=project["run_id"], ms=100.25, tokens=42,
                 at="2026-12-23T07:20:31.254000+00:00", detail="private-detail", prompt="private-prompt")
    return project, entry


def configure(monkeypatch, port=3000):
    monkeypatch.setenv("PAPERLENS_LANGFUSE", "1")
    monkeypatch.setenv("PAPERLENS_LANGFUSE_PORT", str(port))
    monkeypatch.setenv("PAPERLENS_LANGFUSE_PROJECT_ID", "test-project")
    monkeypatch.setenv("PAPERLENS_LANGFUSE_SECRET_KEY", "test-only-placeholder")


def test_disabled_missing_auth_and_invalid_destination(example, monkeypatch):
    monkeypatch.setattr(obs, "_payload", lambda *args:pytest.fail("Unconfigured exporter ran"))
    obs.emit(*example)
    monkeypatch.setenv("PAPERLENS_LANGFUSE", "1")
    obs.emit(*example)
    for port in ("http://example.org", "65536", "0", "3000/private", "3000@elsewhere"):
        configure(monkeypatch, port)
        obs.emit(*example)
    configure(monkeypatch)
    monkeypatch.setenv("PAPERLENS_LANGFUSE_SECRET_KEY", "test\r\nOther-Header: value")
    obs.emit(*example)


def test_filters_and_stable_ids(example):
    p, e = example
    def span(project, entry):
        data = json.loads(obs._payload(project, entry))
        return data["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    first = span(p, e)
    assert first == span(p, e)
    assert re.fullmatch(r"[0-9a-f]{32}", first["traceId"])
    assert re.fullmatch(r"[0-9a-f]{16}", first["spanId"])
    assert int(first["endTimeUnixNano"]) - int(first["startTimeUnixNano"]) == 100250000
    second = span(p | {"status":"failed"}, e | {"node":"retrieval"})
    assert second["traceId"] == first["traceId"] and second["spanId"] != first["spanId"]
    assert second["status"]["code"] == 2
    for bad in ({"node":"private-topic"}, {"tokens":"private-detail"}, {"ms":float("nan")},
                {"tokens":-1}, {"at":"2026-12-23"}, {"run_id":uuid4().hex}):
        with pytest.raises(ValueError):
            span(p, e | bad)
    with pytest.raises(ValueError):
        span(p | {"status":"private-error"}, e)


def test_slow_loopback_collector_and_redirect(example, monkeypatch):
    received = Queue()
    release = Event()
    caller_finished = Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.put((self.path, self.headers, self.rfile.read(int(self.headers["Content-Length"]))))
            release.wait(2)
            self.send_response(307)
            self.send_header("Location", "/redirected")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    configure(monkeypatch, server.server_port)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("LANGFUSE_HOST", "https://example.org")
    server_thread = Thread(target=server.serve_forever, args=(.02,), daemon=True)
    server_thread.start()
    try:
        def call():
            obs.emit(*example)
            caller_finished.set()
        Thread(target=call, daemon=True).start()
        path, headers, raw = received.get(timeout=3)
        assert caller_finished.wait(.25), "emit waited for the HTTP response"
        release.set()
        obs._pending.join()
        assert received.empty()
        assert path == "/api/public/otel/v1/traces"
        assert headers["Host"] == f"127.0.0.1:{server.server_port}"
        assert headers["Authorization"] == "Bearer test-only-placeholder"
        assert headers["langfuse-project-id"] == "test-project"
        assert headers["x-langfuse-ingestion-version"] == "4"
        assert headers["Content-Type"] == "application/json"
        assert all(v.encode() not in raw for v in ("private-", "test-only-placeholder", "test-project",
                                                   example[0]["id"], example[0]["run_id"]))
        assert b"planner" in raw and b"42" in raw
        assert obs._thread.is_alive()
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        server_thread.join(2)
    # A refused connection is also isolated from the caller and the local log.
    obs.emit(*example)
    obs._pending.join()
    assert obs._thread.is_alive()


def test_saturated_queue_drops_without_waiting(example, monkeypatch):
    configure(monkeypatch)
    q = Queue(maxsize=1)
    q.put(b"busy")
    monkeypatch.setattr(obs, "_pending", q)
    monkeypatch.setattr(obs, "_thread", current_thread())
    obs.emit(*example)
    assert q.get_nowait() == b"busy"
