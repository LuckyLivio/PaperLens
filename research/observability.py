"""Optional loopback Langfuse OTLP bridge. Never enqueue the research state."""
from datetime import datetime
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import json
import math
import os
from queue import Full, Queue
import re
from threading import Lock, Thread

_PATH = "/api/public/otel/v1/traces"
_NODES = {"planner", "retrieval", "evidence_agent", "analysis_agent", "writing",
          "verification", "supervisor", "visualization", "checkpoint", "recovery",
          "pause", "resume", "cancel", "retry"}
_STATES = {"running", "queued", "failed", "completed", "pausing", "paused", "cancelled"}
_pending = Queue(maxsize=128)
_lock = Lock()
_thread = None


def _settings():
    if os.getenv("PAPERLENS_LANGFUSE") != "1":
        return None
    port = os.getenv("PAPERLENS_LANGFUSE_PORT", "3000")
    project = os.getenv("PAPERLENS_LANGFUSE_PROJECT_ID", "")
    secret = os.getenv("PAPERLENS_LANGFUSE_SECRET_KEY", "")
    if (re.fullmatch(r"[0-9]{1,5}", port) and 1 <= int(port) <= 65535
            and re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", project)
            and re.fullmatch(r"[a-zA-Z0-9_.-]{1,512}", secret)):
        return int(port), project, secret
    return None


def _payload(project, entry):
    node, state, run = entry["node"], project["status"], entry["run_id"]
    ms, tokens = entry["ms"], entry["tokens"]
    if (node not in _NODES or state not in _STATES or run != project["run_id"]
            or not re.fullmatch(r"[0-9a-f]{32}", run)
            or type(ms) not in (int, float) or not math.isfinite(ms) or not 0 <= ms <= 86_400_000
            or type(tokens) is not int or not 0 <= tokens <= 2**31-1):
        raise ValueError("Unexpected event fields")
    at = datetime.fromisoformat(entry["at"])
    if at.tzinfo is None or at.year < 1971:
        raise ValueError("Invalid event timestamp")
    end = int(at.timestamp())*10**9 + at.microsecond*1000
    trace_id = sha256(f"paperlens/{run}".encode()).hexdigest()[:32]
    span_id = sha256(f"{trace_id}/{node}/{end}".encode()).hexdigest()[:16]
    span = {
        "traceId": trace_id, "spanId": span_id, "name": node, "kind": 1,
        "startTimeUnixNano": str(end - round(ms*10**6)), "endTimeUnixNano": str(end),
        "status": {"code": 2 if state == "failed" else 1},
        "attributes": [
            {"key": "langfuse.trace.name", "value": {"stringValue": "PaperLens"}},
            {"key": "langfuse.observation.metadata.state", "value": {"stringValue": state}},
            {"key": "langfuse.observation.metadata.tokens", "value": {"stringValue": str(tokens)}},
        ],
    }
    data = {"resourceSpans": [{
        "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "paperlens"}}]},
        "scopeSpans": [{"scope": {"name": "research.jobs"}, "spans": [span]}],
    }]}
    return json.dumps(data, allow_nan=False).encode()


def _deliver(body):
    config = _settings()
    if not config:
        return
    port, project, secret = config
    # No DNS host from configuration, environment proxy or redirect handling.
    conn = HTTPConnection("127.0.0.1", port, timeout=0.5)
    try:
        conn.request("POST", _PATH, body=body, headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + secret,
            "langfuse-project-id": project,
            "x-langfuse-ingestion-version": "4",
        })
        with conn.getresponse():
            pass
    finally:
        conn.close()


def _pump():
    while True:
        body = _pending.get()
        try:
            _deliver(body)
        except (OSError, HTTPException, ValueError):
            pass  # Unavailable collector. The durable local trace remains authoritative.
        finally:
            _pending.task_done()


def emit(project: dict, trace_entry: dict) -> None:
    """Fire and forget a sanitized event. A slow collector never stalls the graph."""
    global _thread
    if not _settings():
        return
    try:
        body = _payload(project, trace_entry)
        with _lock:
            if _thread is None or not _thread.is_alive():
                _thread = Thread(target=_pump, name="paperlens-otel", daemon=True)
                _thread.start()
        _pending.put_nowait(body)
    except (Full, RuntimeError, TypeError, ValueError, KeyError, OverflowError, OSError):
        return
