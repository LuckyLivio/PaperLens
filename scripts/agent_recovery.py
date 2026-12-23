"""Stop and restart an actual HTTP worker mid-graph. No synthetic node delays.

--quality requests orderly shutdown during selection. The worker finishes that
node before exiting. This is a node-boundary recovery check, not a power-loss test.
"""

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from uuid import uuid4

import httpx
import psycopg
from psycopg.conninfo import make_conninfo

from research import ROOT
from research.store import dsn, now


def private_port():
    """Avoid connecting to another developer's worker or reusing its stop marker."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        if (ROOT / f".local/stop-research-{port}").exists():
            raise RuntimeError("Stop marker already exists. Retry on a fresh port.")
        return port


def storage(db, project, schema):
    """Include row versions to catch a delete/reinsert with an unchanged logical ID."""
    assert db.execute("SELECT current_schema()").fetchone()[0] == schema
    rows = db.execute(
        "SELECT id,xmin::text FROM research_chunk WHERE project=%s ORDER BY id", (project["id"],)
    ).fetchall()
    assert len(rows) == len({r[0] for r in rows}) > 0
    revisions = db.execute("SELECT run FROM research_revision WHERE project=%s", (project["id"],)).fetchall()
    checkpoints = db.execute(
        "SELECT checkpoint_id FROM checkpoints WHERE thread_id=%s AND checkpoint_ns=''",
        (project["id"] + ":" + project["run_id"],),
    ).fetchall()
    return {
        "chunks": len(rows),
        "chunk_versions_sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        "revisions": [r[0] for r in revisions],
        "checkpoints": sorted(r[0] for r in checkpoints),
    }


def read_snapshot(url, state):
    """Read through the same graph as Jobs.work, without executing a node."""
    from langgraph.checkpoint.postgres import PostgresSaver

    if state["settings"].get("composer") == "2.5":
        from research.desk25 import workflow
    elif state["settings"].get("strong"):
        from research.live_sources import workflow
    elif state["settings"].get("matrix"):
        from research.project_matrix import workflow
    else:
        from research.quality import workflow

    cfg = {"configurable": {"thread_id": state["id"] + ":" + state["run_id"]}}
    with PostgresSaver.from_conn_string(url) as saver:
        return workflow(saver).get_state(cfg)


def usage(rows):
    costs = [r["usage"] for r in rows]
    completion = sum(c["output"] for c in costs)
    return sum(c["input"] for c in costs) + completion, completion


def check_selection(before, snapshot, stored):
    """Only a committed, non-fallback fact selection qualifies for this exercise."""
    s = snapshot.values
    assert before["status"] == "running" and before["run_id"] == s["run_id"]
    assert before["id"] == s["id"] and before["settings"]["quality"] and not s["table_mode"]
    matrix = before["settings"].get("matrix")
    assert tuple(snapshot.next) == (("verification",) if matrix else ("writing",))
    assert snapshot.config["configurable"]["checkpoint_id"] in stored["checkpoints"]
    assert not stored["revisions"]
    trace = before["trace"]
    nodes = ["planner", "retrieval", "evidence_agent", "analysis_agent"]
    assert [r["node"] for r in trace] == (nodes + ["writing"] if matrix else nodes)
    assert s["budget"] == before["budget"]
    picks = s["phase"]["picks"]
    if before["settings"].get("strong"):
        assert s["strong"]["status"] == "ready"
        assert trace[-1]["tokens"] == s["budget"]["tokens"] > 0
        assert s["strong"]["usage"]["output"] == s["budget"]["completion_tokens"] > 0
        return
    if before["settings"].get("matrix"):
        assert not picks and s["phase"]["ledger"] and s["candidates"]
        assert trace[-1]["tokens"] == s["budget"]["tokens"] > 0
        return
    assert picks == s["chosen_pointers"] and picks and s["phase"]["ledger"]
    assert not any(p.get("fallback") or p["reused"] for p in picks)
    tokens, generated = usage(picks)
    assert trace[-1]["tokens"] == s["budget"]["tokens"] == tokens > 0
    assert s["budget"]["completion_tokens"] == generated > 0


def check_resume(before, snapshot, prior, final, after):
    s = snapshot.values
    rid = before["run_id"]
    assert final["status"] == "completed" and rid == final["run_id"] and final["id"] == before["id"]
    assert [r["run_id"] for r in final["history"]] == after["revisions"] == [rid]
    assert prior["chunks"] == after["chunks"]
    assert prior["chunk_versions_sha256"] == after["chunk_versions_sha256"]
    assert set(prior["checkpoints"]) < set(after["checkpoints"])
    trace = final["trace"]
    assert all(r["run_id"] == rid for r in trace)
    start = len(before["trace"])
    assert trace[:start] == before["trace"]
    matrix = before["settings"].get("matrix")
    resumed = ["recovery"] if matrix else ["recovery", "writing"]
    assert [r["node"] for r in trace[start:]] == resumed + ["verification", "supervisor", "visualization"]
    assert final["chosen_pointers"] == s["phase"]["picks"]
    if before["settings"].get("strong"):
        if before["settings"].get("composer") == "2.5":
            from research.desk25 import coverage

            assert final["strong"] == s["strong"] | dict(
                coverage=coverage(s["strong"]["aspects"], final["insights"])
            )
        else:
            assert final["strong"] == s["strong"]
        assert final["matrix"]["cells"] and final["budget"]["retries"] == 0
        assert final["budget"]["tokens"] == s["budget"]["tokens"] == sum(r["tokens"] for r in trace)
        assert final["budget"]["completion_tokens"] == s["budget"]["completion_tokens"]
        drafts = {i["id"]: i["text"] for i in s["insights"]}
        assert drafts and drafts == {i["id"]: i["text"] for i in final["insights"]}
        assert any(i["origin"] == "model" for i in final["insights"])
        return {
            "stop_mode": "graceful_node_boundary",
            "model": s["strong"]["model"],
            "usage": s["strong"]["usage"],
            "next_at_restart": list(snapshot.next),
            "storage_before": prior,
            "storage_after": after,
            "insight_ids": list(drafts),
            "trace": trace,
            "tokens": final["budget"]["tokens"],
        }
    ledger = s["phase"]["ledger"]
    facts = {r["id"]: r for r in ledger}
    written = [r for r in final["insights"] if r.get("atom_id")]
    assert len(facts) == len(ledger) == len(written) == len({r["id"] for r in written}) > 0
    assert {r["atom_id"] for r in written} == facts.keys()
    sources = {e["id"]: e for e in final["evidence"]}
    for item in written:
        fact = facts[item["atom_id"]]
        source = sources[fact["evidence_id"]]
        assert item["dependencies"] == [source["paper_id"]] == [fact["paper_id"]]
        assert item["evidence_ids"] == [source["id"]]
        assert item["passages"] == [fact["premise"]] and fact["premise"] in source["text"]
    tokens, generated = usage(written)
    assert trace[start - 1 if matrix else start + 1]["tokens"] == tokens > 0 and generated > 0
    budget = final["budget"]
    assert (
        budget["tokens"]
        == sum(r["tokens"] for r in trace)
        == before["budget"]["tokens"] + (0 if matrix else tokens)
    )
    if matrix:
        assert before["budget"]["completion_tokens"] == generated
        originals = {x["id"]: x["text"] for x in s["insights"]}
        assert all(originals[y["id"]] in (y["text"], y.get("draft")) for y in written)
    if before["settings"].get("matrix"):
        assert final["matrix"]["cells"]
        assert budget["completion_tokens"] == generated
    else:
        assert budget["completion_tokens"] == before["budget"]["completion_tokens"] + generated
    assert budget["retries"] == 0 and len(final["rounds"]) == 1
    return {
        "stop_mode": "graceful_node_boundary",
        "model": s["local_name"],
        "topic": before["topic"],
        "next_at_restart": list(snapshot.next),
        "storage_before": prior,
        "storage_after": after,
        "analysis_tokens": 0 if matrix else before["budget"]["tokens"],
        "analysis_generated": 0 if matrix else before["budget"].get("completion_tokens", 0),
        "writing_tokens": tokens,
        "writing_generated": generated,
        "tokens": budget["tokens"],
        "generated": budget["completion_tokens"],
        "node_usage": [{k: r[k] for k in ("node", "tokens", "ms", "at")} for r in trace],
        "atom_ids": list(facts),
        "insights": [
            {k: i[k] for k in ("id", "atom_id", "origin", "status", "evidence_ids") if k in i}
            for i in final["insights"]
        ],
    }


def main():
    import argparse

    if not __debug__:
        raise RuntimeError("Run without -O to enable the recovery assertions")
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--synthesis", action="store_true")
    modes.add_argument("--quality", action="store_true")
    modes.add_argument("--matrix", action="store_true")
    modes.add_argument("--strong", action="store_true")
    fixtures = parser.add_mutually_exclusive_group()
    fixtures.add_argument(
        "--browser-survey",
        action="store_true",
        help="Positive control with the first registered quality24 browser scenario",
    )
    fixtures.add_argument(
        "--comparison",
        action="store_true",
        help="Second strong recovery scenario on the same two public PDFs",
    )
    args = parser.parse_args()
    if (args.comparison or args.browser_survey) and not args.strong:
        parser.error("These fixtures require --strong")
    survey = None
    if args.browser_survey:
        survey = json.loads((ROOT / "studio/tests/quality24-cases.json").read_text("utf-8"))[0]
    args.matrix = args.matrix or args.strong
    synthesis, quality = args.synthesis, args.quality or args.matrix
    generative = synthesis or quality
    stop_node = (
        "writing"
        if args.matrix
        else "analysis_agent"
        if quality
        else ("writing" if synthesis else "evidence_agent")
    )
    schema = "check_" + uuid4().hex
    url = dsn()
    with psycopg.connect(url) as db:
        if quality and not db.execute("SELECT to_regtype('public.vector')").fetchone()[0]:
            raise RuntimeError("Start the PaperLens PostgreSQL cluster with pgvector first")
        db.execute(psycopg.sql.SQL("CREATE SCHEMA {}").format(psycopg.sql.Identifier(schema)))
    url = make_conninfo(url, options=f"-csearch_path={schema},public")
    port = private_port()
    base = f"http://127.0.0.1:{port}"
    stop = ROOT / f".local/stop-research-{port}"
    evidence = {"schema": schema, "time": now()}
    if survey:
        evidence["positive_control"] = survey
    outputs = ROOT / ".local" / schema
    outputs.mkdir()

    def start():
        with (outputs / "server.log").open("ab") as log:
            p = subprocess.Popen(
                [sys.executable, "-m", "research.server", "--port", str(port)],
                cwd=ROOT,
                stdout=log,
                stderr=log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env=os.environ
                | {
                    "PAPERLENS_DSN": url,
                    "PAPERLENS_RESEARCH_HOME": str(outputs),
                    "PAPERLENS_CACHE": str(ROOT / ".local/cache" if generative else outputs / "cache"),
                    "PAPERLENS_QWEN_DIR": str(next((ROOT / ".local/cache/models").glob("Qwen3-Embedding-*"))),
                },
            )
        for _ in range(120):
            if p.poll() is not None:
                raise RuntimeError("Check " + str(outputs / "server.log"))
            try:
                if client.get("/api/health").is_success:
                    return p
            except httpx.ConnectError:
                time.sleep(0.25)
        shutdown(p)
        raise TimeoutError("Check " + str(outputs / "server.log"))

    def shutdown(p):
        if p.poll() is not None:
            raise RuntimeError("Worker exited early. Check " + str(outputs / "server.log"))
        stop.touch()
        try:
            assert p.wait(timeout=240 if quality else 100) == 0
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            raise

    with httpx.Client(base_url=base, timeout=40, trust_env=False) as client:
        p = start()
        evidence["first_pid"] = p.pid
        try:
            route = "/api/research/projects"
            pr = (
                client.post(
                    route,
                    json={
                        "topic": survey["topic"]
                        if survey
                        else (
                            "Compare DPR and ColBERTv2. How is the question represented, how are matches scored, and which information can each scoring method use? Synthesize the contrast in your own words."
                            if args.comparison
                            else "How do dense retrievers encode questions?"
                        )
                    },
                )
                .raise_for_status()
                .json()
            )
            path = route + "/" + pr["id"]
            files = [ROOT / ".local/agent-demos/DPR.pdf"]
            if survey:
                files = [ROOT / f".local/quality24/{slug}.pdf" for slug in survey["input"]]
            elif generative:
                files.append(ROOT / ".local/agent-demos/ColBERTv2.pdf")
            for pdf in files:
                with pdf.open("rb") as file:
                    client.post(path + "/papers", files={"file": file}).raise_for_status()
            run = (
                client.post(
                    path + "/run",
                    json={
                        "ranker": "paperrank",
                        "generative": generative,
                        "quality": quality,
                        "matrix": args.matrix,
                        "strong": args.strong,
                    },
                )
                .raise_for_status()
                .json()
            )
            deadline = time.monotonic() + (240 if quality else 100)
            while time.monotonic() < deadline:
                current = client.get(path).raise_for_status().json()
                if current["status"] in ("failed", "completed"):
                    raise RuntimeError(f"Missed {stop_node}. Check {outputs / 'server.log'}")
                if current.get("active_node") == stop_node:
                    break
                time.sleep(0.05 if quality else 0.02)
            assert current.get("active_node") == stop_node
            evidence["stopped_during"] = current["active_node"]
        finally:
            shutdown(p)
        with psycopg.connect(url) as db:
            state = db.execute("select body from research_project where id=%s", (pr["id"],)).fetchone()[0]
            assert state["status"] == "running"
            evidence["before_restart"] = [r["node"] for r in state["trace"]]
            if quality:
                prior = storage(db, state, schema)
                snapshot = read_snapshot(url, state)
                check_selection(state, snapshot, prior)
        p = start()
        try:
            evidence["second_pid"] = p.pid
            for _ in range(960 if quality else 200):
                final = client.get(path).raise_for_status().json()
                if final["status"] in ("completed", "failed"):
                    break
                time.sleep(0.25)
            assert final["status"] == "completed", final["error"]
            assert run["run_id"] == final["run_id"] and len(final["history"]) == 1
            nodes = [r["node"] for r in final["trace"]]
            assert nodes.count("recovery") == nodes.count("evidence_agent") == nodes.count("writing") == 1
            assert len(set(nodes)) == len(nodes)
            if synthesis:
                wrote = next(r for r in final["trace"] if r["node"] == "writing")
                assert wrote["tokens"] == final["budget"]["tokens"] > 0
                assert "writing" in evidence["before_restart"]
                assert final["insights"] and any(x["origin"] == "model" for x in final["insights"])
                evidence.update(
                    tokens=wrote["tokens"],
                    generated=final["budget"]["completion_tokens"],
                    insights=[
                        {k: i[k] for k in ("id", "origin", "status", "evidence_ids")}
                        for i in final["insights"]
                    ],
                )
            with psycopg.connect(url) as db:
                count, unique = db.execute(
                    "SELECT count(*),count(distinct id) FROM research_chunk"
                ).fetchone()
                checkpoints = db.execute("SELECT count(*) FROM checkpoints").fetchone()[0]
                assert count == unique > 0
                if quality:
                    after = storage(db, final, schema)
                    evidence.update(check_resume(state, snapshot, prior, final, after))
            evidence.update(
                nodes=nodes,
                run_id=run["run_id"],
                claims=len(final["claims"]),
                papers=len(final["papers"]),
                chunks=count,
                distinct_chunks=unique,
                checkpoints=checkpoints,
                status=final["status"],
            )
        finally:
            shutdown(p)
    print(json.dumps(evidence, indent=2))
    target = (
        ROOT
        / "artifacts"
        / (
            "agent25"
            if args.strong and state["settings"].get("composer") == "2.5"
            else "agent24"
            if args.strong
            else "agent23"
            if args.matrix
            else "agent22"
            if quality
            else "agent21"
            if synthesis
            else "agent"
        )
    )
    target.mkdir(parents=True, exist_ok=True)
    path = target / "recovery.json"
    if args.matrix and path.exists():
        path = target / ("recovery-" + evidence["run_id"] + ".json")
    path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
