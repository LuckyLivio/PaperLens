"""Stop and restart an actual HTTP worker mid-graph. No synthetic node delays."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import httpx
import psycopg
from psycopg.conninfo import make_conninfo

from research import ROOT
from research.store import dsn, now


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--synthesis", action="store_true")
    synthesis = parser.parse_args().synthesis
    stop_node = "writing" if synthesis else "evidence_agent"
    schema = "check_" + uuid4().hex
    url = dsn()
    with psycopg.connect(url) as db:
        db.execute(psycopg.sql.SQL("CREATE SCHEMA {}").format(psycopg.sql.Identifier(schema)))
    url = make_conninfo(url, options=f"-csearch_path={schema},public")
    port = 18770
    base = f"http://127.0.0.1:{port}"
    stop = ROOT / f".local/stop-research-{port}"
    evidence = {"schema": schema, "time": now()}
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
                | dict(
                    PAPERLENS_DSN=url,
                    PAPERLENS_RESEARCH_HOME=str(outputs),
                    PAPERLENS_CACHE=str(ROOT / ".local/cache" if synthesis else outputs / "cache"),
                    PAPERLENS_QWEN_DIR=str(next((ROOT / ".local/cache/models").glob("Qwen3-Embedding-*"))),
                ),
            )
        for _ in range(120):
            if p.poll() is not None:
                raise RuntimeError("Check " + str(outputs / "server.log"))
            try:
                if client.get("/api/health").is_success:
                    return p
            except httpx.ConnectError:
                time.sleep(0.25)
        raise TimeoutError

    def shutdown(p):
        stop.touch()
        assert p.wait(timeout=100) == 0

    with httpx.Client(base_url=base, timeout=40, trust_env=False) as client:
        p = start()
        evidence["first_pid"] = p.pid
        try:
            route = "/api/research/projects"
            pr = (
                client.post(route, json={"topic": "How do dense retrievers encode questions?"})
                .raise_for_status()
                .json()
            )
            path = route + "/" + pr["id"]
            with open(".local/agent-demos/DPR.pdf", "rb") as file:
                client.post(path + "/papers", files={"file": file}).raise_for_status()
            if synthesis:
                with open(".local/agent-demos/ColBERTv2.pdf", "rb") as file:
                    client.post(path + "/papers", files={"file": file}).raise_for_status()
            run = (
                client.post(path + "/run", json={"ranker": "paperrank", "generative": synthesis})
                .raise_for_status()
                .json()
            )
            for _ in range(3500):
                current = client.get(path).json()
                if current.get("active_node") == stop_node:
                    break
                time.sleep(0.02)
            assert current.get("active_node") == stop_node
            evidence["stopped_during"] = current["active_node"]
        finally:
            shutdown(p)
        with psycopg.connect(url) as db:
            state = db.execute("select body from research_project where id=%s", (pr["id"],)).fetchone()[0]
            assert state["status"] == "running"
            evidence["before_restart"] = [r["node"] for r in state["trace"]]
        p = start()
        try:
            evidence["second_pid"] = p.pid
            for _ in range(200):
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
    Path("artifacts/agent21/recovery.json" if synthesis else "artifacts/agent/recovery.json").write_text(
        json.dumps(evidence, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
