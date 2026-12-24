"""Replay native HTTP endpoints in-process. No synthetic corpus or alternate model call path."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from time import monotonic, sleep

from .database import isolate
from .dev_evidence import choose
from .devset import base_files
from .gpu import Monitor
from .lab import activate
from .ledger import LOCAL, ROOT, experiment, pack, sha

PROJECTS = "/api/research/projects"
SUBMIT = {
    "online": False,
    "adaptive": False,
    "model": False,
    "quality": True,
    "generative": True,
    "matrix": True,
    "review": False,
    "strong": True,
    "ranker": "paperrank",
    "sources": ["arxiv", "crossref", "pubmed"],
}


def configure(namespace, version):
    if "research" in sys.modules:
        raise RuntimeError(
            "The lab must select its isolated workspace before importing research"
        )
    home = activate(namespace)
    os.environ["PAPERLENS_COMPOSER"] = version
    os.environ["PAPERLENS_READING"] = "core"
    os.environ["PAPERLENS_LIBRARY"] = str(home / "reader")
    os.environ["PAPERLENS_TIER"] = "native"
    isolate(namespace.replace("-", "_"))
    return home


@contextmanager
def session(home):
    from fastapi.testclient import TestClient

    from paperlens.app import create_app

    options = {
        "tier": "native",
        "directory": home / "reader",
        "parser_python": Path(sys.executable),
        "parser_device": "cpu",
        "cache_root": home / "vectors",
    }
    app = create_app(options, serve_ui=False, research=True)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        yield client, app.state.research.store


@contextmanager
def observe25(active):
    """Read the unmodified return values, without substituting candidates or model messages."""
    if not active:
        yield {}
        return
    from research import compose25, ranking

    observed = {"paper_orders": []}
    rank = ranking.rank
    compose = compose25.compose

    @wraps(rank)
    def observation(*args, **kwargs):
        result = rank(*args, **kwargs)
        if result and len(args) >= 3 and args[2] == "paperrank":
            observed["paper_orders"].append([e["id"] for e in result])
        return result

    @wraps(compose)
    def output(*args, **kwargs):
        result = compose(*args, **kwargs)
        observed["context"] = [e["id"] for e in result["evidence"]]
        observed["draft"] = result["raw"]
        observed["rejected"] = result["rejected"]
        return result

    try:
        compose25.compose = output
        ranking.rank = observation
        yield observed
    finally:
        compose25.compose = compose
        ranking.rank = rank


def snapshot(store, project, version):
    from langgraph.checkpoint.postgres import PostgresSaver

    from research import desk25, desk26

    cfg = {"configurable": {"thread_id": project["id"] + ":" + project["run_id"]}}
    with PostgresSaver.from_conn_string(store.url) as saver:
        graph = (desk25 if version == "2.5" else desk26).workflow(saver)
        state = graph.get_state(cfg)
    result = state.values
    if (
        state.next
        or project["insights"] != result["insights"]
        or project["evidence"] != result["evidence"]
    ):
        raise ValueError("Publication differs from the last checkpoint")
    return result


def verify_run_profile(project, version, options):
    settings = project["settings"]
    if settings.get("composer") != version:
        raise ValueError("Unexpected evaluation composer")
    if version == "2.6":
        from research.accuracy import policy

        expected = policy.selected(options).payload()
        if settings.get("reading") != expected["revision"] or settings.get(
            "profile26"
        ) not in (None, expected):
            raise ValueError(
                "Saved evaluation profile does not match requested profile; use a new run tag"
            )
        if settings.get("profile26") is None and settings.get(
            "ranker", "paperrank"
        ) != options.get("ranker", "paperrank"):
            raise ValueError("Saved evaluation ranker does not match requested profile")


def original_reranker(directory):
    from paperlens.ranking.cross_encoder import (
        INFERENCE_FILES,
        MODEL_ID,
        REVISION,
        SOURCE,
        QwenReranker,
    )

    official = json.loads(SOURCE.read_bytes())
    hashes = {name: official["files"][name]["sha256"] for name in INFERENCE_FILES}
    if (directory / "paperrank_finetune.json").exists():
        raise ValueError(
            "Original reranker directory cannot contain a fine-tune manifest"
        )
    fingerprint = QwenReranker(directory).fingerprint()
    if (
        official["id"] != MODEL_ID
        or official["revision"] != REVISION
        or fingerprint["model"] != MODEL_ID
        or fingerprint["revision"] != REVISION
        or fingerprint["files_sha256"] != hashes
    ):
        raise ValueError(
            "Development replay requires the pinned official reranker weights"
        )
    return {
        "reranker": fingerprint,
        "upstream_manifest_sha256": sha(SOURCE),
        "design": "versioned-numeric-program-original-reranker",
    }


def project_for(client, store, req, files, receipt, version, options):
    """Persist the project ID before a run. Recovery never resubmits a saved answer."""
    if receipt.exists():
        ref = json.loads(receipt.read_bytes())
        if ref["id"] != req["id"] or ref["version"] != version:
            raise RuntimeError("Different saved question")
        pid = ref["project"]
        project = store.get(pid)
        if project["topic"] != req["topic"]:
            raise ValueError("Question changed")
    else:
        project = (
            client.post(PROJECTS, json={"topic": req["topic"]})
            .raise_for_status()
            .json()
        )
        pid = project["id"]
        with receipt.open("x", encoding="utf8") as f:
            f.write(pack({"id": req["id"], "project": pid, "version": version}))
    if project["run_id"]:
        verify_run_profile(project, version, options)
        if len(project["papers"]) != len(req["paper_ids"]):
            raise ValueError("Changed document set in a saved run")
    route = PROJECTS + "/" + pid
    for index, source in enumerate(req["paper_ids"]):
        path, digest = files[source]
        if sha(path) != digest:
            raise ValueError("Study PDF hash mismatch")
        if len(project["papers"]) <= index:
            with path.open("rb") as doc:
                project = (
                    client.post(
                        route + "/papers",
                        files={"file": (path.name, doc, "application/pdf")},
                    )
                    .raise_for_status()
                    .json()
                )
        if (
            project["papers"][index]["digest"] != digest
            or project["papers"][index]["id"] != digest[:24]
        ):
            raise ValueError("Document identity or order mismatch")
    if len(project["papers"]) != len(req["paper_ids"]):
        raise ValueError("Changed document set")
    if project["run_id"]:
        if (
            project["settings"].get("composer") != version
            or len(project["history"]) != 1
        ):
            raise ValueError("Expected a single evaluation run")
        return pid, True
    return pid, False


def wait(store, pid):
    # Poll row status only. The graph's own budget and model timeout bound execution.
    started = monotonic()
    while monotonic() - started < 720:
        _, status = store.signal(pid)
        if status in ("completed", "failed"):
            return store.get(pid)
        if status not in ("running", "pausing", "queued"):
            raise RuntimeError("Unexpected job lifecycle")
        sleep(0.14)
    raise TimeoutError("Job did not reach a terminal state")


def collect(project, version, store, notes):
    record = {
        k: project.get(k)
        for k in (
            "trace",
            "warnings",
            "budget",
            "settings",
            "strong",
            "provider",
            "coverage",
            "rounds",
            "synthesis",
            "plan",
            "history",
        )
    }
    record.update(
        project=project["id"], run_id=project["run_id"], status=project["status"]
    )
    if project["status"] != "completed":
        return record | {
            "error": project.get("error") or "not completed",
            "insights": [],
            "evidence": [],
        }
    snap = snapshot(store, project, version)
    if (
        len(project["history"]) != 1
        or store.revision(project["id"], project["run_id"])["insights"]
        != project["insights"]
    ):
        raise ValueError("Unexpected publication history")
    if version == "2.5":
        audit = {"selected": [e["id"] for e in snap["shortlist"]], **notes}
    else:
        audit = snap["audit26"]
    used = {eid for item in project["insights"] for eid in item["evidence_ids"]}
    evidence = [e for e in project["evidence"] if e["id"] in used]
    if {e["id"] for e in evidence} != used:
        raise RuntimeError("Broken product citations")
    return record | {
        "audit": audit,
        "error": None,
        "insights": project["insights"],
        "evidence": evidence,
        "evidence_ids": [e["id"] for e in project["evidence"]],
    }


def evaluate(
    tag,
    version,
    requests,
    files,
    *,
    namespace,
    role,
    resume=False,
    options=None,
    seal=None,
    paper_count=3,
):
    if not re.fullmatch(r"26-[a-zA-Z0-9_-]+", tag) or version not in ("2.5", "2.6"):
        raise ValueError("Unexpected arm")
    if paper_count != 3 and not (
        role == "development"
        and seal is None
        and namespace == "dev-" + tag.lower()
        and paper_count in (1, 2)
    ):
        raise ValueError("Variable paper counts require isolated development inputs")
    if any(
        set(req) != {"id", "topic", "paper_ids"}
        or len(req["paper_ids"]) != paper_count
        or len(set(req["paper_ids"])) != paper_count
        for req in requests
    ):
        raise ValueError("Input contract violation")
    supplied = dict(options or {})
    if "profile26" in supplied:
        raise ValueError(
            "Use an explicit accuracy_profile, not an internal policy payload"
        )
    if version != "2.6" and supplied.get("accuracy_profile"):
        raise ValueError("Accuracy profiles require the 2.6 workbench")
    if supplied.get("accuracy_profile") in (
        "accuracy-31a",
        "accuracy-31b",
        "accuracy-31c",
        "accuracy-31d",
    ) and (
        role != "development"
        or namespace != "dev-" + tag.lower()
        or not re.fullmatch(r"26-[A-Z0-9_-]*31[A-Z0-9_-]*", tag)
        or supplied.get("ranker", "paperrank") != "paperrank"
    ):
        raise ValueError(
            "31-series evaluation requires an isolated dev namespace and original PaperRank"
        )
    if supplied.get("accuracy_profile") == "accuracy-31b" and not tag.endswith("31B"):
        raise ValueError(
            "The v2 numeric program requires a new development run tag ending in 31B"
        )
    if supplied.get("accuracy_profile") == "accuracy-31c" and not tag.endswith("31C"):
        raise ValueError(
            "The v3 numeric program requires a new development run tag ending in 31C"
        )
    if supplied.get("accuracy_profile") == "accuracy-31d" and not tag.endswith("31D"):
        raise ValueError(
            "The v4 numeric program requires a new development run tag ending in 31D"
        )
    options = SUBMIT | supplied
    home = configure(namespace, version)
    from research import strong_runtime as rt
    from research.accuracy import policy

    profile = (
        policy.selected(options).payload()
        if version == "2.6"
        else {"model": rt.MODEL, "reading": "core", "context": 16384, "effort": "low"}
    )
    if version == "2.6":
        options["accuracy_profile"] = profile["revision"]
    if profile.get("revision") in (
        policy.NAME,
        policy.PROGRAM_V2,
        policy.PROGRAM_V3,
        policy.PROGRAM_V4,
        *policy.MODERN,
    ):
        from paperlens.ranking.cross_encoder import REVISION

        directory = ROOT / ".local/cache/models" / ("Qwen3-Reranker-0.6B-" + REVISION)
        seal = original_reranker(directory)
        os.environ["PAPERLENS_RERANKER_DIR"] = str(directory)
    cfg = {
        "arm": version,
        "role": role,
        "profile": profile,
        "options": options,
        "seed": 240,
        "temperature": 0,
        "gpu": "serialized",
        "runtime": "llama.cpp b13656, q8_0 kv",
        "namespace": namespace,
        "seal": seal,
        "input_digest": digest(requests),
        "pdfs": digest(sorted((k, v[1]) for k, v in files.items())),
        "code": {
            k: sha(ROOT / k)
            for k in (
                "research/api.py",
                "research/jobs.py",
                "research/desk25.py",
                "research/desk26.py",
                "eval26/native.py",
                "eval26/gpu.py",
                "paperlens/ranking/cross_encoder.py",
                "research/slots.py",
                *(
                    ("research/accuracy/report.py",)
                    if profile.get("revision") in (policy.PROGRAM_V3, policy.PROGRAM_V4, *policy.MODERN)
                    else ()
                ),
                *(
                    (
                        f"research/accuracy/{m}.py"
                        for m in (
                            "programs",
                            "compute",
                            "arithmetic",
                            "values",
                            "alignment",
                            "pipeline",
                            "policy",
                        )
                    )
                    if version == "2.6"
                    else ()
                ),
            )
        },
    }
    log = LOCAL / "receipts" / tag
    log.mkdir(parents=True, exist_ok=True)
    with (
        experiment(tag, [e["id"] for e in requests], cfg, resume=resume) as (n, save),
        session(home) as (client, store),
        Monitor() as gpu,
    ):
        capability = client.get("/api/research/strong").raise_for_status().json()
        if capability.get("composer") != version or not capability["available"]:
            raise RuntimeError("Production composer is unavailable")
        for index, q in enumerate(requests[n:], n):
            if shutil.disk_usage(LOCAL).free < 6 * 1024**3:
                raise OSError("Insufficient disk space for further checkpoints")
            t = monotonic()
            pid, recovered = project_for(
                client, store, q, files, log / f"{index}.json", version, options
            )
            ingest = monotonic() - t
            start = monotonic()
            with observe25(version == "2.5") as capture:
                if not recovered:
                    client.post(
                        PROJECTS + "/" + pid + "/run", json=options
                    ).raise_for_status()
                project = wait(store, pid)
            elapsed = monotonic() - start
            measurements = gpu.measure(start)
            verify_run_profile(project, version, options)
            row = collect(project, version, store, capture)
            mapping = {
                p["id"]: k
                for p, k in zip(project["papers"], q["paper_ids"], strict=True)
            }
            seconds = sum(e["ms"] for e in project["trace"]) / 1000
            save(
                row
                | {
                    "id": q["id"],
                    "topic": q["topic"],
                    "mapping": mapping,
                    "seconds": round(seconds, 4),
                    "wall_s": None if recovered else round(elapsed, 4),
                    "ingest_s": None if recovered else round(ingest, 4),
                    "resumed_project": recovered,
                    "gpu": measurements,
                    "device_MiB": measurements.get("peak_mem_MiB", 0),
                    "fallback": (row.get("strong") or {}).get("status") == "fallback",
                }
            )


def digest(data):
    import hashlib

    return hashlib.sha256(pack(data).encode()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--arm", choices=["2.5", "2.6"], default="2.6")
    p.add_argument("--suite", default="mini")
    p.add_argument(
        "--ranker", choices=["paperrank", "v2b", "bm25"], default="paperrank"
    )
    p.add_argument(
        "--profile",
        choices=[
            "accuracy-26a",
            "accuracy-30a",
            "accuracy-31a",
            "accuracy-31b",
            "accuracy-31c",
            "accuracy-31d",
            "accuracy-40p",
            "accuracy-40r",
            "accuracy-40a",
            "accuracy-40b",
        ],
        help="Select an explicit 2.6 workbench policy (uses the verified original reranker)",
    )
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    options = {"ranker": args.ranker}
    if args.profile:
        if args.arm != "2.6" or args.ranker != "paperrank":
            p.error("Explicit profiles require the original PaperRank workbench")
        options["accuracy_profile"] = args.profile
    evaluate(
        args.tag,
        args.arm,
        choose(args.suite),
        base_files(),
        namespace="dev-" + args.tag.lower(),
        role="development",
        resume=args.resume,
        options=options,
    )
