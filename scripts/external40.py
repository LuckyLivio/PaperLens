"""Single prospective replay. Lock semantic assessments before scoring any answer."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess

from eval26 import ledger, native
from scripts.eval40 import HOME, inputs

TAG = "26-EXTERNAL40"
SPACE = "external40-final"
BASE = HOME / "external"
RUN = BASE / "run"
RAW = RUN / (TAG + ".jsonl.gz")
PROTOCOL = RUN / "lock.json"
REVIEWS = RUN / "review.jsonl"
PUBLIC = ledger.ROOT / "eval40" / (TAG + ".json")


def write(path, data):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        print(json.dumps(data, ensure_ascii=False, indent=2), file=stream)


def source():
    files = (
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "--",
                "research",
                "paperlens",
                "eval26",
                "scripts",
            ],
            cwd=ledger.ROOT,
        )
        .decode()
        .split("\0")
    )
    return native.digest(
        {name: ledger.sha(ledger.ROOT / name) for name in files if name.endswith(".py")}
    )


def material(expected, names):
    path = BASE / "manifest.json"
    if not re.fullmatch("[a-f0-9]{64}", expected) or ledger.sha(path) != expected:
        raise ValueError("Unexpected external cohort")
    manifest = json.loads(path.read_bytes())
    if manifest["role"] != "external" or any(
        ledger.sha(BASE / (key + ".jsonl")) != manifest["sha256"][key + ".jsonl"]
        for key in names
    ):
        raise ValueError("Changed materials")


def run(manifest, profile, *, resume=False):
    material(manifest, ("prompts", "sources"))
    if PUBLIC.exists() or REVIEWS.exists():
        raise FileExistsError("Already evaluated")
    prompts, files = inputs(BASE)
    ids = [f"dev45-{i:02d}" for i in range(1, 9)]
    if (
        len(files) != 3
        or [q["id"] for q in prompts] != ids
        or any(
            len(q["paper_ids"]) != 3 or set(q["paper_ids"]) != files.keys()
            for q in prompts
        )
    ):
        raise ValueError("Need the same three PDFs for every question")
    if subprocess.call(
        [
            "git",
            "diff",
            "--quiet",
            "HEAD",
            "--",
            "research",
            "paperlens",
            "scripts",
            "eval26",
        ],
        cwd=ledger.ROOT,
    ):
        raise ValueError("Commit the implementation before freezing")
    protocol = {
        "run": TAG,
        "git": ledger.revision(),
        "code": source(),
        "profile": profile,
        "manifest_sha256": manifest,
        "input": native.digest(prompts),
        "pdfs": native.digest(sorted((k, v[1]) for k, v in files.items())),
    }
    RUN.mkdir(exist_ok=True)
    if resume:
        if protocol != json.loads(PROTOCOL.read_bytes()):
            raise ValueError("The frozen run changed")
    else:
        write(PROTOCOL, protocol)
    ledger.OUT = ledger.LOCAL = native.LOCAL = RUN
    ledger.LOG = RUN / "events.jsonl"
    native.evaluate(
        TAG,
        "2.6",
        prompts,
        files,
        namespace=SPACE,
        role="external",
        resume=resume,
        options={"accuracy_profile": profile},
    )
    write(
        RUN / "publication.json",
        {"archive_sha256": ledger.sha(RAW), "lock": ledger.sha(PROTOCOL)},
    )


def check():
    protocol = json.loads(PROTOCOL.read_bytes())
    publication = json.loads((RUN / "publication.json").read_bytes())
    if (
        publication != {"archive_sha256": ledger.sha(RAW), "lock": ledger.sha(PROTOCOL)}
        or source() != protocol["code"]
    ):
        raise ValueError("Different publication or implementation")
    meta = json.loads((RUN / (TAG + ".json")).read_bytes())["config"]
    if (
        meta["profile"]["revision"] != protocol["profile"]
        or meta["namespace"] != SPACE
        or meta["role"] != "external"
        or meta["input_digest"] != protocol["input"]
        or meta["pdfs"] != protocol["pdfs"]
    ):
        raise ValueError("Run differs from commitment")
    rows = ledger.read(RAW)
    marks = ledger.read(REVIEWS)
    if len(rows) != 8 or len(marks) != 8:
        raise ValueError("Missing review")
    for row, mark in zip(rows, marks, strict=True):
        if (
            mark["id"] != row["id"]
            or mark["run_id"] != row["run_id"]
            or mark["synthesis_sha256"]
            != hashlib.sha256(row["synthesis"].encode()).hexdigest()
        ):
            raise ValueError("Review belongs to another answer")
        claims = [i for i in row["insights"] if i["status"] == "supported"]
        support = 0
        for item, v in zip(claims, mark["visible_review"], strict=True):
            if (
                item["id"] != v["claim_id"]
                or item["evidence_ids"] != v["citation_ids"]
                or type(v["supported"]) is not bool
                or not v["verdict"].strip()
            ):
                raise ValueError("Invalid citation assessment")
            support += v["supported"]
        if (
            mark["claims"] != len(claims)
            or mark["supported"] != support
            or mark["complete"] not in (0, 1)
            or not isinstance(mark["extra_errors"], list)
            or type(mark["false_rejections"]) is not int
            or mark["false_rejections"] < 0
            or mark["complete"]
            and (mark["extra_errors"] or support != len(claims) or row["error"])
        ):
            raise ValueError("Inconsistent review")
    return protocol | publication | {"review_sha256": ledger.sha(REVIEWS)}, rows, marks


def score():
    from langgraph.checkpoint.postgres import PostgresSaver

    from eval26.development_scores import aggregate, scoring_version
    from scripts.audit40 import audit, engine

    protocol, rows, marks = check()
    if PUBLIC.exists():
        raise FileExistsError("Results already sealed")
    home = native.configure(SPACE, "2.6")
    from research import desk26

    with (
        native.session(home) as (_, store),
        PostgresSaver.from_conn_string(store.url) as saver,
    ):
        graph = desk26.workflow(saver)
        write(RUN / "review-lock.json", protocol)
        material(
            protocol["manifest_sha256"],
            ("papers", "locators", "questions", "prompts", "sources"),
        )
        judge = engine(BASE)
        if any(
            judge.questions[r["id"]]["topic"] != r["topic"]
            or judge.questions[r["id"]]["paper_ids"] != list(r["mapping"].values())
            for r in rows
        ):
            raise ValueError("Question mapping changed")
        labels = [audit(r, judge, graph) for r in rows]
    write(RUN / "audit.json", labels)
    totals = aggregate(labels)
    stages = (
        "shortlist_hits",
        "initial_context_hits",
        "context_hits",
        "draft_hits",
        "lost_at_review",
        "rejected",
    )
    report = protocol | {
        "scoring": scoring_version(),
        "total": totals["total"],
        "mean_seconds": totals["mean_seconds"],
        "peak_MiB": max(x["device_MiB"] for x in labels),
        "fallbacks": sum(int(x["fallback"]) for x in labels),
        "both": sum(
            int(bool(x["complete"] and m["complete"]))
            for x, m in zip(labels, marks, strict=True)
        ),
        "extra_errors": sum(len(m["extra_errors"]) for m in marks),
        "semantic": {
            k: sum(int(m[k]) for m in marks)
            for k in ("complete", "supported", "claims", "false_rejections")
        },
        "stages": {k: sum(len(x[k]) for x in labels) for k in stages},
    }
    write(PUBLIC, report)
    print(report["total"], report["semantic"], "both", report["both"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(required=True, dest="action")
    execute = cmd.add_parser("run")
    execute.add_argument("manifest")
    execute.add_argument("profile", choices=("accuracy-40h", "accuracy-40i"))
    execute.add_argument("--resume", action="store_true")
    cmd.add_parser("check")
    cmd.add_parser("score")
    args = parser.parse_args()
    if args.action == "run":
        run(args.manifest, args.profile, resume=args.resume)
    elif args.action == "check":
        print(check()[0]["review_sha256"])
    else:
        score()
