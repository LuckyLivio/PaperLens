"""Single prospective replay. Lock semantic assessments before scoring any answer."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from dataclasses import dataclass

from eval26 import ledger, native
from scripts.eval40 import HOME, inputs


@dataclass(frozen=True)
class Batch:
    folder: str
    prefix: str
    families: int
    per_family: int

    @property
    def tag(self):
        return "26-" + self.folder.upper() + "40"

    @property
    def space(self):
        return self.folder + "40-final"

    @property
    def base(self):
        return HOME / self.folder

    @property
    def run(self):
        return self.base / "run"

    @property
    def raw(self):
        return self.run / (self.tag + ".jsonl.gz")

    @property
    def protocol(self):
        return self.run / "lock.json"

    @property
    def reviews(self):
        return self.run / "review.jsonl"

    @property
    def public(self):
        return ledger.ROOT / "eval40" / (self.tag + ".json")

    def identifiers(self):
        return [
            f"{self.prefix}-{i:02d}"
            for i in range(1, self.families * self.per_family + 1)
        ]

    def validate(self, prompts, files):
        families = Counter(frozenset(q["paper_ids"]) for q in prompts)
        if (
            [q["id"] for q in prompts] != self.identifiers()
            or any(len(q["paper_ids"]) != 3 for q in prompts)
            or len(families) != self.families
            or any(len(ids) != 3 or n != self.per_family for ids, n in families.items())
            or len(files) != 3 * self.families
            or set().union(*families) != set(files)
        ):
            raise ValueError(
                "Expected disjoint groups of three PDFs and a complete question list"
            )


ORIGINAL = Batch("external", "dev45", 1, 8)
PROSPECTIVE = Batch("prospective", "dev51", 3, 4)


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


def material(expected, names, batch):
    path = batch.base / "manifest.json"
    if not re.fullmatch("[a-f0-9]{64}", expected) or ledger.sha(path) != expected:
        raise ValueError("Unexpected external cohort")
    manifest = json.loads(path.read_bytes())
    if manifest["role"] != "external" or any(
        ledger.sha(batch.base / (key + ".jsonl")) != manifest["sha256"][key + ".jsonl"]
        for key in names
    ):
        raise ValueError("Changed materials")


def run(manifest, profile, *, resume=False, batch=ORIGINAL):
    material(manifest, ("prompts", "sources"), batch)
    if batch.public.exists() or batch.reviews.exists():
        raise FileExistsError("Already evaluated")
    prompts, files = inputs(batch.base)
    batch.validate(prompts, files)
    if profile not in (
        ("accuracy-40h", "accuracy-40i")
        if batch == ORIGINAL
        else ("accuracy-40i", "accuracy-40m", "accuracy-40n", "accuracy-40o")
    ):
        raise ValueError("Profile does not belong to this batch")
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
        "run": batch.tag,
        "git": ledger.revision(),
        "code": source(),
        "profile": profile,
        "manifest_sha256": manifest,
        "input": native.digest(prompts),
        "pdfs": native.digest(sorted((k, v[1]) for k, v in files.items())),
    }
    batch.run.mkdir(exist_ok=True)
    if resume:
        if protocol != json.loads(batch.protocol.read_bytes()):
            raise ValueError("The frozen run changed")
    else:
        write(batch.protocol, protocol)
    ledger.OUT = ledger.LOCAL = native.LOCAL = batch.run
    ledger.LOG = batch.run / "events.jsonl"
    native.evaluate(
        batch.tag,
        "2.6",
        prompts,
        files,
        namespace=batch.space,
        role="external",
        resume=resume,
        options={"accuracy_profile": profile},
    )
    write(
        batch.run / "publication.json",
        {"archive_sha256": ledger.sha(batch.raw), "lock": ledger.sha(batch.protocol)},
    )


def review_digest(row):
    """Failed jobs can terminate before any answer is written."""
    answer = row["synthesis"]
    if answer is None and row["error"]:
        answer = ""
    if not isinstance(answer, str):
        raise TypeError("Missing publication for successful job")
    return hashlib.sha256(answer.encode()).hexdigest()


def check(batch=ORIGINAL):
    protocol = json.loads(batch.protocol.read_bytes())
    publication = json.loads((batch.run / "publication.json").read_bytes())
    if (
        publication
        != {"archive_sha256": ledger.sha(batch.raw), "lock": ledger.sha(batch.protocol)}
        or source() != protocol["code"]
    ):
        raise ValueError("Different publication or implementation")
    meta = json.loads((batch.run / (batch.tag + ".json")).read_bytes())["config"]
    if (
        meta["profile"]["revision"] != protocol["profile"]
        or meta["namespace"] != batch.space
        or meta["role"] != "external"
        or meta["input_digest"] != protocol["input"]
        or meta["pdfs"] != protocol["pdfs"]
    ):
        raise ValueError("Run differs from commitment")
    rows = ledger.read(batch.raw)
    marks = ledger.read(batch.reviews)
    if [r["id"] for r in rows] != batch.identifiers() or len(marks) != len(rows):
        raise ValueError("Missing review")
    for row, mark in zip(rows, marks, strict=True):
        if (
            mark["id"] != row["id"]
            or mark["run_id"] != row["run_id"]
            or mark["synthesis_sha256"] != review_digest(row)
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
    return (
        protocol | publication | {"review_sha256": ledger.sha(batch.reviews)},
        rows,
        marks,
    )


def score(batch=ORIGINAL):
    from langgraph.checkpoint.postgres import PostgresSaver

    from eval26.development_scores import aggregate, scoring_version
    from scripts.audit40 import audit, engine

    protocol, rows, marks = check(batch)
    if batch.public.exists():
        raise FileExistsError("Results already sealed")
    home = native.configure(batch.space, "2.6")
    from research import desk26

    with (
        native.session(home) as (_, store),
        PostgresSaver.from_conn_string(store.url) as saver,
    ):
        graph = desk26.workflow(saver)
        write(batch.run / "review-lock.json", protocol)
        material(
            protocol["manifest_sha256"],
            ("papers", "locators", "questions", "prompts", "sources"),
            batch,
        )
        judge = engine(batch.base)
        if any(
            judge.questions[r["id"]]["topic"] != r["topic"]
            or judge.questions[r["id"]]["paper_ids"] != list(r["mapping"].values())
            for r in rows
        ):
            raise ValueError("Question mapping changed")
        labels = [audit(r, judge, graph) for r in rows]
    write(batch.run / "audit.json", labels)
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
    if batch == PROSPECTIVE:
        report["stages"].update(
            {
                name: sum(len(x.get(name, ())) for x in labels)
                for name in ("draft_context_hits", "missing_in_context", "not_in_draft")
            }
        )
        report["by_kind"] = {}
        for kind, counts in totals["types"].items():
            pairs = [
                (r, m) for r, m in zip(labels, marks, strict=True) if r["kind"] == kind
            ]
            report["by_kind"][kind] = counts | {
                "both": sum(
                    int(bool(r["complete"] and m["complete"])) for r, m in pairs
                ),
                "semantic": sum(m["complete"] for _, m in pairs),
            }
    write(batch.public, report)
    print(report["total"], report["semantic"], "both", report["both"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prospective", action="store_true")
    cmd = parser.add_subparsers(required=True, dest="action")
    execute = cmd.add_parser("run")
    execute.add_argument("manifest")
    execute.add_argument("profile")
    execute.add_argument("--resume", action="store_true")
    cmd.add_parser("check")
    cmd.add_parser("score")
    args = parser.parse_args()
    batch = PROSPECTIVE if args.prospective else ORIGINAL
    if args.action == "run":
        run(args.manifest, args.profile, resume=args.resume, batch=batch)
    elif args.action == "check":
        print(check(batch)[0]["review_sha256"])
    else:
        score(batch)
