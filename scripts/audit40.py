"""Post-publication checkpoint audit. Never import in the generation process."""

from __future__ import annotations

import argparse
import hashlib
import json
import re

from eval26 import ledger, native
from eval26.development_scores import aggregate, label, score_engine, scoring_version
from eval26.scoring import Scorer, with_geometry
from scripts.eval40 import HOME, inputs

# The first development publications predate scoring-material digests. A
# retrospective check must use their original frozen manifests, even if a
# replacement answer key would happen to give the same aggregate result.
LEGACY_MANIFESTS = {
    "pilot": "e0c64c09d668a4a7455fc72b245ef371c002ed02e40c601cd68465ece2cecd67",
    "development": "a378b3c2b65c16ea2fd42028c0d4ad9e4cb81ce07dc16c37437bd8f0c4b458af",
}


def materials_digest(root):
    """Verify each input actually read by the scorer, including geometry and aliases."""
    raw = (root / "manifest.json").read_bytes()
    frozen = json.loads(raw)
    files = ("prompts", "sources", "papers", "questions", "locators")
    if frozen.get("role") != "development" or any(
        frozen["sha256"].get(name + ".jsonl") != ledger.sha(root / (name + ".jsonl"))
        for name in files
    ):
        raise ValueError("Development scoring materials differ from the manifest")
    return hashlib.sha256(raw).hexdigest()


def engine(root):
    _, files = inputs(root)
    geometry = with_geometry(
        ledger.read(root / "papers.jsonl"), {k: v[0] for k, v in files.items()}
    )
    return Scorer(
        ledger.read(root / "questions.jsonl"),
        geometry,
        ledger.read(root / "locators.jsonl"),
    )


def development(tag, rows, manifest, input_digest, pdfs, *, legacy=False):
    cohort = manifest["cohort"]
    if cohort not in ("pilot", "extension", "development") or manifest["tag"] != tag:
        raise ValueError("Not a development cohort")
    root = HOME / "dev" / ("pilot" if cohort == "pilot" else "")
    digest = materials_digest(root)
    if legacy and digest != LEGACY_MANIFESTS.get(cohort):
        raise ValueError("Original development manifest required for legacy scores")
    prompts, files = inputs(root)
    if cohort == "extension":
        pilot, _ = inputs(root / "pilot")
        if prompts[: len(pilot)] != pilot:
            raise ValueError("Changed development prefix")
        prompts = prompts[len(pilot) :]
    if (
        native.digest(prompts) != input_digest
        or manifest["input"] != input_digest
        or manifest["files"] != {k: v[1] for k, v in files.items()}
        or native.digest(sorted(manifest["files"].items())) != pdfs
        or [r["id"] for r in rows] != [p["id"] for p in prompts]
    ):
        raise ValueError("Archived development inputs do not match the frozen cohort")
    judge = engine(root)
    if materials_digest(root) != digest:
        raise ValueError("Development scoring materials changed during loading")
    for row in rows:
        q = judge.questions[row["id"]]
        if q["topic"] != row["topic"] or q["paper_ids"] != list(
            row["mapping"].values()
        ):
            raise ValueError("Question changed")
    return judge, digest


def regrade_legacy(run):
    """Re-score saved publications locally, without a model, database or output file."""
    tag = run["run"]
    if not re.fullmatch(r"26-DEV40-[A-Z0-9]+", tag):
        raise ValueError("Only development publications may be rechecked")
    runs = HOME / "runs"
    manifest = json.loads((runs / (tag + "-manifest.json")).read_bytes())
    if manifest["cohort"] not in LEGACY_MANIFESTS:
        raise ValueError("No frozen legacy development cohort")
    archive = runs / (tag + ".jsonl.gz")
    previous = json.loads((runs / (tag + "-audit.json")).read_bytes())
    summary = run["summary"]
    if (
        summary != previous["summary"]
        or summary["archive_sha256"] != ledger.sha(archive)
        or summary["scoring"] != scoring_version()
        or manifest["profile"] != run["policy"]["revision"]
    ):
        raise ValueError("Archived publication, audit or scorer changed")
    rows = ledger.read(archive)
    judge, digest = development(
        tag, rows, manifest, run["input"], run["pdfs"], legacy=True
    )
    for row, old, public in zip(rows, previous["items"], run["records"], strict=True):
        fresh = label(row, judge)
        if old["run_id"] != row["run_id"] or any(old[k] != v for k, v in fresh.items()):
            raise ValueError(f"Local grading mismatch for {row['id']}")
        exported = {
            "id": fresh["id"],
            "kind": fresh["kind"],
            "complete": fresh["complete"],
            "facts": fresh["facts"],
            "hits": len(fresh["hits"]),
            "calculations": fresh["n_calc"],
            "calculation_hits": len(fresh["calculation_hits"]),
            "failure": bool(fresh["error"]),
            "seconds": fresh["seconds"],
        }
        if any(public[k] != v for k, v in exported.items()):
            raise ValueError(f"Exported counts mismatch for {row['id']}")
    return digest


def audit(row, judge, graph):
    result = label(row, judge)
    cfg = {"configurable": {"thread_id": row["project"] + ":" + row["run_id"]}}
    final = graph.get_state(cfg).values
    writing = next(
        (s.values for s in graph.get_state_history(cfg) if s.next == ("verification",)),
        None,
    )
    evidence = final.get("evidence", [])
    trace = row.get("audit", {})
    if not row.get("error") and final["insights"] != row["insights"]:
        raise ValueError("Checkpoint differs from publication")
    targets = judge.targets(row["id"], evidence, row["mapping"])

    def hits(ids):
        return sorted({j for eid in ids for j in targets[eid]})

    shortlist = hits(trace.get("rank", {}).get("selected", []))
    context = hits(trace.get("context", []))
    initial = hits(trace.get("initial_context", trace.get("context", [])))
    drafting = hits(trace.get("draft_context", trace.get("context", [])))
    before = []
    if writing:
        before = [
            dict(i, status="supported") if i["origin"] != "gap" else i
            for i in writing["insights"]
        ]
    draft = judge.score(row | {"insights": before, "evidence": evidence})
    missing = lambda x, y: sorted(set(x) - set(y))
    return result | {
        "shortlist_hits": shortlist,
        "initial_context_hits": initial,
        "context_hits": context,
        **({"draft_context_hits": drafting} if "draft_context" in trace else {}),
        "draft_hits": draft["hits"],
        "draft_complete": draft["complete"],
        "missing_in_context": missing(range(result["facts"]), context),
        "not_in_draft": missing(context, draft["hits"]),
        "lost_at_review": missing(draft["hits"], result["hits"]),
        "rejected": [
            {"id": i["id"], "reason": i["reason"], "text": i["text"]}
            for i in row["insights"]
            if i["origin"] != "gap" and i["status"] != "supported"
        ],
        "visible": [
            i["text"]
            for i in row["insights"]
            if i["status"] == "supported" or i["origin"] == "gap"
        ],
        "device_MiB": row["device_MiB"],
        "fallback": row["fallback"],
        "run_id": row["run_id"],
    }


def run(tag):
    from langgraph.checkpoint.postgres import PostgresSaver

    if not re.fullmatch("26-[A-Z0-9_-]{1,24}", tag):
        raise ValueError(tag)
    runs = HOME / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    archive = runs / (tag + ".jsonl.gz")
    if not archive.exists():
        archive = ledger.OUT / archive.name
    rows = ledger.read(archive)
    meta = json.loads((ledger.LOCAL / (tag + ".json")).read_bytes())
    if (
        meta["config"]["role"] != "development"
        or [x["id"] for x in rows] != meta["keys"]
    ):
        raise ValueError("Incomplete or non-development run")
    manifest = runs / (tag + "-manifest.json")
    digest = None
    if manifest.exists() or tag.startswith("26-DEV40-"):
        judge, digest = development(
            tag,
            rows,
            json.loads(manifest.read_bytes()),
            meta["config"]["input_digest"],
            meta["config"]["pdfs"],
        )
    else:
        judge = score_engine()
    home = native.configure(meta["config"]["namespace"], "2.6")
    from research import desk26

    with (
        native.session(home) as (_, store),
        PostgresSaver.from_conn_string(store.url) as saver,
    ):
        graph = desk26.workflow(saver)
        labels = [audit(row, judge, graph) for row in rows]
    summary = aggregate(labels)
    summary.update(
        {
            k: sum(len(x[k]) for x in labels)
            for k in (
                "shortlist_hits",
                "initial_context_hits",
                "context_hits",
                "draft_hits",
                "lost_at_review",
            )
        }
    )
    if any("draft_context_hits" in x for x in labels):
        summary["draft_context_hits"] = sum(
            len(x.get("draft_context_hits", x["context_hits"])) for x in labels
        )
    summary.update(
        peak_MiB=max(x["device_MiB"] for x in labels),
        fallbacks=sum(x["fallback"] for x in labels),
        archive_sha256=ledger.sha(archive),
        scoring=scoring_version(),
    )
    for x in labels:
        print(x["id"], x["complete"], x["hits"], x["calculation_hits"], x["reasons"])
    print(summary["total"], summary["mean_seconds"])
    path = runs / f"{tag}-audit.json"
    if digest:
        if path.exists() and json.loads(path.read_bytes()) == {
            "summary": summary,
            "items": labels,
        }:
            # An identical pre-digest audit stays byte-for-byte unchanged.
            return
        summary["scoring_materials_sha256"] = digest
    payload = ledger.pack({"summary": summary, "items": labels})
    if path.exists() and path.read_text("utf8") == payload:
        return
    with path.open("x", encoding="utf8") as stream:
        stream.write(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    run(**vars(parser.parse_args()))
