"""Separate historical scoring audit and matched A/B/C/K review. Never feeds inference."""

from __future__ import annotations

import csv
import json
from collections import Counter

from .anchors import api
from .diagnosis import covered_by, human_readable_audit, write_csv
from .ledger import OUT, read
from .oracle import HISTORY, documents, strong_answer


def table(path):
    with (OUT / path).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def audit():
    labels = human_readable_audit()
    assert len(labels) == 65
    rows = {
        r["id"]: r for r in read(HISTORY / "heldout.jsonl.gz") if r["arm"] == "core"
    }
    qs = table("error_analysis.csv")
    facts = table("fact_funnel.csv")
    audit_rows = []
    matrix = Counter()
    supported = Counter()
    agreement = Counter()
    for q in qs:
        key = q["id"]
        row = rows[key]
        review = labels[key]
        votes = review["labels"]
        shown = [c for c in row["insights"] if c["origin"] != "gap"]
        if len(shown) != len(votes):
            raise ValueError("Draft order differs")
        visible = [j for j, c in enumerate(shown) if c["status"] == "supported"]
        covers = covered_by(votes, visible)
        mentions = {f for j in visible for f in votes[j]["mentions"]}
        supported.update(votes[j]["s"] for j in visible)
        flags = []
        if q["malformed_gap"] == "1":
            flags.append("format_loss")
        if len(mentions) < int(q["refs"]):
            flags.append("incomplete")
        if any(votes[j]["s"] == "C" for j in visible):
            flags.append("contradicted")
        if any(votes[j]["s"] in {"P", "U"} for j in visible) or (mentions - covers):
            flags.append("unsupported_or_partial")
        if any(votes[j]["r"] == 0 for j in visible):
            flags.append("off_topic")
        if q["kind"] == "conflict" and not (set(visible) & set(review["correction"])):
            flags.append("missing_correction")
        if (
            len(covers) == len(mentions) == int(q["refs"])
            and not flags
            and q["ai_complete"] == "1"
        ):
            flags.append("complete" if q["refs"] != "0" else "explicit_refusal")
        changes = []
        for f in facts:
            if f["id"] != key:
                continue
            i = int(f["ref"])
            got = int(f["published_cited"])
            real = int(i in covers)
            matrix[f"{got}/{real}"] += 1
            if got != real:
                if got:
                    code = "anchor_without_relation"
                elif f["loss"] == "no_lexical_match":
                    code = "paraphrase"
                else:
                    code = "alternative_passage"
                changes.append(f"{i}={code}")
                agreement[code] += 1
            if f["original_credit"] != f["published_cited"]:
                changes.append(f"{i}=legacy_rejected_or_gap")
                agreement["legacy_rejected_or_gap"] += 1
        audit_rows.append(
            {
                "id": key,
                "case": review["case"],
                "kind": q["kind"],
                "legacy_complete": q["original_complete"],
                "visible_complete": q["published_complete"],
                "semantic_complete": q["ai_complete"],
                "visible_claims": len(visible),
                "fully_supported": q["fully_supported"],
                "refs": q["refs"],
                "semantic_mentions": len(mentions),
                "old_visible": q["published_cited"],
                "semantic_covers": len(covers),
                "flags": " ".join(flags),
                "fact_disagreements": " ".join(changes),
                "reason_for_unfiltered_draft": review["reason"],
                "visible_rationale": " ".join(
                    f"{j}={votes[j]['why']}" for j in visible
                ),
            }
        )
    write_csv("scoring_audit.csv", audit_rows)
    assert len(qs) == 65 and sum(matrix.values()) == 182
    results = {
        "agreement": matrix,
        "differences": agreement,
        "visible": supported,
        "flags": Counter(k for r in audit_rows for k in r["flags"].split()),
        "mentions": sum(r["semantic_mentions"] for r in audit_rows),
        "coverage": sum(r["semantic_covers"] for r in audit_rows),
        "reference_complete": sum(
            r["semantic_covers"] == int(r["refs"]) > 0 for r in audit_rows
        ),
        "strict": sum(int(r["semantic_complete"]) for r in audit_rows),
    }
    return results


def controls():
    docs = documents()
    q = {r["id"]: r for r in api.sealed_rows("questions.jsonl")}
    arms = {arm: read(OUT / f"26-O{arm}-check.jsonl.gz") for arm in "KABC"}
    old = {r["id"]: r for r in read(HISTORY / "heldout.jsonl.gz") if r["arm"] == "core"}
    rows = []
    kinds = Counter()
    for entries in zip(*arms.values(), strict=True):
        key = entries[0]["id"]
        kind = q[key]["kind"]
        assert all(r["id"] == key for r in entries)

        def msg(r):
            return strong_answer.messages(r["topic"], docs, r["evidence"])

        control, _, b, _ = entries
        assert msg(control) == msg(old[key])
        match = msg(control) == msg(b)
        output = {
            "id": key,
            "kind": kind,
            "refs": len(q[key]["refs"]),
            "context_B_eq_K": int(match),
            "draft_B_eq_K": int(b["raw"] == control["raw"]),
            "all_calls_B_eq_K": int(b["raw_stages"] == control["raw_stages"]),
            "scored_B_eq_K": int(b["published"] == control["published"]),
            "draft_H_eq_K": int(old[key]["raw"] == control["raw"]),
            "draft_H_eq_B": int(old[key]["raw"] == b["raw"]),
            "date": " ".join(control["calendar"]),
        }
        for arm, row in zip(arms, entries, strict=True):
            for label, stage in (
                ("draft", "before"),
                ("legacy", "metrics"),
                ("visible", "published"),
            ):
                output[arm + "_" + label + "_hits"] = row[stage]["counts"]["grounded"]
                output[arm + "_" + label + "_complete"] = row[stage]["complete"]
                kinds[arm + "_" + label + "_" + kind] += row[stage]["complete"]
            output[arm + "_available"] = row["published"]["counts"]["retrieved"]
            output[arm + "_blocks"] = len(row["evidence"])
            output[arm + "_seconds"] = round(row["seconds"], 4)
        rows.append(output)
    write_csv("oracle_paired.csv", rows)
    return {
        "types": dict(kinds),
        "fixed": {
            k: sum(r[k] for r in rows if r["context_B_eq_K"])
            for k in rows[0]
            if "_eq_" in k
        },
        "changed": [r["id"] for r in rows if not r["context_B_eq_K"]],
        "means": {
            arm: round(sum(r[arm + "_seconds"] for r in rows) / len(rows), 4)
            for arm in arms
        },
    }


def main():
    results = {"audit": audit(), "control": controls()}
    (OUT / "historical_audit.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print(results)


if __name__ == "__main__":
    main()
