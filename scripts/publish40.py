"""Export aggregate numbers only after both local reviews have been sealed."""

from __future__ import annotations

import json
import math
import re

from scripts import blind40 as b

MAIN = [
    "questions",
    "execution_error",
    "complete",
    "semantic_complete",
    "exact_subanswers",
    "subanswers",
    "correct_document",
    "all_reference_pages",
    "reference_page_groups",
    "shortlist_page_groups",
    "context_page_groups",
    "draft_page_groups",
    "published_page_groups",
    "statements",
    "supported_statements",
    "useful_links",
    "links",
    "wrong_source_atoms",
    "contradictions",
    "unsupported_atoms",
]
BLOCKED = [
    "execution_errors",
    "rejected",
    "without_resolved_source",
    "duplicates",
    "false_rejections",
    "nonduplicate_false_rejections",
    "questions_with_rejections",
    "questions_with_false_rejections",
    "questions_with_nonduplicate_false_rejections",
]


def counts(row, fields):
    if set(row) != set(fields) or any(
        type(v) is not int or v < 0 for v in row.values()
    ):
        raise ValueError("Unexpected aggregate field or value")
    return {k: row[k] for k in fields}


def portable(summary, blocked):
    total = counts(summary["total"], MAIN)
    rejection = counts(blocked["totals"], BLOCKED)
    if total["questions"] != 20 or blocked["questions"] != 20:
        raise ValueError("Full cohort required")
    if rejection["execution_errors"] != total["execution_error"]:
        raise ValueError("Inconsistent execution counts")
    groups = {}
    for key, row in summary["by_kind"].items():
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,35}", key):
            raise ValueError("Unexpected question type")
        groups[key] = counts(row, MAIN)
    if any(sum(g[k] for g in groups.values()) != v for k, v in total.items()):
        raise ValueError("Subgroups do not sum to total")
    result = {"total": total, "by_kind": groups, "rejections": rejection}
    for key in ("mean_task_seconds", "timed_questions", "max_sampled_mib"):
        v = summary[key]
        if v is None and key == "mean_task_seconds" and summary["timed_questions"] == 0:
            result[key] = None
        elif type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError("Invalid resource summary")
        else:
            result[key] = round(v, 3)
    return result


def main():
    def read(name):
        return json.loads((b.RUN / name).read_bytes())

    frozen = read("attempt.json")
    finished = read("finished.json")
    summary = read("review/summary.json")
    blocked = read("rejections/summary.json")
    if (
        b.sha(b.RUN / "attempt.json") != finished["attempt"]
        or b.sha(b.ARCHIVE / (b.TAG + ".jsonl.gz")) != finished["archive"]
        or blocked["archive_sha256"] != finished["archive"]
        or frozen["manifest"] != b.MANIFEST
        or summary["review_sha256"] != b.sha(b.RUN / "review/marks.jsonl")
        or blocked["marks_sha256"] != b.sha(b.RUN / "rejections/marks.jsonl")
        or not re.fullmatch(r"accuracy-40[a-z0-9]+", frozen["profile"])
        or not re.fullmatch(r"[a-f0-9]{40}", frozen["git"])
    ):
        raise ValueError("Inconsistent locked review")
    results = {
        "run": b.TAG,
        "profile": frozen["profile"],
        "git": frozen["git"],
        "fingerprint": b.fingerprint(frozen),
        "manifest_sha256": b.MANIFEST,
        "archive_sha256": finished["archive"],
        "semantic_marks_sha256": summary["review_sha256"],
        "rejection_marks_sha256": blocked["marks_sha256"],
        **portable(summary, blocked),
    }
    with (b.ROOT / "eval40" / (b.TAG + ".json")).open(
        "x", encoding="utf8", newline="\n"
    ) as out:
        json.dump(results, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
