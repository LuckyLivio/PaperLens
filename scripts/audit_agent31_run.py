"""Export immutable run diagnostics for a separate, explicitly pending semantic audit.

This does not grade answers, alter scores, or infer citation support from product status.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(archive: Path, scores: Path, destination: Path) -> dict:
    with gzip.open(archive, "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    grading = [json.loads(line) for line in scores.read_text("utf-8").splitlines() if line.strip()]
    ids = [r["id"] for r in rows]
    score_ids = [r["id"] for r in grading]
    if not ids or len(set(ids)) != len(ids) or len(set(score_ids)) != len(score_ids):
        raise ValueError("Empty run or duplicate question identifiers")
    if set(ids) != set(score_ids):
        raise ValueError("Run and score question sets differ")
    by_id = {r["id"]: r for r in grading}
    questions = []
    for row in rows:
        numbers = row.get("audit", {}).get("numbers", {})
        score = by_id[row["id"]]
        questions.append({
            "id": row["id"], "topic": row["topic"],
            "status": row.get("status"), "error": row.get("error"),
            "synthesis": row.get("synthesis", ""),
            "original_score": score,
            "numeric_trials": numbers.get("trials", []),
            "numeric_attempts": numbers.get("attempts", []),
            "numeric_issues": numbers.get("issues", []),
            "intent": numbers.get("intent"),
            "completeness": row.get("audit", {}).get("completeness"),
            "semantic_audit": {
                "status": "pending", "reviewer": None,
                "complete_correct": None, "additional_errors": None,
                "substantive_claims": None, "fully_supported_claims": None,
                "explicit_refusal": None, "refusal_correct": None,
                "evidence_notes": [],
            },
        })
    result = {
        "schema": "paperlens-run-review-v1",
        "archive_sha256": digest(archive), "scores_sha256": digest(scores),
        "question_count": len(rows),
        "automatic": {
            "complete": sum(bool(r.get("complete")) for r in grading),
            "fact_hits": sum(len(r.get("hits", [])) for r in grading),
            "fact_total": sum(r["facts"] for r in grading),
            "calculation_hits": sum(len(r.get("calculation_hits", [])) for r in grading),
            "calculation_total": sum(r["n_calc"] for r in grading),
            "execution_failures": sum(r.get("status") != "completed" or bool(r.get("error")) for r in rows),
        },
        "citation_support_rate": None,
        "semantic_complete_rate": None,
        "note": "Semantic and citation metrics remain unavailable until independent source review. Execution failures remain in the question denominator. This export is not a new scorer.",
        "questions": questions,
    }
    # Never overwrite an earlier review or silently create an alternate score.
    with destination.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    result = export(args.archive, args.scores, args.destination)
    print(json.dumps({"questions": result["question_count"], "automatic": result["automatic"], "semantic_review": "pending"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
