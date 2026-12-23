"""Stage accounting with existing source-aware, lexical development anchors."""

import json
from statistics import mean
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "artifacts/agent22"


def main():
    entries = [json.loads(t) for t in (ROOT / "diagnosis.jsonl").read_text("utf8").splitlines()]
    assert len(entries) == 12 and not any(
        e[a]["warnings"] for e in entries for a in ("current", "oracle") if e[a]
    )
    usable = [e for e in entries if e["ref_count"]]
    outcome = {}
    for key in usable[0]["retrieval"]:
        vals = [e["retrieval"][key]["score"] for e in usable]
        outcome[key] = {
            k: round(mean(x[k] for x in vals), 5)
            for k in ("mrr", "recall_at_5", "recall_at_10", "evidence_recall")
        }
    for name in ["current", "oracle"]:
        total = Counter()
        for r in usable:
            s = r[name]
            all_ids = set(range(r["ref_count"]))
            retrieved = {int(i) for i in s["draft"]["hits"]["ranks"]}
            chosen = set(s["selected"])
            draft = set(s["draft"]["hits"]["cited"])
            kept = set(s["kept"]["hits"]["cited"])
            total.update(
                dict(
                    targets=len(all_ids),
                    retrieved=len(retrieved),
                    chosen=len(chosen),
                    draft=len(draft),
                    kept=len(kept),
                    not_retrieved=len(all_ids - retrieved),
                    not_selected=len(retrieved - chosen),
                    omitted=len(chosen - draft),
                    extra_matches=len(draft - chosen),
                    removed=len(draft - kept),
                    unlinked_answer=len(set(s["draft"]["hits"]["answers"]) - draft),
                    complete_draft=s["draft"]["complete"],
                    complete_kept=s["kept"]["complete"],
                )
            )
        outcome[name] = dict(total)
    print(json.dumps(outcome, indent=2))
    (ROOT / "diagnosis.json").write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
