"""Reproduce the pre-change 634 probe pairs before auditing the independent PDF check."""

import argparse
import json
from collections import Counter, defaultdict
from unittest.mock import patch

from eval26.scoring.check_dev import scoring_inputs, source_controls
from general_eval import metrics as old
from research.accuracy.sources import measurement
from research.documents import card

from .stress import (
    HERE,
    ROOT,
    axes_options,
    cell_control,
    encode,
    evaluate,
    preceding,
    probes,
    quantity,
    sha,
    summary,
    verify,
)


def variants(label, amount):
    row, col = label["row"], label["column"]
    return {
        "reverse_en": f"For {col}, {row} returned {amount}.",
        "reverse_zh": f"在 {col} 条件下，{row} 的值为 {amount}。",
        "value_first_en": f"The recorded measurement was {amount} for {row} on {col}.",
        "value_first_zh": f"表中数值 {amount} 对应 {row} 的 {col}。",
    }


def styles(engine, previous, rows, mapping):
    """Probe valid paraphrases, repetitions in a comparison and newly worded corruptions."""
    for qid, targets in engine.labels.items():
        for j, t in enumerate(targets):
            if t.cell is None:
                continue
            pid, n = t.ref["paper_id"], t.ref["page"]
            view, c, panel = cell_control(t, rows[pid, n])
            precise = measurement(view, c)
            quote = card(
                precise["paper_id"], t.ref["quote"], n, list(t.boxes[0]), "text"
            )
            evidence = [quote, precise]
            value = quantity(c)
            examples = variants(c, value) | {
                "annotated": t.ref["atom"],
                "ellipsis_en": f"The experiment in the cited row gave a reading of {value}.",
                "ellipsis_zh": f"在上述实验设置下，论文报告的观测值是 {value}。",
            }
            trials = [("positive", name, body) for name, body in examples.items()]
            for kind, _, alt in axes_options(c, panel):
                if kind in ("same_value_wrong_row", "other_column_cited"):
                    continue
                for name, body in variants(alt, value).items():
                    trials.append((kind, name, body))
                # The competing axis pair is a valid comparison point, not the claim's subject.
                trials.append(
                    (
                        "positive",
                        "comparison",
                        f"Unlike {alt['row']} under {alt['column']}, {c['row']} under {c['column']} returned {value}.",
                    )
                )
            for kind, name, body in trials:
                before = evaluate(previous, mapping, qid, j, body, evidence)
                after = evaluate(engine, mapping, qid, j, body, evidence)
                if before[0] != after[0]:
                    raise ValueError("Legacy criterion changed")
                yield {
                    "id": qid,
                    "ref": j,
                    "fault": kind,
                    "style": name,
                    "accept": [before[0], before[1], after[1]],
                    "text_sha256": sha(body.encode()),
                }


def by_style(rows):
    groups = defaultdict(list)
    for r in rows:
        key = "valid" if r["fault"] == "positive" else "faulty"
        groups[key + "/" + r["style"]].append(r)
    return {
        name: {
            "n": len(items),
            "hits": [sum(r["accept"][i] for r in items) for i in range(3)],
            "new_rejections": sum(r["accept"][1] > r["accept"][2] for r in items),
        }
        for name, items in sorted(groups.items())
    }


def check():
    engine, paths = scoring_inputs()
    previous = preceding(engine)
    rows, mapping = source_controls(engine, paths)
    skipped = []
    with patch.object(old, "source", lambda split: engine.pool.corpus):
        before = list(probes(previous, mapping, rows, skipped))
        after = list(probes(engine, mapping, rows, []))
        variants = list(styles(engine, previous, rows, mapping))
    prior = verify(before, skipped)
    changes = []
    for a, b in zip(before, after, strict=True):
        permitted = a["faulty"][1] and not b["faulty"][1]
        if a != b:
            if not permitted or a | {"faulty": [a["faulty"][0], 0]} != b:
                raise ValueError(
                    (a, b, "Control changed, mutation changed or score relaxed")
                )
            changes.append(
                {k: b[k] for k in ("id", "ref", "view", "fault", "pair_sha256")}
            )
    checks = Counter()
    for labels in engine.labels.values():
        for t in labels:
            if t.cell:
                checks["tabular"] += 1
                checks["with_alternatives"] += int(t.axis_check is not None)
    files = [
        *prior["sha256"],
        "eval26/scoring/axes.py",
        "eval26/scoring/validation/revision.py",
    ]
    result = {
        "id": "26-SCORE-FAULT02",
        "domain": "public development only",
        "inference": False,
        "prior_git": "0c01648",
        "prior_sha256": prior["case_sha256"],
        "axis_profile": dict(checks),
        "sha256": {
            f: sha((ROOT / f).read_bytes().replace(b"\r\n", b"\n")) for f in files
        },
        "after": summary(after),
        "new_rejections": changes,
        "style_order": ["legacy", "strict_before", "strict_after"],
        "styles": by_style(variants),
        "styles_sha256": sha(encode(variants).encode()),
        "valid_style_losses": [
            r
            for r in variants
            if r["fault"] == "positive" and r["accept"][1] > r["accept"][2]
        ],
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--create", action="store_true", help="Save a new snapshot without overwriting."
    )
    args = parser.parse_args()
    result = check()
    actual = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    output = HERE / "revision.json"
    if args.create:
        with output.open("x", encoding="utf8", newline="\n") as f:
            f.write(actual)
    elif actual != output.read_text(encoding="utf8"):
        raise ValueError("Revision snapshot differs")
    print("Paired probes verified", result["axis_profile"])
    print("Fewer false hits", len(result["new_rejections"]))
    print("Valid style losses", len(result["valid_style_losses"]))
    print(json.dumps(result["styles"], indent=2))


if __name__ == "__main__":
    main()
