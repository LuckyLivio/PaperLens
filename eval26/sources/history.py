"""26-LIT01. Reconcile existing 2.5 paired records, labels and masks without regrading."""

import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "artifacts" / "agent25"
FILES = (
    "heldout.jsonl.gz",
    "report/targets.csv",
    "audit-key.json",
    "anonymous-decisions.jsonl",
)
ARMS = ("core", "v24", "anchor", "pages", "solo-pages", "old-check", "rag")


def source_digest(name):
    raw = (BASE / name).read_bytes()
    if not name.endswith(".gz"):
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def load_history():
    with gzip.open(BASE / FILES[0], "rt", encoding="utf8") as stream:
        raw = [json.loads(line) for line in stream if line.strip()]
    runs = {(r["id"], r["arm"]): r for r in raw}
    if len(runs) != len(raw) or Counter(r["arm"] for r in raw) != Counter(
        dict.fromkeys(ARMS, 65)
    ):
        raise ValueError("Incomplete archive or duplicate answer")
    targets = {arm: {} for arm in ARMS}
    with (BASE / FILES[1]).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            arm, qid, ref = row["arm"], row["id"], row["ref"]
            code = (qid, ref)
            before = runs[qid, arm]["before"]["hits"]
            if (
                code in targets[arm]
                or (ref in before["ranks"]) != bool(int(row["retrieved"]))
                or (int(ref) in before["cited"]) != bool(int(row["before"]))
            ):
                raise ValueError(f"Target metadata mismatch on {arm}, {code}")
            targets[arm][code] = {
                key for key in ("retrieved", "before", "accepted") if row[key] == "1"
            }
    if len(targets["core"]) != 182 or any(
        t.keys() != targets["core"].keys() for t in targets.values()
    ):
        raise ValueError("Inconsistent target set")
    return runs, targets


def paired(targets, left, right):
    """Presence groups refer to actual source anchors in context. Keep gross gains and losses."""
    counts = {k: Counter() for k in ("neither", "new", "lost", "both")}
    for key, a in targets[left].items():
        b = targets[right][key]
        group = ("neither", "new", "lost", "both")[
            2 * ("retrieved" in a) + ("retrieved" in b)
        ]
        counts[group]["n"] += 1
        for stage in ("before", "accepted"):
            status = ("neither", "gain", "loss", "retained")[
                2 * (stage in a) + (stage in b)
            ]
            counts[group][f"{stage}_{status}"] += 1
    return {group: dict(counts[group]) for group in counts}


def audited(runs):
    """Follow eval25.audit.mask order. S/C/U are the frozen AI judgment, independently of NLI."""
    key = json.loads((BASE / FILES[2]).read_text(encoding="utf8"))
    judgments = [
        json.loads(line)
        for line in (BASE / FILES[3]).read_text(encoding="utf8").splitlines()
    ]
    masked = {tuple(key[j["case"]]): j for j in judgments}
    if (
        len(masked) != 54
        or len(judgments) != 54
        or set(key) != {j["case"] for j in judgments}
    ):
        raise ValueError("Unexpected or duplicate masked labels")
    result = {}
    for arm in ("v24", "core"):
        buckets = {name: Counter() for name in ("extract", "nli_ge_065", "nli_lt_065")}
        labeled = 0
        for (qid, label), run in runs.items():
            if label != arm:
                continue
            published = [s for s in run["insights"] if s["status"] == "supported"]
            audit = masked.get((qid, arm))
            labeled += audit is not None
            scores = audit["support"] if audit else [None] * len(published)
            relevance = audit["relevant"] if audit else [None] * len(published)
            for claim, verdict, relevant in zip(
                published, scores, relevance, strict=True
            ):
                if claim.get("editor") is not True:
                    raise ValueError(
                        "Positive publication without a positive reread vote"
                    )
                if claim["origin"] == "extract":
                    group = "extract"
                elif claim["origin"] == "model" and claim.get("nli") is not None:
                    group = "nli_ge_065" if claim["nli"] >= 0.65 else "nli_lt_065"
                else:
                    raise ValueError("Unclassified publication")
                count = buckets[group]
                count["published_all"] += 1
                if verdict is not None:
                    if verdict not in {"S", "C", "U"}:
                        raise ValueError("Unknown judgment")
                    count["audited"] += 1
                    count[verdict] += 1
                    count["supported_and_relevant"] += int(
                        verdict == "S" and relevant == 1
                    )
        if labeled != 27:
            raise ValueError("Incomplete audit")
        result[arm] = {
            name: {
                field: c[field]
                for field in (
                    "published_all",
                    "audited",
                    "S",
                    "C",
                    "U",
                    "supported_and_relevant",
                )
            }
            for name, c in buckets.items()
        }
    return result


def summarize():
    runs, targets = load_history()
    pairs = [("anchor", "pages"), ("solo-pages", "pages"), ("core", "old-check")]
    return {
        "id": "26-LIT01",
        "scope": "2.5 archive only, post hoc description. No model run, training, relabeling or selection.",
        "input_sha256_text_lf": {name: source_digest(name) for name in FILES},
        "paired_target_changes": {
            f"{a} -> {b}": paired(targets, a, b) for a, b in pairs
        },
        "published_by_route": audited(runs),
    }


if __name__ == "__main__":
    result = summarize()
    expected = json.loads(
        Path(__file__).with_name("history.json").read_text(encoding="utf8")
    )
    if result != expected:
        raise ValueError("Historical inputs or paired counts changed")
    print(json.dumps(result, indent=2))
