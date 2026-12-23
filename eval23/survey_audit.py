"""Post-hoc survey review. No regrading of the sealed primary outcomes."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from random import Random

from .corpus import BASE, LOCAL, OUT, records

FILE = LOCAL / "survey-blind.jsonl"
KEY = OUT / "survey-key.json"
GRADES = OUT / "survey-grades.jsonl"


def prepare():
    titles = {x["id"]: x["title"] for x in records(BASE / "heldout/papers.jsonl")}
    questions = {q["id"]: q for q in records(BASE / "heldout/questions.jsonl") if q["kind"] == "survey"}
    with gzip.open(OUT / "heldout.jsonl.gz", "rt", encoding="utf8") as f:
        rows = [r for r in map(json.loads, f) if r["arm"] in ("matrix", "v22") and r["id"] in questions]
    assert len(rows) == 24 and len(questions) == 12
    Random(23417).shuffle(rows)
    index = {}
    with FILE.open("x", encoding="utf8") as f:
        for n, r in enumerate(rows):
            q = questions[r["id"]]
            case = f"comparison-{n + 1:02}"
            index[case] = [q["id"], r["arm"]]
            refs = [
                dict(source=titles[x["paper_id"]], reference=x["atom"], quote=x["quote"]) for x in q["refs"]
            ]
            claims = [
                dict(source=titles[x["dependencies"][0]], answer=x["text"], quote=x["passages"][0])
                for x in r["insights"]
                if x["status"] == "supported"
            ]
            print(
                json.dumps(
                    dict(case=case, question=q["topic"], rubric=q["rubric"], targets=refs, claims=claims),
                    ensure_ascii=False,
                ),
                file=f,
            )
    KEY.write_text(json.dumps(index, indent=2) + "\n", encoding="utf8")


def analyze():
    rows = {x["case"]: x for x in records(FILE)}
    key = json.loads(KEY.read_text("utf8"))
    results = records(GRADES)
    assert len(results) == len({x["case"] for x in results}) == len(key) == len(rows) == 24
    grouped = defaultdict(Counter)
    for row in results:
        case = row["case"]
        qid, arm = key[case]
        labels = row["targets"]
        assert len(labels) == len(rows[case]["targets"]) and set(labels) <= {"yes", "partial", "no"}
        assert row["reason"].strip() and type(row["complete"]) is bool
        assert not row["complete"] or set(labels) == {"yes"}
        grouped[arm].update(labels)
        grouped[arm].update(dict(complete=int(row["complete"]), count=1, targets=len(labels)))
    out = json.dumps(grouped, ensure_ascii=False, indent=2)
    (OUT / "survey-audit.json").write_text(out + "\n", encoding="utf8")
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true")
    if p.parse_args().prepare:
        prepare()
    else:
        analyze()
