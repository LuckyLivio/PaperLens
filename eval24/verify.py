"""Read-only replay of the frozen experiment. No GPU, network or new grading decisions."""

import json
import shutil
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

from eval22.trial import grade

from . import audit, ledger, report, seal
from .corpus import BASE, LOCAL, OUT, benchmark
from .trial import rows


def equal(actual, archived, stage):
    if actual != archived:
        raise ValueError(f"Archived {stage} differs from recomputation")


def load(path):
    return json.loads(path.read_text("utf-8"))


def masked_replay(source, tmp):
    """Rebuild masked input from citations. Compare scores using exactly the saved AI decisions."""
    masked, key = audit.mask(
        source, rows(BASE / "heldout/questions.jsonl"), rows(BASE / "heldout/papers.jsonl"), seal.PRIMARY
    )
    equal(key, load(OUT / "audit-key.json"), "mask assignment")
    with (tmp / "anonymous.jsonl").open("x", encoding="utf8") as f:
        for sample in masked:
            print(json.dumps(sample, ensure_ascii=False), file=f)
    for name in ["anonymous-decisions.jsonl", "audit-key.json"]:
        shutil.copyfile(OUT / name, tmp / name)
    # Run the frozen audit on scratch paths, never write into the original archive.
    old_out, old_local = audit.OUT, audit.LOCAL
    try:
        audit.OUT = audit.LOCAL = tmp
        with redirect_stdout(StringIO()):
            audit.audit()
    finally:
        audit.OUT, audit.LOCAL = old_out, old_local
    equal(load(tmp / "semantic.json"), load(OUT / "semantic.json"), "masked AI totals")
    return len(masked)


def audit_breakdown():
    items = load(OUT / "semantic.json")["records"]
    decisions = {x["case"]: x for x in rows(OUT / "anonymous-decisions.jsonl")}
    pairs = {}
    types = {x["id"]: x["kind"] for x in rows(BASE / "heldout/questions.jsonl")}
    for arm in ("matrix", seal.PRIMARY):
        empty = joint = 0
        by_type = Counter()
        complete = Counter()
        for record in items:
            if record["arm"] != arm:
                continue
            qid = record["id"]
            dec = decisions[record["case"]]
            empty += not dec["support"]
            joint += sum(
                flag == "S" and relevant
                for flag, relevant in zip(dec["support"], dec["relevant"], strict=True)
            )
            by_type[types[qid]] += 1
            complete[types[qid]] += record["complete"]
            pairs.setdefault(qid, {})[arm] = record["complete"]
        print(
            arm,
            "empty claims",
            empty,
            "supported and relevant",
            joint,
            {k: f"{complete[k]}/{n}" for k, n in sorted(by_type.items())},
        )
    wins, losses, ties = (sum(x[seal.PRIMARY] - x["matrix"] == d for x in pairs.values()) for d in (1, -1, 0))
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    print("Masked review W/L/T", wins, losses, ties, "paired sign p", p)


def run():
    if not __debug__:
        raise RuntimeError("Use normal Python without -O for assertion checks")
    print("Experiment", seal.check())
    counts, _ = ledger.run("heldout")
    equal(counts, load(OUT / "ledger/ledger.json"), "cost ledger")
    path = OUT / "heldout.jsonl.gz"
    source = rows(path)
    with benchmark("heldout") as (qs, _, _, score):
        questions = {q["id"]: q for q in qs}
        for row in source:
            new = grade(questions[row["id"]], row, score)
            for field in ("metrics", "model_score"):
                equal(new[field], row[field], f"{row['id']} {row['arm']} {field}")
    with TemporaryDirectory(dir=LOCAL) as folder:
        tmp = Path(folder)
        report.report(path, "heldout", seal.PRIMARY, tmp)
        equal(load(tmp / "summary.json"), load(OUT / "report/summary.json"), "summary")
        masked = masked_replay(source, tmp)
    print(f"Verified {len(source)} output records and {masked} masked review decisions.")
    audit_breakdown()


if __name__ == "__main__":
    run()
