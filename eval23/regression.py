"""Use archived 2.2 outputs and new 2.3 runs. Never call a model or mix the two older cohorts."""

import gzip
from hashlib import sha256
import json

from eval22 import report as base, sealed
from general_eval import run21
from .corpus import OUT


def rows(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [json.loads(s) for s in f]


def summarize(n):
    folder = OUT / f"reg{n}"
    folder.mkdir(exist_ok=True)
    original = sealed.OUT / ("heldout.jsonl.gz" if n == 73 else "regression.jsonl.gz")
    questions = sealed.records(sealed.DATA / "questions.jsonl" if n == 73 else run21.BASE / "test.jsonl")
    old = [r | dict(arm="v22") for r in rows(original) if r["arm"] == "fixed"]
    new = rows(OUT / f"reg{n}.jsonl.gz")
    if len(old) != len(new) or len(new) != len(questions) or len(new) != n:
        raise ValueError("Missing comparison")
    data, samples, groups = base.calculate(old + new, questions, "matrix")
    latest = OUT / f"reg{n}.jsonl.gz"
    qpath = sealed.DATA / "questions.jsonl" if n == 73 else run21.BASE / "test.jsonl"
    data.update(
        source=latest.name,
        sha256=sha256(latest.read_bytes()).hexdigest(),
        archived_source=original.name,
        archived_sha256=sha256(original.read_bytes()).hexdigest(),
        questions_source=qpath.name,
        questions_sha256=sha256(qpath.read_bytes()).hexdigest(),
    )
    if data["missing"]:
        raise ValueError("Missing rows")
    base.write_csv(folder / "samples.csv", samples, ["id", "arm"])
    base.write_csv(folder / "groups.csv", groups, ["arm", "split_by", "group"])
    (folder / "summary.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    header = f"# {n} 题历史回归\n\n旧版取自已封存的 {original.name} 中的 fixed。新版独立运行。已知数据集，计时跨进程及不同实验批次，不能作为新题泛化结论。\n\n"
    base.plot(data, folder / "overview.png")
    base.plot_intervals(data, folder / "paired.png")
    (folder / "report.md").write_text(header + base.render(data), encoding="utf8")
    print(n, {k: r["passed"] for k, r in data["arms"].items()})


if __name__ == "__main__":
    for n in (73, 60):
        summarize(n)
