"""Identical graph implementation in the app and the closed-pool track."""

from time import perf_counter

from eval22 import trial
from research import matrix_graph

from .corpus import OUT, benchmark


def invoke(topic, arm, papers, pool):
    if arm in ("v22", "single"):
        return trial.invoke(topic, "fixed" if arm == "v22" else arm, papers, pool)
    settings = dict(
        matrix=True,
        quality=True,
        generative=True,
        model=False,
        background=False,
        online=False,
        adaptive=False,
        ranker="paperrank",
    )
    initial = matrix_graph.initial(dict(topic=topic, papers=papers), settings, arm)
    events = []
    start = perf_counter()
    out = matrix_graph.workflow(pool=pool, events=events).invoke(initial)
    fields = "topic evidence insights budget warnings slot_plan phase coverage rounds local_name matrix synthesis".split()
    return {k: out[k] for k in fields} | dict(method=arm, events=events, seconds=perf_counter() - start)


def dev():
    import sys

    tag = sys.argv[1]
    assert tag.isalnum()
    with benchmark() as (qs, docs, pool, score), (OUT / (tag + ".jsonl")).open("x", encoding="utf8") as f:
        for q in qs:
            row = trial.grade(q, invoke(q["topic"], "matrix", docs, pool), score)
            trial.write(f, row | dict(arm="matrix"))


if __name__ == "__main__":
    dev()
