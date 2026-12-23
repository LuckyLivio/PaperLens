"""Shared execution and metrics for development and sealed experiments."""

import json
from pathlib import Path
from time import perf_counter

from general_eval import run21
from general_eval.metrics import score
from research import quality

from .diagnose import OUT

BASE = Path(__file__).resolve().parent


def invoke(topic, arm, papers, pool, previous=None):
    if arm in ("v21", "single"):
        return run21.run(topic, "single" if arm == "single" else "full", papers, pool)
    settings = dict(
        quality=True,
        generative=True,
        model=False,
        background=False,
        online=False,
        adaptive=arm in ("full", "no_semantic", "nli", "global", "no_plan"),
        ranker="paperrank",
    )
    state = quality.initial((previous or {}) | dict(topic=topic, papers=papers), settings, arm)
    record = []
    start = perf_counter()
    out = quality.workflow(pool=pool, events=record).invoke(state)
    elapsed = perf_counter() - start
    return {
        k: out[k]
        for k in (
            "topic",
            "evidence",
            "insights",
            "budget",
            "warnings",
            "slot_plan",
            "phase",
            "coverage",
            "rounds",
            "chosen_pointers",
            "local_name",
        )
    } | dict(method=arm, events=record, seconds=elapsed)


def grade(q, row, scorer=score):
    ev, claims = row["evidence"], row["insights"]
    kept = [r for r in claims if r["origin"] == "model" and r["status"] == "supported"]
    return row | dict(id=q["id"], metrics=scorer(q, ev, claims), model_score=scorer(q, ev, kept))


def write(f, row):
    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    f.flush()
    print(
        row["id"],
        row["arm"],
        round(row["seconds"], 2),
        row["budget"]["tokens"],
        row["metrics"]["complete"],
        row["metrics"]["counts"]["grounded"],
        row["model_score"]["counts"]["grounded"],
        row["budget"]["retries"],
        row["warnings"],
        flush=True,
    )


def develop():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument(
        "arms",
        nargs="+",
        choices=["v21", "single", "fixed", "full", "global", "no_plan", "no_semantic", "nli", "aligned"],
    )
    args = p.parse_args()
    assert args.name.isalnum()
    papers, pool = run21.corpus("dev")
    qs = [json.loads(l) for l in (run21.BASE / "dev.jsonl").read_text("utf8").splitlines()]
    with (OUT / ("experiment-" + args.name + ".jsonl")).open("x", encoding="utf8") as f:
        for n, q in enumerate(qs):
            for arm in args.arms if n % 2 else args.arms[::-1]:
                row = grade(q, invoke(q["topic"], arm, papers, pool))
                write(f, row | dict(arm=arm))


if __name__ == "__main__":
    develop()
