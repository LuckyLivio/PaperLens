"""Development only. Replay 2.2 blocks or run a full-text candidate scan with --scan."""

import argparse
import json
from collections import defaultdict
from time import perf_counter

from eval22.sealed import records
from research import fact_model, facts, inquiry
from research import matrix_select as ms

from .corpus import OUT, benchmark, pointers


def compare(questions, docs, score, name, pool):
    totals = defaultdict(CounterStats)
    with (OUT / f"{name}.jsonl").open("x", encoding="utf8") as output:
        for q, r in zip(questions, records(OUT / "dev22.jsonl"), strict=True):
            assert q["id"] == r["id"]
            ev, plan = r["evidence"], r["slot_plan"]
            b = dict(r["budget"], tokens=0, calls=0)
            if pool:
                from research.matrix_scan import extend, prune

                blocks = extend(plan, ev, pool)
                allrows, warnings = ms.candidates(plan, docs, blocks, b)
                ev, rows = prune(plan, allrows, blocks, ev)
            else:
                rows, warnings = ms.candidates(plan, docs, ev, b)
            missing = ms.missing(plan, ev)
            arms = {}
            for method in ("v22", "all", "lexical", "one", "plain", "matrix"):
                chosen = (
                    rows
                    if method == "all"
                    else r["phase"]["ledger"]
                    if method == "v22"
                    else []
                    if missing
                    else ms.select(plan, rows, method)
                )
                m = score(q, r["evidence"] if method == "v22" else ev, pointers(chosen))
                totals[method].add(m)
                arms[method] = dict(ids=[x["id"] for x in chosen], metrics=m)
            print(
                json.dumps(
                    dict(
                        id=q["id"],
                        evidence=ev,
                        candidates=rows,
                        missing=missing,
                        arms=arms,
                        warnings=warnings,
                    ),
                    ensure_ascii=False,
                ),
                file=output,
                flush=True,
            )
    for method, v in totals.items():
        print(method, v.__dict__)


class CounterStats:
    def __init__(self):
        self.hits = self.links = self.targets = self.complete = 0

    def add(self, m):
        self.hits += m["counts"]["grounded"]
        self.links += m["counts"]["links"]
        self.targets += m["counts"]["relevant"]
        self.complete += m["complete"]


def size(questions, docs, score, name, src):
    import torch

    from research import matrix_write as mw

    with (OUT / f"{name}.jsonl").open("x", encoding="utf8") as output:
        for q, r, p in zip(
            questions, records(OUT / "dev22.jsonl"), records(OUT / f"{src}.jsonl"), strict=True
        ):
            assert q["id"] == r["id"] == p["id"]
            ev, plan = r["evidence"], r["slot_plan"]
            ev = p.get("evidence", ev)
            model = fact_model.active()
            rows = {x["id"]: x | dict(order=x["id"], fallback=False) for x in p["candidates"]}
            chosen = [rows[i] for i in p["arms"]["matrix"]["ids"]]
            if not chosen:
                continue
            for style in ["brief", "faithful"] if model == fact_model.SMALL else ["faithful"]:
                torch.cuda.reset_peak_memory_stats()
                b = {k: v for k, v in r["budget"].items() if k.startswith("max_")} | dict(tokens=0, calls=0)
                start = perf_counter()
                if style == "brief":
                    draft, w = facts.draft(plan, chosen, b, model)
                    results = inquiry.validate(plan, draft, ev, docs)
                else:
                    draft, w = mw.draft(plan, chosen, b, model)
                    results = mw.validate(plan, draft, ev, docs)
                seconds = perf_counter() - start
                mem = round(torch.cuda.max_memory_allocated() / 1024**2)
                graded = score(q, ev, results)
                gen = score(q, ev, [x for x in results if x["origin"] == "model"])
                print(
                    json.dumps(
                        dict(
                            id=q["id"],
                            model=model,
                            style=style,
                            budget=b,
                            seconds=seconds,
                            allocated_MiB=mem,
                            ledger=chosen,
                            draft=draft,
                            insights=results,
                            warnings=w,
                            metrics=graded,
                            model_score=gen,
                        ),
                        ensure_ascii=False,
                    ),
                    file=output,
                    flush=True,
                )
                print(
                    q["id"],
                    style,
                    round(seconds, 2),
                    mem,
                    graded["counts"]["grounded"],
                    gen["counts"]["grounded"],
                    w,
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--writer-input")
    p.add_argument("--scan", action="store_true")
    a = p.parse_args()
    assert a.name.isalnum()
    with benchmark() as (qs, docs, pool, score):
        if a.writer_input:
            size(qs, docs, score, a.name, a.writer_input)
        else:
            compare(qs, docs, score, a.name, pool if a.scan else None)
