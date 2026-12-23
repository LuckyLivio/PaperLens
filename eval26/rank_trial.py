"""Isolated development retrieval trials. Stage frozen orders before scoring."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np

from .dev_evidence import Corpus, activate, choose
from .ledger import OUT, ROOT, event, experiment, read, sha


def config(views, options):
    return {
        "views": views.tag,
        "digest": views.digest,
        "role": "development",
        "seed": 240,
        "limits": {"cross": 54, "per_facet": 8},
        "encoder": "Qwen3-Embedding-0.6B@97b0c614 / bf16",
        "rerank": "Qwen3-Reranker-0.6B@e61197ed / bf16",
        "training": sha(OUT / "ranking_selection.json"),
        "code": {
            n: sha(ROOT / ("research/accuracy/" + n + ".py"))
            for n in ("retrieval", "requests")
        },
        "options": options,
    }


def generate(args):
    activate("dev")
    import torch

    from research import strong_runtime as rt
    from research.accuracy import requests as tasks
    from research.accuracy import retrieval as search

    torch.set_num_threads(1)
    data = Corpus(args.views)
    raw = choose(args.suite)
    options = {
        "suite": args.suite,
        "plan": args.plan,
        "head": args.head,
        "cross": not args.no_cross,
        "semantic": not args.lex_only,
    }
    cfg = config(data, options)
    plans = {}
    if args.plan not in ("plain", "split"):
        path = OUT / (args.plan + ".jsonl.gz")
        cfg["plan_digest"] = sha(path)
        plans = {q["id"]: q["plan"] for q in read(path)}
    with experiment(args.tag, [q["id"] for q in raw], cfg, resume=args.resume) as (
        n,
        save,
    ):
        index = None
        group = None
        for q in raw[n:]:
            start = perf_counter()
            docs, groups, mapping = data.group(q)
            encoded = tuple(groups)
            if group != encoded:
                group = encoded
                index = search.Index(docs, groups)
            plan = (
                plans[q["id"]]
                if plans
                else tasks.automatic(q["topic"], docs)
                if args.plan == "split"
                else search.primary(q["topic"])
            )
            order = index.search(
                plan,
                cross=not args.no_cross,
                ranker=args.head,
                semantic=not args.lex_only,
            )
            ids = {e["id"]: i for i, e in enumerate(order.rows)}
            if len(ids) != len(order.rows):
                raise ValueError("Repeated identifier")
            save(
                {
                    "id": q["id"],
                    "plan": plan,
                    "mapping": mapping,
                    "views": args.views,
                    "orders": {k: list(map(int, v)) for k, v in order.orders.items()},
                    "chosen": [ids[e["id"]] for e in order.choose()],
                    "scores": [
                        [int(i), round(float(order.scores["reranked"][i]), 6)]
                        for i in order.orders["reranked"]
                    ],
                    "versions": order.provenance,
                    "encoder": index.model.timing(),
                    "n": len(ids),
                    "seconds": round(perf_counter() - start, 5),
                    "device_MiB": rt.vram()[0],
                }
            )


def recall_metrics(targets, order, *, n):
    """Target recall counts references, while MRR and DCG use unique evidence cards."""
    relevant = {i for i, r in enumerate(targets) if r}
    ranks = {}
    rr = 0
    dcg = 0.0
    for rank, i in enumerate(order, 1):
        if i in relevant:
            rr = rr or 1.0 / rank
            if rank <= 10:
                dcg += 1.0 / np.log2(rank + 1)
            for ref in targets[i]:
                ranks.setdefault(ref, rank)
    ideal = sum(1 / np.log2(i + 2) for i in range(min(10, len(relevant))))
    return {
        "mrr": rr,
        "ndcg10": float(dcg / ideal) if ideal else 0.0,
        **{f"r{k}": sum(v <= k for v in ranks.values()) / n for k in (5, 10, 20)},
        "facts": len(ranks),
        "complete": int(len(ranks) == n),
        "ranks": [ranks.get(j) for j in range(n)],
    }


def score(tags, suffix="ranking"):
    from .development_scores import score_engine, scoring_version

    engine = score_engine()
    data_cache = {}
    match_cache = {}
    for tag in tags:
        results = []
        for row in read(OUT / f"{tag}.jsonl.gz"):
            name = row["views"]
            if name not in data_cache:
                data_cache[name] = Corpus(name)
            q = engine.questions[row["id"]]
            n = len(q["refs"])
            if not n:
                continue
            _, rows, mapping = data_cache[name].flattened(q)
            if row["mapping"] != mapping or len(rows) != row["n"]:
                raise ValueError("Native candidate pool changed")
            if (q["id"], name) not in match_cache:
                lookup = engine.targets(q["id"], rows, mapping)
                match_cache[q["id"], name] = [lookup[e["id"]] for e in rows]
            labels = match_cache[q["id"], name]
            for arm, order in (row["orders"] | {"selected": row["chosen"]}).items():
                results.append(
                    {
                        "id": row["id"],
                        "kind": q["kind"],
                        "refs": n,
                        "arm": arm,
                        **recall_metrics(labels, order, n=n),
                    }
                )
        totals = {}
        for arm in dict.fromkeys(r["arm"] for r in results):
            subset = [r for r in results if r["arm"] == arm]
            avg = {
                k: round(float(np.mean([r[k] for r in subset])), 6)
                for k in ("mrr", "ndcg10", "r5", "r10", "r20")
            }
            counts = {
                k: sum(r[k] for r in subset) for k in ("refs", "facts", "complete")
            }
            totals[arm] = {"n": len(subset), **avg, **counts}
            print(tag, arm, *avg.values(), counts["facts"], counts["complete"])
        payload = {"code": scoring_version(), "summary": totals, "rows": results}
        path = OUT / f"{tag}-{suffix}.json"
        if path.exists():
            if json.loads(path.read_bytes()) != payload:
                raise ValueError("Scores changed. Specify a new suffix.")
        else:
            path.write_text(
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
                encoding="utf8",
                newline="\n",
            )
            event(tag, "scored", metrics=totals, sha=sha(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--score", action="store_true")
    p.add_argument("--views", default="26-PDF02")
    p.add_argument("--suite", default="all")
    p.add_argument("--plan", default="plain")
    p.add_argument("--head", default="rank26", choices=["rank26", "v2b", "dense"])
    p.add_argument("--no-cross", action="store_true")
    p.add_argument("--lex-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--suffix", default="ranking")
    args = p.parse_args()
    if args.score:
        score(args.tag.split(","), args.suffix)
    else:
        generate(args)
