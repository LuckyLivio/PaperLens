"""Recheck a locked set of drafts, preserving both sides of every edit."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from time import perf_counter

from .dev_evidence import Corpus, activate, choose
from .ledger import experiment, read, sha
from .read_trial import file, revision


def recheck(args):
    activate("dev")
    from research import strong_runtime as rt
    from research.accuracy import claims, context, reader, verify
    from research.accuracy.retrieval import primary
    from research.accuracy.runtime import GEMMA, GPT, SEED, worker
    from scripts import agent_nli, fetch_accuracy

    model = GEMMA if args.model == "gemma" else GPT
    effort = "off" if model == GEMMA else args.model
    data = Corpus(args.views)
    src = file(args.drafts)
    inputs = read(src)
    prompts = {r["id"]: r for r in choose("all")}
    cfg = {
        "input": sha(src),
        "views": data.digest,
        "role": "development",
        "seed": SEED,
        "temperature": 0,
        "models": [agent_nli.NAME, fetch_accuracy.MODELS["xnli"][0]]
        if args.nli
        else [model, effort],
        "version": revision(
            [
                "verify",
                "claims",
                "context",
                "entailment",
                "requests",
                "reader",
                "runtime",
            ]
        ),
        "settings": {k: v for k, v in vars(args).items() if k not in {"tag", "resume"}},
        "runner": sha(__file__),
    }
    with (
        experiment(args.tag, [i["id"] for i in inputs], cfg, resume=args.resume) as (
            n,
            save,
        ),
        nullcontext() if args.nli else worker(model, args.context, effort) as client,
    ):
        for row in inputs[n:]:
            at = 0 if not client else len(client.calls)
            t = perf_counter()
            q = prompts[row["id"]]
            papers, rows, mapping = data.flattened(q)
            if q["topic"] != row["topic"] or row["mapping"] != mapping:
                raise ValueError("Changed scope")
            lookup = {r["id"]: r for r in rows}
            cards = [lookup[eid] for eid in row.get("context", [])]
            original = row.get("insights", [])
            selected = [i for i in original if i["origin"] == "model"]
            fixed = [i for i in original if i["origin"] != "model"]
            record = {
                k: row.get(k)
                for k in ("id", "topic", "mapping", "context", "error", "warnings")
            }
            record["previous_seconds"] = row["seconds"] + row.get("previous_seconds", 0)
            if args.nli:
                lookup.update({e["id"]: e for e in row.get("evidence", [])})
                out = verify.nli(selected, lookup, papers)
                if args.nli == "only":
                    audited = [
                        claims.verdict(
                            i,
                            "SUPPORTED" if i["nli"] >= 0.65 else "INSUFFICIENT",
                            "独立 NLI 对照",
                        )
                        for i in out
                    ]
                else:
                    audited = [verify.hybrid(i) for i in out]
            else:
                ctx = context.Context(papers, cards, primary(q["topic"]))
                checked = verify.inspect(
                    client, ctx, selected, batch=args.batch, repair=not args.no_repair
                )
                audited = checked.pop("items")
                record.update(checked)
                record["warnings"] = row.get("warnings", []) + checked["warnings"]
                lookup.update({e["id"]: e for e in row.get("evidence", [])})
            published = (
                [x for x in fixed if x["origin"] != "gap"]
                + audited
                + [x for x in fixed if x["origin"] == "gap"]
            )
            record.update(
                insights=published,
                evidence=reader.cited(published, lookup.values()),
                calls=[] if not client else client.calls[at:],
                seconds=round(perf_counter() - t, 5),
                device_MiB=rt.vram()[0],
            )
            save(record)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("drafts")
    p.add_argument("--views", default="26-PDF02")
    p.add_argument("--nli", choices=["only", "hybrid"])
    p.add_argument("--batch", type=int, default=5)
    p.add_argument("--no-repair", action="store_true")
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--model", choices=["gemma", "low", "medium"], default="gemma")
    p.add_argument("--resume", action="store_true")
    recheck(p.parse_args())
