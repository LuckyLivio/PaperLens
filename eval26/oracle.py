"""Historical diagnostics only. Gold prose, aliases and labels are never sent to generation."""

from __future__ import annotations

import argparse
import hashlib
import re
from time import perf_counter

from eval25.corpus import OUT as HISTORY
from eval25.corpus import benchmark
from eval25.trial import assess
from research import compose25, reading25, strong_answer
from research import strong_runtime as rt

from .anchors import api
from .ledger import OUT, ROOT, experiment, read, sha

SOURCE = HISTORY / "heldout-retrieve.jsonl.gz"
ARMS = {"A": "evidence", "B": "retrieval", "C": "context", "K": "replay25"}


def config(arm):
    return {
        "arm": arm,
        "role": "diagnosis",
        "data": sha(SOURCE),
        "locators": sha(api.HIST / "locators.jsonl"),
        "model": rt.MODEL,
        "gguf": "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
        "runtime": "llama.cpp b13656 CUDA 13.5",
        "context": rt.CTX,
        "effort": "low",
        "seed": 240,
        "temperature": 0,
        "prompt": "2.5 core",
        "checker": "referee25",
        "output_limit": 5120,
        "retrieval": ARMS[arm],
        "prompt_hash": sha(ROOT / "research/strong_answer.py"),
    }


def documents():
    sources = api.sealed_rows("papers.jsonl")
    return [{"id": p["id"], "title": p["title"]} for p in sources]


def writer(arm, tag, resume=False):
    docs = documents()
    pool = list(api._pool().values())
    bases = [b for b in read(SOURCE) if api.cards(b["id"])]
    assert len(bases) == 56
    retrieval = {}
    if arm == "B":
        retrieval = {r["id"]: r["oracle_seed"] for r in read(OUT / "26-R01.jsonl.gz")}
    with (
        experiment(tag, [b["id"] for b in bases], config(arm), resume=resume) as (
            n,
            save,
        ),
        rt.server() as client,
    ):
        for b in bases[n:]:
            start = perf_counter()
            qid, plan = b["id"], b["slot_plan"]
            assert b["topic"] == plan["question"]
            cards = (
                reading25.allocate(plan, b["seed"], pool, "core")
                if arm == "K"
                else api.cards(qid, ARMS[arm])
            )
            if arm == "B":
                lookup = {x["id"]: x for x in pool}
                seed = [lookup[eid] for eid in retrieval[qid]]
                cards = reading25.allocate(plan, seed, pool, "core")
            inputs = cards
            if arm == "C":
                inputs = api.rendered(qid)
                assert [e["id"] for e in inputs] == [e["id"] for e in cards]
            answer = compose25.compose(client, plan, docs, inputs, "core")
            if arm == "K":
                prompt = strong_answer.messages(b["topic"], docs, answer["evidence"])
                rendered = client.post(
                    "/apply-template", {"messages": prompt, "reasoning_effort": "low"}
                )["prompt"]
                answer["template_digest"] = hashlib.sha256(
                    rendered.encode()
                ).hexdigest()
                answer["calendar"] = re.findall(
                    r"Current date: (\d{4}-\d{2}-\d{2})", rendered[:500]
                )
            if arm == "C":
                # Transcribed table rows are a view. Score against the unmodified PDF blocks.
                answer["rendered"] = answer["evidence"]
                answer["evidence"] = cards[: len(answer["evidence"])]
            for x, y in zip(answer["evidence"], cards):
                assert x == y
            usage = answer["usage"]
            save(
                answer
                | {
                    "id": qid,
                    "topic": b["topic"],
                    "slot_plan": plan,
                    "arm": arm,
                    "local_name": rt.MODEL,
                    "budget": {
                        "tokens": usage["input"] + usage["output"],
                        "calls": usage["calls"],
                    },
                    "seconds": perf_counter() - start + usage.get("load_seconds", 0),
                    "device_MiB": rt.vram()[0],
                }
            )


def screen(tag, resume=False):
    """Only this separate, post-generation stage reads the question annotations."""
    from .ledger import event

    data = read(OUT / (tag + ".jsonl.gz"))
    docs = documents()
    with benchmark("heldout") as (qs, score):
        qs = {q["id"]: q for q in qs if q["refs"]}
        assert list(qs) == [r["id"] for r in data]
        with experiment(
            tag + "-check",
            qs,
            {
                "source": sha(OUT / (tag + ".jsonl.gz")),
                "checker": "referee25",
                "nli": "cross-encoder/nli-deberta-v3-small@fa28048",
            },
            resume=resume,
        ) as (n, save):
            for row in data[n:]:
                q = qs[row["id"]]
                assessed = assess(row, q, docs, score)
                visible = [
                    i
                    for i in assessed["insights"]
                    if i["status"] == "supported" or i["origin"] == "gap"
                ]
                assessed["published"] = score(q, row["evidence"], visible)
                assessed["device_MiB"] = rt.vram()[0]
                save(assessed)
        judged = read(OUT / (tag + "-check.jsonl.gz"))
        results = {
            scope: {
                "complete": sum(r[scope]["complete"] for r in judged),
                "cited": sum(r[scope]["counts"]["grounded"] for r in judged),
                "retrieved": sum(r[scope]["counts"]["retrieved"] for r in judged),
            }
            for scope in ("before", "metrics", "published")
        }
        event(
            tag,
            "scored",
            questions=len(qs),
            refs=sum(len(q["refs"]) for q in qs.values()),
            results=results,
        )
        print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tag")
    args = parser.parse_args()
    tag = args.tag or "26-O" + args.arm
    if args.screen:
        screen(tag, args.resume)
    else:
        writer(args.arm, tag, args.resume)
