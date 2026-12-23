"""Paired development-only attribution checks, with one optional local review per passage."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from eval22.sealed import build_pool
from research import (
    compose25,
    referee25,
    semantics,
    slots,
    strong_answer,
    strong_read,
    strong_verify,
)
from research import strong_runtime as rt
from research.ranking import gpu
from scripts.agent_nli import NAME

from .corpus import BASE, OUT, rows
from .dev.build import digest, encode

QUESTION = "Does this paper's cited passage support the proposed statement?"
DEV = BASE / "dev"
STATES = ("supported", "insufficient", "conflict")


def prepare():
    labels = rows(DEV / "pairs.jsonl")
    papers = DEV / "papers.jsonl"
    audit = json.loads((DEV / "pair-locators.json").read_text(encoding="utf8"))
    if (
        digest(encode(labels)) != audit["pairs_sha256"]
        or digest(papers.read_bytes().replace(b"\r\n", b"\n")) != audit["papers_sha256"]
        or len(labels) != 2 * len(audit["locations"])
    ):
        raise ValueError("Development labels or sources changed. Check the locator audit.")
    docs, pool = build_pool(papers)
    by_paper = defaultdict(list)
    for card in pool:
        by_paper[card["paper_id"]].append(card)
    plan = slots.plan(QUESTION)
    cards, items = [], []
    for i, loc in enumerate(audit["locations"]):
        pid, block = loc["paper_id"], loc["block"]
        card = by_paper[pid][block]
        pair = labels[2 * i : 2 * i + 2]
        if (
            loc["lines"] != [2 * i + 1, 2 * i + 2]
            or card["page"] != loc["page"]
            or digest(card["text"].encode()) != loc["premise_sha256"]
            or any((r["paper_id"], r["block"]) != (pid, block) for r in pair)
        ):
            raise ValueError(f"Bad premise for pair {i + 1}")
        text = "\n".join("[E1] " + r["claim"] for r in pair)
        parsed, gaps, invalid = strong_answer.parse(text, [card], docs, plan, model="dev-claim")
        if gaps or invalid or [x["text"] for x in parsed] != [r["claim"] for r in pair]:
            raise ValueError(f"Could not parse pair {i + 1} intact")
        # Test semantic acceptance even for an exact substring. Never substitute an excerpt.
        items.extend(x | {"origin": "model"} for x in parsed)
        cards.append(card)
    if len({x["id"] for x in items}) != len(labels):
        raise ValueError("Duplicate claim identity")
    return audit, labels, docs, cards, items


def review_pairs(docs, cards, items):
    votes, logs = {}, []
    with gpu:
        rt.release()
        with rt.server() as client:
            for i, card in enumerate(cards):
                pair = items[2 * i : 2 * i + 2]
                meter = compose25.Meter(client)
                meter.name = "同源断言复读"
                meter.paper_ids = [card["paper_id"]]
                start = perf_counter()
                try:
                    decisions, _ = strong_read.review(meter, QUESTION, pair, docs, [card])
                except ValueError:
                    # No usable final channel. Both arms get the same absent decisions.
                    decisions = {}
                votes.update(decisions)
                logs.append(
                    dict(
                        pair=i + 1,
                        seconds=perf_counter() - start,
                        usage=meter.summary(),
                        missing=[x["id"] for x in pair if x["id"] not in decisions],
                    )
                )
        # server() has stopped the 20B worker before independent NLI starts.
        rt.release()
    return votes, logs


def summarize(results, arm):
    matrix = {a: {b: 0 for b in STATES} for a in STATES}
    false_accept, false_reject, missing = [], [], []
    correct_pairs = Counter()
    for row in results:
        expected, observed = row["expected"], row[arm]["status"]
        matrix[expected][observed] += 1
        if row[arm]["reason"] == "未完成独立语义检查":
            missing.append(row["line"])
        if expected == "supported" and observed != "supported":
            false_reject.append(row["line"])
        elif expected != "supported" and observed == "supported":
            false_accept.append(row["line"])
        else:
            correct_pairs[row["pair"]] += 1
    return dict(
        n=len(results),
        n_supported=sum(matrix["supported"].values()),
        exact=sum(matrix[k][k] for k in STATES),
        by_expected_then_observed=matrix,
        false_accept=false_accept,
        false_reject=false_reject,
        binary_correct=len(results) - len(false_accept) - len(false_reject),
        pairs=len(results) // 2,
        both_binary_correct=sum(c == 2 for c in correct_pairs.values()),
        missing_nli=missing,
    )


def evaluate(editor=False):
    audit, labels, docs, cards, items = prepare()
    code = {
        module.__name__: digest(Path(module.__file__).read_text(encoding="utf8").encode())
        for module in (strong_answer, strong_read, compose25, rt, semantics, strong_verify, referee25)
    }
    start = perf_counter()
    votes, logs = review_pairs(docs, cards, items) if editor else (None, [])
    results = [
        label
        | dict(
            line=i + 1,
            pair=i // 2 + 1,
            claim_id=x["id"],
            evidence_id=x["evidence_ids"][0],
            editor=(votes or {}).get(x["id"]),
        )
        for i, (label, x) in enumerate(zip(labels, items, strict=True))
    ]
    stats = {}
    for name, verify, options in (
        ("v24", strong_verify.verify, {}),
        ("v25", referee25.verify, {"extract": False}),
    ):
        t = perf_counter()
        checked = verify(items, cards, docs, votes, **options)
        seconds = perf_counter() - t
        for row, x in zip(results, checked, strict=True):
            if x["id"] != row["claim_id"] or x["origin"] != "model" or x["text"] != row["claim"]:
                raise ValueError("A verifier changed the proposed claim")
            row[name] = {
                k: x[k]
                for k in (
                    "status",
                    "reason",
                    "locator",
                    "passages",
                    "nli",
                    "contradiction",
                    "term_overlap",
                    "first_verdict",
                    "local_nli",
                    "local_contradiction",
                )
                if k in x
            }
        stats[name] = summarize(results, name) | dict(batch_seconds=seconds)
    return dict(
        split="dev",
        question=QUESTION,
        labels="AI-assisted development annotations",
        source_sha256=code,
        nli_model=NAME,
        editor_model=rt.MODEL if editor else None,
        timings="v24 includes initial NLI load; v25 reuses the same loaded weights",
        seconds=perf_counter() - start,
        summary=stats,
        audit=audit,
        papers=docs,
        evidence=cards,
        review=logs,
        results=results,
    )


def run(tag, editor=False):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", tag):
        raise ValueError("Invalid output tag")
    path = OUT / f"{tag}-pairs.json"
    if path.exists():
        raise FileExistsError(path)
    report = evaluate(editor)
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    with path.open("x", encoding="utf8", newline="\n") as f:
        f.write(payload + "\n")
    print(path, json.dumps(report["summary"]))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--editor", action="store_true", help="Use shared local gpt-oss votes before NLI")
    run(**vars(parser.parse_args()))
