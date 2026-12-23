"""Shared PaperRank shortlist then isolated local writer and checker processes."""

import argparse
import gzip
import json
from contextlib import nullcontext
from time import perf_counter

from eval22.trial import grade
from research import compose25, engine, reading25
from research import matrix_graph as graph
from research import strong_runtime as rt
from research.strong_answer import parse
from research.strong_verify import verify, with_gaps

from .corpus import LOCAL, OUT, benchmark, inference, rows

ARMS = ["v24", "rag", "core", "anchor", "pages", "solo-pages"]


def retrieve(topic, docs, pool):
    settings = dict(
        matrix=True,
        quality=True,
        generative=True,
        online=False,
        adaptive=False,
        model=False,
        ranker="paperrank",
    )
    s = graph.initial(dict(topic=topic, papers=docs), settings)
    events = []
    for node, fn in (
        ("planner", graph.planner),
        ("retrieval", engine.retrieval),
        ("evidence_agent", lambda st: graph.evidence(st, None, pool)),
    ):
        t = perf_counter()
        s.update(fn(s))
        events.append(dict(node=node, ms=round(1000 * (perf_counter() - t), 3), detail=s["detail"]))
    return dict(
        events=events,
        slot_plan=s["slot_plan"],
        seed=s["shortlist"],
        warnings=s["warnings"],
        budget=s["budget"],
    )


def writer(base, docs, pool, client, arm):
    t = perf_counter()
    plan = base["slot_plan"]
    cards = reading25.allocate(plan, base["seed"], pool, arm)
    result = compose25.compose(client, plan, docs, cards, arm)
    usage = result["usage"]
    initial = base["budget"]
    budget = dict(
        tokens=usage["input"] + usage["output"],
        completion_tokens=usage["output"],
        max_tokens=compose25.TOTAL,
        retries=0,
        calls=initial["calls"] + usage["calls"],
        max_calls=initial["max_calls"],
    )
    seconds = perf_counter() - t + sum(x["ms"] for x in base["events"]) / 1000 + usage.get("load_seconds", 0)
    result["warnings"] += base["warnings"]
    return result | dict(
        budget=budget, slot_plan=plan, seconds=seconds, local_name=rt.MODEL, events=base["events"]
    )


def run(split, tag, kind, arms, resume):
    from .seal import check

    if split == "heldout":
        if tag != "heldout" or arms != ARMS:
            raise ValueError("Formal trial requires the entire frozen design")
        seal = check()
    else:
        seal = "dev"
    path = OUT / f"{tag}-{kind}.jsonl.gz"
    file = LOCAL / path.stem
    if path.exists() or (file.exists() and not resume):
        raise FileExistsError(path)
    questions, docs, pool = inference(split)
    if kind == "retrieve":
        arms = ["retrieve"]
    bases = {} if kind == "retrieve" else {x["id"]: x for x in rows(OUT / f"{split}-retrieve.jsonl.gz")}
    order = [(q, a) for j, q in enumerate(questions) for a in arms[j % len(arms) :] + arms[: j % len(arms)]]
    prefix = rows(file) if file.exists() else []
    for row, (q, a) in zip(prefix, order):
        if row["seal"] != seal or (row["id"], row["topic"], row["arm"]) != (q["id"], q["topic"], a):
            raise ValueError("Changed prefix")
    if len(prefix) > len(order):
        raise ValueError("Extra records")
    with (
        file.open("a" if resume else "x", encoding="utf8", newline="\n") as stream,
        nullcontext() if kind == "retrieve" else rt.server() as client,
    ):
        for j, (q, arm) in enumerate(order[len(prefix) :], len(prefix) + 1):
            if kind == "retrieve":
                record = retrieve(q["topic"], docs, pool)
            else:
                b = bases[q["id"]]
                assert b["seal"] == seal and q["topic"] == b["topic"]
                record = writer(b, docs, pool, client, arm)
            record.update(**q, seal=seal, arm=arm, device_MiB=rt.vram()[0], cold=j == len(prefix) + 1)
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=stream, flush=True)
            print(
                j,
                len(order),
                q["id"],
                arm,
                round(record.get("seconds", 0), 2),
                record["budget"]["tokens"],
                len(record["warnings"]),
                flush=True,
            )
    with gzip.open(path, "xb") as stream:
        stream.write(file.read_bytes())


def assess(row, q, docs, score, variant=None):
    from research import referee25

    start = perf_counter()
    cards = row["evidence"]
    decisions = row["usage"]["decisions"]
    items, gaps, rejected = parse(row["raw"], cards, docs, row["slot_plan"])
    before = [i | dict(status="supported") for i in items]
    arm = variant or row["arm"]
    verify_fn = verify if arm in ("v24", "rag", "old-check") else referee25.verify
    checked = verify_fn(items, cards, docs, decisions)
    shown = with_gaps(q["topic"], checked, gaps) if checked or gaps else []
    elapsed = perf_counter() - start
    raw = with_gaps(q["topic"], before, gaps) if before or gaps else []
    out = row | dict(
        arm=arm,
        before=score(q, cards, raw),
        insights=shown,
        rejected=rejected,
        seconds=row["seconds"] + elapsed,
        verification_seconds=elapsed,
    )
    return grade(q, out, score)


def screen(split, tag, dest):
    from .seal import PRIMARY, check

    formal = split == "heldout"
    if formal:
        if tag != split or dest != split:
            raise ValueError("Wrong destination")
        seal = check()
    path = OUT / f"{dest}.jsonl.gz"
    if path.exists():
        raise FileExistsError(path)
    qs, docs, _ = inference(split)
    raw = rows(OUT / f"{tag}-writer.jsonl.gz")
    variants = [(r["id"], r["arm"]) for r in raw]
    if formal:
        assert len(set(variants)) == len(variants) == len(ARMS) * len(qs)
        assert set(variants) == {(q["id"], a) for q in qs for a in ARMS}
    reference = (
        PRIMARY
        if formal
        else next(
            (
                k
                for k in ("layer", "brief", "short", "joint", "edit", "classic", "anchor", "pages")
                if any(a == k for _, a in variants)
            ),
            PRIMARY,
        )
    )
    with benchmark(split) as (qs, score):
        by_id = {q["id"]: q for q in qs}
        data = []
        for row in raw:
            q = by_id[row["id"]]
            assert row["topic"] == q["topic"] and (not formal or row["seal"] == seal)
            data.append(assess(row, q, docs, score))
            if row["arm"] == reference:
                data.append(assess(row, q, docs, score, "old-check"))
    with gzip.open(path, "xt", encoding="utf8", newline="\n") as stream:
        for r in data:
            print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=stream)
    for a in dict.fromkeys(r["arm"] for r in data):
        subset = [r for r in data if r["arm"] == a]
        print(
            a,
            len(subset),
            "completion:grounded",
            *[
                str(sum(r[m]["complete"] for r in subset))
                + ":"
                + str(sum(r[m]["counts"]["grounded"] for r in subset))
                for m in ("before", "metrics", "model_score")
            ],
            sum(x["budget"]["tokens"] for x in subset),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "heldout"])
    parser.add_argument("kind", choices=["retrieve", "writer", "screen"])
    parser.add_argument("--tag")
    parser.add_argument("--dest")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=ARMS
        + ["layer", "flat", "plain", "joint", "brief", "short", "base", "edit", "draft", "classic", "solo"],
        default=ARMS,
    )
    a = parser.parse_args()
    tag = a.tag or a.split
    if a.split == "dev" and "heldout" in {tag.lower(), (a.dest or "").lower()}:
        parser.error("Cannot reserve a formal artifact for development")
    if not tag.isalnum() or (a.dest and not a.dest.isalnum()):
        parser.error("invalid label")
    if a.kind == "screen":
        screen(a.split, tag, a.dest or tag)
    else:
        run(a.split, tag, a.kind, a.arms, a.resume)
