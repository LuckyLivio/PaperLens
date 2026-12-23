"""Same-source local verification of old/new citation parsing, without repair."""

import argparse
from time import perf_counter

from .dev_evidence import Corpus, activate, choose
from .ledger import OUT, experiment, read, sha
from .read_trial import parse_direct_json, revision


def run(tag, source):
    activate("dev")
    from research.accuracy import context, reader, verify
    from research.accuracy.retrieval import primary
    from research.accuracy.runtime import GEMMA, SEED, worker

    path = OUT / f"{source}.jsonl.gz"
    originals = read(path)
    data = Corpus("26-PDF02")
    prompts = {q["id"]: q for q in choose("pilot")}
    cfg = {
        "role": "development",
        "input": sha(path),
        "views": data.digest,
        "model": GEMMA,
        "seed": SEED,
        "effort": "off",
        "repair": False,
        "code": revision(["verify", "reader", "context", "claims", "runtime"]),
        "runner": sha(__file__),
    }
    keys = [r["id"] + ":" + arm for r in originals for arm in ("old", "new")]
    with experiment(tag, keys, cfg) as (_, save), worker(GEMMA, 16384, "off") as client:
        for row in originals:
            qid, topic = row["id"], row["topic"]
            q = prompts[qid]
            papers, cards, mapping = data.flattened(q)
            if q["topic"] != topic or mapping != row["mapping"]:
                raise ValueError("Input scope changed")
            by_id = {c["id"]: c for c in cards}
            ctx = context.Context(
                papers, [by_id[i] for i in row.get("context", [])], primary(topic)
            )
            raw = row.get("raw")
            parser = reader.parse_direct if source == "26-Q01" else parse_direct_json
            parsed = parser(raw, topic, ctx, client.name) if raw is not None else None
            for arm in ("old", "new"):
                start = perf_counter()
                before = len(client.calls)
                items = (
                    row.get("insights", [])
                    if arm == "old"
                    else (parsed["drafts"] + parsed["gaps"] if parsed else [])
                )
                drafts = [x for x in items if x["origin"] == "model"]
                gaps = [x for x in items if x["origin"] == "gap"]
                result = (
                    verify.inspect(client, ctx, drafts, repair=False)
                    if drafts
                    else {"items": [], "warnings": []}
                )
                checked = result.pop("items") + gaps
                save(
                    {
                        "id": qid + ":" + arm,
                        "question_id": qid,
                        "arm": arm,
                        "topic": topic,
                        "mapping": mapping,
                        "context": row.get("context", []),
                        "insights": checked,
                        "evidence": reader.cited(checked, ctx.cards),
                        "error": ("empty" if raw is not None else row.get("error"))
                        if not items
                        else None,
                        "seconds": perf_counter() - start,
                        "calls": client.calls[before:],
                        **result,
                    }
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("source", choices=["26-Q01", "26-Q03"])
    args = p.parse_args()
    run(args.tag, args.source)
