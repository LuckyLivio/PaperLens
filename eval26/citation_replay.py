"""Rebind archived development drafts, without generation or semantic promotion."""

import argparse
from collections import Counter

from research.accuracy.context import Context
from research.accuracy.reader import parse_direct

from .dev_evidence import Corpus, choose
from .ledger import OUT, experiment, read, sha
from .read_trial import parse_direct_json, revision


def replay(source, tag):
    if source not in ("26-Q01", "26-Q03"):
        raise ValueError("Only archived development controls can be replayed")
    data = Corpus("26-PDF02")
    prompts = {q["id"]: q for q in choose("pilot")}
    path = OUT / f"{source}.jsonl.gz"
    originals = read(path)
    parser = parse_direct if source == "26-Q01" else parse_direct_json
    cfg = {
        "role": "development",
        "source": source,
        "sha": sha(path),
        "views": data.digest,
        "code": revision(["reader", "context", "claims"]),
        "runner": sha(__file__),
    }
    with experiment(tag, [r["id"] for r in originals], cfg) as (_, save):
        for row in originals:
            q = prompts[row["id"]]
            papers, cards, mapping = data.flattened(q)
            if mapping != row["mapping"] or q["topic"] != row["topic"]:
                raise ValueError("Changed question or document scope")
            ids = row.get("context", [])
            lookup = {c["id"]: c for c in cards}
            ctx = Context(papers, [lookup[i] for i in ids], {"facets": []})
            raw = row.get("raw")
            out = (
                parser(raw, q["topic"], ctx, "offline citation replay")
                if raw is not None
                else None
            )
            before = [c for c in row.get("insights", []) if c["origin"] == "model"]
            after = out["drafts"] if out else []
            old_ids = {c["id"] for c in before}
            save(
                {
                    "id": q["id"],
                    "context": ids,
                    "mapping": mapping,
                    "topic": q["topic"],
                    "before": len(before),
                    "bound": len(after),
                    "new": sum(c["id"] not in old_ids for c in after),
                    "insights": after,
                    "error": row.get("error") if out is None else None,
                    "rejections": dict(Counter(out["invalid"])) if out else {},
                }
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", choices=["26-Q01", "26-Q03"])
    p.add_argument("tag")
    args = p.parse_args()
    replay(args.source, args.tag)
