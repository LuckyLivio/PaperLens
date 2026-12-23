"""Where does each of the 27 physically annotated development cells rank?"""

from __future__ import annotations

import argparse
from time import perf_counter

from .devset import PROJECT, SUPPLEMENT, activate, base_files, papers, prompts
from .ledger import OUT, ROOT, event, experiment, read, sha

LIMITS = (8, 16, 32, 64, 96, 128, 160, 240)


def run(tag, mode):
    activate("dev")
    from research.accuracy import sources, values

    docs = papers()
    raw = prompts("extra")
    cfg = {
        "mode": mode,
        "data": sha(SUPPLEMENT / "prompts.jsonl"),
        "device": "CPU",
        "limits": list(LIMITS),
        "source": {
            f.name: sha(f)
            for f in sorted((ROOT / "research/accuracy").glob("*.py"))
            if f.stem.startswith(
                ("geometry", "layout", "sources", "values", "retrieval")
            )
        },
    }
    with experiment(tag, [q["id"] for q in raw], cfg) as (_, save):
        views = {
            pid: sources.passages(PROJECT, doc)[0]
            for pid, doc in docs.items()
            if any(pid in x["paper_ids"] for x in raw)
        }
        for row in raw:
            t = perf_counter()
            group = [docs[pid] for pid in row["paper_ids"]]
            material = [e for pid in row["paper_ids"] for e in views[pid]]
            mapping = {
                p["id"]: pid for pid, p in zip(row["paper_ids"], group, strict=True)
            }
            order = values.ranking(row["topic"], group, material, mode=mode)
            positions = {e.id: j for j, e in enumerate(order, 1)}
            selected = {
                k: [positions[e.id] for e in values.select(order, k)] for k in LIMITS
            }
            visible, _book = values.display(values.select(order, 128), group)
            entries = [
                (
                    mapping[e.paper],
                    e.view["page"],
                    e.view["table_number"],
                    e.cell["bbox"],
                )
                for e in order
            ]
            save(
                {
                    "id": row["id"],
                    "order": entries,
                    "selected": selected,
                    "chars": len(visible),
                    "seconds": round(perf_counter() - t, 4),
                }
            )
    score(tag)


def score(tag):
    import pymupdf

    idx = read(SUPPLEMENT / "locators.jsonl")
    layout = {}
    for k, (p, _) in base_files().items():
        with pymupdf.open(p) as doc:
            layout[k] = [
                ((page.rect.width, page.rect.height), page.rotation_matrix)
                for page in doc
            ]
    out = []
    for row in read(OUT / f"{tag}.jsonl.gz"):
        for c in idx:
            if c["id"] != row["id"] or "cell_bbox" not in c:
                continue
            (w, h), rotate = layout[c["paper_id"]][c["page"] - 1]
            a, b, d, e = pymupdf.Rect(c["cell_bbox"]) * rotate
            x, y = (a + d) / (2 * w), (b + e) / (2 * h)
            matches = [
                j
                for j, (pid, pg, table, box) in enumerate(row["order"], 1)
                if pid == c["paper_id"]
                and pg == c["page"]
                and str(table) == str(c["table"])
                and box[0] <= x <= box[2]
                and box[1] <= y <= box[3]
            ]
            rank = min(matches) if matches else None
            out.append(
                {
                    "id": row["id"],
                    "ref": c["ref"],
                    "rank": rank,
                    "bank_chars_at_128": row["chars"],
                    **{f"top{k}": int(rank is not None and rank <= k) for k in LIMITS},
                    **{
                        f"balanced{k}": int(rank in row["selected"][str(k)])
                        for k in LIMITS
                    },
                }
            )
    assert len(out) == 27
    from .diagnosis import write_csv

    write_csv(f"{tag}-recall.csv", out)
    stats = {
        k: sum(x[k] for x in out) for k in out[0] if k.startswith(("top", "balanced"))
    }
    print(
        "misses", [(x["id"], x["ref"], x["rank"]) for x in out if not x["balanced128"]]
    )
    print("of", len(out), stats)
    event(tag, "scored", n=len(out), recall=stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument(
        "--mode", default="units", choices=["initial", "deduplicated", "units"]
    )
    args = p.parse_args()
    run(args.tag, args.mode)
