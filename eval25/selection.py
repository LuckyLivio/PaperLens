"""Tabulate development outcomes only. Never read held-out artifacts here."""

import csv

from .corpus import OUT, benchmark, rows
from .report import published


def run():
    with benchmark("dev") as (qs, score):
        for file in ("dev", "second", "third", "fourth", "fifth", "sixth", "corrected"):
            data = rows(OUT / (file + ".jsonl.gz"))
            rows_out = published(data, qs, score)
            for arm in dict.fromkeys(r["arm"] for r in data):
                subset = [r for r in data if r["arm"] == arm]

                def aggregate(origin):
                    return next(
                        x
                        for x in rows_out
                        if x["kind"] == "all" and x["arm"] == arm and x["origin"] == origin
                    )

                all_rows = aggregate("any")
                yield dict(
                    trial=file,
                    mode=arm,
                    questions=len(subset),
                    complete=sum(r["metrics"]["complete"] for r in subset),
                    before=sum(r["before"]["counts"]["grounded"] for r in subset),
                    final=sum(r["metrics"]["counts"]["grounded"] for r in subset),
                    **{
                        k: all_rows[k]
                        for k in (
                            "refs",
                            "retrieved",
                            "grounded",
                            "asserted",
                            "relevant",
                            "supported",
                            "empty",
                        )
                    },
                    generated=aggregate("model")["grounded"],
                    excerpts=aggregate("extract")["grounded"],
                    tokens=sum(r["budget"]["tokens"] for r in subset),
                    caps=sum(r["usage"]["finish"] == "length" for r in subset),
                    drafts=sum(len(r["source_drafts"]) for r in subset),
                )


if __name__ == "__main__":
    outputs = list(run())
    with (OUT / "development.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(outputs[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(outputs)
    print("Development only.", len(outputs), "rows")
