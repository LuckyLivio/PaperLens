"""Development-only coverage diagnostics, no generation or held-out inputs."""

import json

from research import context25
from research import reading25 as rd

from .corpus import OUT, benchmark, inference, rows


def main():
    base = rows(OUT / "dev-retrieve.jsonl.gz")
    _, docs, pool = inference("dev")
    with benchmark("dev") as (qs, score):
        records = []
        for q, s in zip(qs, base, strict=True):
            assert q["id"] == s["id"]
            params = s["slot_plan"], s["seed"], pool
            for label, ev in [
                ("seed", s["seed"]),
                ("compact", rd.select(*params, False)),
                ("fields", rd.select(*params, True)),
                ("expand", context25.expand(*params)),
            ]:
                records.append(
                    dict(
                        id=q["id"],
                        label=label,
                        refs=len(q["refs"]),
                        **{f"r{k}": score(q, ev[:k], [])["counts"]["retrieved"] for k in [12, 24, 36, 48]},
                    )
                )
        for key in dict.fromkeys(r["label"] for r in records):
            print(key, [sum(r[f"r{k}"] for r in records if r["label"] == key) for k in [12, 24, 36, 48]])
        (OUT / "allocation.json").write_text(json.dumps(records, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    main()
