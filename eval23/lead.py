import json

from eval22.sealed import records

from .brief_ablation import compose
from .corpus import OUT


def main():
    with (OUT / "lead.jsonl").open("x", encoding="utf8") as f:
        for row in records(OUT / "end1.jsonl"):
            b = dict(row["budget"])
            brief, w = compose(row["slot_plan"], row["insights"], row["local_name"], b, {})
            print(
                json.dumps(
                    dict(id=row["id"], brief=brief, warnings=w, tokens=b["tokens"] - row["budget"]["tokens"]),
                    ensure_ascii=False,
                ),
                file=f,
                flush=True,
            )
            print(row["id"], len(brief), [x.get("text", "—") for x in brief], flush=True)


if __name__ == "__main__":
    main()
