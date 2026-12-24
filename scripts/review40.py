"""Bind independent local reviews to exact development answers and export counts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re

from eval26 import ledger
from scripts.eval40 import HOME


def summarize(tag):
    if not re.fullmatch("26-DEV40-[A-Z0-9]+", tag):
        raise ValueError("Only the development cohort may be exported")
    path = HOME / "reviews" / (tag.split("-")[-1].lower() + ".jsonl")
    raw = HOME / "runs" / (tag + ".jsonl.gz")
    dest = ledger.ROOT / "eval40"
    counts = json.loads((dest / (tag + ".json")).read_bytes())
    if ledger.sha(raw) != counts["summary"]["archive_sha256"]:
        raise ValueError("The reviewed publication has changed")
    rows = []
    for r, mark, key in zip(
        ledger.read(raw), ledger.read(path), counts["records"], strict=True
    ):
        if (
            r["id"] != mark["id"]
            or mark["id"] != key["id"]
            or mark["run_id"] != r["run_id"]
            or mark["synthesis_sha256"]
            != hashlib.sha256(r["synthesis"].encode("utf8")).hexdigest()
        ):
            raise ValueError("Review belongs to another answer")
        claims = [i for i in r["insights"] if i["status"] == "supported"]
        support = 0
        for claim, v in zip(claims, mark["visible_review"], strict=True):
            if (
                v["claim_id"] != claim["id"]
                or v["citation_ids"] != claim["evidence_ids"]
                or type(v["supported"]) is not bool
                or not v["verdict"].strip()
            ):
                raise ValueError("Changed claim or missing evidence judgment")
            support += v["supported"]
        if mark["supported"] != support or mark["claims"] != len(claims):
            raise ValueError("Check independent review counts")
        rows.append(
            {
                "id": key["id"],
                "complete": int(mark["complete"]),
                "claims": len(claims),
                "supported": support,
                "false_rejections": int(mark["false_rejections"]),
                "extra_errors": len(mark["extra_errors"]),
            }
        )
    report = {
        "run": tag,
        "review_sha256": ledger.sha(path),
        "questions": len(rows),
        "totals": {k: sum(r[k] for r in rows) for k in rows[0] if k != "id"},
        "records": rows,
    }
    with (dest / (tag + "-review.json")).open("x", encoding="utf8", newline="\n") as f:
        print(json.dumps(report, indent=2), file=f)
    print(report["totals"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    summarize(**vars(parser.parse_args()))
