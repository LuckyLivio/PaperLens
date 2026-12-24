"""Export aggregate and per-item counts only, with no prompts, text, citations or labels."""

from __future__ import annotations

import argparse
import json
import re

from eval26 import ledger
from scripts.eval40 import HOME


def export(tag):
    if not re.fullmatch("26-[A-Z0-9_-]{1,24}", tag):
        raise ValueError("Invalid run name")
    source = HOME / "runs" / (tag + "-audit.json")
    audit = json.loads(source.read_bytes())
    descriptor = json.loads((ledger.LOCAL / (tag + ".json")).read_bytes())
    cfg = descriptor["config"]
    if cfg["role"] != "development" or descriptor["keys"] != [
        x["id"] for x in audit["items"]
    ]:
        raise ValueError("Only complete public development runs are exportable")
    records = []
    for x in audit["items"]:
        if not re.fullmatch(r"dev\d{2}-\d{2}", x["id"]):
            raise ValueError("Unknown question identifier")
        records.append(
            {
                "id": x["id"],
                "kind": x["kind"],
                "complete": x["complete"],
                "facts": x["facts"],
                "calculations": x["n_calc"],
                **{
                    k: len(x[k])
                    for k in (
                        "shortlist_hits",
                        "initial_context_hits",
                        "context_hits",
                        "draft_hits",
                        "lost_at_review",
                        "hits",
                        "calculation_hits",
                        "rejected",
                    )
                },
                **(
                    {"draft_context_hits": len(x["draft_context_hits"])}
                    if "draft_context_hits" in x
                    else {}
                ),
                "seconds": x["seconds"],
                "device_MiB": x["device_MiB"],
                "fallback": x["fallback"],
                "failure": bool(x["error"]),
            }
        )
    safe = {
        "run": tag,
        "policy": cfg["profile"],
        "input": cfg["input_digest"],
        "pdfs": cfg["pdfs"],
        "summary": audit["summary"],
        "records": records,
    }
    folder = ledger.ROOT / "eval40"
    folder.mkdir(exist_ok=True)
    with (folder / (tag + ".json")).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(safe, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    export(**vars(parser.parse_args()))
