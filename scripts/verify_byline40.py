"""Audit the reading-only author ablation using two full development publications."""

from __future__ import annotations

import argparse
import json
from collections import Counter

from eval26 import ledger
from scripts.compare40 import compare
from scripts.eval40 import HOME


def _load(tag):
    archive = HOME / "runs" / (tag + ".jsonl.gz")
    scores = json.loads((ledger.ROOT / "eval40" / (tag + ".json")).read_bytes())
    if ledger.sha(archive) != scores["summary"]["archive_sha256"]:
        raise ValueError("Publication differs from the reviewed run")
    return scores["policy"]["revision"], ledger.read(archive)


def audit(before, after):
    pairs = compare(before, after)
    base, old = _load(before)
    version, new = _load(after)
    if (base, version) != ("accuracy-40i", "accuracy-40l"):
        raise ValueError("Expected an I to L pair")
    counts = Counter()
    for a, b in zip(old, new, strict=True):
        if a["id"] != b["id"] or a["mapping"] != b["mapping"]:
            raise ValueError("Different question or paper order")
        counts["questions"] += 1
        x, y = a["audit"], b["audit"]
        plan = y["plan"].copy()
        labels = plan.pop("bylines40", {})
        counts["labeled"] += bool(labels)
        counts["same_plan"] += x["plan"] == plan
        counts["same_cross_pairs"] += (
            x["rank"]["versions"]["cross_inputs_sha256"]
            == y["rank"]["versions"]["cross_inputs_sha256"]
        )
        counts["same_selected"] += x["rank"]["selected"] == y["rank"]["selected"]
        counts["same_initial"] += x["initial_context"] == y["initial_context"]
        counts["same_draft_input"] += x["draft_context"] == y["draft_context"]
    return dict(counts) | {"both": pairs["total"]["both"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
