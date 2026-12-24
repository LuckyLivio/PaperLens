"""Verify exact vote and quantity recovery on paired workbench publications."""

import argparse
import json
from collections import Counter

from scripts.compare40 import compare
from scripts.verify_byline40 import _load


def audit(before, after):
    result = compare(before, after)
    base, left = _load(before)
    rev, right = _load(after)
    if (base, rev) != ("accuracy-40i", "accuracy-40m"):
        raise ValueError("Expected I and M development results")
    counts = Counter()
    for x, y in zip(left, right, strict=True):
        if x["mapping"] != y["mapping"] or x["id"] != y["id"]:
            raise ValueError("Different paper order or identifier")
        a, b = x["audit"], y["audit"]
        plan = b["plan"].copy()
        if not plan.pop("witness40", False):
            raise ValueError("Missing witness flag")
        counts["questions"] += 1
        counts["same_plan"] += a["plan"] == plan
        counts["same_selected"] += a["rank"]["selected"] == b["rank"]["selected"]
        counts["same_initial"] += a["initial_context"] == b["initial_context"]
        counts["same_draft_input"] += a["draft_context"] == b["draft_context"]
        counts["same_draft"] += a["draft"] == b["draft"]
        counts["same_votes"] += a["review"]["votes"] == b["review"]["votes"]
        original = b["review"]["original"]
        published = {r["id"] for r in y["insights"] if r["status"] == "supported"}
        previous = {r["id"] for r in x["insights"] if r["status"] == "supported"}
        counts["lost_publications"] += len(previous - published)
        for name, test in (
            ("echo", lambda r: r.get("review_binding") == "exact_statement"),
            ("count", lambda r: r.get("checks", {}).get("count_witness")),
        ):
            touched = {r["id"] for r in original if test(r)}
            counts[name + "_questions"] += bool(touched)
            counts[name + "_claims"] += len(touched)
            counts[name + "_newly_published"] += len((touched & published) - previous)
    return dict(counts) | {"both": result["total"]["both"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
