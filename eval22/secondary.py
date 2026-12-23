"""Additional descriptive paired checks. No influence on model, selection, or primary scoring."""

import csv
import json

from .report import paired
from .sealed import OUT


def main():
    for split in ("heldout", "regression"):
        folder = OUT / split
        with (folder / "samples.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))

        def side(arm, metric):
            return {
                r["id"]: {"cluster": r["cluster"], metric: float(r[metric]) if r[metric] else None}
                for r in rows
                if r["arm"] == arm
            }

        result = [
            paired(side("fixed", key), side("v21", key), key)
            for key in ("recall_at_10", "answerable_complete", "conflict_detected", "correct_refusal")
        ]
        (folder / "secondary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
