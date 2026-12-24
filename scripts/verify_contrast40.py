"""Verify published contrast operands against the stored development bindings."""

import argparse
import json
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal

from scripts.compare40 import compare
from scripts.verify_byline40 import _load


def verify(claim):
    calc = claim["calculation"]
    link = calc["binding"]
    if "baseline_table" in link:
        kind = "reference_table"
    elif "condition" in link and "measure" in link:
        kind = "percent_columns"
    else:
        return None
    values = []
    for source, operand, ref in zip(
        calc["inputs"], link["operands"], claim["bindings"], strict=True
    ):
        (cell,) = ref["cells"]
        x = Decimal(source["value"])
        if (
            source["paper_id"] != ref["paper_id"]
            or source["source"] != ref["evidence_id"]
            or operand["page"] != ref["page"]
            or operand["table"] != ref["table"]
            or operand["cell_id"] != cell["cell_id"]
            or operand["unit"] != source["unit"]
            or x != Decimal(cell["value"].strip().rstrip("%"))
            or any(
                len(cell.get(key, ())) != 4
                for key in ("bbox", "row_bbox", "column_bbox")
            )
        ):
            raise ValueError("Published input differs from its bound table cell")
        values.append(x)
    a, b = values
    left, right = link["operands"]
    if left["cell_id"] == right["cell_id"] or left["row"] != right["row"]:
        raise ValueError("Expected two distinct cells on the same row label")
    if kind == "reference_table":
        if (
            left["column"] != right["column"]
            or left["table"] == right["table"]
            or link["baseline_table"] != right["table"]
            or left["unit"] != right["unit"]
            or calc["op"] not in ("relative_change", "relative_improvement")
            or calc["unit"] != "%"
            or b <= 0
        ):
            raise ValueError("Inconsistent reference table")
        answer = (a - b) * Decimal(100) / b
    else:
        if (
            left["table"] != right["table"]
            or left["column"] == right["column"]
            or not left["unit"] == right["unit"] == "%"
            or calc["op"] not in ("percentage_points", "subtract")
            or calc["unit"] != "pp"
        ):
            raise ValueError("Inconsistent percentage columns")
        answer = a - b
    digits = calc["digits"]
    rounded = answer.quantize(
        Decimal(1).scaleb(-digits if digits is not None else -12),
        rounding=ROUND_HALF_UP,
    )
    if rounded != Decimal(calc["result"]):
        raise ValueError("Published calculation differs from its input cells")
    return kind


def audit(before, after):
    comparison = compare(before, after)
    base, old = _load(before)
    revision, new = _load(after)
    if (base, revision) not in (
        ("accuracy-40i", "accuracy-40n"),
        ("accuracy-40k", "accuracy-40n"),
        ("accuracy-40n", "accuracy-40o"),
    ):
        raise ValueError("Expected a numeric development pair")
    counts = Counter()
    for x, y in zip(old, new, strict=True):
        if x["mapping"] != y["mapping"] or x["id"] != y["id"]:
            raise ValueError("Different question or paper order")
        counts["questions"] += 1
        for row, prefix in ((x, "before"), (y, "after")):
            for item in row["insights"]:
                if item["status"] == "supported" and item["origin"] == "calculation":
                    counts[prefix + "_calculations"] += 1
                    if kind := verify(item):
                        counts[prefix + "_" + kind] += 1
    return dict(counts) | {"both": comparison["total"]["both"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
