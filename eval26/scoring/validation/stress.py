"""Paired fault injection for the citation and answer proxies. Public development sources only."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from eval26.scoring.check_dev import scoring_inputs, source_controls
from general_eval import metrics as old
from research.accuracy.sources import measurement
from research.documents import card

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def inside(box, bounds):
    return all(bounds[i] <= (box[i] + box[i + 2]) / 2 <= bounds[i + 2] for i in (0, 1))


def separate(a, b):
    return any(a[i + 2] < b[i] or b[i + 2] < a[i] for i in (0, 1))


def page_control(t, pages):
    """Closest disjoint, substantive passage. Prefer a repeated anchor when present."""
    source = t.boxes[0]

    def distance(e):
        return sum(
            (e["bbox"][i] + e["bbox"][i + 2] - source[i] - source[i + 2]) ** 2
            for i in (0, 1)
        )

    def rank(e):
        repeated = old.has(old.norm(e["text"]), t.ref["answer"])
        return (not repeated, distance(e), e["id"])

    alternatives = [
        e
        for e in pages
        if e["kind"] == "text"
        and all(separate(e["bbox"], b) for b in t.boxes)
        and len(re.findall("[a-z]{2,}", old.norm(e["text"]))) >= 8
        and old.norm(t.ref["quote"]) not in old.norm(e["text"])
        and old.norm(e["text"]) not in old.norm(t.ref["quote"])
    ]
    return min(alternatives, key=rank, default=None)


def cell_control(t, pages):
    """Join directly by page, table number and center of the annotated PDF word."""
    cells = [
        (view, entry)
        for view in pages
        if str(view.get("table_number")) == str(t.loc["table"])
        for entry in view.get("observations", [])
    ]
    matched = [(v, c) for v, c in cells if inside(t.cell, c["bbox"])]
    if len(matched) != 1:
        raise ValueError((t.ref["paper_id"], t.ref["page"], t.cell, len(matched)))
    view, measured = matched[0]
    panel = [(v, c) for v, c in cells if v["table_id"] == view["table_id"]]
    return view, measured, panel


def num(c):
    return Decimal(c["number_text"].replace("−", "-").replace(",", ""))


def quantity(c, wrong=False):
    if wrong:
        return c["number_text"] + (" s" if c["unit"] == "GB" else " GB")
    # Preserve suffixes as printed. When units occur in headers, express them explicitly.
    return c["value"] + (" " + c["unit"] if c["unit"] not in c["value"] else "")


def statement(c, *, axes=None, wrong_unit=False):
    label = axes or c
    return f"The table reports {label['row']} under {label['column']} at {quantity(c, wrong_unit)}."


def axes_options(c, panel):
    """Generate genuine alternative cells without reference to either scoring decision."""
    sorted_panel = sorted(
        panel,
        key=lambda p: (
            abs(c["r"] - p[1]["r"]) + abs(c["c"] - p[1]["c"]),
            p[1]["r"],
            p[1]["c"],
            p[1]["cell_id"],
        ),
    )
    seen = set()
    for view, alt in sorted_panel:
        if (
            c["r"] != alt["r"]
            and c["c"] == alt["c"]
            and c["column"] == alt["column"]
            and c["row"] != alt["row"]
        ):
            axis = "row"
        elif (
            c["r"] == alt["r"]
            and c["c"] != alt["c"]
            and c["row"] == alt["row"]
            and c["column"] != alt["column"]
        ):
            axis = "column"
        else:
            continue
        same_unit = c["unit"] == alt["unit"]
        if axis == "row" and same_unit and num(alt) == num(c):
            # Include every collision. These are not independent observations.
            yield "same_value_wrong_row", view, alt
        if axis == "column" and "citation" not in seen:
            # Citation error alone. The target remains printed in the cited row.
            yield "other_column_cited", view, alt
            seen.add("citation")
        if not same_unit or any(
            x["row"] == alt["row"] and x["column"] == alt["column"] and num(x) == num(c)
            for _, x in panel
        ):
            continue
        # Distinguish a changed quantitative setting from a categorical alternative.
        pattern = r"\d+(?:\.\d+)?"
        numeric = re.sub(pattern, "#", c[axis]) == re.sub(pattern, "#", alt[axis])
        mode = "numeric_condition" if numeric else f"wrong_{axis}_label"
        if mode not in seen:
            yield mode, view, alt
            seen.add(mode)


def as_cards(value):
    return value if isinstance(value, list) else [value]


def evaluate(engine, mapping, qid, index, text, evidence):
    cards = as_cards(evidence)
    claim = {
        "text": text,
        "status": "supported",
        "origin": "reference",
        "evidence_ids": [e["id"] for e in cards],
    }
    row = {
        "id": qid,
        "mapping": mapping,
        "evidence": cards,
        "insights": [claim],
        "error": None,
    }
    scores = engine.score(row)
    historical = old.score(
        engine.questions[qid] | {"id": "dev-check"},
        [e | {"paper_id": mapping[e["paper_id"]]} for e in cards],
        [claim],
    )
    if scores["legacy_hits"] != historical["hits"]["cited"]:
        raise ValueError((qid, index, "legacy proxy drift"))
    return [int(index in scores[name]) for name in ("legacy_hits", "hits")]


def probes(engine, mapping, rows, skipped):
    for qid, targets in engine.labels.items():
        for j, t in enumerate(targets):
            pid, n = t.ref["paper_id"], t.ref["page"]
            native = engine.pool.papers[pid]["sha256"][:24]
            pages = rows[pid, n]
            atomic = t.ref["atom"]
            quote = card(native, t.ref["quote"], n, list(t.boxes[0]), "text")

            def pair(
                mode,
                form,
                source,
                *,
                replacement=None,
                original=atomic,
                changed=None,
                alternate=None,
                qid=qid,
                j=j,
            ):
                damaged = replacement or source
                mutant = changed or original
                if damaged == source and original == mutant:
                    raise ValueError((qid, j, mode, "empty mutation"))
                return {
                    "id": qid,
                    "ref": j,
                    "fault": mode,
                    "view": form,
                    "source": [e["id"] for e in as_cards(source)],
                    "cited": [e["id"] for e in as_cards(damaged)],
                    "alternate": (alternate or {}).get("cell_id"),
                    "control": evaluate(engine, mapping, qid, j, original, source),
                    "faulty": evaluate(engine, mapping, qid, j, mutant, damaged),
                    "pair_sha256": sha(
                        encode([original, mutant, source, damaged]).encode()
                    ),
                }

            if not t.cell:
                wrong = page_control(t, pages)
                if wrong:
                    yield pair("other_passage", "quote", quote, replacement=wrong)
                    shifted = card(native, quote["text"], n, wrong["bbox"], "text")
                    yield pair("shifted_box", "quote", quote, replacement=shifted)
                else:
                    skipped.append([qid, j, "no disjoint passage"])
                continue
            view, c, panel = cell_control(t, pages)
            precise = measurement(view, c)
            forms = [("quote", quote), ("grid", precise), ("dual", [quote, precise])]
            truth = statement(c)
            for form, source in forms:
                yield pair(
                    "wrong_unit",
                    form,
                    source,
                    original=truth,
                    changed=statement(c, wrong_unit=True),
                )
            for mode, v, alt in axes_options(c, panel):
                if mode in {"same_value_wrong_row", "other_column_cited"}:
                    yield pair(
                        mode,
                        "grid",
                        precise,
                        replacement=measurement(v, alt),
                        alternate=alt,
                    )
                    shifted = card(native, quote["text"], n, alt["bbox"], "text")
                    yield pair(
                        mode + "_box",
                        "quote",
                        quote,
                        replacement=shifted,
                        alternate=alt,
                    )
                    # Coordinated stale link: both physical links point to the alternative.
                    # This case is reported separately from genuine one-link grid errors.
                    yield pair(
                        mode + "_box",
                        "dual",
                        [quote, precise],
                        replacement=[shifted, measurement(v, alt)],
                        alternate=alt,
                    )
                else:
                    for form, source in forms:
                        yield pair(
                            mode,
                            form,
                            source,
                            original=truth,
                            changed=statement(c, axes=alt),
                            alternate=alt,
                        )


def summary(records):
    groups = defaultdict(list)
    for r in records:
        groups[r["fault"] + "/" + r["view"]].append(r)
    output = {}
    for name, rows in sorted(groups.items()):
        output[name] = g = {
            "n": len(rows),
            "references": len({(r["id"], r["ref"]) for r in rows}),
        }
        for k, key in enumerate(("legacy", "strict")):
            positive = sum(r["control"][k] for r in rows)
            passed = sum(r["faulty"][k] for r in rows)
            both = sum(r["control"][k] * r["faulty"][k] for r in rows)
            g[key] = {
                "positive_hits": positive,
                "false_hits": passed,
                "rate": passed / len(rows),
                "conditional_false_hits": both,
                "conditional_rate": both / positive if positive else None,
            }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--create",
        action="store_true",
        help="Save initial expected results, refusing to overwrite.",
    )
    args = parser.parse_args()
    engine, paths = scoring_inputs()
    rows, mapping = source_controls(engine, paths)
    skipped = []
    with patch.object(old, "source", lambda split: engine.pool.corpus):
        records = list(probes(engine, mapping, rows, skipped))
    lines = "".join(encode(r) + "\n" for r in records)
    files = [
        "eval26/scoring/api.py",
        "eval26/scoring/source.py",
        "eval26/scoring/numbers.py",
        "eval26/scoring/check_dev.py",
        "general_eval/metrics.py",
        "research/accuracy/sources.py",
        "research/accuracy/geometry.py",
        "eval26/scoring/validation/stress.py",
    ] + [
        f"eval{v}/dev/{k}.jsonl"
        for v in ("24", "25", "26")
        for k in ("questions", "locators", "papers")
    ]
    result = {
        "name": "26-SCORE-FAULT01",
        "domain": "public development only",
        "inference": False,
        "case_order": ["legacy", "strict"],
        "pairs": len(records),
        "skipped": skipped,
        "sha256": {
            f: sha((ROOT / f).read_bytes().replace(b"\r\n", b"\n")) for f in files
        },
        "case_sha256": sha(lines.encode()),
        "groups": summary(records),
    }
    results = {
        "cases.jsonl": lines,
        "summary.json": json.dumps(result, indent=2, sort_keys=True) + "\n",
    }
    if args.create and any((HERE / name).exists() for name in results):
        raise FileExistsError("Validation snapshot already present")
    for name, text in results.items():
        path = HERE / name
        if args.create:
            with path.open("x", encoding="utf8", newline="\n") as out:
                out.write(text)
        elif path.read_text(encoding="utf8") != text:
            raise ValueError(
                f"Development probe outputs or input digest changed: {name}"
            )
    for key, g in result["groups"].items():
        print(
            key,
            g["n"],
            *[
                (
                    g[p]["positive_hits"],
                    g[p]["false_hits"],
                    g[p]["conditional_false_hits"],
                )
                for p in ("legacy", "strict")
            ],
        )
    print("Paired negative controls", len(records), "unavailable", skipped)


if __name__ == "__main__":
    main()
