"""Reference-only positive and negative controls. No answers from any model."""

import importlib.util
import re
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from .annotation import UNITS, words
from .sources import CACHE, ROOT, records, require

PRINTED = re.compile(r"[-+−]?\d+(?:,\d{3})*(?:\.\d+)?")


def numeric_part(text):
    return Decimal(PRINTED.match(text).group().replace(",", "").replace("−", "-"))


def evaluate(op, fs):
    a, b = fs[:2]
    match op:
        case "add":
            return a + b
        case "subtract":
            return a - b
        case "multiply":
            return a * b
        case "divide":
            return a / b
        case "mean":
            return sum(fs) / len(fs)
        case "relative_change":
            return (a / b - 1) * 100
        case "percentage":
            return 100 * a / b
        case _:
            raise ValueError("Invalid arithmetic operation")


def arithmetic(q):
    """Cross-check declared Decimal results with rational arithmetic."""
    for c in q["calculations"]:
        qid = q["id"]
        fs = [
            Fraction(
                q["refs"][i]["answer"].replace(",", "").replace("−", "-").rstrip("%")
            )
            for i in c["refs"]
        ]
        require(fs == list(map(Fraction, c["operands"])), ("Operand order", qid))
        val = evaluate(c["op"], fs)
        unit = c["unit"]
        require(UNITS[unit or "_"] == c["unit_aliases"], ("Units changed", qid))
        place = 10 ** c["precision"]
        require(Fraction(c["atol"]) == Fraction(1, 2 * place), ("Tolerance", qid))
        # Independent half-away-from-zero rule, with no binary floating point.
        exact = abs(val) * place
        rounded = (2 * exact.numerator + exact.denominator) // (2 * exact.denominator)
        result = Fraction(rounded if val >= 0 else -rounded, place)
        require(result == Fraction(c["result"]), ("Calculation mismatch", qid))
        require(
            Decimal(c["result"]).as_tuple().exponent == -c["precision"],
            ("Precision", qid),
        )
        require(
            abs(val - result) <= Fraction(c["atol"]), ("Inconsistent tolerance", qid)
        )
        require(
            all(abs(v - val) > Fraction(c["atol"]) for v in fs),
            ("Source value is accepted", qid),
        )
        if c["op"] in ("subtract", "relative_change", "divide", "percentage"):
            reversed_value = evaluate(c["op"], fs[::-1])
            require(
                abs(reversed_value - val) > Fraction(c["atol"]),
                ("Reversal indistinguishable", qid),
            )


def adjacent_cell(loc):
    """Pick a real alternative in the same PDF row, or a vertically aligned cell."""
    page = words(loc["paper_id"], loc["page"])
    row, target = loc["word_indices"][:2]
    x, y, _, _, val, raw = page[target][:6]
    # Repeated text for bold digits can have nearly identical coordinates.
    require(
        [round(v, 3) for v in page[target][:4]] == loc["cell_bbox"],
        "Cell coordinate mismatch",
    )
    alternatives = [
        (abs(pos_y - y) * 20 + abs(pos_x - x), i, token)
        for i, (pos_x, pos_y, _, _, token, block, *_) in enumerate(page)
        if i != target
        and block == raw
        and pos_x > page[row][0] + 3
        and (abs(pos_y - y) < 2.4 or abs(pos_x - x) < 5)
        and re.match(r"^[-+−]?\d", token)
        and token.split("±")[0] != val.split("±")[0]
    ]
    require(alternatives, ("No alternative cell", loc["id"], loc["ref"]))
    return min(alternatives)[2].split("±")[0]


def substitute_value(reference, replacement):
    """Keep the scope, printed units and link unchanged in a wrong-value control."""
    atom = reference["atom"]

    source = numeric_part(reference["answer"])
    wrong = PRINTED.match(replacement).group()
    require(numeric_part(wrong) != source, "Unchanged neighboring value")
    where = [m for m in PRINTED.finditer(atom) if numeric_part(m.group()) == source]
    require(len(where) == 1, "Ambiguous printed observation")
    return atom[: where[0].start()] + wrong + atom[where[0].end() :]


def describe_cell(locator, value):
    return (
        f"Table {locator['table']} reports {value} for "
        f"{locator['row']} / {locator['column']} at PDF box {locator['cell_bbox']}."
    )


def check(questions, papers, locators, inspect_cells=False, bindings=None):
    # Isolate the historical metric's cached source in a temporary directory.
    CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as folder:
        base = Path(folder)
        (base / "dev_papers.jsonl").write_bytes(records(papers))
        spec = importlib.util.spec_from_file_location(
            "legacy26_controls", ROOT / "general_eval/metrics.py"
        )
        scorer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scorer)
        scorer.BASE = base
        return exercise(questions, papers, locators, scorer, inspect_cells, bindings)


def exercise(questions, papers, locators, scorer, inspect_cells, bindings):
    blocks = {p["id"]: p["blocks"] for p in papers}
    by_ref = {(l["id"], l["ref"]): l for l in locators}
    counts, tables = Counter(), defaultdict(list)
    anchors = {
        (q["id"], i): r["answer"] for q in questions for i, r in enumerate(q["refs"])
    }
    for loc in locators:
        if "table" in loc:
            tables[loc["paper_id"], loc["page"], loc["table"]].append(loc)
    for q in questions:
        qid = q["id"]
        item = dict(q, id="dev-" + qid)
        if not q["refs"]:
            refusal = [
                {
                    "status": "insufficient",
                    "text": "No matched observation.",
                    "evidence_ids": [],
                }
            ]
            require(scorer.score(item, [], refusal)["complete"], ("Refusal", qid))
            require(not scorer.score(item, [], [])["complete"], ("Empty", qid))
            counts["refusal_vs_empty"] += 1
            continue

        arithmetic(q)
        counts["rational_recomputations"] += len(q["calculations"])
        claims, evidence = [], {}
        for i, r in enumerate(q["refs"]):
            loc = by_ref[qid, i]
            key = f"{loc['paper_id']}/{loc['block']}"
            text = blocks[loc["paper_id"]][loc["block"]]["text"]
            evidence[key] = {
                "id": key,
                "paper_id": loc["paper_id"],
                "page": loc["page"],
                "text": text,
            }
            claims.append(
                {"text": r["atom"], "status": "supported", "evidence_ids": [key]}
            )

        cards = list(evidence.values())
        positive = scorer.score(item, cards, claims)
        require(
            positive["complete"] and positive["target_precision"] == 1,
            ("Reference incomplete", qid),
        )
        counts["complete_reference_sets"] += 1
        for i, r in enumerate(q["refs"]):
            loc = by_ref[qid, i]
            others = [p for p in q["paper_ids"] if p != r["paper_id"]]
            wrong = next((c for c in cards if c["paper_id"] in others), None)
            if wrong is None:
                alt = next(b for b in blocks[others[0]] if len(b["text"]) >= 12)
                wrong = {
                    "id": "other",
                    "paper_id": others[0],
                    "page": alt["page"],
                    "text": alt["text"],
                }
            require(
                not scorer.score(item, cards, claims[:i] + claims[i + 1 :])["complete"],
                ("Omitted atom", qid, i),
            )
            counts["omitted_atoms"] += 1
            for mode, extra, patch in (
                ("missing_links", [], {"evidence_ids": []}),
                (
                    "wrong_papers",
                    [wrong] if wrong["id"] not in evidence else [],
                    {"evidence_ids": [wrong["id"]]},
                ),
            ):
                altered = claims.copy()
                altered[i] = dict(claims[i], **patch)
                require(
                    not scorer.score(item, cards + extra, altered)["complete"],
                    (mode, qid, i),
                )
                counts[mode] += 1
            if inspect_cells and "table" in loc:
                alternative = adjacent_cell(loc)
                altered = claims.copy()
                # Change only the claimed value, leaving its citation fixed.
                altered[i] = dict(claims[i], text=substitute_value(r, alternative))
                require(
                    not scorer.score(item, cards, altered)["complete"],
                    ("Wrong cell", qid, i),
                )
                counts["wrong_cell_values"] += 1
            if "table" in loc:
                # Keep the target number and citation but bind that number to a
                # different cell known to contain a different observation. This
                # probes the legacy metric's limitation without changing a gate.
                for alt in tables[loc["paper_id"], loc["page"], loc["table"]]:
                    if (
                        alt["block"] != loc["block"]
                        or (alt["row"], alt["column"]) == (loc["row"], loc["column"])
                        or numeric_part(anchors[alt["id"], alt["ref"]])
                        == numeric_part(r["answer"])
                    ):
                        continue

                    altered = claims.copy()
                    actual = anchors[alt["id"], alt["ref"]]
                    altered[i] = dict(claims[i], text=describe_cell(alt, actual))
                    baseline = scorer.score(item, cards, altered)["complete"]
                    require(not baseline, "Cell label matches the requested answer")
                    altered[i] = dict(claims[i], text=describe_cell(alt, r["answer"]))
                    counts["wrong_binding_trials"] += 1
                    accepted = scorer.score(item, cards, altered)["complete"]
                    counts["wrong_bindings_accepted_by_legacy"] += int(accepted)
                    if bindings is not None:
                        bindings.append(
                            {
                                "id": qid,
                                "ref": i,
                                "other_id": alt["id"],
                                "other_ref": alt["ref"],
                                "other_cell_true_value_complete": bool(baseline),
                                "other_cell_false_value_complete": bool(accepted),
                            }
                        )
                    break
    for values in tables.values():
        for loc in values:
            # A block ID alone cannot distinguish a second cell in that block.
            # Report the extent of this ambiguity; an automatic score is a proxy.
            if any(
                v["block"] == loc["block"]
                and v["word_indices"][1] != loc["word_indices"][1]
                for v in values
            ):
                counts["cells_sharing_a_block_with_another_reference_cell"] += 1
    return dict(counts)
