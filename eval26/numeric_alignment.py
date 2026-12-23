"""Development control: exact physical alignment of already-proposed operands."""

import argparse
import re
from copy import deepcopy

from .dev_evidence import Corpus, choose
from .ledger import OUT, experiment, read, sha
from .read_trial import revision


def shared_setting(topic, entries, picks):
    from research.accuracy.arithmetic import normalized as norm

    if len(entries) != 2 or len({e.id for e in entries}) != 2:
        return None
    a, b = entries
    scope = lambda e: (e.paper, e.view["table_id"], e.view["page"], e.view.get("panel"))
    path = lambda e, axis: tuple(norm(h["text"]) for h in e.cell[axis + "_headers"])
    if scope(a) != scope(b) or not all(
        p.get("setting") and p.get("metric") for p in picks
    ):
        return None
    if norm(picks[0]["metric"]) != norm(picks[1]["metric"]):
        return None
    for moving, fixed, coord in [("row", "column", "c"), ("column", "row", "r")]:
        left, right = (path(e, moving) for e in entries)
        if not left or not right or left[:-1] != right[:-1] or left[-1] == right[-1]:
            continue
        if (
            not path(a, fixed)
            or path(a, fixed) != path(b, fixed)
            or a.cell[coord] != b.cell[coord]
        ):
            continue
        terms = [re.sub(r"\s*\([^)]*\)$", "", x[-1]).strip() for x in (left, right)]
        if any(not x for x in terms) or len(set(terms)) != 2:
            continue
        target = norm(topic)
        pats = [
            re.compile(r"(?<![a-z0-9+])" + re.escape(x) + r"(?![a-z0-9+])")
            for x in terms
        ]
        if not all(
            p.search(target) or x in {"ours", "baseline"} for p, x in zip(pats, terms)
        ):
            continue
        residuals = []
        for pick, pat in zip(picks, pats):
            remain, n = pat.subn("", norm(pick["setting"]))
            if n != 1:
                break
            residuals.append(
                re.sub(r"\s+", " ", remain.replace("()", "")).strip(" ,/()")
            )
        if len(residuals) != 2 or not residuals[0] or residuals[0] != residuals[1]:
            continue
        # Scope contextual controls to the shared parent column family. Unmapped
        # controls are not silently treated as equivalent.
        if moving == "row":
            family = path(a, "column")[:-1]

            def controls(entry):
                return {
                    (str(c["column"]), str(c["value"]))
                    for c in entry.context
                    if tuple(norm(h["text"]) for h in c.get("column_headers", [])[:-1])
                    == family
                }

            if controls(a) != controls(b):
                continue
        return residuals[0]
    return None


def candidate(topic, book, choice):
    from research.accuracy.compute import normalize_code

    out = deepcopy(choice)
    picks = {p["code"]: p for p in out["values"]}
    changes = {}
    for op in out["calculations"]:
        codes = [normalize_code(c) for c in op["codes"]]
        if not op.get("comparable") or any(
            c not in picks or c not in book for c in codes
        ):
            continue
        setting = shared_setting(
            topic, [book[c] for c in codes], [picks[c] for c in codes]
        )
        if setting:
            for code in codes:
                changes.setdefault(code, set()).add(setting)
    for code, options in changes.items():
        if len(options) == 1:
            picks[code]["setting"] = next(iter(options))
    return out


def run(tag):
    from research.accuracy import compute

    src = OUT / "26-NUM04.jsonl.gz"
    rows = read(src)
    data = Corpus("26-PDF02")
    prompts = {q["id"]: q for q in choose("numeric")}
    cfg = {
        "role": "development",
        "source": sha(src),
        "views": data.digest,
        "runner": sha(__file__),
        "code": revision(["compute", "values", "arithmetic"]),
    }
    with experiment(tag, [r["id"] for r in rows], cfg) as (_, save):
        for row in rows:
            q = prompts[row["id"]]
            topic = q["topic"]
            papers, cards, mapping = data.flattened(q)
            _, book = compute.make_input(topic, papers, cards)
            if (
                mapping != row["mapping"]
                or {k: v.id for k, v in book.items()} != row["addresses"]
            ):
                raise ValueError("Original operand mapping changed")
            choice = candidate(topic, book, row["choice"])
            out = compute.execute(
                topic, papers, book, choice, "offline alignment control"
            )
            save(
                {
                    "id": q["id"],
                    "topic": topic,
                    "mapping": mapping,
                    "choice": choice,
                    "error": None,
                    "warnings": out["issues"],
                    **out,
                }
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    run(p.parse_args().tag)
