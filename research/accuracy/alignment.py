"""Conservative physical-axis normalization for proposed measurement conditions."""

import re
from copy import deepcopy


def shared_setting(topic, entries, picks, *, hierarchical=False):
    from .arithmetic import normalized as norm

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
        if not left or not right:
            continue
        if hierarchical:
            if len(left) != len(right):
                continue
            changed = [i for i, (x, y) in enumerate(zip(left, right)) if x != y]
            if len(changed) != 1:
                continue
            axis_index = changed[0]
        else:
            if left[:-1] != right[:-1] or left[-1] == right[-1]:
                continue
            axis_index = -1
        if (
            not path(a, fixed)
            or path(a, fixed) != path(b, fixed)
            or a.cell[coord] != b.cell[coord]
        ):
            continue
        if hierarchical:
            # Only author aliases are annotations; numeric schedules are conditions.
            terms = [
                re.sub(r"\s*\(ours\)$", "", x[axis_index]).strip()
                for x in (left, right)
            ]
        else:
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
            setting_text = norm(pick["setting"])
            if hierarchical:
                setting_text = re.sub(r"\s*\(ours\)", "", setting_text)
            remain, n = pat.subn("", setting_text)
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

            def controls(entry, family=family):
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


def candidate(topic, book, choice, *, hierarchical=False):
    from .compute import normalize_code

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
            topic,
            [book[c] for c in codes],
            [picks[c] for c in codes],
            hierarchical=hierarchical,
        )
        if setting:
            for code in codes:
                changes.setdefault(code, set()).add(setting)
    for code, options in changes.items():
        if len(options) == 1:
            picks[code]["setting"] = next(iter(options))
    return out
