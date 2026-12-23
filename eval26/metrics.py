"""Predeclared paired estimands. No reader, model, evidence or answer selection."""

from __future__ import annotations

from collections import Counter

import numpy as np

from .statistics import fraction, harmonic, paired

PRIMARY = ("strict_answerable", "fact_f1")
SEMANTIC = (
    "semantic",
    "semantic_answerable",
    "sentence_support",
    "fact_precision",
    "fact_recall",
    "fact_f1",
    "citation_precision",
    "citation_recall",
    "hallucination",
    "misattributed",
    "contradiction",
    "irrelevant",
)
AUTO = (
    "strict",
    "strict_answerable",
    "strict_recall",
    "legacy",
    "legacy_answerable",
    "legacy_recall",
    "calculation",
    "refusal",
    "false_rejection",
    "no_positive",
    "failure",
    "fallback",
)


def holm(ps):
    order = sorted(ps, key=ps.get)
    current = 0
    out = {}
    for j, k in enumerate(order):
        current = max(current, min(1, (len(order) - j) * ps[k]))
        out[k] = current
    return out


def paired_counts(row, name):
    n = row["facts"]
    if name in ("strict", "strict_answerable"):
        return [row["complete"], 1]
    if name in ("legacy", "legacy_answerable"):
        return [row["legacy_complete"], 1]
    if name == "strict_recall":
        return [len(row["hits"]), n]
    if name == "legacy_recall":
        return [len(row["legacy_hits"]), n]
    if name == "calculation":
        return [len(row["calculation_hits"]), row["n_calc"]]
    if name in ("refusal", "false_rejection"):
        return [int(row["refusal"] and not row.get("error")), 1]
    if name == "no_positive":
        return [int(row["published"] == 0), 1]
    if name in ("failure", "fallback"):
        return [int(bool(row.get("error" if name == "failure" else "fallback"))), 1]
    if name in ("seconds", "tokens", "wall_s", "ingest_s"):
        x = row.get(name)
        return [0, 0] if x is None else [x, 1]
    if name.startswith("rank_"):
        return [row["retrieval"][name[5:]], 1]
    m = row["semantic"]
    if name in ("semantic", "semantic_answerable"):
        return [m["complete"], 1]
    if name == "sentence_support":
        return [m["supported"], m["statements"]]
    if name == "fact_precision":
        return [m["relevant"], m["atoms"]]
    if name == "fact_recall":
        return [m["hits"], n]
    if name == "fact_f1":
        return [m["relevant"], m["atoms"], m["hits"], n]
    if name == "citation_precision":
        return [m["useful_links"], m["links"]]
    if name == "citation_recall":
        return [m["relevant"] + m["extraneous"], m["atoms"]]
    if name == "hallucination":
        return [m["ungrounded"] + m["contradiction"], m["atoms"]]
    if name in ("misattributed", "contradiction", "irrelevant"):
        field = {"misattributed": "wrong_source", "irrelevant": "extraneous"}.get(
            name, name
        )
        return [m[field], m["atoms"]]
    raise KeyError(name)


def include(row, name):
    if name == "calculation":
        return row["n_calc"] > 0
    if (
        name.endswith("_answerable")
        or name.startswith("rank_")
        or name in ("false_rejection", "no_positive")
    ):
        return row["facts"] > 0
    if name == "refusal":
        return row["facts"] == 0
    return True


def estimate(left, right, name, *, exact=True):
    data = []
    for a, b in zip(left, right, strict=True):
        if any(a[k] != b[k] for k in ("id", "cluster", "facts", "kind", "n_calc")):
            raise ValueError("Labels or ordering differ between arms")
        if include(a, name):
            data.append((a["cluster"], paired_counts(a, name), paired_counts(b, name)))
    if not data:
        return {"n": 0, "difference": None}
    groups, counts_a, counts_b = zip(*data, strict=True)
    fn = harmonic if name == "fact_f1" else fraction
    return paired(groups, counts_a, counts_b, fn=fn, exact=exact)


def compare(a, b, *, exact=True):
    if len({r["id"] for r in a}) != len(a) or not a:
        raise ValueError("Empty or repeated question IDs")
    has_semantic = all("semantic" in row for row in a + b)
    metrics = list(AUTO)
    if has_semantic:
        metrics.extend(SEMANTIC)
    if all("retrieval" in row for row in a + b if row["facts"]):
        metrics.extend("rank_" + k for k in ("r5", "r10", "r20", "mrr", "ndcg10"))
    metrics.extend(
        name
        for name in ("seconds", "tokens", "wall_s", "ingest_s")
        if any(row.get(name) is not None for row in a + b)
    )
    effects = {name: estimate(a, b, name, exact=exact) for name in metrics}
    if exact and has_semantic:
        ps = {name: effects[name].get("p_cluster", 1) for name in PRIMARY}
        for name, value in holm(ps).items():
            effects[name]["holm"] = value
    types = {}
    for kind in sorted({r["kind"] for r in a}):
        x = [r for r in a if r["kind"] == kind]
        y = [r for r in b if r["kind"] == kind]
        targets = ["strict", "legacy", "strict_recall"] + (
            ["semantic", "fact_f1"] if has_semantic else []
        )
        types[kind] = {m: estimate(x, y, m, exact=exact) for m in targets}
    return {"effects": effects, "types": types}


def costs(rows):
    def profile(field):
        xs = [r[field] for r in rows if r.get(field) is not None]
        if not xs:
            return {"n": 0}
        return {
            "n": len(xs),
            "mean": float(np.mean(xs)),
            "max": float(max(xs)),
            "p50": float(np.median(xs)),
            "p95": float(np.percentile(xs, 95)),
        }

    counts = Counter()
    for r in rows:
        strong = r.get("strong") or {}
        counts["failures"] += bool(r.get("error"))
        counts["fallbacks"] += bool(r.get("fallback"))
        counts["recovered"] += bool(r.get("resumed_project"))
        counts["length"] += sum(
            x.get("finish") == "length"
            for x in strong.get("stages", r.get("calls", []))
        )
        counts["warnings"] += bool(r.get("warnings"))
        counts["nli_error"] += bool(r.get("audit", {}).get("nli_error"))
    return {
        "counts": dict(counts),
        "n": len(rows),
        **{k: profile(k) for k in ("seconds", "ingest_s", "wall_s", "device_MiB")},
    }
