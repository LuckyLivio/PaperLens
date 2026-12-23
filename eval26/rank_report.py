"""After both arms close, recreate native candidate IDs from PDF and evaluate saved orders."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .ledger import sha
from .rank_trial import recall_metrics
from .statistics import paired


def documents(files, ids, project, structured):
    from research import documents as pdf
    from research.accuracy import sources

    docs = []
    mapping = {}
    pool = {}
    for code in ids:
        path, digest = files[code]
        if sha(path) != digest:
            raise ValueError("Changed study PDF")
        p = pdf.ingest(project, path.read_bytes(), path.name)
        assert p["id"] == digest[:24]
        docs.append(p)
        mapping[p["id"]] = code
        rows, _ = sources.passages(project, p, structured=structured)
        for r in [*p["blocks"], *rows]:
            pool[r["id"]] = r
    return docs, mapping, pool


def metrics_for(raw, q, mapping, catalog, engine, version):
    if raw["mapping"] != mapping:
        raise ValueError("Source ID mismatch")
    observed = raw.get("audit", {})
    rank = observed.get("rank", {})
    pool = rank.get("pool", [])
    if len(pool) != len(set(pool)):
        raise ValueError("Duplicate ranked ID")
    cards = dict(catalog)
    for e in raw.get("evidence", []):
        if e["id"] in cards and cards[e["id"]]["text"] != e["text"]:
            raise ValueError("Evidence changed after selection")
        cards[e["id"]] = e
    orders = {}
    if version == "2.6":
        for k, indices in rank.get("orders_full", {}).items():
            orders[k] = [pool[i] for i in indices]
        for k, order in rank.get("orders", {}).items():
            if order != orders.get(k, order)[: len(order)]:
                raise ValueError("Ranking trace does not match the prefix")
            orders.setdefault(k, order)
        orders["selected"] = rank.get("selected", [])
    else:
        orders["selected"] = observed.get("selected", [])
    orders["context"] = observed.get("context", [])
    filled = engine.targets(q["id"], list(cards.values()), mapping)
    if set(filled) != set(cards):
        raise ValueError("Incomplete relevance catalog")
    positions = {eid: j for j, eid in enumerate(filled)}
    targets = list(filled.values())
    scores = {}
    for k, order in orders.items():
        if len(order) != len(set(order)):
            raise ValueError("Duplicate returned ID")
        # Old workflows can add local auxiliary cards not present as raw textual chunks.
        # An unreconstructable card is flagged and never given a positive match.
        missing = [eid for eid in order if eid not in filled]
        if missing and version == "2.6":
            raise ValueError("Unreconstructable source in candidate path")
        # IDCG must use all relevant candidate blocks, including those below the cutoff.
        indices = [positions.get(eid, -1) for eid in order]
        scores[k] = recall_metrics(targets, indices, n=len(q["refs"])) | {
            "unknown": len(missing),
            "length": len(order),
        }
    return scores


def assess(engine, files, arms, *, project):
    # One project dedicated to deterministic re-parsing, independent of both inference arms.
    if len(project) != 32 or set(project) - set("0123456789abcdef"):
        raise ValueError("Need a valid private project ID")
    cache = {}
    results = {}
    for version, raws in arms.items():
        results[version] = {}
        for raw in raws:
            q = engine.questions[raw["id"]]
            if not q["refs"]:
                continue
            ids = tuple(q["paper_ids"])
            if ids not in cache:
                cache[ids] = documents(files, ids, project, True)
            _, mapping, cards = cache[ids]
            results[version][q["id"]] = metrics_for(
                raw, q, mapping, cards, engine, version
            )
    return results


def summarize(results, engine, *, exact=True):
    totals = {}
    for version, questions in results.items():
        groups = defaultdict(list)
        for qid, m in questions.items():
            for name in m:
                groups[name].append(qid)
        totals[version] = {}
        for name, qids in groups.items():
            fields = ("r5", "r10", "r20", "mrr", "ndcg10", "length")
            total = {
                f: float(np.mean([questions[qid][name][f] for qid in qids]))
                for f in fields
            }
            for k in ("unknown", "facts", "complete"):
                total[k] = sum(questions[qid][name][k] for qid in qids)
            total.update(
                n=len(qids),
                references=sum(len(engine.questions[q]["refs"]) for q in qids),
            )
            totals[version][name] = total
    trained = {}
    questions = results.get("2.6", {})
    for base in ("v2b", "dense", "bm25"):
        if not questions:
            break
        for m in ("r5", "r10", "r20", "mrr", "ndcg10"):
            data = [
                (
                    engine.questions[qid]["cluster"],
                    [r.get(base, {}).get(m, 0), 1],
                    [r.get("rank26", {}).get(m, 0), 1],
                )
                for qid, r in questions.items()
            ]
            trained[f"{base}_vs_rank26_{m}"] = paired(
                *zip(*data, strict=True), exact=exact
            )
    return {"summary": totals, "learned": trained}
