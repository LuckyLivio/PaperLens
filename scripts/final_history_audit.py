"""Re-score archived candidate IDs. No new inference or evaluation-set selection."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from paperlens.pdf_domain.matching import EvidencePanel
from paperlens.pdf_domain.ranking import token_counter
from paperlens.pdf_domain.reconstruct import reconstruct_document
from paperlens.ranking.runtime import Ranker
from scripts.evidence_benchmark import cases
from scripts.final_depth_audit import OUT, ROOT, dump
from scripts.hybrid_benchmark import inputs


def gzjson(path):
    with gzip.open(path, "rt", encoding="utf8") as source:
        return json.load(source)


def archived(split, count):
    if split in ("dev", "historical", "smoke"):
        with gzip.open(ROOT / f"artifacts/v4/{split}_rankings.jsonl.gz", "rt", encoding="utf8") as src:
            predictions = {q["qid"]:q for q in map(json.loads, src)}
        for pid, document, questions in inputs(ROOT/"artifacts/v4", split):
            rows = reconstruct_document(document, count_tokens=count)["paragraphs"]
            for q in questions:
                r = predictions[q["id"]]
                method = "ce_uniform_30_answer" if split == "dev" else "ce_uniform"
                yield pid, rows, q, r["ranks"][method], r["methods"][method]
    else:
        cohort = "historical" if split == "external" else split
        for pid, _, questions, _ in cases(cohort):
            archive = ROOT/"artifacts/v5/records"/cohort
            rows = gzjson(archive / f"{pid}.units.json.gz")["assembly"]
            predictions = {q["qid"]: q for q in gzjson(archive/f"{pid}.queries.json.gz")}
            for q in questions:
                r = predictions[q["id"]]
                yield pid, rows, q, [v["id"] for v in r["rankings"]["assembly_hybrid"]], r["methods"]["assembly_hybrid"]


def counts_by_gold(panel, groups, order):
    covered = [set() for _ in panel.thresholds]
    for i in order:
        for j, shingles in panel.matches[i].items():
            covered[j].update(shingles)
    return [any(len(covered[j]) >= panel.thresholds[j] for j in g) for g in groups]


def analyze(pid, rows, q, ranked, saved, category, split):
    raw = [p["aliases"] for p in q["answer_points"]] if "answer_points" in q else [[g] for g in q["evidence"]]
    golds, groups = [], []
    for options in raw:
        groups.append(list(range(len(golds),len(golds)+len(options))))
        golds.extend(options)
    assert groups
    panel = EvidencePanel(golds, rows)
    indices = {r["paragraph_id"]: i for i, r in enumerate(rows)}
    ids = [indices[k] for k in ranked[:30]]
    top = rows[ids[0]] if ids else {}
    inventory = counts_by_gold(panel, groups, range(len(rows)))
    pool = counts_by_gold(panel, groups, ids)
    head = counts_by_gold(panel, groups, ids[:1])
    flags = {
        "inventory_unverified": not any(inventory),
        "shortlist_miss_given_recoverable": any(inventory) and not any(pool),
        "shortlist_hit_below_first": any(pool) and not any(head),
        "partial_first": any(head) and not all(head),
        "complete_first": all(head),
    }
    assert sum(flags.values()) == 1
    top_grade = 2 if all(head) else int(any(head))
    if "complete_1" in saved:
        assert int(all(head)) == saved["complete_1"]
    if "candidate_recall" in saved:
        assert abs(mean(pool) - saved["candidate_recall"]) < 1e-8
    return {
        "paper_id":pid,"qid":q["id"],"question":q["text"],"cohort":split,"type":category,
        "method":"Phase 10 Hybrid" if split in ("dev","historical","smoke") else "Phase 11 assembled Hybrid",
        "requested_units":len(groups),"all_inventory_units":inventory,"shortlist_units":pool,"first_units":head,
        "first_id":top.get("paragraph_id"),"first_section":top.get("section_path"),"first_text":top.get("text"),
        "gold_texts":[[g["text"] for g in options] for options in raw],
        "gold_mapping":[[g.get("mapping_status") for g in options] for options in raw],
        "stage":next(key for key,value in flags.items() if value),
        "pool_hit":float(any(pool)),"candidate_recall":mean(pool),"complete_first":int(top_grade==2),
        "hit_1":saved["hit_at_1"],"hit_5":saved["hit_at_5"],"mrr":saved["mrr_at_30"],
    }


def summarize(rows):
    def metrics(items):
        return {"questions":len(items),
                **{key:mean(r[key] for r in items) for key in
                   ("pool_hit","candidate_recall","hit_1","complete_first","hit_5","mrr")},
                "stage_counts":dict(Counter(r["stage"] for r in items))}
    by_type, by_cohort, by_source_type = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
        by_cohort[r["cohort"]].append(r)
        by_source_type[(r["method"],r["type"])].append(r)
    return {"all":metrics(rows),"by_type":{c:metrics(v) for c,v in by_type.items()},
            "by_cohort":{c:metrics(v) for c,v in by_cohort.items()},
            "by_pipeline_and_type":{str(c):metrics(v) for c,v in by_source_type.items()}}


def main(out):
    labels = json.loads((ROOT/"benchmarks/final/audit/question_types.json").read_text("utf8"))
    types = {(r["cohort"],r["qid"]):r["type"] for r in labels["rows"]}
    count = token_counter(Ranker(ROOT/"artifacts/model"))
    audit = []
    for split in ("dev","historical","smoke","external","new","depth"):
        for pid, rows, q, ranked, measured in archived(split, count):
            audit.append(analyze(pid,rows,q,ranked,measured,types[split,q["id"]],split))
    assert {(r["cohort"],r["qid"]) for r in audit} == set(types)
    out.mkdir(exist_ok=True,parents=True)
    dump(out/"history_question_results.json.gz", audit)
    dump(out/"history_summary.json", summarize(audit))
    # Use only observed history and query IDs. Sampling does not depend on a predicted failure subtype.
    sample = []
    for category in sorted({r["type"] for r in audit}):
        candidates = [r for r in audit if r["type"]==category and r["first_text"] and not r["complete_first"]]
        sample.extend(sorted(candidates,key=lambda r:sha256(("phase12-review/"+r["qid"]).encode()).hexdigest())[:3])
    dump(out/"first_evidence_review_inputs.json", sample)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    main(p.parse_args().out)
