"""Local, frozen development selection and one-shot final PDF application benchmark."""

from argparse import ArgumentParser
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from paperlens.pdf_domain.assembly import assemble_document
from paperlens.pdf_domain.context_ranking import rank_context_hybrid
from paperlens.pdf_domain.list_markers import restore_list_markers
from paperlens.pdf_domain.matching import EvidencePanel
from paperlens.pdf_domain.ranking import local_encoder, token_counter
from paperlens.pdf_domain.reconstruct import reconstruct_document
from paperlens.rank_v2.runtime import ExperimentalRanker
from paperlens.ranking import Paragraph
from paperlens.ranking.answer_coverage import coverage_bonus
from paperlens.ranking.cross_encoder import ANSWER_INSTRUCTION, DEFAULT_INSTRUCTION, QwenReranker
from paperlens.ranking.hybrid import CONTROL, HYBRID, search_hybrid
from paperlens.ranking.qasper import file_digest, load_json
from paperlens.ranking.runtime import Ranker
from scripts.evidence_benchmark import gz, score
from scripts.final_pdf_dataset import OUT, ROOT
from scripts.hybrid_benchmark import inputs, save, utc

PROMPTS = {
    "official": DEFAULT_INSTRUCTION,
    "answer": ANSWER_INSTRUCTION,
    "explicit": ("Retrieve passages that explicitly contain the information needed to answer the scientific question. "
                 "Prefer passages providing concrete quantities, definitions, explanations, conditions, or procedural "
                 "details when requested. Topic similarity alone is insufficient."),
}
METRICS = ("hit_at_1", "hit_at_5", "mrr_at_30", "point_coverage_1", "complete_1", "complete_3",
           "candidate_recall", "candidate_hit", "query_ms")


def fingerprints():
    names = ["artifacts/final/benchmark/" + n for n in (
        "holdout.json", "manifest.json", "protocol.md", "extension.md", "answer_points.json")]
    names += ["artifacts/v3/manifest.json", "artifacts/v3/parse_index.json", "artifacts/v4/selection.json",
              "artifacts/v5/selection.json", "artifacts/v2/models/selected_random_only.pt",
              "paperlens/ranking/answer_coverage.py", "paperlens/pdf_domain/assembly.py",
              "paperlens/pdf_domain/list_markers.py", "paperlens/pdf_domain/context_ranking.py",
              "paperlens/ranking/hybrid.py", "paperlens/ranking/cross_encoder.py", "scripts/evidence_benchmark.py",
              "scripts/final_retrieval_benchmark.py", "paperlens/pdf_domain/matching.py"]
    return {n: file_digest(ROOT / n) for n in names}


def cases(split):
    manifest = load_json(OUT / "holdout.json")
    if split == "dev":
        papers = load_json(ROOT / "artifacts/v3/manifest.json")["splits"]["dev"]
        paths = {p["paper_id"]: p["pdf_path"] for p in papers}
        for pid, doc, questions in inputs(ROOT / "artifacts/v4", "dev"):
            assert [q["id"] for q in questions] == manifest["development_qids"][pid]
            yield pid, doc, questions, paths[pid]
        return
    index = load_json(OUT / "parse_index.json")
    if index["manifest_sha256"] != file_digest(OUT / "holdout.json"):
        raise ValueError("Final parse index no longer matches the dataset")
    for paper in manifest["splits"]["holdout"]:
        pid = paper["paper_id"]
        rec = index["documents"][pid]
        if file_digest(Path(paper["pdf_path"])) != paper["pdf_sha256"]:
            raise ValueError("Final PDF bytes differ")
        if rec.get("document_path"):
            path = Path(rec["document_path"])
            if file_digest(path) != rec["document_sha256"]:
                raise ValueError("Final parse differs")
            doc = load_json(path)
        else:
            doc = {"blocks": [], "paragraphs": [], "parser": {}}
        yield pid, doc, paper["questions"], paper["pdf_path"]


class Evaluator:
    def __init__(self):
        # Use the same stored float32 vectors as the workbench. Re-encoding
        # missing passages in different bfloat16 batches can shift close scores.
        os.environ["PAPERLENS_CACHE"] = str(Path("E:/PaperLensCache"))
        self.ranker = Ranker(ROOT / "artifacts/model")
        self.encoder = local_encoder(self.ranker)
        self.encoder.load()
        self.uniform = ExperimentalRanker(ROOT / "artifacts/v2/models", "challenger.json")
        self.count = token_counter(self.ranker)
        self.config = load_json(ROOT / "artifacts/v4/selection.json")
        self.scorer = QwenReranker(device="cuda", max_length=self.config["max_length"],
                                   batch_size=self.config["batch_size"])
        self.scorer.load()

    def prepare(self, doc, pdf_path):
        raw = reconstruct_document(doc, count_tokens=self.count)["paragraphs"] if doc["paragraphs"] else []
        archives = doc.get("parser", {}).get("chunk_archives", [])
        assembled = assemble_document(doc, raw, raw_archives=archives, count_tokens=self.count)
        clean, observations = restore_list_markers(doc, raw, pdf_path)
        repaired = (assemble_document(doc, clean, raw_archives=archives, count_tokens=self.count)
                    if observations else assembled)
        for rows in (raw, assembled, repaired):
            self.encoder.encode([r["text"] for r in rows])
            self.encoder.encode([r["section_path"][-1] for r in rows if r["section_path"]])
        paragraphs = [Paragraph(r["paragraph_id"], r["text"], tuple(r["section_path"]), r["section_id"]) for r in raw]
        self.encoder.encode([p.heading for p in paragraphs if p.heading])
        return {"raw": raw, "p11": assembled, "markers": repaired}, paragraphs, observations

    def rank(self, q, pools, paragraphs, method, profile, prompt):
        if not paragraphs:
            return []
        if method in {"bm25", "qwen", "ablated"}:
            return [{"paragraph_id": pid, "score": val} for pid, val in self.ranker.rank(q, paragraphs, method, 30)]
        if method == "v2":
            return self.uniform.compare(self.ranker, q, paragraphs, 30)["results"]
        if profile == "raw":
            return search_hybrid(self.ranker, self.uniform, self.scorer, q, paragraphs, method, budget=30,
                                 instruction=PROMPTS[prompt], limit=30)["results"]
        config = {**self.config, "instruction": PROMPTS[prompt]}
        return rank_context_hybrid(q, pools["raw"], pools[profile], method, ranker=self.ranker,
                                   uniform=self.uniform, scorer=self.scorer, config=config,
                                   strategy="before_rerank", limit=30)["results"]


def adjusted(query, hits, rows):
    texts = {r["paragraph_id"]: r["text"] for r in rows}
    updated = []
    for hit in hits:
        bonus = coverage_bonus(query, texts[hit["paragraph_id"]])
        updated.append({**hit, "score": hit["score"] + bonus,
                        "retrieval": {**hit["retrieval"], "coverage_bonus": bonus}})
    updated.sort(key=lambda h: (-h["score"], h["retrieval"]["fusion_rank"]))
    return [{**h, "retrieval": {**h["retrieval"], "final_rank": i}} for i, h in enumerate(updated, 1)]


def measurements(question, rows, hits, costs, elapsed):
    numeric, ranking = score(question, rows, hits, costs)
    panel = EvidencePanel(question["evidence"], rows)
    ids = {r["paragraph_id"]: i for i, r in enumerate(rows)}
    coverage, _ = panel.rank([ids[h["paragraph_id"]] for h in hits], [0] * len(rows))
    numeric.update(candidate_recall=coverage["recall_at_30"], candidate_hit=coverage["hit_at_5"]
                   if len(hits) <= 5 else int(coverage["first_rank"] is not None), query_ms=elapsed)
    return numeric, ranking


def aggregate(records):
    result = {}
    for method in records[0]["methods"]:
        vals = [r["methods"][method] for r in records]
        result[method] = {k: mean(v[k] for v in vals) for k in METRICS}
        result[method]["p50_ms"], result[method]["p95_ms"] = np.percentile([v["query_ms"] for v in vals], [50, 95])
    return result


def paper_deltas(records, left, right, metric="mrr_at_30"):
    out = defaultdict(list)
    for r in records:
        out[r["paper_id"]].append(r["methods"][left][metric] - r["methods"][right][metric])
    return out


def passes(records, method, baseline):
    deltas = paper_deltas(records, method, baseline)
    rising = sum(mean(v) > 1e-9 for v in deltas.values())
    falling = sum(mean(v) < -1e-9 for v in deltas.values())
    stats = aggregate(records)
    return (stats[method]["mrr_at_30"] >= stats[baseline]["mrr_at_30"] + .02
            and stats[method]["hit_at_1"] >= stats[baseline]["hit_at_1"]
            and stats[method]["complete_1"] >= stats[baseline]["complete_1"] and rising >= 2 and rising > falling)


def intervals(records, pairs):
    out = []
    for left, right in pairs:
        for metric in ("mrr_at_30", "hit_at_1", "point_coverage_1", "complete_1"):
            papers = list(paper_deltas(records, left, right, metric).values())
            rng = np.random.default_rng(1207)
            picks = rng.integers(len(papers), size=(10000, len(papers)))
            sums = np.array([sum(p) for p in papers])
            sizes = np.array([len(p) for p in papers])
            draws = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
            out.append({"left": left, "right": right, "metric": metric, "delta": sums.sum()/sizes.sum(),
                        "ci95": np.quantile(draws, [.025, .975]).tolist()})
    return out


def run_suite(evaluator, split, plans, tag):
    records, source_markers = [], {}
    directory = OUT / "records" / tag
    directory.mkdir(parents=True, exist_ok=False)
    for pid, doc, questions, pdf in cases(split):
        pools, paragraphs, observed = evaluator.prepare(doc, pdf)
        source_markers[pid] = observed
        costs = {profile: {r["paragraph_id"]: evaluator.count(r["text"]) for r in rows}
                 for profile, rows in pools.items()}
        source_rows = {profile: [{k: r[k] for k in ("paragraph_id", "text", "sources", "section_path")}
                                  for r in rows] for profile, rows in pools.items()}
        gz(directory / (pid + ".units.json.gz"), source_rows)
        paper_records = []
        for q in questions:
            evaluator.encoder.encode([q["text"]], query=True)
            record = {"paper_id": pid, "qid": q["id"], "question": q["text"], "methods": {}, "rankings": {}}
            reused = {}
            for name, (method, profile, prompt, bonus) in plans.items():
                canonical = "p11" if profile == "markers" and not observed else profile
                key = (method, canonical, prompt)
                rows = pools[profile]
                if key not in reused:
                    start = perf_counter()
                    hits = evaluator.rank(q["text"], pools, paragraphs, method, profile, prompt)
                    reused[key] = hits, (perf_counter() - start) * 1000
                hits, ms = reused[key]
                if bonus:
                    start = perf_counter()
                    hits = adjusted(q["text"], hits, rows)
                    ms += (perf_counter()-start)*1000
                measurement, ranking = measurements(q, rows, hits, costs[profile], ms)
                record["methods"][name] = measurement
                record["rankings"][name] = ranking
            paper_records.append(record)
        gz(directory / (pid + ".queries.json.gz"), paper_records)
        records.extend(paper_records)
        print(tag, pid, len(questions), len(observed), flush=True)
    save(directory / "markers.json", source_markers)
    return records, source_markers


def develop(evaluator, frozen):
    plans = {key: (HYBRID, "raw", key, False) for key in PROMPTS}
    dev, _ = run_suite(evaluator, "dev", plans, "dev_prompts")
    stats = aggregate(dev)
    eligible = [m for m in ("official", "explicit") if passes(dev, m, "answer")]
    prompt = max(eligible, key=lambda m: (stats[m]["mrr_at_30"], stats[m]["hit_at_1"])) if eligible else "answer"
    probes = {"selected_prompt": (HYBRID, "raw", prompt, False), "coverage": (HYBRID, "raw", prompt, True),
              "p11": (HYBRID, "p11", prompt, False), "markers": (HYBRID, "markers", prompt, False)}
    checks, observed = run_suite(evaluator, "dev", probes, "dev_probes")
    probes_summary = aggregate(checks)
    bonus = passes(checks, "coverage", "selected_prompt")
    guard = all(probes_summary["markers"][k] >= probes_summary["p11"][k]
                for k in ("mrr_at_30", "hit_at_1", "complete_1"))
    profile = "markers" if guard and any(observed.values()) else "p11"
    save(OUT / "development.json", {"prompt_results": stats, "probe_results": probes_summary,
         "prompt_eligible": eligible, "coverage_eligible": bonus, "structure_metric_guard": guard,
         "marker_counts": {p: len(v) for p, v in observed.items()}, "device": evaluator.scorer.fingerprint(),
         "encoder_cache": str(evaluator.encoder.cache_file), "encoder_namespace": json.loads(evaluator.encoder.namespace)})
    selection = {"selected_utc": utc(), "instruction_key": prompt, "instruction": PROMPTS[prompt], "budget": 30,
                 "assembly_default": False, "selected_structure_profile": profile,
                 "coverage_bonus_enabled": bonus, "stage": "before_rerank", "frozen_files": frozen,
                 "development_sha256": file_digest(OUT / "development.json")}
    save(OUT / "selection.json", selection)
    print("Selected", prompt, bonus, profile, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev",))
    opt = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    torch.set_num_threads(2)
    frozen = fingerprints()
    if (OUT / "selection.json").exists():
        raise FileExistsError(OUT / "selection.json")
    save(OUT / "dev_start.json", {"started_utc": utc(), "instructions": PROMPTS, "frozen_files": frozen})
    develop(Evaluator(), frozen)
