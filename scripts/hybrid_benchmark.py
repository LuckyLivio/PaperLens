"""Select on historical development and evaluate frozen PDF retrieval methods offline."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import inspect
from itertools import combinations
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from paperlens.pdf_domain.benchmark import paired
from paperlens.pdf_domain.matching import EvidencePanel
from paperlens.pdf_domain.ranking import local_encoder, token_counter
from paperlens.pdf_domain.reconstruct import reconstruct_document
from paperlens.rank_v2.runtime import ExperimentalRanker
from paperlens.ranking.cross_encoder import ANSWER_INSTRUCTION, DEFAULT_INSTRUCTION, QwenReranker
from paperlens.ranking.features import Paragraph
from paperlens.ranking.hybrid import fuse_ranks, rerank_rows
from paperlens.ranking.qasper import file_digest, load_json
from paperlens.ranking.runtime import Ranker


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/v4"
V3 = ROOT / "artifacts/v3"
LEGACY = ROOT / "benchmarks/pdf_regression_v2.json"
PROTOCOL = ROOT / "benchmarks/v4/protocol.md"
INSTRUCTIONS = {"official": DEFAULT_INSTRUCTION, "answer": ANSWER_INSTRUCTION}
BRANCHES = ("qwen", "uniform")
METRICS = ("mrr_at_30", "hit_at_1", "hit_at_3", "hit_at_5", "recall_at_10", "recall_at_30")


def save(path, value):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")
    temp.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def frozen_files(out):
    paths = [PROTOCOL, Path(__file__), V3 / "manifest.json", V3 / "parse_index.json", LEGACY,
             out / "external_manifest.json", out / "reranker_source.json", ROOT / "artifacts/model/model.json",
             ROOT / "artifacts/v2/models/challenger.json", ROOT / "artifacts/model/ablated.pt",
             ROOT / "artifacts/v2/models/selected_random_only.pt"]
    for module in ["ranking/cross_encoder", "ranking/features", "ranking/encoders",
                   "rank_v2/runtime", "rank_v2/model", "rank_v2/features", "pdf_domain/matching",
                   "pdf_domain/reconstruct"]:
        paths.append(ROOT / ("paperlens/" + module + ".py"))
    hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): file_digest(p) for p in paths}
    for function in (fuse_ranks, rerank_rows):
        hashes["hybrid." + function.__name__] = sha256(inspect.getsource(function).encode()).hexdigest()
    return hashes


def inputs(out, split):
    if split == "smoke":
        for p in load_json(LEGACY)["documents"]:
            path = ROOT / p["parse_directory"] / "document.json"
            if file_digest(path) != p["parser_document_sha256"]:
                raise ValueError("Smoke parser document changed")
            doc = load_json(path)
            paragraphs = {r["paragraph_id"]: r for r in doc["paragraphs"]}
            questions = []
            for q in p["cases"]:
                evidence = []
                for ref in q["evidence"]:
                    row = paragraphs[ref["paragraph_id"]]
                    if not any(region["page_index"] == ref["page"] - 1 for region in row["sources"]):
                        raise ValueError("Smoke target page mismatch")
                    evidence.append({"id": row["paragraph_id"], "text": row["text"],
                        "mapping_status": "matched", "locations": row["sources"]})
                questions.append({"id": q["id"], "text": q["question"], "evidence": evidence})
            yield p["filename"], doc, questions
        return
    external = split == "external"
    manifest = out / "external_manifest.json" if external else V3 / "manifest.json"
    index = load_json(out / "external_parse_index.json" if external else V3 / "parse_index.json")
    papers = load_json(manifest)["splits"]["dev" if split == "dev" else "holdout"]
    if index["manifest_sha256"] != file_digest(manifest):
        raise ValueError("Parse index belongs to a different manifest")
    for p in papers:
        record = index["documents"][p["paper_id"]]
        if record["pdf_sha256"] != p["pdf_sha256"] or file_digest(Path(p["pdf_path"])) != p["pdf_sha256"]:
            raise ValueError("Original bytes changed for " + p["paper_id"])
        questions = [q for q in p["questions"] if q["status"] == "answerable"]
        if record["status"] == "failed":
            doc = {"id": p["pdf_sha256"], "paragraphs": [], "pages": [], "blocks": []}
        else:
            path = Path(record["document_path"])
            if file_digest(path) != record["document_sha256"]:
                raise ValueError("Unexpected parser document for " + p["paper_id"])
            doc = load_json(path)
        yield p["paper_id"], doc, questions


def measured(function, *args, **kwargs):
    started = perf_counter()
    output = function(*args, **kwargs)
    return output, (perf_counter() - started) * 1000


def metrics(panel, ids, costs, ranked, limit):
    pos = {pid: i for i, pid in enumerate(ids)}
    indices = [pos[pid] for pid in ranked]
    scored, _ = panel.rank(indices, costs)
    candidate, _ = panel.rank(indices[:limit], [0] * len(ids))
    return scored | {"candidate_recall": candidate["recall_at_30"],
                     "candidate_hit": int(candidate["first_rank"] is not None)}


def summary(cases):
    result = {}
    for method in cases[0]["methods"]:
        records = [q["methods"][method] for q in cases]
        multi = [x["multi_complete_at_30"] for x in records if x["multi_complete_at_30"] is not None]
        result[method] = {k: float(np.mean([one[k] for one in records])) for k in
                          (*METRICS, "candidate_recall", "candidate_hit")}
        result[method].update(multi_complete_at_30=float(np.mean(multi)) if multi else None,
            multi_questions=len(multi), p50_ms=float(np.percentile([x["query_ms"] for x in records], 50)),
            p95_ms=float(np.percentile([x["query_ms"] for x in records], 95)))
    return result


def run(split, out):
    os.environ.setdefault("PAPERLENS_CACHE", "E:/PaperLensCache")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen GPU configuration is unavailable")
    if (out / f"{split}_summary.json").is_file():
        raise FileExistsError("This split has already completed")
    dev = split == "dev"
    frozen = frozen_files(out)
    if dev:
        if (out / "selection.json").exists():
            raise ValueError("The development selection was already sealed")
        configs = [(k, key) for k in (20, 30) for key in INSTRUCTIONS]
    else:
        selected = load_json(out / "selection.json")
        if selected["frozen_files"] != frozen:
            raise ValueError("Frozen data, code or checkpoint changed")
        configs = [(selected["budget"], selected["instruction_key"])]
    completed = list(inputs(out, split))
    if not dev:
        start = out / f"{split}_started.json"
        receipt = {"selection_sha256": file_digest(out / "selection.json"), "paper_ids": [p for p, _, _ in completed]}
        if split == "external":
            receipt["parse_index_sha256"] = file_digest(out / "external_parse_index.json")
        if start.exists():
            previous = load_json(start)
            if any(previous[key] != val for key, val in receipt.items()):
                raise ValueError("Split start receipt differs from frozen selection")
        else:
            save(start, receipt | {"started_utc": utc()})
    state_dir = out / (split + "_records")
    state_dir.mkdir(exist_ok=True)
    stable = Ranker(ROOT / "artifacts/model")
    count = token_counter(stable)
    encoder = local_encoder(stable)
    uniform = ExperimentalRanker(ROOT / "artifacts/v2/models", "challenger.json")
    scorer = QwenReranker(device="cuda", max_length=1024, batch_size=8)
    cases, papers = [], []
    for pid, doc, questions in completed:
        paper_file = state_dir / (pid + ".json")
        if paper_file.exists():
            checkpoint = load_json(paper_file)
            if checkpoint["frozen_files"] != frozen or checkpoint["configs"] != [list(x) for x in configs]:
                raise ValueError("Partial run mismatch")
            cases.extend(checkpoint["cases"])
            papers.append(checkpoint["paper"])
            continue
        started = perf_counter()
        rows = reconstruct_document(doc, count_tokens=count)["paragraphs"] if doc["paragraphs"] else []
        paragraphs = [Paragraph(r["paragraph_id"], r["text"], tuple(r["section_path"]), r["section_id"]) for r in rows]
        raw_paras = [Paragraph(r["paragraph_id"], r["text"], tuple(r["section_path"]), r["section_id"])
                     for r in doc["paragraphs"]]
        for view in (paragraphs, raw_paras):
            encoder.encode([p.text for p in view])
            encoder.encode([p.heading for p in view if p.heading])
        ids = [p.id for p in paragraphs]
        texts = {p.id: p.text for p in paragraphs}
        raw_ids = [p.id for p in raw_paras]
        raw_costs = [count(p.text) for p in raw_paras]
        costs = [count(p.text) for p in paragraphs]
        paper = {"paper_id": pid, "questions": len(questions), "raw_candidates": len(raw_paras),
                 "candidates": len(rows), "index_seconds": perf_counter() - started}
        local = []
        for q in questions:
            question = q["text"]
            _, qms = measured(encoder.encode, [question], query=True)
            panel = EvidencePanel(q["evidence"], rows)
            raw_panel = EvidencePanel(q["evidence"], doc["paragraphs"])
            metrics_by_method, trace, timings, ranks, overlaps, details = {}, {}, {}, {}, {}, {}
            shortlist_k = configs[0][0]
            def add(name, rank, query_ms, k, *, raw=False):
                ms = metrics(raw_panel if raw else panel, raw_ids if raw else ids,
                             raw_costs if raw else costs, rank, k)
                metrics_by_method[name] = ms | {"query_ms": query_ms}
                ranks[name] = rank
            for name in ("bm25", "qwen", "ablated", "uniform", "raw_ablated"):
                use_raw = name == "raw_ablated"
                view = raw_paras if use_raw else paragraphs
                if name == "uniform":
                    scored, ms = measured(uniform.compare, stable, question, view, len(view))
                    ranking = [p["paragraph_id"] for p in scored["results"]]
                else:
                    scored, ms = measured(stable.rank, question, view, "ablated" if use_raw else name, len(view))
                    ranking = [p[0] for p in scored]
                timings[name] = ms + (qms if name != "bm25" else 0.)
                add(name, ranking, timings[name], shortlist_k, raw=use_raw)
            for k in sorted({k for k, _ in configs}):
                pools = {}
                for branch in BRANCHES:
                    fused, ms = measured(fuse_ranks, ranks["bm25"], ranks[branch], k)
                    fused_name = f"rrf_{branch}" + (f"_{k}" if dev else "")
                    pool = [r["paragraph_id"] for r in fused]
                    pools[branch] = set(pool)
                    recall_ms = ms + timings["bm25"] + timings[branch]
                    add(fused_name, pool, recall_ms, k)
                    for _, instruction in [item for item in configs if item[0] == k]:
                        reranked_name = f"ce_{branch}" + (f"_{k}_{instruction}" if dev else "")
                        scores, crossed_ms = measured(scorer.score, question, [texts[p] for p in pool],
                                                     instruction=INSTRUCTIONS[instruction])
                        ordered, sort_ms = measured(rerank_rows, fused, scores)
                        add(reranked_name, [r["paragraph_id"] for r in ordered], recall_ms + crossed_ms + sort_ms, k)
                        trace[reranked_name] = {"pool_scores_in_fusion_order": scores, "joint_scoring_ms": crossed_ms}
                a, b = pools.values()
                overlaps[str(k)] = len(a & b) / max(1, len(a | b))
                all_pools = {n: set(ranks[n][:k]) for n in ("bm25", "qwen", "uniform")}
                all_pools.update({f"rrf_{name}": pool for name, pool in pools.items()})
                details[str(k)] = {"|".join((a, b)): len(all_pools[a] & all_pools[b]) /
                    max(1, len(all_pools[a] | all_pools[b])) for a, b in combinations(all_pools, 2)}
            local.append({"paper_id": pid, "qid": q["id"], "question": question,
                "evidence_ids": [e["id"] for e in q["evidence"]], "methods": metrics_by_method,
                "ranks": ranks, "cross_encoder": trace, "candidate_jaccard": overlaps,
                "jaccard_all_pairs": details, "query_vector_ms": qms})
        save(paper_file, {"frozen_files": frozen, "configs": configs, "paper": paper, "cases": local})
        cases.extend(local)
        papers.append(paper)
        print(split, pid, len(rows), "paragraphs", len(local), "questions", flush=True)
    numbers = summary(cases)
    result = {"split": split, "created_utc": utc(), "papers": len(papers), "questions": len(cases),
        "methods": numbers, "paper_counts": papers, "joint_encoder": scorer.metadata(), "encoder": encoder.timing(),
        "candidate_overlap_jaccard": {str(k): float(np.mean([q["candidate_jaccard"][str(k)] for q in cases]))
                                     for k in sorted({c[0] for c in configs})}}
    if dev:
        def key(config):
            k, ins = config
            pair = [numbers[f"ce_{b}_{k}_{ins}"] for b in BRANCHES]
            return (sum(p["mrr_at_30"] for p in pair),sum(p["hit_at_1"] for p in pair),-k,ins=="official")
        budget, ins = max(configs, key=key)
        save(out / "dev_summary.json", result)
        save(out / "selection.json", {"created_utc": utc(), "budget": budget, "instruction_key": ins,
            "instruction": INSTRUCTIONS[ins], "rrf_k": 60, "max_length": 1024, "batch_size": 8,
            "selection_scope": "40 Phase08 development questions only", "frozen_files": frozen,
            "scorer": scorer.fingerprint(), "dev_summary_sha256": file_digest(out / "dev_summary.json")})
    else:
        contrasts = [("ce_uniform", "raw_ablated"), ("ce_uniform", "ablated"), ("ce_uniform", "ce_qwen"),
                     ("ce_uniform", "rrf_uniform"), ("ce_qwen", "rrf_qwen"), ("rrf_uniform", "rrf_qwen"),
                     ("rrf_qwen", "qwen"), ("rrf_uniform", "uniform")]
        result["paired_cluster_bootstrap"] = [paired(cases, a, b) for a, b in contrasts]
        save(out / f"{split}_summary.json", result)
    print("completed", split, len(cases), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=("dev", "historical", "smoke", "external"))
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    run(args.split, args.out)
