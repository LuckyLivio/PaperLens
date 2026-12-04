"""Evaluate frozen PDF-level adaptation with one guarded holdout opening."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from paperlens.rank_v2.runtime import ExperimentalRanker
from paperlens.ranking.features import BM25, Paragraph, minmax, order
from paperlens.ranking.model import load_head, method_scores
from paperlens.ranking.runtime import Ranker
from .matching import EvidencePanel, TOKEN_BUDGET
from .ranking import calibrated, local_encoder, score_vectors, token_counter
from .reconstruct import reconstruct_document

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
V3 = ART / "v3"
PROTOCOL = ROOT / "benchmarks" / "v3" / "protocol.md"
ALPHAS = (.0, .02, .04, .08)
KEYS = ("mrr_at_30", "hit_at_1", "hit_at_3", "hit_at_5", "recall_at_10", "recall_at_30")
RAW = ("raw_bm25", "raw_qwen", "raw_ablated", "raw_uniform", "raw_hard")


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, item):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")
    temp.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def weights_and_code():
    code = Path(__file__).parent
    freeze = {"protocol_sha256": sha(PROTOCOL), "code_sha256": {
        name: sha(code / name) for name in ("benchmark.py", "ranking.py", "matching.py", "reconstruct.py")
    }}
    freeze["frozen_weight_sha256"] = {name: sha(ART / "v2/models" / name) for name in
                                     ("challenger.json", "selected.json", "b_alpha8.pt", "selected_random_only.pt")}
    freeze["phase07_inventory_sha256"] = sha(V3 / "stable_inventory.json")
    return freeze


def load_inputs(root, split):
    manifest = load(root / "manifest.json")
    frozen = sha(root / "manifest.json")
    index = load(root / "parse_index.json")
    assert index["manifest_sha256"] == frozen
    papers = manifest["splits"][split]
    pending = [p["paper_id"] for p in papers if index["documents"].get(p["paper_id"], {}).get("status")
               not in {"complete", "partial", "failed"}]
    if pending:
        raise RuntimeError(f"{split} has {len(pending)} papers awaiting terminal parser state: {pending}")
    records = {p["paper_id"]: index["documents"][p["paper_id"]] for p in papers}
    return manifest, frozen, papers, records


def make_ranker():
    stable = Ranker(ART / "model")
    uniform = ExperimentalRanker(ART / "v2" / "models", "challenger.json")
    hard = ExperimentalRanker(ART / "v2" / "models", "selected.json")
    return stable, uniform.load_model(uniform.selection(stable.model_info())), hard.load_model(hard.selection(stable.model_info()))


def prepared(encoder, rows, count, *, contextual=False):
    ps = tuple(Paragraph(p["paragraph_id"], p["text"], tuple(p["section_path"]), p["section_id"]) for p in rows)
    inputs = [p.get("context_text", p["text"]) if contextual else p["text"] for p in rows]
    passages = encoder.encode(inputs) if ps else np.empty((0, 1024), dtype=np.float32)
    costs = [max(count(p["text"]), count(i)) for p, i in zip(rows, inputs)]
    return rows, ps, passages, costs, BM25(ps) if ps else None


def metrics_for(panel, ids, costs, values, elapsed, rows):
    started = perf_counter()
    candidates = order(ids, values)
    score_ms = elapsed + (perf_counter() - started) * 1000
    metrics, used = panel.rank(candidates, costs)
    top = [{"id": ids[i], "text": rows[i]["text"][:300], "sources": rows[i]["sources"],
            "score": float(values[i])} for i in used[:3]]
    return metrics | {"top": top, "rank_ms": score_ms}


def score_view(name, query, qvec, view, uniform, hard, ablated, alphas):
    rows, paragraphs, pvec, costs, bm25 = view
    ids = [p.id for p in paragraphs]
    panel = EvidencePanel(query["evidence"], rows)
    if not rows:
        score = {}
        for key in (RAW if name == "raw" else (f"{name}_qwen", f"{name}_uniform")):
            score[key] = metrics_for(panel, [], [], [], 0., rows)
        for alpha in alphas:
            score[f"{name}_alpha_{alpha:.2f}"] = metrics_for(panel, [], [], [], 0., rows)
        return score, panel.coverage()
    query_text = query["text"]
    before = perf_counter()
    base = pvec @ qvec
    baseline = (perf_counter() - before) * 1000
    before = perf_counter()
    (same_base, uniform_residual, final), _ = score_vectors(uniform, query_text, paragraphs, qvec, pvec,
                                                                  bm25=bm25)
    uniform_ms = (perf_counter() - before) * 1000
    if not np.array_equal(base, same_base):
        raise ValueError("Qwen and V2 must share the same raw cosine scores")
    score = {
        f"{name}_qwen": metrics_for(panel, ids, costs, base, baseline, rows),
        f"{name}_uniform": metrics_for(panel, ids, costs, final, uniform_ms, rows),
    }
    if name == "raw":
        before = perf_counter()
        hard_final = score_vectors(hard, query_text, paragraphs, qvec, pvec, bm25=bm25)[0][2]
        hard_ms = (perf_counter() - before) * 1000
        before = perf_counter()
        lexical = minmax(bm25.score(query_text))
        lexical_ms = (perf_counter() - before) * 1000
        before = perf_counter()
        v1 = method_scores("ablated", np.column_stack((base, lexical)), {"ablated": ablated})
        v1_ms = (perf_counter() - before) * 1000
        score["raw_hard"] = metrics_for(panel, ids, costs, hard_final, hard_ms, rows)
        score["raw_ablated"] = metrics_for(panel, ids, costs, v1, v1_ms + lexical_ms + baseline, rows)
        score["raw_bm25"] = metrics_for(panel, ids, costs, lexical, lexical_ms, rows)
    for alpha in alphas:
        before = perf_counter()
        residual, adjusted = calibrated(base, uniform_residual, uniform.alpha, alpha)
        elapsed = (perf_counter() - before) * 1000 + (uniform_ms if alpha else baseline)
        item = metrics_for(panel, ids, costs, adjusted, elapsed, rows)
        for hit in item["top"]:
            i = ids.index(hit["id"])
            hit["qwen_cosine"], hit["residual"] = float(base[i]), float(residual[i])
        score[f"{name}_alpha_{alpha:.2f}"] = item
    return score, panel.coverage()


def cause(raw_coverage, raw):
    if not any(g["original_mapping_status"] == "matched" for g in raw_coverage):
        return "E8"
    if not any(g["candidate_available"] for g in raw_coverage):
        return "E1"
    if not any(g["single_paragraph_recovered"] for g in raw_coverage):
        return "E2"
    original, v2 = raw["raw_qwen"]["first_rank"], raw["raw_uniform"]["first_rank"]
    if original is None:
        return "E5"
    if v2 is None or v2 > original:
        return "E6"
    return None


def metrics_summary(cases):
    names = list(cases[0]["methods"])
    output = {}
    for name in names:
        rows = [row["methods"][name] for row in cases]
        multi = [r["multi_complete_at_30"] for r in rows if r["multi_complete_at_30"] is not None]
        output[name] = {key: float(np.mean([row[key] for row in rows])) for key in (*KEYS, "rank_ms")}
        output[name]["multi_complete_at_30"] = float(np.mean(multi)) if multi else None
        output[name]["multi_answerable"] = len(multi)
        profile = "context" if name.startswith("context") else "reconstructed" if name.startswith("reconstructed") else "raw"
        if name in ("selected", "selected_qwen"):
            profile = cases[0]["selection_profile"]
        matched = [q["methods"][name]["mrr_at_30"] for q in cases
                   if any(item["candidate_available"] for item in q["coverage"][profile])]
        output[name]["conditional_questions"] = len(matched)
        output[name]["conditional_mrr_at_30"] = float(np.mean(matched)) if matched else None
    return output


def coverage_summary(cases, papers, profile):
    unique = {(q["paper_id"], item["id"]): item for q in cases for item in q["coverage"][profile]}
    measured = list(unique.values())
    mapped = [x for x in measured if x["original_mapping_status"] == "matched"]
    localized = [x for x in measured if x["candidate_available"]]
    def avg(items, key):
        return float(np.mean([row[key] for row in items])) if items else None
    lengths = [n for p in papers for n in p["profiles"][profile]["tokens"]]
    return {"unique_gold": len(measured), "physical_mapped_gold": len(mapped),
            "evidence_text_coverage": avg(measured, "text_coverage"),
            "evidence_text_coverage_if_mapped": avg(mapped, "text_coverage"),
            "candidate_recall": avg(measured, "candidate_available"),
            "single_paragraph_recovery": avg(measured, "single_paragraph_recovered"),
            "verified_location_rate_all_gold": avg(measured, "localized"),
            "verified_location_rate_recovered": avg(localized, "localized"),
            "candidates": len(lengths), "over_512_body": sum(n > 512 for n in lengths),
            "at_most_32_tokens": sum(n <= 32 for n in lengths),
            "percentiles": {str(p): float(np.percentile(lengths, p)) for p in (25, 50, 75, 95)} if lengths else {}}


def verify_document(paper, record):
    if record["status"] == "failed":
        return {"id": paper["pdf_sha256"], "paragraphs": [], "pages": [], "blocks": []}
    path = Path(record["document_path"])
    doc = load(path)
    if doc["id"] != paper["pdf_sha256"] or record["pdf_sha256"] != paper["pdf_sha256"]:
        raise ValueError(f"Parser cache belongs to a different PDF: {paper['paper_id']}")
    if doc["parser"]["name"] != "MinerU" or doc["parser"]["tier"] != "basic":
        raise ValueError(f"Unexpected parser profile: {doc['parser']}")
    return doc


def evaluate(out, split, papers, index, selection=None):
    stable, uniform, hard = make_ranker()
    ablated = load_head(ART / "model" / "ablated.pt", 2)
    count = token_counter(stable)
    encoder = local_encoder(stable)
    cases, per_paper, status = [], [], Counter()
    before = perf_counter()
    preparation = 0.0
    for paper in papers:
        pid = paper["paper_id"]
        record = index[pid]
        doc = verify_document(paper, record)
        accepted = [q for q in paper["questions"] if q["status"] == "answerable"]
        status.update(q["status"] for q in paper["questions"])
        if any(not q["evidence"] for q in accepted):
            raise ValueError(f"Answerable question has no text labels in {pid}")
        prep = perf_counter()
        qvecs = encoder.encode([q["text"] for q in accepted], query=True)
        recon = reconstruct_document(doc, count_tokens=count)
        orig, reconstructed = doc["paragraphs"], recon["paragraphs"]
        modes = {"raw": prepared(encoder, orig, count),
                 "reconstructed": prepared(encoder, reconstructed, count),
                 "context": prepared(encoder, reconstructed, count, contextual=True)}
        preparation += perf_counter() - prep
        paper_cases = []
        for q, qvec in zip(accepted, qvecs):
            all_methods, coverage = {}, {}
            for profile, view in modes.items():
                alphas = ALPHAS if selection is None and profile != "raw" else ()
                if selection and profile == selection["profile"]:
                    alphas = (selection["alpha"],)
                measured, coverage[profile] = score_view(profile, q, qvec, view, uniform, hard, ablated, alphas)
                all_methods.update(measured)
            if selection:
                profile, alpha = selection["profile"], selection["alpha"]
                all_methods["selected"] = all_methods[f"{profile}_alpha_{alpha:.2f}"]
                all_methods["selected_qwen"] = all_methods[f"{profile}_qwen"]
            paper_cases.append({"paper_id": pid, "qid": q["id"], "question": q["text"],
                "gold": q["evidence"], "coverage": coverage, "methods": all_methods,
                "raw_diagnostic": cause(coverage["raw"], all_methods),
                "selection_profile": selection["profile"] if selection else None})
        cases.extend(paper_cases)
        per_paper.append({"paper_id": pid, "parser_status": record["status"], "parser_pages": len(doc["pages"]),
                         "original_pages": paper["pages"], "questions": len(paper_cases),
                         "reconstruction": recon["metrics"],
                         "profiles": {name: {"tokens": [count(p["text"]) for p in view[0]]}
                                      for name, view in modes.items()},
                         "method_means": metrics_summary(paper_cases) if paper_cases else {}})
        print(split, pid, record["status"], len(orig), "->", len(reconstructed),
              f"{len(paper_cases)} questions", flush=True)
    with (out / f"{split}_predictions.jsonl").open("x", newline="\n", encoding="utf-8") as target:
        for row in cases:
            target.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    save(out / f"{split}_papers.json", per_paper)
    numbers = {"split": split, "papers": len(papers), "answerable_questions": len(cases),
               "question_statuses": dict(status), "parse_status": dict(Counter(p["parser_status"] for p in per_paper)),
               "token_budget": TOKEN_BUDGET, "wall_seconds": perf_counter() - before,
               "shared_preparation_seconds": preparation, "encoder_timing": encoder.timing(),
               "coverage": {profile: coverage_summary(cases, per_paper, profile) for profile in
                            ("raw", "reconstructed", "context")},
               "metrics": metrics_summary(cases)}
    save(out / f"{split}_metrics.json", numbers)
    return numbers, cases


def choose(numbers):
    anchors = numbers["metrics"]["raw_qwen"]
    specs = [{"profile": mode, "alpha": a, "metrics": numbers["metrics"][f"{mode}_alpha_{a:.2f}"]}
             for mode in ("reconstructed", "context") for a in ALPHAS]
    valid = [spec for spec in specs if all(spec["metrics"][k] >= anchors[k] - .02 for k in
                                          ("hit_at_1", "recall_at_10"))]
    if not valid:
        valid = [spec for spec in specs if spec["alpha"] == 0]
        guarded = False
    else:
        guarded = True
    spec = max(valid, key=lambda row: (row["metrics"]["mrr_at_30"], -row["alpha"], row["profile"] == "reconstructed"))
    return spec | {"method": "paperrank-v2-pdf", "recall_and_hit_guard_passed": guarded,
                   "question_ids_used_for_selection": "dev", "weights": "frozen phase07 uniform V2-B"}


def paired(cases, left, right):
    group = defaultdict(list)
    for row in cases:
        group[row["paper_id"]].append(row["methods"][left]["mrr_at_30"] - row["methods"][right]["mrr_at_30"])
    grouped = list(group.values())
    total = np.array([sum(x) for x in grouped])
    count = np.array([len(x) for x in grouped])
    draws = np.random.default_rng(8417).integers(len(grouped), size=(10000, len(grouped)))
    samples = total[draws].sum(axis=1) / count[draws].sum(axis=1)
    return {"left": left, "right": right, "papers": len(grouped), "questions": int(count.sum()),
            "mrr_delta": float(total.sum() / count.sum()), "ci95": np.percentile(samples, [2.5, 97.5]).tolist(),
            "replicates": 10000, "cluster_key": "paper_id"}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=("dev", "holdout"))
    cli.add_argument("--out", type=Path, default=V3)
    args = cli.parse_args()
    torch.set_num_threads(2)
    os.environ.setdefault("PAPERLENS_CACHE", "E:/PaperLensCache")
    out, split = args.out, args.split
    if (out / f"{split}_predictions.jsonl").exists():
        raise SystemExit(f"Existing {split} predictions are read-only.")
    _, manifest_hash, papers, records = load_inputs(out, split)
    freeze = weights_and_code() | {"manifest_sha256": manifest_hash}
    if split == "dev":
        if (out / "holdout_started.json").exists():
            raise SystemExit("Holdout already opened.")
        dev, _ = evaluate(out, split, papers, records)
        save(out / "selection.json", choose(dev) | {"frozen_utc": utc(), **freeze,
              "dev_metrics_sha256": sha(out / "dev_metrics.json")})
    else:
        selection = load(out / "selection.json")
        if any(selection[key] != value for key, value in freeze.items()):
            raise ValueError("Frozen holdout protocol, weights, source code or data changed")
        if selection["dev_metrics_sha256"] != sha(out / "dev_metrics.json"):
            raise ValueError("Development metrics were modified after selection")
        with (out / "holdout_started.json").open("x", encoding="utf-8") as marker:
            json.dump({"utc": utc(), "selection_sha256": sha(out / "selection.json"),
                       "parse_index_sha256": sha(out / "parse_index.json")}, marker)
        metrics, rows = evaluate(out, split, papers, records, selection)
        contrasts = {
            "full_vs_raw_qwen": paired(rows, "selected", "raw_qwen"),
            "full_vs_original_uniform": paired(rows, "selected", "raw_uniform"),
            "reranking_same_input": paired(rows, "selected", "selected_qwen"),
            "reconstruction_qwen": paired(rows, "reconstructed_qwen", "raw_qwen"),
            "reconstruction_uniform": paired(rows, "reconstructed_uniform", "raw_uniform"),
            "uniform_vs_qwen_raw": paired(rows, "raw_uniform", "raw_qwen"),
            "uniform_vs_qwen_reconstructed": paired(rows, "reconstructed_uniform", "reconstructed_qwen"),
            "residual_calibration": paired(rows, "selected", f"{selection['profile']}_uniform"),
        }
        save(out / "evaluation_summary.json", {"phase": 8, "default_method": "ablated",
            "selection": {k: selection[k] for k in ("alpha", "profile", "method")},
            "splits": {"dev": load(out / "dev_metrics.json"), "holdout": metrics}, "contrasts": contrasts,
            "scope": "PDF pipeline holdout; documents previously used in structured QASPER evaluations"})


if __name__ == "__main__":
    main()
