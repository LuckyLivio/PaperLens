"""Diagnose retrieval with train/validation evidence only."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from paperlens.ranking.encoders import QwenEncoder
from paperlens.ranking.features import BM25, FEATURE_NAMES, minmax, order, words
from paperlens.ranking.model import load_head, method_scores
from paperlens.ranking.qasper import (
    extract_paper, file_digest, input_paths, load_json, paper_rows, rows,
)

from .data import (
    ARTIFACTS, CACHE_ROOT, MANIFEST, PREPARED, ROOT, Corpus, atomic_json, read_json,
)


CUTS = (1, 3, 5, 10, 20)
BINS = ((2, 2), (3, 3), (4, 5), (6, 10), (11, 20), (21, 10**9))


def v1_features(query, paragraphs, pv, hv, qv, bm25, lengths):
    """Exactly the stable six-feature representation using staged Qwen vectors."""
    cos = pv @ qv
    lexical = bm25.score(query)
    position = np.arange(len(paragraphs), dtype=np.float32) / max(len(paragraphs) - 1, 1)
    same = np.array([left.section_id == right.section_id
                     for left, right in zip(paragraphs, paragraphs[1:])], dtype=bool)
    neighbor = np.zeros_like(cos)
    count = np.zeros_like(cos)
    neighbor[1:] += cos[:-1] * same
    neighbor[:-1] += cos[1:] * same
    count[1:] += same
    count[:-1] += same
    return lexical, np.column_stack((cos, minmax(lexical), hv @ qv, position,
                                     lengths, neighbor / np.maximum(count, 1))).astype(np.float32)


def quantiles(values):
    arr = np.asarray(values)
    return {"p05": float(np.quantile(arr, .05)), "p50": float(np.quantile(arr, .50)),
            "p95": float(np.quantile(arr, .95)), "mean": float(arr.mean())}


def score_levels(relevant_ranks):
    r = sorted(relevant_ranks)
    return {
        "mrr": 1 / r[0],
        **{f"recall@{k}": sum(pos <= k for pos in r) / len(r) for k in CUTS},
        **{f"hit@{k}": float(r[0] <= k) for k in CUTS},
    }


def group_metrics(group):
    mixed = {key: float(np.mean([row["qwen"][key] for row in group])) for key in group[0]["qwen"]}
    mixed["questions"] = len(group)
    mixed["paper_count"] = len({r["paper_id"] for r in group})
    mixed["v1_full_mrr"] = float(np.mean([r["full_rr"] for r in group]))
    mixed["v1_ablated_mrr"] = float(np.mean([r["ablation_rr"] for r in group]))
    mixed["best_gold_rank"] = quantiles([r["ranks"][0] for r in group])
    mixed["first_gold_rank_among_misses"] = {
        (f"{lo}" if lo == hi else f"{lo}–{hi}" if hi < 10**9 else f"{lo}+"):
        sum(lo <= row["ranks"][0] <= hi for row in group)
        for lo, hi in BINS
    }
    mixed["candidate_profiles"] = {}
    for k in (5, 10, 20):
        mixed["candidate_profiles"][f"qwen_top{k}"] = {
            "gold_recall": mixed[f"recall@{k}"],
            "any_gold": mixed[f"hit@{k}"],
            "oracle_mrr_truncated": mixed[f"hit@{k}"],
            "oracle_mrr_tail_kept": float(np.mean([
                1.0 if r["ranks"][0] <= k else r["qwen"]["mrr"] for r in group
            ])),
            "oracle_recall@5": float(np.mean([
                min(5, sum(rank <= k for rank in r["ranks"])) / len(r["ranks"]) for r in group
            ])),
        }
    mixed["candidate_profiles"]["qwen20_union_bm2520"] = {
        "gold_recall": float(np.mean([r["union_gold"] / len(r["ranks"]) for r in group])),
        "any_gold": float(np.mean([r["union_gold"] > 0 for r in group])),
        "oracle_recall@5": float(np.mean([min(5, r["union_gold"]) / len(r["ranks"]) for r in group])),
        "mean_size": float(np.mean([r["union_size"] for r in group])),
    }
    return mixed


def feature_summary(matrices, targets):
    arr = np.concatenate(matrices)
    flags = np.concatenate(targets)
    return {
        name: {
            **quantiles(arr[:, j]),
            "gold_mean": float(arr[flags, j].mean()),
            "candidate_negative_mean": float(arr[~flags, j].mean()),
            "label_pearson": float(np.corrcoef(arr[:, j], flags)[0, 1]),
        } for j, name in enumerate((*FEATURE_NAMES, "raw_bm25"))
    }, np.corrcoef(arr.T).tolist()


def annotation_audit(raw, papers):
    """Audit actual annotation combinations without altering QASPER labels."""
    selected = {p.paper_id for p in papers}
    summary = Counter()
    all_counts = Counter()
    for paper_id, record in raw.items():
        extracted = extract_paper(paper_id, record)
        all_counts.update(extracted.counts)
        if paper_id not in selected:
            continue
        trace_by_id = {t["question_id"]: t for t in extracted.alignment}
        for row in rows(record.get("qas")):
            question_id = str(row.get("question_id"))
            trace = trace_by_id.get(question_id)
            if trace is None:
                continue
            answerable = trace["answerable_annotations"]
            answer_rows = rows(row.get("answers"))
            positives = [set(item.get("candidate_ids", [])) for item in trace["evidence"]
                         if item["status"] in {"exact", "whitespace_nfkc"}]
            summary["questions_seen"] += 1
            if not answerable:
                summary["questions_with_no_answerable_annotation"] += 1
            if 0 < answerable < len(answer_rows):
                summary["mixed_answerability_questions"] += 1
            if trace["status"] != "accepted":
                summary[trace["status"]] += 1
                continue
            summary["accepted_questions"] += 1
            if answerable > 1:
                summary["accepted_with_multiple_answerable_annotations"] += 1
            if len(trace["gold_ids"]) > 1:
                summary["accepted_with_multiple_gold"] += 1
            if any(item["status"] == "ambiguous" for item in trace["evidence"]):
                summary["accepted_with_ambiguous_evidence"] += 1
            if any(item["status"] == "unmatched" for item in trace["evidence"]):
                summary["accepted_with_unmatched_evidence"] += 1
            if 0 < answerable < len(answer_rows):
                summary["accepted_with_mixed_answerability"] += 1
            if answerable <= 1 or not positives:
                continue
            # Recompute each annotator separately against exactly the official alignment rules.
            isolated = []
            for annotation in answer_rows:
                copy = dict(record)
                copy["qas"] = [row | {"answers": [annotation]}]
                paper_only = extract_paper(paper_id, copy)
                isolated.append(len(paper_only.questions[0].gold) if paper_only.questions else 0)
            if len(trace["gold_ids"]) > max(isolated):
                summary["accepted_union_adds_gold_vs_every_single_annotation"] += 1
    return {"selected_papers": dict(summary), "all_official_papers": dict(all_counts)}


def find_phrase(candidate_text, phrases):
    needle_space = " " + " ".join(words(candidate_text)) + " "
    for span in phrases:
        tokens = words(span)
        if 3 <= len(tokens) <= 35 and f" {' '.join(tokens)} " in needle_space:
            return span
    return None


def negative_audit(corpus, path):
    papers = {p.paper_id: p for p in corpus.papers}
    questions, paragraphs = {}, {}
    for paper in papers.values():
        questions.update({(paper.paper_id, q["id"]): q for q in paper.queries})
        paragraphs.update({p.id: p for p in paper.paragraphs})
    counts = Counter(candidate_negative_is_aligned_gold=0, positive_not_aligned_gold=0,
                     ambiguous_evidence_candidate=0)
    details = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            q = questions[row["paper_id"], row["question_id"]]
            positive = paragraphs[row["positive_id"]]
            candidate = paragraphs[row["candidate_negative_id"]]
            counts["triplets"] += 1
            counts["sample_" + row["negative_sampling"]] += 1
            if candidate.id in q["gold"]:
                counts["candidate_negative_is_aligned_gold"] += 1
            if positive.id not in q["gold"]:
                counts["positive_not_aligned_gold"] += 1
            if candidate.id in q.get("ambiguous_ids", []):
                counts["ambiguous_evidence_candidate"] += 1
            if positive.section_id == candidate.section_id:
                counts["same_section_candidate"] += 1
            match = find_phrase(candidate.text, q.get("extractive_answer_phrases", []))
            if match:
                counts["candidate_contains_annotated_extractive_phrase"] += 1
            if match and len(details) < 24:
                details.append(row | {"question": q["text"], "answer_phrase": match,
                                      "candidate_text": candidate.text, "matched_positive_text": positive.text})
    return {"counts": dict(counts), "phrase_proxy_examples": details}


def truncation_audit(corpus, config):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["model_dir"], padding_side="left", local_files_only=True)
    gate = config["max_tokens"]
    document = [(p.id, p.text) for paper in corpus.papers for p in paper.paragraphs]
    gold = {p for paper in corpus.papers for query in paper.queries for p in query["gold"]}
    query = [QwenEncoder.input_text(q["text"], True) for paper in corpus.papers for q in paper.queries]

    def lengths(texts):
        return [count for i in range(0, len(texts), 512)
                for count in tokenizer(texts[i:i + 512], return_length=True,
                                       return_attention_mask=False, truncation=False, verbose=False)["length"]]

    doc_lengths = lengths([row[1] for row in document])
    gold_lengths = [size for size, (pid, _) in zip(doc_lengths, document, strict=True) if pid in gold]
    query_lengths = lengths(query)
    return {"cutoff": gate, "paragraphs": len(document), "distinct_gold_paragraphs": len(gold),
            "queries": len(query), "paragraphs_exceeding": sum(n > gate for n in doc_lengths),
            "gold_paragraphs_exceeding": sum(n > gate for n in gold_lengths),
            "queries_exceeding": sum(n > gate for n in query_lengths),
            "maximum_paragraph_tokens": max(doc_lengths), "maximum_query_tokens": max(query_lengths)}


def collect(corpus, split, manifest, models, length_stats):
    group, matrices, targets = [], [], []
    norm_error = max(
        float(np.max(np.abs(np.linalg.norm(matrix, axis=1) - 1)))
        for matrix in (corpus.paragraph_vectors, corpus.query_vectors)
    )
    subsets = {key: set(manifest[key]) for key in ("historic_train_paper_ids", "historic_validation_paper_ids")}
    for paper in corpus.papers:
        pv, hv = corpus.vectors(paper)
        bm25 = BM25(paper.paragraphs)
        lengths = (np.log1p([len(words(p.text)) for p in paper.paragraphs]) - length_stats["mean"]) / length_stats["std"]
        ids = [p.id for p in paper.paragraphs]
        for q in paper.queries:
            raw_bm, x = v1_features(q["text"], paper.paragraphs, pv, hv,
                                    corpus.query_vectors[q["query_index"]], bm25, lengths)
            gold = set(q["gold"])
            mask = np.asarray([i in gold for i in ids])
            qr = order(ids, x[:, 0])
            br = order(ids, raw_bm)
            ranks = [i + 1 for i, member in enumerate(qr) if ids[member] in gold]
            f_ranks = order(ids, method_scores("paperrank", x, models))
            a_ranks = order(ids, method_scores("ablated", x, models))
            union = set(qr[:20]).union(br[:20])
            group.append({
                "paper_id": paper.paper_id, "query_id": q["id"], "ranks": ranks,
                "historic": paper.paper_id in subsets[
                    "historic_train_paper_ids" if split == "train" else "historic_validation_paper_ids"
                ],
                "qwen": score_levels(ranks),
                "full_rr": next(1 / (i + 1) for i, member in enumerate(f_ranks) if mask[member]),
                "ablation_rr": next(1 / (i + 1) for i, member in enumerate(a_ranks) if mask[member]),
                "union_size": len(union), "union_gold": sum(bool(mask[i]) for i in union),
                "candidate_count": len(ids), "gold_count": len(gold),
                "query_token_count": len(words(q["text"])),
                "qwen_local_score_range": float(np.ptp(x[:, 0])),
                "bm25_local_raw_range": float(np.ptp(raw_bm)),
                "qwen_top1_top2_gap": float(x[qr[0], 0] - x[qr[1], 0]),
                "top1_best_gold_gap": float(x[qr[0], 0] - x[qr[ranks[0] - 1], 0]),
            })
            matrices.append(np.column_stack((x, raw_bm)))
            targets.append(mask)
    feature_stats, feature_corr = feature_summary(matrices, targets)
    families = ["candidate_count", "gold_count", "query_token_count", "qwen_local_score_range",
                "bm25_local_raw_range", "qwen_top1_top2_gap", "top1_best_gold_gap"]
    metrics = group_metrics(group)
    metrics["historic_subset"] = group_metrics([row for row in group if row["historic"]])
    metrics["additional_papers"] = group_metrics([row for row in group if not row["historic"]])
    metrics["query_distribution"] = {
        family: quantiles([row[family] for row in group]) for family in families
    }
    metrics["maximum_unit_norm_error"] = norm_error
    metrics["features"] = feature_stats
    metrics["feature_correlations"] = feature_corr
    return metrics, group


def main():
    import torch

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=CACHE_ROOT / "qasper")
    parser.add_argument("--output", type=Path, default=ARTIFACTS)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    parser.add_argument("--splits", nargs="+", choices=("train", "validation"),
                        default=("validation", "train"))
    parser.add_argument("--audit-tokenizer", action="store_true")
    args = parser.parse_args()
    manifest_path = args.output / MANIFEST
    digest = file_digest(manifest_path)
    manifest = read_json(manifest_path)
    torch.set_num_threads(1)
    v1_paths = ROOT / "artifacts" / "model"
    old = read_json(v1_paths / "model.json")
    models = {
        "paperrank": load_head(v1_paths / "paperrank.pt", 6),
        "ablated": load_head(v1_paths / "ablated.pt", 2),
    }
    for split in args.splits:
        corpus = Corpus(args.prepared, split, digest)
        result, by_question = collect(corpus, split, manifest, models, old["length_stats"])
        raw = dict(paper_rows(load_json(input_paths(args.data)[split])))
        result["annotation_audit"] = annotation_audit(raw, corpus.papers)
        if args.audit_tokenizer:
            result["tokenizer_audit"] = truncation_audit(corpus, old["embedding_config"])
        result["split"] = split
        result["manifest_sha256"] = digest
        atomic_json(args.output / f"diagnosis_{split}.json", result)
        atomic_json(args.output / f"diagnosis_ranks_{split}.json", by_question)
        print(split, result["questions"], result["mrr"], result["recall@20"],
              result["hit@20"], result["v1_full_mrr"], result["v1_ablated_mrr"], flush=True)
        if split == "train":
            atomic_json(args.output / "v1_negative_audit.json",
                        negative_audit(corpus, ROOT / "artifacts" / "train_triplets.jsonl"))


if __name__ == "__main__":
    main()
