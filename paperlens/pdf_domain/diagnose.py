"""Measure the observed BLEU/ROUGE failures and train/serving parity."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

from scripts import v2_pdf_regression as regression
from paperlens.rank_v2.data import Corpus
from paperlens.rank_v2.features import build_features, FEATURE_NAMES
from paperlens.rank_v2.runtime import ExperimentalRanker
from paperlens.ranking.features import Paragraph, order
from paperlens.ranking.runtime import Ranker
from .ranking import compare_pdf, local_encoder, local_tokenizer, score_vectors, token_counter


ROOT = regression.ROOT
ART = ROOT / "artifacts"
V2 = ART / "v2"
V3 = ART / "v3"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def converted(rows):
    return tuple(Paragraph(p["paragraph_id"], p["text"], tuple(p["section_path"]), p["section_id"])
                 for p in rows)


def check_consistency(stable, uniform):
    phase07 = load(V2 / "selection_lock.json")
    corpus = Corpus(V2, "train", phase07["manifest_sha256"])
    sample = next(p for p in corpus.papers if p.queries)
    qa = sample.queries[0]
    trained_p, trained_h = corpus.vectors(sample)
    trained_q = corpus.query_vectors[qa["query_index"]]
    stable_encoder = local_encoder(stable)
    serving_p = stable_encoder.encode([row.text for row in sample.paragraphs])
    serving_q = stable_encoder.encode([qa["text"]], query=True)[0]
    expected_features = build_features(qa["text"], sample.paragraphs, trained_q, trained_p,
                                       heading_vectors=trained_h)
    expected = []
    model = uniform.load_model(uniform.selection(stable.model_info()))
    def capture(_module, args):
        expected.append(args[0].detach().clone())
    hook = model.hidden[0].register_forward_pre_hook(capture)
    with patch("paperlens.rank_v2.features.build_features", wraps=build_features) as measured:
        old = uniform.compare(stable, qa["text"], sample.paragraphs, limit=len(sample.paragraphs))
    hook.remove()
    serve_args = measured.call_args
    serving_features = build_features(*serve_args.args, **serve_args.kwargs)
    effective = model.scalar_count
    with torch.inference_mode():
        q = torch.from_numpy(serving_q)
        p = torch.from_numpy(serving_p)
        width = p.shape[-1]
        w = model.projection.weight
        projected_q = (q @ w.T) * width ** .5
        projected_p = (p @ w.T) * width ** .5
        norm = ((torch.from_numpy(expected_features[:, :effective]) - model.scalar_mean) /
                model.scalar_scale).clamp(-8, 8)
        reference = torch.cat((norm, projected_q * projected_p, (projected_q - projected_p).abs()), dim=1)
    new = compare_pdf(stable, uniform, qa["text"], sample.paragraphs, alpha=model.alpha,
                      limit=len(sample.paragraphs))
    zero = compare_pdf(stable, uniform, qa["text"], sample.paragraphs, alpha=0, limit=len(sample.paragraphs))
    independent, _ = score_vectors(model, qa["text"], sample.paragraphs, trained_q, trained_p)
    qwen = stable.rank(qa["text"], sample.paragraphs, "qwen", limit=len(sample.paragraphs))
    checks = {
        "training_candidate_example": {"paper_id": sample.paper_id, "qid": qa["id"],
                                        "same_qasper_candidates": len(sample.paragraphs)},
        "namespace_training": corpus.index["namespace"], "namespace_serving": json.loads(stable_encoder.namespace),
        "dtype": str(serving_p.dtype), "dimension": serving_p.shape[1], "standardized_scalar_clip": [-8, 8],
        "checkpoint_sha256": sha(V2/"models"/"selected_random_only.pt"),
        "query_instruction_exact": corpus.index["namespace"] == json.loads(stable_encoder.namespace),
        "tokenizer_padding_side": local_tokenizer(stable_encoder.model_dir).padding_side,
        "max_tokens": stable_encoder.max_tokens,
        "question_vector_max_abs_diff": float(np.max(np.abs(trained_q - serving_q))),
        "paragraph_vector_max_abs_diff": float(np.max(np.abs(trained_p - serving_p))),
        "p_norm_max_error": float(np.max(np.abs(np.linalg.norm(serving_p, axis=1) - 1))),
        "enabled_scalar_max_abs_diff": float(np.max(np.abs(
            expected_features[:, :effective] - serving_features[:, :effective]))),
        "projection_interaction_max_abs_diff": float((expected[0] - reference).abs().max()),
        "used_scalars": list(FEATURE_NAMES[:effective]), "model_eval_mode": not model.training, "alpha": model.alpha,
        "original_and_v3_result_rows_equal": old == new,
        "training_order_and_serving_equal": [p.id for p in [sample.paragraphs[i] for i in
                order([x.id for x in sample.paragraphs], independent[2])]] == [x["paragraph_id"] for x in old["results"]],
        "alpha_zero_qwen_equal": [(r["paragraph_id"], r["score"]) for r in zero["results"]] == qwen,
    }
    checkpoint_meta = load(ART / "qwen_source.json")
    checkpoint = Path(stable_encoder.model_dir) / "model.safetensors"
    checks["installed_qwen_weight_sha256"] = sha(checkpoint)
    checks["qwen_weight_matches_source"] = checks["installed_qwen_weight_sha256"] == checkpoint_meta["sha256"]["model.safetensors"]
    assert checks["qwen_weight_matches_source"] and checks["query_instruction_exact"]
    assert checks["enabled_scalar_max_abs_diff"] < 2e-6 and checks["projection_interaction_max_abs_diff"] < 1e-5
    assert checks["original_and_v3_result_rows_equal"] and checks["training_order_and_serving_equal"]
    assert checks["alpha_zero_qwen_equal"]
    return checks


def run(out, cache):
    stable = Ranker(ART / "model")
    uniform = ExperimentalRanker(V2 / "models", "challenger.json")
    hard = ExperimentalRanker(V2 / "models", "selected.json")
    count = token_counter(stable)
    cases, full = [], []
    sensitivity = {"short_at_most_32": [], "medium_33_to_246": [], "long_over_246": []}
    for spec in load(regression.FIXTURE)["documents"]:
        pdf = cache / "parser" / "papers" / spec["filename"]
        path = ROOT / spec["parse_directory"] / "document.json"
        doc = load(path)
        assert sha(path) == spec["parser_document_sha256"] and sha(pdf) == spec["sha256"]
        anchors = regression.paragraph_sources(doc, spec, pdf)
        paragraphs = converted(doc["paragraphs"])
        by_id = {row["paragraph_id"]: row for row in doc["paragraphs"]}
        blocks = {row["block_id"]: row for row in doc["blocks"]}
        counts = Counter()
        for p in doc["paragraphs"]:
            for loc in p["sources"]:
                counts[blocks[loc["block_id"]]["type"]] += 1
        lengths = {p.id: count(p.text) for p in paragraphs}
        for qa in spec["cases"]:
            golds = {g["paragraph_id"] for g in qa["evidence"]}
            result = uniform.compare(stable, qa["question"], paragraphs, limit=len(paragraphs))
            other = hard.compare(stable, qa["question"], paragraphs, limit=len(paragraphs))
            qwen = {r["paragraph_id"]: r["comparison"]["qwen_rank"] for r in result["qwen_results"]}
            v2 = {r["paragraph_id"]: r for r in result["results"]}
            hard_ranks = {r["paragraph_id"]: r["comparison"]["v2_rank"] for r in other["results"]}
            first_qwen = min(qwen[g] for g in golds)
            first_uniform = min(v2[g]["comparison"]["v2_rank"] for g in golds)
            evidence = []
            for g in sorted(golds):
                loc = by_id[g]["sources"]
                coverage = next(row for row in anchors if row["case"] == qa["id"] and row["paragraph_id"] == g)
                pages = sorted({part["page_index"] + 1 for part in loc})
                evidence.append({"paragraph_id": g, "qwen": qwen[g], "uniform": v2[g]["comparison"]["v2_rank"],
                                 "hard": hard_ranks[g], "tokens": lengths[g], "source_pages": pages,
                                 "locations": loc, "parsing_anchor_coverage": coverage["source_box_anchor_coverage"],
                                 "section_name": by_id[g]["section_path"], "text": by_id[g]["text"],
                                 "starts_lowercase": by_id[g]["text"][0].islower(),
                                 "ends_with_terminal": by_id[g]["text"].rstrip()[-1] in ".?!",
                                 **v2[g]["comparison"]})
            lost_to = []
            qwen_best = min(golds, key=qwen.get)
            for p in result["results"]:
                ix = p["paragraph_id"]
                if ix not in golds and p["comparison"]["v2_rank"] < first_uniform and qwen[ix] > first_qwen:
                    lost_to.append({"paragraph_id": ix, "text": by_id[ix]["text"][:280],
                                    "source_pages": sorted({s["page_index"] + 1 for s in by_id[ix]["sources"]}),
                                    **p["comparison"]})
            reason = "E6" if first_uniform > first_qwen else None
            cases.append({"pdf": spec["filename"], "id": qa["id"], "question": qa["question"],
                          "first_qwen": first_qwen, "first_uniform": first_uniform,
                          "first_hard": min(hard_ranks[g] for g in golds), "primary_error": reason,
                          "anchor_count": len(evidence), "gold": evidence,
                          "old_qwen_best": qwen_best, "promoted_above_gold": lost_to,
                          "parser_source_types": dict(counts), "paragraph_tokens": list(lengths.values())})
            for ix, row in v2.items():
                size = lengths[ix]
                bucket = "short_at_most_32" if size <= 32 else "medium_33_to_246" if size <= 246 else "long_over_246"
                sensitivity[bucket].append(abs(row["comparison"]["residual"]))
                full.append({"case": qa["id"], "pdf": spec["filename"], "tokens": size,
                             "gold": ix in golds, "sections": by_id[ix]["section_path"],
                             "sources": by_id[ix]["sources"], **row})
    with (out / "diagnosis_candidates.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for row in full:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    write(out / "legacy_diagnosis.json", {"cases": cases,
          "candidate_score_rows": len(full), "length_sensitivity_descriptive": {
          key: {"pairs": len(rows), "median_abs_residual": median(rows) if rows else None}
          for key, rows in sensitivity.items()}})
    write(out / "consistency.json", check_consistency(stable, uniform))
    print(f"Real PDF rows {len(full)}, seven annotated questions; actual train/serving parity passed")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=V3)
    cli.add_argument("--cache", type=Path, default=Path("E:/PaperLensCache"))
    args = cli.parse_args()
    torch.set_num_threads(2)
    run(args.out, args.cache)


if __name__ == "__main__":
    main()
