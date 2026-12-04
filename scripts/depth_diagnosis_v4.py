"""Replay one user-reported failure on the existing original and frozen Phase 07 heads.

Run from the repository root with the rank environment using -m scripts.depth_diagnosis_v4.
The production library is only read. The query cache exercise uses an isolated temporary library.
"""
import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import httpx
import numpy as np
import pymupdf
import torch

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "9a0d8ee"


def replay_from_original_checkout():
    """Import exactly the released code even when this script is run after Phase 10."""
    with TemporaryDirectory(dir=ROOT / ".local") as tmp:
        package = subprocess.check_output(["git", "archive", "--format=zip", BASELINE, "paperlens"], cwd=ROOT)
        with ZipFile(io.BytesIO(package)) as archive:
            archive.extractall(tmp)
        env = os.environ | {"PAPERLENS_DEPTH_DIAGNOSTIC_WORKER": "1", "PYTHONPATH": tmp}
        return subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
                              cwd=ROOT, env=env, check=False).returncode


if __name__ == "__main__" and not os.environ.get("PAPERLENS_DEPTH_DIAGNOSTIC_WORKER"):
    raise SystemExit(replay_from_original_checkout())

from paperlens.app import Library
from paperlens.pdf_domain.ranking import local_encoder, local_tokenizer
from paperlens.rank_v2.features import FEATURE_NAMES as V2_NAMES, build_features
from paperlens.rank_v2.runtime import METHOD as HARD, UNIFORM_METHOD as UNIFORM
from paperlens.ranking.features import BM25, DocumentFeatures, FEATURE_NAMES as V1_NAMES, Paragraph, words
from paperlens.ranking.qasper import file_digest


DOC = "b156a023aa9a5e33bda60489962af809a67e748797d4357c790d063739fed2d7"
QUERY = "How are potentially unreliable pseudo-labels handled during training?"
KEYWORDS = "top largest loss regions during training"
GOLD, DISTRACTOR = "p0005-0012", "p0009-0002"
PDF_METHOD = "paperrank-v2-pdf"
METHODS = ("bm25", "qwen", "ablated", "paperrank", "fusion", UNIFORM, HARD, PDF_METHOD)


def digest_text(text):
    return sha256(text.encode("utf-8")).hexdigest()


def init_replay(tmp, cache, parsed_path, profile):
    model_dir = ROOT / "artifacts" / "model"
    meta = json.loads((model_dir / "model.json").read_text("utf-8"))
    embedding_dir = Path(os.environ.get("PAPERLENS_EMBEDDING_DIR", meta["embedding_config"]["model_dir"]))
    lib = Library(Path(tmp), "standard", ROOT / ".venv-parser/Scripts/python.exe", model_dir,
                  embedding_dir, cache, ROOT / "artifacts/v2/models", ROOT / "artifacts/v3/selection.json")
    target = lib.document_json(DOC, profile)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(parsed_path, target)
    return lib


def ranks(response):
    return {p["paragraph_id"]: {"rank": i, "score": p["score"], **({"comparison": p["comparison"]}
            if "comparison" in p else {})} for i, p in enumerate(response["results"], 1)}


def fusion_diagnostic(rankings, ids):
    # Independent reference formula, used to audit both fixed-budget candidate lists.
    def rrf(semantic):
        return sorted(ids, key=lambda key: (
            -(1 / (60 + rankings["bm25"][key]["rank"]) + 1 / (60 + rankings[semantic][key]["rank"])), key))

    names = ("bm25", "qwen", UNIFORM)
    orders = {name: sorted(ids, key=lambda key: rankings[name][key]["rank"]) for name in names}
    orders.update(bm25_qwen=rrf("qwen"), bm25_uniform=rrf(UNIFORM))
    result = {}
    for k in (20, 30):
        top = {name: order[:k] for name, order in orders.items()}
        intersection = set(top["bm25_qwen"]) & set(top["bm25_uniform"])
        result[str(k)] = {
            "one_gold_candidate": {name: {"rank": order.index(GOLD) + 1, "in_budget": GOLD in top[name]}
                                   for name, order in orders.items()},
            "top_ids": top,
            "rrf_intersection_count": len(intersection),
            "rrf_jaccard": len(intersection) / len(set(top["bm25_qwen"]) | set(top["bm25_uniform"])),
        }
    return result


def source_clip(pdf, candidate):
    source = candidate["sources"][0]
    page = pdf[source["page_index"]]
    x1, y1, x2, y2 = source["bbox"]
    assert page.rotation == 0  # These two known source pages are both upright.
    rect = pymupdf.Rect(x1 * page.rect.width - 2, y1 * page.rect.height - 2,
                        x2 * page.rect.width + 2, y2 * page.rect.height + 2)
    text = page.get_text(clip=rect)
    return {"page_number": page.number + 1, "normalized_bbox": source["bbox"],
            "clip_points_with_2pt_margin": list(rect), "embedded_pdf_text": text}


def inspect_features(lib, rows, rankings):
    stable = lib.ranker()
    encoder = local_encoder(stable)
    paras = [Paragraph(p["paragraph_id"], p["text"], tuple(p["section_path"]), p["section_id"]) for p in rows]
    panel = DocumentFeatures(paras, encoder, stable._metadata()["length_stats"])
    v1 = panel.for_query(QUERY)
    q = encoder.encode([QUERY], query=True)[0]
    p = panel.paragraph_vectors
    headings = np.zeros_like(p)
    headings[panel.heading_rows] = panel.heading_vectors
    training = build_features(QUERY, paras, q, p, heading_vectors=headings, bm25=panel.bm25)
    raw_bm25 = BM25(paras).score(QUERY)
    tokenizer = local_tokenizer(encoder.model_dir)
    actual_query = encoder.input_text(QUERY, True)
    tokens = tokenizer(actual_query, return_attention_mask=False)["input_ids"]
    details, consistency = {}, {}
    for method in (UNIFORM, HARD):
        experimental = lib.experimental[method][1]
        model = experimental.load_model(experimental.selection(stable.model_info()))
        with torch.inference_mode():
            scalars = torch.from_numpy(training[:, :model.scalar_count])
            standardized = ((scalars - model.scalar_mean) / model.scalar_scale).clamp(-8, 8)
            question = torch.from_numpy(np.repeat(q[None, :], len(p), axis=0))
            passages = torch.from_numpy(p)
            pq = model.projection(question) * 32
            pp = model.projection(passages) * 32
            inputs = torch.cat((standardized, pq * pp, (pq - pp).abs()), dim=1)
            train_style = model(torch.from_numpy(training), question, passages).numpy()
            manual_score = training[:, 0] + (model.alpha * torch.tanh(model.output(model.hidden(inputs)))).ravel().numpy()
        served = np.array([rankings[method][x.id]["score"] for x in paras])
        consistency[method] = {
            "eval_mode": not model.training, "active_scalars": model.scalar_count,
            "train_shape_to_serving_max_abs": float(np.max(np.abs(train_style - served))),
            "independent_interaction_to_serving_max_abs": float(np.max(np.abs(manual_score - served))),
        }
        np.testing.assert_allclose(served, manual_score, rtol=0, atol=1e-6)
        details[method] = inputs.tolist()
    details_by_id = {}
    matched = set(words(QUERY))
    for i, candidate in enumerate(rows):
        key = candidate["paragraph_id"]
        text = candidate["text"]
        encoded = tokenizer(text, truncation=False, return_attention_mask=False)
        limited = tokenizer(text, max_length=encoder.max_tokens, truncation=True, return_attention_mask=False)
        details_by_id[key] = {
            "v1": v1[i].tolist(), "v2_active": training[i, :7].tolist(), "bm25_raw": float(raw_bm25[i]),
            "literal_query_terms_matched": sorted(matched & set(words(text))),
            "tokens": len(encoded["input_ids"]), "full_tokens_survived": limited["input_ids"] == encoded["input_ids"],
        }
        if key in (GOLD, DISTRACTOR):
            details_by_id[key]["v2_mlp_inputs"] = {m: v[i] for m, v in details.items()}
    return details_by_id, {
        "encoder_namespace": json.loads(encoder.namespace), "query_string": actual_query, "query_tokens": len(tokens),
        "passage_norm_range": [float(n) for n in (np.linalg.norm(p, axis=1).min(), np.linalg.norm(p, axis=1).max())],
        "query_norm": float(np.linalg.norm(q)), "vector_shape": list(p.shape), "vector_dtype": str(p.dtype),
        "v1_feature_names": V1_NAMES, "v2_active_feature_names": V2_NAMES[:7],
        "interaction_checks": consistency,
    }


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--library", type=Path, default=ROOT / ".local/library")
    cmd.add_argument("--out", type=Path, default=ROOT / "artifacts/v4/depth")
    cmd.add_argument("--check-live", action="store_true", help="verify every method's top 30 on the running workbench")
    cmd.add_argument("--raw-cached-only", action="store_true",
                     help="measure the original 83-segment input with cached vectors and CPU heads only")
    args = cmd.parse_args()
    cache = Path(os.environ.setdefault("PAPERLENS_CACHE", "E:/PaperLensCache"))
    pdf_path = args.library / "pdf" / f"{DOC}.pdf"
    assert file_digest(pdf_path) == DOC
    with sqlite3.connect((args.library / "library.sqlite3").resolve().as_uri() + "?mode=ro", uri=True) as db:
        profile, state = db.execute("select profile, state from documents where id=?", (DOC,)).fetchone()
    if state != "ready":
        raise ValueError(f"Source document is {state}; expected completed parse")
    parsed = args.library / "parsed" / f"{DOC}-{profile}" / "document.json"
    args.out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=ROOT / ".local") as temp:
        lib = init_replay(temp, cache, parsed, profile)
        row = {"id": DOC, "profile": profile}
        doc = lib.result(DOC, profile)
        if args.raw_cached_only:
            def disallow_model_forward(_texts):
                raise RuntimeError("Missing frozen Qwen vectors in cache-only raw reproduction")
            encoder = local_encoder(lib.ranker())
            encoder._forward = disallow_model_forward
            results = {}
            for method in ("bm25", "qwen", "ablated", UNIFORM):
                raw = ranks(lib.rank(QUERY, method, len(doc["paragraphs"]), doc["paragraphs"]))
                results[method] = {p: values for p, values in raw.items()
                                   if p in (GOLD, DISTRACTOR) or values["rank"] == 1}
            record = {"source_commit": BASELINE, "document_sha256": DOC, "query": QUERY,
                      "profile": "raw", "candidates": len(doc["paragraphs"]), "results": results,
                      "cache_misses": encoder.cache_misses, "encoder_forward_seconds": encoder.inference_seconds}
            (args.out / "raw_reference.json").write_text(json.dumps(record, indent=2) + "\n", "utf-8")
            return
        candidates = lib.candidate_set(doc, "reconstructed", profile)
        ids = [c["paragraph_id"] for c in candidates]
        assert len(ids) == 82 and len(set(ids)) == 82 and GOLD in ids and DISTRACTOR in ids
        rankings, configs, checks = {}, {}, {}
        for method in METHODS:
            response = lib.search(row, QUERY, method, len(ids), True)
            assert not response["cache_hit"]
            retried = lib.search(row, QUERY, method, len(ids), True)
            assert retried["cache_hit"] and retried["results"] == response["results"]
            assert len(response["results"]) == len(ids)
            rankings[method], configs[method] = ranks(response), response["serving"]
            checks[method] = {"first_cache_hit": False, "second_cache_hit": True}
            if args.check_live:
                live = httpx.post(f"http://127.0.0.1:8765/api/documents/{DOC}/search", trust_env=False, timeout=90,
                                  json={"query": QUERY, "method": method, "limit": 30, "reconstruction": True})
                live.raise_for_status()
                assert ranks(live.json()) == ranks({"results": response["results"][:30]})
                checks[method]["live_top30_exact"] = True
        rows_by_id, features = inspect_features(lib, candidates, rankings)
        changing_profile = lib.search(row, QUERY, "bm25", len(ids), False)
        changing_query = lib.search(row, KEYWORDS, "bm25", len(ids), True)
        assert not changing_query["cache_hit"] and not changing_profile["cache_hit"]
        with pymupdf.open(pdf_path) as pdf, (args.out / "candidate_rankings.jsonl").open("w", encoding="utf-8") as out:
            for c in candidates:
                key = c["paragraph_id"]
                record = {k: c[k] for k in ("paragraph_id", "section_path", "sources", "original_paragraph_ids")}
                record.update(text_sha256=digest_text(c["text"]), features=rows_by_id[key],
                              methods={m: r[key] for m, r in rankings.items()})
                if key in (GOLD, DISTRACTOR):
                    record.update(full_text=c["text"], original_pdf_clip=source_clip(pdf, c))
                out.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        summary = {
            "role": "known development regression; excluded from independent estimates", "document_sha256": DOC,
            "baseline_commit": BASELINE, "parsed_document_sha256": file_digest(parsed), "parser_profile": profile,
            "query": QUERY,
            "raw_count": len(doc["paragraphs"]), "reconstructed_count": len(ids),
            "candidate_ids_texts_hash": digest_text(json.dumps([[p["paragraph_id"], p["text"]] for p in candidates],
                                                             ensure_ascii=False, separators=(",", ":"))),
            "configurations": configs, "features": features, "cache_checks": checks,
            "alternate_profiles_or_query_cache_miss": True,
            "results": {m: {k: v for k, v in ranking.items() if k in (GOLD, DISTRACTOR) or v["rank"] == 1}
                        for m, ranking in rankings.items()},
            "rrf": fusion_diagnostic(rankings, ids),
            "keyword_diagnostic_only": {"query": KEYWORDS, "bm25": {k: r for k, r in ranks(changing_query).items()
                                                                      if k in (GOLD, DISTRACTOR)}},
            "rankings_sha256": file_digest(args.out / "candidate_rankings.jsonl"),
        }
        (args.out / "diagnosis.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8")
        print(json.dumps({m: [r[GOLD]["rank"], r[DISTRACTOR]["rank"]] for m, r in rankings.items()}))


if __name__ == "__main__":
    main()
