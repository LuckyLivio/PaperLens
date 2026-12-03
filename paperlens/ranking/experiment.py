"""Stage the QASPER experiment without opening formal test results during training."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np

from .encoders import QWEN_INSTRUCTION, QWEN_MODEL, QwenEncoder, TfidfEncoder
from .features import DocumentFeatures, FEATURE_NAMES, length_statistics, order, words
from .qasper import SEED, TARGETS, file_digest, freeze_splits, load_selected, normalized, text_digest
from .runtime import CHECKPOINTS, create_encoder


ROOT = Path(__file__).resolve().parents[2]
TRAIN_CONFIG = {
    "seed": SEED, "learning_rate": 0.001, "weight_decay": 0.0001, "batch_size": 128,
    "max_epochs": 20, "patience": 4, "optimizer": "AdamW",
    "loss": "mean(softplus(s_neg - s_pos))", "head_device": "cpu", "early_stop_metric": "validation MRR",
}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_text(path, content):
    scratch = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    scratch.write_text(content, encoding="utf-8", newline="\n")
    scratch.replace(path)


def save_json(path, data):
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def save_jsonl(path, rows):
    atomic_text(path, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def prepare(args):
    artifacts = args.out
    output = artifacts / "data_manifest.json"
    if output.exists():
        raise SystemExit(f"Manifest already frozen at {output}")
    targets = {"train": 10, "validation": 5} if args.smoke else TARGETS
    manifest, stats, selected = freeze_splits(args.data, targets, smoke=args.smoke)
    if not all(selected.values()):
        raise ValueError("Selected manifest has an empty split")
    manifest["protocol_sha256"] = file_digest(ROOT / "benchmarks/protocol.md")
    save_json(output, manifest)
    stats["manifest_sha256"] = file_digest(output)
    save_json(artifacts / "data_stats.json", stats)
    save_json(artifacts / "feature_schema.json", {
        "schema_version": 1, "ordered_features": FEATURE_NAMES,
        "document_order": "candidate order in data_manifest; for PDFs, parsed block order",
        "normalization_fit": "training paragraphs only", "scoring_tie_break": "paragraph_id ascending",
        "protocol_sha256": manifest["protocol_sha256"],
    })
    save_jsonl(artifacts / "alignment.jsonl", (
        {"split": split, **trace}
        for split, papers in selected.items() for paper in papers for trace in paper.alignment
    ))
    samples = []
    for paper in selected["train"]:
        for question in paper.questions:
            gold = next(candidate for candidate in paper.paragraphs if candidate.id in question.gold)
            trace = next(row for row in paper.alignment if row["question_id"] == question.id)
            match = next(e for e in trace["evidence"] if e["candidate_ids"] == [gold.id]
                         and e["status"] in {"exact", "whitespace_nfkc"})
            samples.append({"paper_id": paper.id, "paper_title": paper.title, "question_id": question.id,
                            "query": question.text, "candidate_id": gold.id, "section": gold.section_path,
                            "source_paragraph_prefix": gold.text[:160], "source_paragraph_sha256": text_digest(gold.text),
                            "annotation_evidence_sha256": match["evidence_sha256"], "match_status": match["status"]})
            break
        if len(samples) == 3:
            break
    save_json(artifacts / "alignment_examples.json", samples)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


@dataclass(frozen=True)
class CandidateCase:
    paper_id: str
    question_id: str
    query: str
    ids: tuple[str, ...]
    gold: frozenset[str]
    feats: np.ndarray


def cases_for(papers, encoder, length_stats, split):
    started = perf_counter()
    if isinstance(encoder, QwenEncoder):
        docs = list(dict.fromkeys(
            text for paper in papers for paragraph in paper.paragraphs
            for text in (paragraph.text, paragraph.heading) if text
        ))
        queries = list(dict.fromkeys(q.text for paper in papers for q in paper.questions))
        print(f"{split}: {len(papers)} papers, {len(docs)} unique document/title inputs, {len(queries)} unique queries", flush=True)
        encoder.encode(docs, progress=True)
        encoder.encode(queries, query=True, progress=True)
    cases = []
    for paper in papers:
        document = DocumentFeatures(paper.paragraphs, encoder, length_stats)
        ids = tuple(p.id for p in paper.paragraphs)
        for q in paper.questions:
            feats = document.for_query(q.text)
            if not np.isfinite(feats).all():
                raise ValueError(f"Nonfinite feature for question {q.id}")
            cases.append(CandidateCase(paper.id, q.id, q.text, ids, q.gold, feats))
    timing = encoder.timing()
    timing.update(feature_wall_seconds=perf_counter() - started, questions=len(cases), papers=len(papers))
    print(f"{split}: {len(cases)} complete candidate pools; timing {timing}", flush=True)
    return cases, timing


def duplicate(candidate_norm, candidate_terms, positive_norms, positive_terms):
    if candidate_norm in positive_norms:
        return True
    for terms in positive_terms:
        union_size = len(candidate_terms | terms)
        if union_size and len(candidate_terms & terms) / union_size >= 0.85:
            return True
    return False


def build_triplets(cases, papers):
    text = {p.id: p.text for paper in papers for p in paper.paragraphs}
    norms = {key: normalized(value).casefold() for key, value in text.items()}
    tokens = {key: set(words(value)) for key, value in text.items()}
    positive_feats, negative_feats, rows = [], [], []
    for case in cases:
        positives = [j for j, ident in enumerate(case.ids) if ident in case.gold]
        positive_norms = {norms[ident] for ident in case.gold}
        positive_terms = [tokens[ident] for ident in case.gold]
        eligible = {
            j for j, ident in enumerate(case.ids)
            if ident not in case.gold and not duplicate(norms[ident], tokens[ident], positive_norms, positive_terms)
        }
        bm25 = [j for j in order(case.ids, case.feats[:, 1]) if j in eligible]
        semantic = [j for j in order(case.ids, case.feats[:, 0]) if j in eligible]
        for pos in positives:
            hard = {}
            for ranked, source in ((bm25, "bm25"), (semantic, "semantic")) * 2:
                j = next((element for element in ranked if element not in hard), None)
                if j is not None:
                    hard[j] = source
            pool = sorted(eligible - hard.keys())
            rng = random.Random(f"{SEED}:{case.paper_id}:{case.question_id}:{case.ids[pos]}")
            negatives = list(hard.items()) + [(j, "random") for j in rng.sample(pool, min(4, len(pool)))]
            for neg, source in negatives:
                positive_feats.append(case.feats[pos])
                negative_feats.append(case.feats[neg])
                rows.append({"paper_id": case.paper_id, "question_id": case.question_id,
                             "positive_id": case.ids[pos], "candidate_negative_id": case.ids[neg],
                             "negative_sampling": source})
    if not rows:
        raise ValueError("No training triplets were generated")
    return np.stack(positive_feats), np.stack(negative_feats), rows


def hit_metrics(gold, ranked_ids):
    positions = [i for i, ident in enumerate(ranked_ids, 1) if ident in gold]
    count1 = sum(pos <= 1 for pos in positions)
    count5 = sum(pos <= 5 for pos in positions)
    dcg = sum(1 / math.log2(i + 1) for i in positions if i <= 5)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, 1 + min(5, len(gold))))
    return {
        "hit@1": float(count1 > 0), "hit@5": float(count5 > 0),
        "recall@1": count1 / len(gold), "recall@5": count5 / len(gold),
        "mrr": 1 / positions[0] if positions else 0.0, "ndcg@5": dcg / idcg,
    }, positions


def evaluate(cases, methods, models):
    from .model import method_scores

    rows = []
    times = defaultdict(float)
    totals = defaultdict(lambda: defaultdict(float))
    for case in cases:
        pool_hash = text_digest("\n".join(case.ids))
        for method in methods:
            t0 = perf_counter()
            scores = method_scores(method, case.feats, models)
            ranked = order(case.ids, scores)
            times[method] += perf_counter() - t0
            values, positions = hit_metrics(case.gold, [case.ids[j] for j in ranked])
            for metric, score in values.items():
                totals[method][metric] += score
            rows.append({
                "method": method, "paper_id": case.paper_id, "question_id": case.question_id,
                "candidate_count": len(case.ids), "candidate_pool_sha256": pool_hash,
                "gold_ids": sorted(case.gold), "top_5": [
                    {"paragraph_id": case.ids[j], "score": float(scores[j])} for j in ranked[:5]
                ],
                "gold_positions": positions, **values,
            })
    return {
        method: {**{metric: value / len(cases) for metric, value in totals[method].items()},
                 "rank_total_seconds": times[method], "rank_mean_ms": 1000 * times[method] / len(cases)}
        for method in methods
    }, rows


def fit_head(method, positive, negative, validation, log_path, weights_path):
    import torch
    from .model import head_scores, make_head, load_head

    width = CHECKPOINTS[method][1]
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    pos_all = torch.tensor(positive[:, :width])
    neg_all = torch.tensor(negative[:, :width])
    head = make_head(width)
    optimizer = torch.optim.AdamW(head.parameters(), lr=TRAIN_CONFIG["learning_rate"],
                                  weight_decay=TRAIN_CONFIG["weight_decay"])
    generator = torch.Generator().manual_seed(SEED)
    best = -1.0
    best_epoch = 0
    trace = []
    best_scores = None
    gradient_evidence = None
    report = {
        "method": method, "inputs": width, "parameters": sum(p.numel() for p in head.parameters()),
        "pytorch": torch.__version__, "device": "cpu", "config": TRAIN_CONFIG, "triplets": len(pos_all),
        "epochs": trace,
    }
    for epoch in range(1, TRAIN_CONFIG["max_epochs"] + 1):
        t0 = perf_counter()
        head.train()
        running_loss = 0.0
        batches = torch.randperm(len(pos_all), generator=generator).split(TRAIN_CONFIG["batch_size"])
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            positive_scores = head(pos_all[batch])
            negative_scores = head(neg_all[batch])
            loss = torch.nn.functional.softplus(negative_scores - positive_scores).mean()
            loss.backward()
            first_step = gradient_evidence is None
            if first_step:
                before = torch.cat([param.detach().reshape(-1) for param in head.parameters()])
                gradient_evidence = {
                    "batch": len(batch), "loss": loss.item(), "positive_score_mean": positive_scores.mean().item(),
                    "negative_score_mean": negative_scores.mean().item(),
                    "gradient_l2": torch.cat([param.grad.reshape(-1) for param in head.parameters()]).norm().item(),
                }
            optimizer.step()
            if first_step:
                after = torch.cat([param.detach().reshape(-1) for param in head.parameters()])
                gradient_evidence["weight_delta_l2"] = (after - before).norm().item()
                if not gradient_evidence["gradient_l2"] or not gradient_evidence["weight_delta_l2"]:
                    raise ValueError("The initial optimizer step did not update model parameters")
            running_loss += loss.item() * len(batch)
        head.eval()
        val, _ = evaluate(validation, [method], {method: head})
        mrr = val[method]["mrr"]
        row = {"epoch": epoch, "mean_train_pair_loss": running_loss / len(pos_all),
               "validation": val[method], "epoch_wall_seconds": perf_counter() - t0}
        trace.append(row)
        if mrr > best:
            best, best_epoch = mrr, epoch
            temporary = weights_path.with_name(f".{weights_path.name}.{uuid4().hex}.tmp")
            torch.save(head.state_dict(), temporary)
            temporary.replace(weights_path)
            best_scores = head_scores(head, validation[0].feats[:3]).tolist()
        report.update(best_epoch=best_epoch, best_validation_mrr=best, first_step=gradient_evidence)
        save_json(log_path, report)
        print(f"{method} epoch {epoch}: loss {row['mean_train_pair_loss']:.6f}, validation MRR {mrr:.6f}", flush=True)
        if epoch - best_epoch >= TRAIN_CONFIG["patience"]:
            break
    reloaded = load_head(weights_path, width)
    scores = head_scores(reloaded, validation[0].feats[:3])
    if not np.array_equal(scores, best_scores):
        raise ValueError(f"Reloaded {method} does not reproduce saved scores")
    return reloaded, report, best_scores


def model_inputs():
    return {name: file_digest(ROOT / "paperlens" / "ranking" / name)
            for name in ("experiment.py", "qasper.py", "features.py", "encoders.py", "model.py", "runtime.py")}


def train(args):
    import torch

    artifacts = args.out
    model_dir = artifacts / "model"
    manifest_path = artifacts / "data_manifest.json"
    completed_path = artifacts / "experiment_lock.json"
    if completed_path.exists() or (artifacts / "formal_test_started.json").exists():
        raise SystemExit("Training is frozen for this artifact directory")
    model_dir.mkdir(exist_ok=True)
    manifest = get_json(manifest_path)
    protocol_hash = file_digest(ROOT / "benchmarks/protocol.md")
    if protocol_hash != manifest["protocol_sha256"]:
        raise ValueError("Protocol hash differs from frozen manifest")
    selected = load_selected(args.data, manifest, ("train", "validation"))
    train_paragraphs = [p for paper in selected["train"] for p in paper.paragraphs]
    length_stats = length_statistics(train_paragraphs)
    train_start = now()
    meta = {
        "schema_version": 1, "features": FEATURE_NAMES, "length_stats": length_stats, "started_utc": train_start,
        "manifest_sha256": file_digest(manifest_path), "protocol_sha256": protocol_hash,
        "semantic_method": args.encoder, "embedding_config": {},
    }
    if args.encoder == "qwen":
        if not args.embedding_dir or not args.revision or not args.cache_file:
            raise ValueError("Provide --embedding-dir, --revision, and --cache-file for Qwen")
        if len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision):
            raise ValueError("Pin the Qwen model to its 40-character commit revision")
        meta["embedding_config"] = {
            "model": QWEN_MODEL, "revision": args.revision, "model_dir": str(args.embedding_dir.resolve()),
            "max_tokens": 512, "batch_size": args.embedding_batch, "query_instruction": QWEN_INSTRUCTION,
            "pooling": "last token with left padding then L2 normalize in FP32",
        }
        meta["encoder_sha256"] = file_digest(args.embedding_dir / "model.safetensors")
        encoder = create_encoder(meta, model_dir, args.embedding_dir, args.device, args.cache_file)
        meta["embedding_config"].update(training_device=encoder.device, forward_dtype=str(encoder.dtype))
    else:
        vector_file = model_dir / "tfidf.json.gz"
        encoder = TfidfEncoder.fit([p.text for p in train_paragraphs], vector_file)
        meta["encoder_sha256"] = file_digest(vector_file)
    save_json(artifacts / "training_config.json", {**TRAIN_CONFIG, "semantic_method": args.encoder,
              "embedding_config": meta["embedding_config"], "manifest_sha256": meta["manifest_sha256"],
              "protocol_sha256": protocol_hash})
    train_cases, train_times = cases_for(selected["train"], encoder, length_stats, "train")
    validation, val_times = cases_for(selected["validation"], encoder, length_stats, "validation")
    digest_keys = ("load_seconds", "lookup_seconds", "inference_seconds", "cache_hits", "cache_misses")
    for key in digest_keys:
        if key in val_times:
            val_times[key] -= train_times[key]
    save_json(artifacts / "feature_timing.json", {"train": train_times, "validation": val_times, "device": encoder.device})
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # Keep sample pairs so the training count and selection policy can be checked directly.
    positive, negative, triplets = build_triplets(train_cases, selected["train"])
    save_jsonl(artifacts / "train_triplets.jsonl", triplets)
    data_stats = get_json(artifacts / "data_stats.json")
    data_stats["train"].update(training_triplets=len(triplets),
                              questions_with_triplets=len({(r["paper_id"], r["question_id"]) for r in triplets}))
    save_json(artifacts / "data_stats.json", data_stats)
    print(f"Generated {len(triplets)} training triplets for the two heads", flush=True)
    models, meta["weights_sha256"], best_scores, reports = {}, {}, {}, {}
    for method, (filename, _) in CHECKPOINTS.items():
        path = model_dir / filename
        models[method], reports[method], best_scores[method] = fit_head(
            method, positive, negative, validation, artifacts / f"train_{method}.json", path,
        )
        meta["weights_sha256"][method] = file_digest(path)
    methods = ["bm25", args.encoder, "fusion", "ablated", "paperrank"]
    val_metrics, _ = evaluate(validation, methods, models)
    meta["default_method"] = max(methods, key=lambda m: val_metrics[m]["mrr"])
    meta["training"] = {
        method: {key: report[key] for key in ("inputs", "parameters", "best_epoch", "best_validation_mrr")}
        for method, report in reports.items()
    }
    save_json(artifacts / "validation_metrics.json", val_metrics)
    save_json(artifacts / "reload_fixture.json", {
        "source_question_id": validation[0].question_id,
        "candidate_ids": validation[0].ids[:3],
        "features": validation[0].feats[:3].tolist(), "scores": best_scores, "training_pid": os.getpid(),
    })
    save_json(model_dir / "model.json", meta)
    save_json(completed_path, {
        "created_utc": now(), "smoke": manifest["smoke"], "model_json_sha256": file_digest(model_dir / "model.json"),
        "manifest_sha256": meta["manifest_sha256"], "protocol_sha256": protocol_hash,
        "weights_sha256": meta["weights_sha256"], "code_sha256": model_inputs(),
        "validation_default_method": meta["default_method"], "formal_test_previously_evaluated": False,
    })
    print(f"Frozen {method=} checkpoints and default={meta['default_method']}", flush=True)


def verified_metadata(artifacts):
    model_dir = artifacts / "model"
    frozen = get_json(artifacts / "experiment_lock.json")
    for path, field in ((model_dir / "model.json", "model_json_sha256"),
                        (artifacts / "data_manifest.json", "manifest_sha256"),
                        (ROOT / "benchmarks/protocol.md", "protocol_sha256")):
        if file_digest(path) != frozen[field]:
            raise ValueError(f"Frozen input differs: {path}")
    for method, (name, _) in CHECKPOINTS.items():
        if file_digest(model_dir / name) != frozen["weights_sha256"][method]:
            raise ValueError(f"Frozen weights differ: {method}")
    return get_json(model_dir / "model.json"), frozen


def verify(args):
    from .model import load_head, head_scores

    meta, _ = verified_metadata(args.out)
    fixture = get_json(args.out / "reload_fixture.json")
    features = np.asarray(fixture["features"], dtype=np.float32)
    if os.getpid() == fixture["training_pid"]:
        raise ValueError("Run the checkpoint reload check from a separate process")
    evidence = {"verified_utc": now(), "verification_pid": os.getpid(), "training_pid": fixture["training_pid"],
                "fixture_question_id": fixture["source_question_id"], "methods": {}}
    for method, (name, width) in CHECKPOINTS.items():
        reloaded = load_head(args.out / "model" / name, width)
        values = head_scores(reloaded, features).tolist()
        if values != fixture["scores"][method]:
            raise ValueError(f"Checkpoint scores differ for {method}")
        evidence["methods"][method] = {"sha256": meta["weights_sha256"][method], "scores": values, "exact_match": True}
    save_json(args.out / "checkpoint_reload.json", evidence)
    print(json.dumps(evidence, indent=2), flush=True)


def test(args):
    import torch
    from .model import load_head

    artifacts = args.out
    meta, frozen = verified_metadata(artifacts)
    if frozen["smoke"] or model_inputs() != frozen["code_sha256"]:
        raise ValueError("Test requires the frozen formal protocol and code")
    if not (artifacts / "checkpoint_reload.json").is_file():
        raise ValueError("Run independent checkpoint verification before test")
    started = artifacts / "formal_test_started.json"
    if started.exists() or (artifacts / "metrics.json").exists():
        raise ValueError("A formal test already started for this frozen experiment")
    torch.set_num_threads(1)
    model_dir = artifacts / "model"
    models = {key: load_head(model_dir / name, width) for key, (name, width) in CHECKPOINTS.items()}
    manifest = get_json(artifacts / "data_manifest.json")
    selected = load_selected(args.data, manifest, ("test",))
    encoder = create_encoder(meta, model_dir, args.embedding_dir, args.device, args.cache_file)
    if meta["semantic_method"] == "qwen":
        if file_digest(Path(encoder.model_dir) / "model.safetensors") != meta["encoder_sha256"]:
            raise ValueError("Qwen weights differ from the frozen experiment")
        if str(encoder.dtype) != meta["embedding_config"]["forward_dtype"]:
            raise ValueError("Qwen precision differs from the frozen experiment")
    cases, feature_timing = cases_for(selected["test"], encoder, meta["length_stats"], "test")
    with started.open("x", encoding="utf-8") as marker:
        json.dump({"utc": now(), "lock_sha256": file_digest(artifacts / "experiment_lock.json")}, marker)
    methods = ["bm25", meta["semantic_method"], "fusion", "ablated", "paperrank"]
    metrics, rows = evaluate(cases, methods, models)
    save_jsonl(artifacts / "test_predictions.jsonl", rows)
    findings = []
    per_question = defaultdict(dict)
    for row in rows:
        per_question[(row["paper_id"], row["question_id"])][row["method"]] = row
    for case in cases:
        scores = per_question[(case.paper_id, case.question_id)]
        alternatives = [method for method in methods[:-1] if scores[method]["mrr"] > scores["paperrank"]["mrr"]]
        if alternatives or not scores["paperrank"]["hit@5"]:
            findings.append({"paper_id": case.paper_id, "question_id": case.question_id, "query": case.query,
                             "better_baselines": alternatives, "method_results": scores})
    save_jsonl(artifacts / "error_cases.jsonl", findings)
    numbers = {
        "split": "test", "completed_utc": now(), "papers": len(selected["test"]), "questions": len(cases),
        "candidate_paragraphs": sum(len(p.paragraphs) for p in selected["test"]),
        "question_candidate_pairs": sum(len(case.ids) for case in cases), "gold_pairs": sum(len(case.gold) for case in cases),
        "methods": metrics, "feature_timing": feature_timing, "embedding_device": encoder.device, "ranking_device": "cpu",
        "manifest_sha256": frozen["manifest_sha256"], "experiment_lock_sha256": file_digest(artifacts / "experiment_lock.json"),
        "weights_sha256": meta["weights_sha256"], "encoder_sha256": meta["encoder_sha256"],
        "prediction_file_sha256": file_digest(artifacts / "test_predictions.jsonl"),
        "validation_default_method": frozen["validation_default_method"],
    }
    save_json(artifacts / "metrics.json", numbers)
    print(json.dumps(numbers, ensure_ascii=False, indent=2), flush=True)


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "train", "verify", "test"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--encoder", choices=("qwen", "tfidf"), default="qwen")
    parser.add_argument("--embedding-dir", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--cache-file", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--embedding-batch", type=int, default=32)
    args = parser.parse_args()
    if args.step != "verify" and args.data is None:
        parser.error("--data is required for this step")
    if args.embedding_batch < 1:
        parser.error("--embedding-batch must be positive")
    if args.smoke and args.step != "prepare":
        parser.error("--smoke is a prepare option, use that separate --out directory for training")
    args.out.mkdir(parents=True, exist_ok=True)
    return args


if __name__ == "__main__":
    options = parse()
    {"prepare": prepare, "train": train, "verify": verify, "test": test}[options.step](options)
