"""Train the predeclared V2 arms and score the fresh holdout after selection."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from paperlens.ranking.features import BM25, order, words
from paperlens.ranking.model import load_head, method_scores
from paperlens.ranking.qasper import file_digest
from .data import Corpus
from .features import build_features, FEATURE_NAMES
from .mining import MiningDocument
from .model import ResidualRanker

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "artifacts"
PROTOCOL = ROOT / "benchmarks" / "v2" / "protocol.md"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
CANDIDATE_POLICY = "same-paper/full"
SEED = 17
KS = (1, 3, 5, 10)
TEMPERATURE = .06
BATCH = 256
MAX_EPOCHS = 16
PATIENCE = 4
LEARNING_RATE = .001
WEIGHT_DECAY = .001
RECALL_TOLERANCE = .01
MATERIAL_MRR = .02
BASELINES = ("bm25", "qwen", "fusion", "paperrank", "ablated")
CODE_FILES = ("experiment.py", "data.py", "features.py", "model.py", "mining.py")


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8", newline="\n")
    pending.replace(path)


def save_rows(path, rows):
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    pending.replace(path)


@dataclass(frozen=True)
class Query:
    paper: str
    question: dict
    ids: tuple
    start: int
    stop: int
    paper_index: int

    @property
    def gold(self):
        return set(self.question["gold"])


class Cases:
    def __init__(self, out, split, manifest_hash, length_stats, mine=False):
        started = perf_counter()
        self.source = Corpus(out, split, manifest_hash)
        self.questions = []
        self.mining_documents = []
        q_rows, p_rows, panels, lengths = [], [], [], []
        rows = 0
        for paper_index, paper in enumerate(self.source.papers):
            paragraphs = paper.paragraphs
            pvec, hvec = self.source.vectors(paper)
            bm25 = BM25(paragraphs)
            ids = tuple(p.id for p in paragraphs)
            if mine:
                self.mining_documents.append(MiningDocument(paragraphs))
            word_lengths = np.log1p([len(words(p.text)) for p in paragraphs])
            z_lengths = (word_lengths - length_stats["mean"]) / length_stats["std"]
            for q in paper.queries:
                qidx = q["query_index"]
                scalars = build_features(q["text"], paragraphs, self.source.query_vectors[qidx], pvec,
                                         heading_vectors=hvec, bm25=bm25)
                stop = rows + len(ids)
                self.questions.append(Query(paper.paper_id, q, ids, rows, stop, paper_index))
                panels.append(scalars)
                lengths.append(z_lengths)
                p_rows.append(np.arange(paper.paragraph_start, paper.paragraph_start + len(ids)))
                q_rows.append(np.full(len(ids), qidx, dtype=np.int64))
                rows = stop
        self.x = np.concatenate(panels)
        self.v1_x = np.column_stack((
            self.x[:, 0], self.x[:, 1], self.x[:, 7], self.x[:, 9], np.concatenate(lengths), self.x[:, 8]
        )).astype(np.float32)
        self.q_rows = np.concatenate(q_rows)
        self.p_rows = np.concatenate(p_rows)
        self.feature_seconds = perf_counter() - started

    def positions(self, ranking, q):
        gold = q.gold
        return [rank for rank, row in enumerate(ranking, 1) if q.ids[row] in gold]

    def mine(self, strategy, out):
        positives, negatives, weights, paper_ids = [], [], [], []
        counts = Counter()
        examples = {group: [] for group in ("random", "qwen_hard", "bm25_hard", "section_hard", "protected")}
        triplets = []
        for q in self.questions:
            panel = self.x[q.start:q.stop]
            samples, stats = self.mining_documents[q.paper_index].mine(q.question, panel, SEED, strategy)
            counts.update(stats)
            for sample in samples:
                positives.append(q.start + sample.positive)
                negatives.append(q.start + sample.negative)
                weights.append(sample.weight)
                paper_ids.append(q.paper_index)
                row = {"paper_id": q.paper, "question_id": q.question["id"],
                       "positive": q.ids[sample.positive], "negative": q.ids[sample.negative],
                       "group": sample.group, "weight": sample.weight, "protection": sample.protection}
                triplets.append(row)
                group = sample.group
                example = row | {"qwen": float(panel[sample.negative, 0]),
                                 "bm25": float(panel[sample.negative, 1])}
                if len(examples[group]) < 5:
                    examples[group].append(example)
                if sample.weight < 1 and len(examples["protected"]) < 8:
                    examples["protected"].append(example)
        unique = {(row["paper_id"], row["question_id"], row["positive"], row["negative"]) for row in triplets}
        if len(unique) != len(triplets):
            raise ValueError("Duplicate sampled training triplet")
        save_rows(out / f"triplets_{strategy}.jsonl", triplets)
        unique_negatives = {(row["paper_id"], row["question_id"], row["negative"]) for row in triplets}
        save(out / f"mining_{strategy}.json", {
            "seed": SEED, "questions": len(self.questions), "papers": len(self.source.papers),
            "positive_question_paragraph_pairs": counts["annotated_positives"],
            "unique_sampled_negative_question_paragraph_pairs": len(unique_negatives),
            "historical_prefix_triplets": sum(i < 120 for i in paper_ids),
            "counts": dict(counts), "examples": examples,
        })
        return tuple(np.asarray(a, dtype=dtype) for a, dtype in (
            (positives, np.int64), (negatives, np.int64), (weights, np.float32), (paper_ids, np.int64)
        ))


class TorchCases:
    def __init__(self, cases, device):
        self.x = torch.as_tensor(cases.x, device=device)
        self.p_rows = torch.as_tensor(cases.p_rows, device=device)
        self.q_rows = torch.as_tensor(cases.q_rows, device=device)
        self.p = torch.tensor(cases.source.paragraph_vectors, device=device)
        self.q = torch.tensor(cases.source.query_vectors, device=device)

    def score(self, net, indices, interaction):
        if interaction:
            return net(self.x[indices], self.q[self.q_rows[indices]], self.p[self.p_rows[indices]])
        return net(self.x[indices])


def per_question(gold_positions, total_gold):
    row = {"mrr": 1.0 / gold_positions[0] if gold_positions else 0.0}
    for k in KS:
        row[f"recall@{k}"] = sum(position <= k for position in gold_positions) / total_gold
    return row


def means(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in ("mrr", *(f"recall@{k}" for k in KS))}


def quick_metrics(scores, cases):
    rows = []
    for q in cases.questions:
        ranking = order(q.ids, scores[q.start:q.stop])
        rows.append(per_question(cases.positions(ranking, q), len(q.gold)))
    return means(rows)


def bundle_model(out, spec):
    path = out / "models" / spec["checkpoint"]
    if file_digest(path) != spec["sha256"]:
        raise ValueError(f"V2 weight bytes changed: {path}")
    model = ResidualRanker(**spec["config"])
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval()


def scores_v2(net, spec, cases, q):
    indices = slice(q.start, q.stop)
    x = torch.from_numpy(cases.x[indices])
    with torch.inference_mode():
        if spec["config"]["variant"] == "b":
            p = torch.from_numpy(np.asarray(cases.source.paragraph_vectors[cases.p_rows[indices]]))
            qvec = torch.from_numpy(np.asarray(cases.source.query_vectors[cases.q_rows[indices]]))
            return net(x, qvec, p).numpy()
        return net(x).numpy()


def evaluate(cases, out, specs, report_name):
    v1 = {name: load_head(V1 / "model" / f"{name}.pt", width)
          for name, width in (("paperrank", 6), ("ablated", 2))}
    nets = {name: bundle_model(out, spec) for name, spec in specs.items()}
    summary, records = {}, []
    for name in (*BASELINES, *nets):
        rows, elapsed = [], []
        for q in cases.questions:
            before = perf_counter()
            if name in nets:
                scores = scores_v2(nets[name], specs[name], cases, q)
            else:
                scores = method_scores(name, cases.v1_x[q.start:q.stop], v1)
            ordering = order(q.ids, scores)
            elapsed.append((perf_counter() - before) * 1000)
            positions = cases.positions(ordering, q)
            ranking = [{"paragraph_id": q.ids[i], "score": float(scores[i])} for i in ordering[:10]]
            row = per_question(positions, len(q.gold)) | {
                "method": name, "paper_id": q.paper, "question_id": q.question["id"],
                "candidate_count": len(q.ids), "gold": sorted(q.gold), "gold_positions": positions, "top10": ranking,
            }
            rows.append(row)
        summary[name] = means(rows) | {"rank_mean_ms": float(np.mean(elapsed)),
                                      "rank_p95_ms": float(np.percentile(elapsed, 95))}
        records.extend(rows)
    report = {"questions": len(cases.questions), "papers": len(cases.source.papers),
              "candidate_pairs": len(cases.x), "shared_feature_wall_seconds": cases.feature_seconds,
              "ranking_device": "cpu", "candidate_policy": CANDIDATE_POLICY, "methods": summary}
    save(out / f"{report_name}_metrics.json", report)
    save_rows(out / f"{report_name}_predictions.jsonl", records)
    return report, records


def run_training(name, config, seed, pair_data, train, val, raw_train, raw_val, out,
                 device, strategy="hard", paper_limit=None):
    pos, neg, weights, paper_indices = pair_data
    selected = np.arange(len(pos)) if paper_limit is None else np.flatnonzero(paper_indices < paper_limit)
    scalar_count = len(FEATURE_NAMES) if config["structure"] else 7
    if paper_limit is None:
        fit = raw_train.x[:, :scalar_count]
    else:
        cutoff = max(q.stop for q in raw_train.questions if q.paper_index < paper_limit)
        fit = raw_train.x[:cutoff, :scalar_count]
    torch.manual_seed(seed)
    net = ResidualRanker(**config).to(device)
    net.set_standardization(fit.mean(0), fit.std(0))
    param_count = sum(p.numel() for p in net.parameters())
    optimizer = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    pos, neg, weights = (torch.as_tensor(a, device=device) for a in (pos, neg, weights))
    rng = np.random.default_rng(seed)
    interaction = config["variant"] == "b"
    state, best_epoch, best = None, 0, -1.0
    history = []
    first_step = None
    for epoch in range(1, MAX_EPOCHS + 1):
        started = perf_counter()
        batch_order = rng.permutation(selected)
        net.train()
        totals = torch.zeros(2, device=device)
        for start in range(0, len(batch_order), BATCH):
            ids = torch.as_tensor(batch_order[start:start + BATCH], device=device)
            optimizer.zero_grad(set_to_none=True)
            p = train.score(net, pos[ids], interaction)
            n = train.score(net, neg[ids], interaction)
            losses = F.softplus((n - p) / TEMPERATURE)
            weights_sum = weights[ids].sum()
            weighted = torch.dot(losses, weights[ids])
            loss = weighted / weights_sum
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            previous = net.output.weight.detach().clone() if first_step is None else None
            optimizer.step()
            if previous is not None:
                first_step = {"gradient_l2": float(grad_norm),
                              "output_update_l2": float((net.output.weight.detach() - previous).norm())}
            totals += torch.stack((weighted.detach(), weights_sum))
        net.eval()
        with torch.inference_mode():
            validation_scores = torch.cat([
                val.score(net, slice(i, i + 8192), interaction) for i in range(0, len(raw_val.x), 8192)
            ]).cpu().numpy()
        metric = quick_metrics(validation_scores, raw_val)
        item = {"epoch": epoch, "loss": float((totals[0] / totals[1]).item()),
                "validation": metric, "seconds": perf_counter() - started}
        history.append(item)
        print(f"{name} seed {seed} epoch {epoch:02d}: loss {item['loss']:.5f}; val MRR {metric['mrr']:.6f}; "
              f"{item['seconds']:.2f} seconds", flush=True)
        if metric["mrr"] > best + 1e-10:
            best = metric["mrr"]
            best_epoch = epoch
            state = {key: tensor.detach().cpu().clone() for key, tensor in net.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    path = out / "models" / f"{name}.pt"
    torch.save(state, path)
    spec = {"name": name, "checkpoint": path.name, "sha256": file_digest(path), "config": config,
            "seed": seed, "parameters": param_count, "train_device": str(device),
            "strategy": strategy, "papers": paper_limit or len(raw_train.source.papers),
            "triplets": len(selected), "best_epoch": best_epoch,
            "first_step": first_step, "validation": history[best_epoch - 1]["validation"]}
    save(out / "training" / f"{name}.json", spec | {"history": history})
    return spec


def config(variant, alpha, structure=False, residual=True):
    return {"variant": variant, "alpha": alpha, "width": 32 if variant == "a" else 64,
            "projection": 32, "dropout": .10 if variant == "a" else .18,
            "structure": structure, "residual": residual}


def best_spec(specs):
    return max(specs, key=lambda spec: (spec["validation"]["mrr"], -spec["config"]["alpha"]))


def source_hashes(out):
    directory = Path(__file__).parent
    return {"manifest_sha256": file_digest(out / "data_manifest.json"),
            "protocol_sha256": file_digest(PROTOCOL),
            "code_sha256": {name: file_digest(directory / name) for name in CODE_FILES},
            "v1_sha256": {name: file_digest(V1 / "model" / name)
                          for name in ("model.json", "paperrank.pt", "ablated.pt")}}


def train(args):
    out = args.out
    if any((out / marker).exists() for marker in ("selection_lock.json", "test_started.json")):
        raise SystemExit("Phase 07 training is frozen in this output directory.")
    if not (out / "diagnosis_validation.json").is_file():
        raise SystemExit("Complete the train/validation diagnosis before training.")
    sources = source_hashes(out)
    if (out / "test" / "index.json").exists():
        raise SystemExit("Holdout features already exist before model selection; retain isolation.")
    save(out / "training_config.json", {
        **sources, "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "batch_size": BATCH,
        "max_epochs": MAX_EPOCHS, "temperature": TEMPERATURE, "patience": PATIENCE, "seed": SEED,
        "candidate_policy": CANDIDATE_POLICY, "bootstrap_seed": 20261204,
        "validation_selection": "max MRR after -0.01 absolute Recall@1/@5 guard if any qualify",
    })
    v1_meta = load_json(V1 / "model" / "model.json")
    raw_train = Cases(out, "train", sources["manifest_sha256"], v1_meta["length_stats"], mine=True)
    raw_val = Cases(out, "validation", sources["manifest_sha256"], v1_meta["length_stats"])
    (out / "models").mkdir(parents=True, exist_ok=True)
    hard = raw_train.mine("hard", out)
    random = raw_train.mine("random", out)
    if len(hard[0]) != len(random[0]):
        raise ValueError("Negative-mining control must preserve total pair budget")
    device = torch.device(args.device)
    train_cases = TorchCases(raw_train, device)
    val_cases = TorchCases(raw_val, device)
    qwen = quick_metrics(raw_val.x[:, 0], raw_val)
    print(f"Validation baseline Qwen {qwen}; train pairs {len(hard[0])}", flush=True)

    def fit(name, settings, seed=SEED, strategy="hard", limit=None):
        return run_training(name, settings, seed, hard if strategy == "hard" else random,
                            train_cases, val_cases, raw_train, raw_val, out, device, strategy, limit)

    a_arms = [fit(f"a_alpha{tag}", config("a", alpha)) for tag, alpha in ((8, .08), (16, .16))]
    a_best = best_spec(a_arms)
    structured = fit("a_structure", a_best["config"] | {"structure": True})
    b_arms = [fit(f"b_alpha{tag}", config("b", alpha)) for tag, alpha in ((8, .08), (16, .16))]
    b_best = best_spec(b_arms)
    primary_candidates = a_arms + [structured] + b_arms
    guarded = [spec for spec in primary_candidates if all(
        spec["validation"][metric] >= qwen[metric] - RECALL_TOLERANCE for metric in ("recall@1", "recall@5")
    )]
    selected = best_spec(guarded or primary_candidates)
    settings = selected["config"]
    print(f"Validation selected {selected['name']} with MRR {selected['validation']['mrr']:.6f}", flush=True)
    controls = {
        "selected_random_only": fit("selected_random_only", settings, strategy="random"),
        "selected_120_papers": fit("selected_120_papers", settings, limit=120),
        "selected_no_residual": fit("selected_no_residual", settings | {"residual": False}),
    }
    if settings["variant"] == "b":
        controls["selected_no_interaction"] = fit("selected_no_interaction", settings | {"variant": "a"})
    else:
        controls["b_no_interaction"] = fit("b_no_interaction", b_best["config"] | {"variant": "a"})
    if settings["structure"]:
        controls["selected_no_structure"] = a_best
    seeds = {"selected_seed23": fit("selected_seed23", settings, seed=23),
             "selected_seed41": fit("selected_seed41", settings, seed=41)}
    specs = {"v2_a": a_best, "v2_a_structure": structured, "v2_b": b_best, "v2_selected": selected, **controls, **seeds}
    evaluation, _ = evaluate(raw_val, out, specs, "validation")
    validation_delta = evaluation["methods"]["v2_selected"]["mrr"] - evaluation["methods"]["qwen"]["mrr"]
    release = selected | {
        "embedding_revision": REVISION, "candidate_policy": CANDIDATE_POLICY,
        "selection": {"validation_mrr_delta": validation_delta, "within_recall_guard": bool(guarded),
                      "material_mrr_threshold": MATERIAL_MRR, "validation_material_uplift": validation_delta >= MATERIAL_MRR},
    }
    save(out / "models" / "selected.json", release)
    lock = {"frozen_utc": utc(), **sources, "specs": specs, "qwen_validation": qwen,
            "selected": release, "selected_json_sha256": file_digest(out / "models" / "selected.json"),
            "search_candidates": a_arms + [structured] + b_arms,
            "negative_controls": sorted(controls), "test_previously_scored_by_v2": False,
            "embedding_revision": REVISION, "candidate_policy": CANDIDATE_POLICY}
    save(out / "selection_lock.json", lock)


def confidence(records, test_metrics):
    def identity(row):
        return row["paper_id"], row["question_id"]

    qwen = {identity(row): row for row in records if row["method"] == "qwen"}
    results = {}
    for name in test_metrics["methods"]:
        if name == "qwen":
            continue
        entries = [row for row in records if row["method"] == name]
        if len(entries) != len(qwen) or set(map(identity, entries)) != qwen.keys():
            raise ValueError(f"Method {name} does not share the Qwen question pool")
        deltas = np.array([r["mrr"] - qwen[identity(r)]["mrr"] for r in entries])
        paper_groups = sorted({r["paper_id"] for r in entries})
        paper_index = {key: i for i, key in enumerate(paper_groups)}
        membership = np.array([paper_index[r["paper_id"]] for r in entries])
        paper_sum = np.bincount(membership, weights=deltas)
        paper_count = np.bincount(membership)
        rng_question = np.random.default_rng(20261204)
        rng_paper = np.random.default_rng(20261205)
        question_samples, paper_samples = [], []
        for _ in range(20):
            picks = rng_question.integers(len(deltas), size=(500, len(deltas)))
            question_samples.extend(deltas[picks].mean(axis=1))
            picks = rng_paper.integers(len(paper_groups), size=(500, len(paper_groups)))
            paper_samples.extend(paper_sum[picks].sum(axis=1) / paper_count[picks].sum(axis=1))
        point = float(deltas.mean())
        results[name] = {"delta_mrr": point, "relative_mrr_pct": point / test_metrics["methods"]["qwen"]["mrr"] * 100,
                         "paired_question_ci95": np.percentile(question_samples, [2.5, 97.5]).tolist(),
                         "paired_paper_ci95": np.percentile(paper_samples, [2.5, 97.5]).tolist(),
                         "wins": int(np.count_nonzero(deltas > 0)), "losses": int(np.count_nonzero(deltas < 0)),
                         "ties": int(np.count_nonzero(deltas == 0))}
    return {"baseline": "qwen", "replicates": 10000, "bootstrap_question_seed": 20261204,
            "bootstrap_paper_seed": 20261205, "methods": results}


def test(args):
    out = args.out
    lock = load_json(out / "selection_lock.json")
    sources = source_hashes(out)
    if any(value != lock[key] for key, value in sources.items()):
        raise ValueError("Frozen data, source or protocol changed")
    if lock["selected_json_sha256"] != file_digest(out / "models" / "selected.json"):
        raise ValueError("Selected model package changed after freeze")
    for spec in lock["specs"].values():
        bundle_model(out, spec)
    cases = Cases(out, "test", sources["manifest_sha256"], load_json(V1 / "model" / "model.json")["length_stats"])
    with (out / "test_started.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump({"utc": utc(), "selection_sha256": file_digest(out / "selection_lock.json")}, f)
    report, records = evaluate(cases, out, lock["specs"], "test")
    bootstrap = confidence(records, report)
    seed_scores = [report["methods"][name]["mrr"] for name in ("v2_selected", "selected_seed23", "selected_seed41")]
    bootstrap["selected_seeds"] = {"17": seed_scores[0], "23": seed_scores[1], "41": seed_scores[2],
                                  "mrr_mean": float(np.mean(seed_scores)), "mrr_sample_std": float(np.std(seed_scores, ddof=1))}
    save(out / "bootstrap.json", bootstrap)
    print(json.dumps(report["methods"], indent=2), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("train", "test"))
    cli.add_argument("--out", type=Path, default=V1 / "v2")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(2)
    {"train": train, "test": test}[args.command](args)


if __name__ == "__main__":
    main()
