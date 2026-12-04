"""Freeze a validation-only confirmation of the matched sampling control."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from paperlens.ranking.qasper import file_digest
from .experiment import (
    Cases, TorchCases, V1, RECALL_TOLERANCE, bundle_model, confidence,
    evaluate, load_json, run_training, save, source_hashes, utc,
)

PLAN = "confirmation_plan.json"
LOCK = "confirmation_lock.json"
PLAN_TEXT = V1.parent / "benchmarks" / "v2" / "confirmation.md"


def verified_primary(out):
    primary = load_json(out / "selection_lock.json")
    sources = source_hashes(out)
    if any(value != primary[key] for key, value in sources.items()):
        raise ValueError("Primary freeze hashes changed")
    if file_digest(out / "models" / "selected.json") != primary["selected_json_sha256"]:
        raise ValueError("Primary model package changed")
    return primary


def ensure_untouched(out):
    if any(path.exists() for path in (out / "test_started.json", out / "test" / "index.json")):
        raise SystemExit("The holdout cannot enter secondary model selection.")


def plan(out):
    ensure_untouched(out)
    if (out / PLAN).exists():
        raise SystemExit("Confirmation plan already exists.")
    primary = verified_primary(out)
    metrics = load_json(out / "validation_metrics.json")["methods"]
    reference = metrics["qwen"]
    observed = metrics["selected_random_only"]
    primary_delta = observed["mrr"] - metrics["v2_selected"]["mrr"]
    if primary_delta < .02 or any(observed[k] < reference[k] - RECALL_TOLERANCE
                                  for k in ("recall@1", "recall@5")):
        raise ValueError("Validation contrast did not meet the confirmation rule")
    save(out / PLAN, {
        "frozen_utc": utc(), "source_primary_selection_sha256": file_digest(out / "selection_lock.json"),
        "manifest_sha256": primary["manifest_sha256"], "protocol_sha256": file_digest(PLAN_TEXT),
        "confirmation_code_sha256": file_digest(Path(__file__)),
        "validation_trigger": {"matched_random_mrr": observed["mrr"], "hard_primary_mrr": metrics["v2_selected"]["mrr"],
                               "paired_arm_mrr_difference": primary_delta, "qwen_mrr": reference["mrr"]},
        "checkpoint": primary["specs"]["selected_random_only"],
        "additional_seeds": [23, 41], "seed_primary": 17,
        "random_pairs_sha256": file_digest(out / "triplets_random.jsonl"),
        "test_previously_opened": False,
    })


def verified_plan(out):
    pre = load_json(out / PLAN)
    if (file_digest(out / "selection_lock.json") != pre["source_primary_selection_sha256"]
            or file_digest(Path(__file__)) != pre["confirmation_code_sha256"]
            or file_digest(PLAN_TEXT) != pre["protocol_sha256"]):
        raise ValueError("Confirmation planning hashes changed")
    return pre


def replay_pairs(path, train, expected):
    if file_digest(path) != expected:
        raise ValueError("Uniform sampling replay changed")
    lookup = {(q.paper, q.question["id"]): q for q in train.questions}
    indices = {key: {pid: row for row, pid in enumerate(q.ids, q.start)} for key, q in lookup.items()}
    positive, negative, weights, papers = [], [], [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = row["paper_id"], row["question_id"]
            if row["group"] != "random" or row["negative"] in lookup[key].gold:
                raise ValueError("Unexpected triplet in uniform-sampling arm")
            positive.append(indices[key][row["positive"]])
            negative.append(indices[key][row["negative"]])
            weights.append(row["weight"])
            papers.append(lookup[key].paper_index)
    return tuple(np.asarray(values, dtype=dtype) for values, dtype in (
        (positive, np.int64), (negative, np.int64), (weights, np.float32), (papers, np.int64)))


def train(out, device):
    ensure_untouched(out)
    if (out / LOCK).exists():
        raise SystemExit("Confirmation is frozen.")
    primary = verified_primary(out)
    pre = verified_plan(out)
    length = load_json(V1 / "model" / "model.json")["length_stats"]
    training = Cases(out, "train", primary["manifest_sha256"], length)
    validation = Cases(out, "validation", primary["manifest_sha256"], length)
    ttrain, tval = TorchCases(training, device), TorchCases(validation, device)
    pairs = replay_pairs(out / "triplets_random.jsonl", training, pre["random_pairs_sha256"])
    headline = pre["checkpoint"]
    specs = {f"uniform_seed{seed}": run_training(f"uniform_seed{seed}", headline["config"], seed,
             pairs, ttrain, tval, training, validation, out, device, strategy="random")
             for seed in pre["additional_seeds"]}
    release = headline | {
        "embedding_revision": primary["embedding_revision"], "candidate_policy": primary["candidate_policy"],
        "selection": {"role": "validation-only confirmation of matched uniform negative sampling",
                      "validation_mrr_delta": headline["validation"]["mrr"] - primary["qwen_validation"]["mrr"],
                      "primary_selection_unchanged": True},
    }
    save(out / "models" / "challenger.json", release)
    save(out / LOCK, {
        "frozen_utc": utc(), "confirmation_plan_sha256": file_digest(out / PLAN),
        "primary_selection_sha256": file_digest(out / "selection_lock.json"),
        "manifest_sha256": primary["manifest_sha256"], "fixed_seed17": headline,
        "seed_repeats": specs, "challenger_json_sha256": file_digest(out / "models" / "challenger.json"),
    })


def evaluate_both(out):
    if (out / "test_started.json").exists() or (out / "test_metrics.json").exists():
        raise SystemExit("The recorded holdout evaluation must not be reopened.")
    primary = verified_primary(out)
    verified_plan(out)
    secondary = load_json(out / LOCK)
    for path, key in ((out / PLAN, "confirmation_plan_sha256"),
                      (out / "selection_lock.json", "primary_selection_sha256"),
                      (out / "models" / "challenger.json", "challenger_json_sha256")):
        if file_digest(path) != secondary[key]:
            raise ValueError("A frozen confirmation artifact changed.")
    specs = primary["specs"] | secondary["seed_repeats"]
    for spec in specs.values():
        bundle_model(out, spec)
    cases = Cases(out, "test", primary["manifest_sha256"], load_json(V1 / "model" / "model.json")["length_stats"])
    with (out / "test_started.json").open("x", encoding="utf-8", newline="\n") as file:
        json.dump({"utc": utc(), "selection_sha256": file_digest(out / "selection_lock.json"),
                   "confirmation_sha256": file_digest(out / LOCK)}, file)
    report, records = evaluate(cases, out, specs, "test")
    result = confidence(records, report)
    for key, arms in (
        ("primary_seeds", ("v2_selected", "selected_seed23", "selected_seed41")),
        ("uniform_seeds", ("selected_random_only", "uniform_seed23", "uniform_seed41")),
    ):
        scores = [report["methods"][name]["mrr"] for name in arms]
        result[key] = dict(zip(("17", "23", "41"), scores)) | {
            "mrr_mean": float(np.mean(scores)), "mrr_sample_std": float(np.std(scores, ddof=1))}
    save(out / "bootstrap.json", result)
    print(json.dumps(report["methods"], indent=2), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("plan", "train", "test"))
    cli.add_argument("--out", type=Path, default=V1 / "v2")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.command == "train":
        train(args.out, torch.device(args.device))
    else:
        {"plan": plan, "test": evaluate_both}[args.command](args.out)


if __name__ == "__main__":
    main()
