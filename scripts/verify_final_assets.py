"""Offline release check for the previously trained weights, public source and frozen runs."""

import json
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path
import subprocess
import sys

import torch

from paperlens.rank_v2.model import ResidualRanker

ROOT = Path(__file__).resolve().parents[1]


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify():
    historical = read("artifacts/v5/integrity.json")["hashes"]
    doc_id = historical["source.pdf"]
    parsed = next((ROOT / ".local/library/parsed").glob(doc_id + "-*/document.json")).parent
    assets = {"source.pdf": ROOT / ".local/library/pdf" / (doc_id + ".pdf"),
              "document.json": parsed / "document.json", "raw.zip": parsed / "raw.zip"}
    qwen = Path(read("artifacts/qwen_source.json")["local_directory"])
    reranker = read("artifacts/v4/reranker_source.json")
    assets["embedding/model.safetensors"] = qwen / "model.safetensors"
    assets["reranker/model.safetensors"] = qwen.parent / ("Qwen3-Reranker-0.6B-" + reranker["revision"]) / "model.safetensors"
    for name in historical:
        if name.startswith("v1/"):
            assets[name] = ROOT / "artifacts/model" / (name.split("/")[1] + ".pt")
        if name.startswith("v2/"):
            assets[name] = ROOT / "artifacts/v2/models" / name.split("/")[1]
    hashes = {name: digest(path) for name, path in assets.items()}
    if hashes != historical:
        raise ValueError("Archived weights or public diagnostic PDF changed")
    trained = read("artifacts/v2/models/challenger.json")
    log = read("artifacts/v2/training/selected_random_only.json")
    model = ResidualRanker(**trained["config"])
    state = torch.load(ROOT / "artifacts/v2/models" / trained["checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not log["history"] or parameters != trained["parameters"] or trained["best_epoch"] != log["best_epoch"]:
        raise ValueError("Model graph or training log disagrees with the validation checkpoint")
    metrics = read("artifacts/v2/test_metrics.json")
    mrr = metrics["methods"]["selected_random_only"]["mrr"]
    baseline = metrics["methods"]["qwen"]["mrr"]
    protected = ["artifacts/v2", "artifacts/v3", "artifacts/v4", "artifacts/v5",
                 "paperlens/parsing", "paperlens/rank_v2"]
    subprocess.run(["git", "diff", "--quiet", "ddba2fe", "--", *protected], cwd=ROOT, check=True)
    return {"verified_utc": datetime.now(timezone.utc).isoformat(), "protected_files_sha256": hashes,
            "historical_paths_checked_against_ddba2fe": protected, "checkpoint": trained["checkpoint"],
            "trainable_parameters": parameters, "train_device": trained["train_device"], "seed": trained["seed"],
            "training_papers": trained["papers"], "training_triplets": trained["triplets"],
            "logged_epochs": len(log["history"]), "best_validation_epoch": trained["best_epoch"],
            "independent_test_papers": metrics["papers"], "independent_test_questions": metrics["questions"],
            "qwen_mrr": baseline, "uniform_mrr": mrr, "absolute_delta": mrr-baseline,
            "relative_percent": 100*(mrr-baseline)/baseline}


if __name__ == "__main__":
    report = json.dumps(verify(), indent=2)
    if len(sys.argv) == 2:
        with Path(sys.argv[1]).open("x", encoding="utf-8", newline="\n") as out:
            out.write(report + "\n")
    else:
        print(report)
