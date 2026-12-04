"""Read the immutable local evidence shown in the Model Laboratory."""

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path


RUNS = (
    ("b_alpha8", "hard"),
    ("selected_seed23", "hard"),
    ("selected_seed41", "hard"),
    ("selected_random_only", "uniform"),
    ("uniform_seed23", "uniform"),
    ("uniform_seed41", "uniform"),
)
QASPER_METHODS = {
    "bm25": "BM25",
    "qwen": "Frozen Qwen cosine",
    "fusion": "Fixed fusion",
    "ablated": "PaperRank V1 ablated",
    "paperrank": "PaperRank V1",
    "v2_a": "V2-A scalar residual",
    "v2_a_structure": "V2-A with structure",
    "v2_selected": "V2-B hard negatives",
    "selected_random_only": "V2-B uniform negatives",
}
PDF_METHODS = {
    "raw_bm25": "Raw · BM25",
    "raw_qwen": "Raw · Qwen",
    "raw_ablated": "Raw · V1 ablated",
    "raw_hard": "Raw · V2-B hard",
    "raw_uniform": "Raw · V2-B uniform",
    "selected_qwen": "Rebuilt · Qwen (same candidates)",
    "selected": "PDF adaptation · Rebuilt + V2-B",
}
SOURCES = {
    "weights": ("artifacts/v2/models/selected.json", "artifacts/v2/models/challenger.json"),
    "training": ("artifacts/v2/training_config.json", "artifacts/v2/training/"),
    "structured": ("artifacts/v2/data_stats.json", "artifacts/v2/test_metrics.json", "artifacts/v2/bootstrap.json"),
    "ablations": ("artifacts/v2/ablation_effects.json",),
    "pdf": ("artifacts/v3/manifest.json", "artifacts/v3/holdout_metrics.json",
            "artifacts/v3/evaluation_summary.json", "artifacts/v3/examples.json"),
    "sampling": ("artifacts/v2/mining_random.json", "artifacts/v2/mining_hard.json"),
    "application": ("artifacts/v4/external_summary.json", "artifacts/v5/new_summary.json",
                    "artifacts/v5/blind_summary.json"),
}


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


@lru_cache(maxsize=8)
def inspected_tensors(path, checksum, config, _revision):
    """Verify the actual checkpoint and reconstruct its module on CPU."""
    import torch

    from .rank_v2.model import ResidualRanker

    contents = path.read_bytes()
    if sha256(contents).hexdigest() != checksum:
        raise ValueError("Checkpoint checksum differs from the frozen training manifest")
    state = torch.load(BytesIO(contents), map_location="cpu", weights_only=True)
    model = ResidualRanker(**json.loads(config))
    model.load_state_dict(state, strict=True)
    return [
        {"name": name, "shape": list(state[name].shape), "parameters": parameter.numel()}
        for name, parameter in model.named_parameters() if parameter.requires_grad
    ]


def checkpoint(directory, name, label):
    meta = read_json(directory / f"{name}.json")
    filename = meta["checkpoint"]
    if Path(filename).name != filename or not filename.endswith(".pt"):
        raise ValueError("Invalid local checkpoint filename")
    path = directory / filename
    info = {
        "id": label,
        "file": filename,
        "sha256": meta["sha256"],
        "config": meta["config"],
        "embedding_revision": meta["embedding_revision"],
        "recorded_parameters": meta["parameters"],
        "verified_parameters": None,
        "verification": "unavailable",
        "tensors": [],
    }
    try:
        fingerprint = path.stat()
        tensors = inspected_tensors(path, meta["sha256"], json.dumps(meta["config"], sort_keys=True),
                                    (fingerprint.st_mtime_ns, fingerprint.st_size))
        count = sum(tensor["parameters"] for tensor in tensors)
        if count != meta["parameters"]:
            raise ValueError("Parameter count differs from the training manifest")
    except FileNotFoundError:
        return info
    except (ValueError, RuntimeError, OSError):
        return info | {"verification": "failed"}
    return info | {"verified_parameters": count, "verification": "verified", "tensors": tensors}


def training_run(path, group):
    run = read_json(path)
    epochs = [
        {"epoch": row["epoch"], "loss": row["loss"], "validation_mrr": row["validation"]["mrr"],
         "seconds": row["seconds"]}
        for row in run["history"]
    ]
    config = run["config"]
    return {
        "id": run["name"], "group": group, "seed": run["seed"], "device": run["train_device"],
        "papers": run["papers"], "triplets": run["triplets"], "best_epoch": run["best_epoch"],
        "epoch_seconds": sum(row["seconds"] for row in epochs), "epochs": epochs,
        "dropout": config["dropout"], "alpha": config["alpha"], "first_step": run["first_step"],
    }


def seed_summary(rows, group):
    return {
        "group": group,
        "mean": rows["mrr_mean"],
        "sample_std": rows["mrr_sample_std"],
        "results": [{"seed": seed, "mrr": rows[str(seed)]} for seed in (17, 23, 41)],
    }


def qasper_summary(base):
    splits = read_json(base / "data_stats.json")["splits"]
    measured = read_json(base / "test_metrics.json")
    intervals = read_json(base / "bootstrap.json")
    methods = measured["methods"]
    effects = read_json(base / "ablation_effects.json")["test"]
    return {
        "splits": [
            {
                "name": label, "papers": splits[key]["papers"], "questions": splits[key]["eligible_questions"],
                "paragraphs": splits[key]["paragraphs"], "gold_pairs": splits[key]["gold_pairs"],
                "unanswerable": splits[key]["excluded_unanswerable"],
            }
            for key, label in (("train", "Train"), ("validation", "Validation"), ("test", "Independent holdout"))
        ],
        "previous_test_papers_excluded": splits["test"]["excluded_historical_papers"],
        "holdout_papers": measured["papers"], "holdout_questions": measured["questions"],
        "rows": [
            {"id": key, "label": label, "mrr": methods[key]["mrr"],
             "recall1": methods[key]["recall@1"], "recall5": methods[key]["recall@5"]}
            for key, label in QASPER_METHODS.items()
        ],
        "replicates": intervals["replicates"],
        "contrasts": [
            {"id": key, "label": QASPER_METHODS[key], **intervals["methods"][key]}
            for key in ("selected_random_only", "v2_selected")
        ],
        "seeds": [seed_summary(intervals["uniform_seeds"], "uniform"),
                  seed_summary(intervals["primary_seeds"], "hard")],
        "ablations": [
            {
                "label": item["control"], "with_mrr": methods[item["with"]]["mrr"],
                "control_mrr": methods[item["without"]]["mrr"], "delta": item["mrr_delta"],
            }
            for item in effects
        ],
    }


def pdf_summary(base, historical_path):
    result = read_json(base / "holdout_metrics.json")
    evaluation = read_json(base / "evaluation_summary.json")
    examples = read_json(base / "examples.json")
    manifest = read_json(base / "manifest.json")["splits"]["holdout"]
    historical_papers = {paper["paper_id"] for paper in read_json(historical_path)["splits"]["test"]}
    return {
        "papers": result["papers"], "questions": result["answerable_questions"],
        "unmapped_questions": examples["raw_reasons"]["E8"],
        "prior_v2_papers": sum(paper["previously_scored_structured_in_v2"] for paper in manifest),
        "prior_v1_papers": sum(paper["paper_id"] in historical_papers for paper in manifest),
        "default_method": evaluation["default_method"], "alpha": evaluation["selection"]["alpha"],
        "coverage": {
            "gold_count": result["coverage"]["raw"]["unique_gold"],
            "raw_single_candidate": round(result["coverage"]["raw"]["single_paragraph_recovery"] *
                                          result["coverage"]["raw"]["unique_gold"]),
            "rebuilt_single_candidate": round(result["coverage"]["reconstructed"]["single_paragraph_recovery"] *
                                              result["coverage"]["reconstructed"]["unique_gold"]),
        },
        "rows": [
            {"id": key, "label": label, "mrr": result["metrics"][key]["mrr_at_30"],
             "hit1": result["metrics"][key]["hit_at_1"], "recall30": result["metrics"][key]["recall_at_30"]}
            for key, label in PDF_METHODS.items()
        ],
        "contrasts": [
            {"id": key, **evaluation["contrasts"][key]}
            for key in ("full_vs_raw_qwen", "reranking_same_input")
        ],
        "examples": [
            {
                "id": name, "paper_id": examples[name]["paper_id"], "question": examples[name]["question"],
                "ranks": {key: examples[name]["methods"][key]["first_rank"]
                          for key in ("raw_qwen", "selected_qwen", "selected")},
            }
            for name in ("success", "regression")
        ],
    }


def laboratory_payload(root: Path):
    """Build a display-only response from known local artifact paths."""
    base = root / "artifacts"
    v2 = base / "v2"
    config = read_json(v2 / "training_config.json")
    sampling = read_json(v2 / "mining_random.json")
    hybrid = read_json(base / "v4/external_summary.json")
    assembly = read_json(base / "v5/new_summary.json")
    blind = read_json(base / "v5/blind_summary.json")
    return {
        "checkpoints": [checkpoint(v2 / "models", "challenger", "uniform"),
                        checkpoint(v2 / "models", "selected", "hard")],
        "training": {
            "optimizer": "AdamW", "device_name": read_json(base / "qwen_probe.json")["device"],
            "config": {key: config[key] for key in ("lr", "weight_decay", "batch_size", "max_epochs",
                                                    "temperature", "patience")},
            "runs": [training_run(v2 / "training" / f"{run}.json", group) for run, group in RUNS],
            "sampling": {"gold_pairs": sampling["positive_question_paragraph_pairs"],
                         "negative_pairs": sampling["unique_sampled_negative_question_paragraph_pairs"],
                         "uniform_triplets": sampling["counts"]["triplets"]},
        },
        "qasper": qasper_summary(v2),
        "pdf": pdf_summary(base / "v3", base / "data_manifest.json"),
        "application": {
            "hybrid": {
                "papers": hybrid["papers"], "questions": hybrid["questions"],
                "mrr": {key: hybrid["methods"][key]["mrr_at_30"] for key in ("raw_ablated", "ce_qwen", "ce_uniform")},
                "contrasts": [row for row in hybrid["paired_cluster_bootstrap"]
                              if row["left"] == "ce_uniform" and row["right"] in ("rrf_uniform", "ce_qwen")],
            },
            "assembly": {
                "papers": assembly["papers"], "questions": blind["questions"],
                "old_complete_1": blind["methods"]["old_hybrid"]["complete_1"],
                "new_complete_1": blind["methods"]["assembly_hybrid"]["complete_1"],
                "old_coverage_1": blind["methods"]["old_hybrid"]["point_coverage_1"],
                "new_coverage_1": blind["methods"]["assembly_hybrid"]["point_coverage_1"],
            },
        },
        "sources": SOURCES,
    }
