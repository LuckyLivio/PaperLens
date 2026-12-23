"""CPU-only development experiment for per-fact entailment. No model downloads."""

import argparse
import hashlib
import json
import os
import platform
import time
from collections import Counter
from pathlib import Path

from .ground_cases import SOURCE, cases

BASE = Path(__file__).resolve().parent
LABELS = ("supported", "conflict", "insufficient")


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def compare(items):
    report = {}
    for arm in ("legacy", "owner_only", "ground"):
        matrix = [[0 for _ in LABELS] for _ in LABELS]
        for item in items:
            matrix[LABELS.index(item["expected"])][LABELS.index(item[arm]["status"])] += 1
        report[arm] = {
            "matrix": matrix,
            "correct": sum(row[k] for k, row in enumerate(matrix)),
            "accepted_positive": matrix[0][0],
            "accepted_negative": sum(row[0] for row in matrix[1:]),
            "errors": [x["id"] for x in items if x["expected"] != x[arm]["status"]],
        }
    return report


def evaluate(samples):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    import transformers

    from research import grounding, semantics
    from scripts.agent_nli import MODEL, REV

    torch.set_num_threads(3)
    assert not torch.cuda.is_available()
    _, model = semantics.nli()
    assert model.device.type == "cpu" and model.config.id2label[0] == "contradiction"
    rows = [sample["row"] for sample in samples]
    pairs = [(row["premise"], row["text"]) for row in rows]
    # Both runs share a loaded model. Timing is diagnostic, not a speed comparison.
    start = time.perf_counter()
    scores = semantics.predict(pairs)
    t1 = time.perf_counter()
    results = grounding.ground(rows)
    t2 = time.perf_counter()
    if not any(r["nli"] is not None for r in results):
        raise RuntimeError("No evaluated ground pairs")
    raw = []
    for sample, (p, c), values, out in zip(samples, pairs, scores, results, strict=True):
        status, reason = semantics.verdict(p, c, values)
        legacy = {"status": status, "reason": reason, "nli": values[1]}
        owner = (
            legacy
            if sample["row"]["paper_id"] == sample["row"]["source_id"]
            else {
                "status": "insufficient",
                "reason": "来源 ID 不同",
                "nli": None,
            }
        )
        raw.append({**sample, "legacy": legacy, "owner_only": owner, "ground": out})
    return {
        "config": {
            "device": str(model.device),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
            "transformers": transformers.__version__,
            "model": MODEL,
            "revision": REV,
            "entailment": 0.65,
            "contradiction": 0.82,
            "legacy_seconds": t1 - start,
            "ground_seconds": t2 - t1,
            "sha256": {
                p.name: sha(p)
                for p in [
                    SOURCE,
                    Path(grounding.__file__),
                    Path(semantics.__file__),
                    BASE / "ground_cases.py",
                    BASE / "ground_eval.py",
                    BASE / "ground_protocol.md",
                ]
            },
        },
        "matrix_order_true_by_pred": LABELS,
        "classes": dict(Counter(x["family"] for x in raw)),
        "abstract": compare([x for x in raw if "url" in x]),
        "fixture": compare([x for x in raw if "url" not in x]),
        "all": compare(raw),
        "rows": raw,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True, choices=(1, 2, 3))
    args = parser.parse_args()
    path = BASE / f"ground_round{args.round}.json"
    if path.exists():
        raise FileExistsError(f"Preserved development record {path}. Run in a clean copy.")
    result = evaluate(list(cases()))
    with path.open("x", encoding="utf8", newline="\n") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2, allow_nan=False)
        fp.write("\n")
    for group in ("abstract", "fixture", "all"):
        for arm, data in result[group].items():
            print(group, arm, data["matrix"], "correct", data["correct"])
    print("Wrote", path)


if __name__ == "__main__":
    main()
