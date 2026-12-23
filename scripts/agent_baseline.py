"""One independent CPU replay on the original locked features. No training or selection."""

import json
from pathlib import Path
from shutil import copy2

import torch

from paperlens.rank_v2.confirmation import verified_plan, verified_primary
from paperlens.rank_v2.experiment import (
    V1,
    Cases,
    evaluate,
    file_digest,
    load_json,
    utc,
)


def main():
    src = V1 / "v2"
    primary = verified_primary(src)
    verified_plan(src)
    spec = primary["specs"]["selected_random_only"]
    dst = Path(".local/agent-baseline") / utc().replace(":", "-")
    (dst / "models").mkdir(parents=True)
    copy2(src / "models" / spec["checkpoint"], dst / "models")
    torch.set_num_threads(1)
    cases = Cases(src, "test", primary["manifest_sha256"], load_json(V1 / "model/model.json")["length_stats"])
    metrics, _ = evaluate(cases, dst, {"selected_random_only": spec}, "replay")
    metrics.update(
        utc=utc(),
        predictions=str(dst / "replay_predictions.jsonl"),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        checkpoint=spec["sha256"],
        inputs={p.name: file_digest(p) for p in (src / "test").iterdir() if p.is_file()},
    )
    if torch.cuda.is_available():
        torch.ones(1, device="cuda").cpu()
        metrics.update(
            gpu=torch.cuda.get_device_name(), vram_bytes=torch.cuda.get_device_properties(0).total_memory
        )
    ref = load_json(src / "test_metrics.json")
    metrics["matches_frozen_metrics"] = all(
        abs(result[key] - ref["methods"][name][key]) < 1e-10
        for name, result in metrics["methods"].items()
        for key in result
        if not key.endswith("_ms")
    )
    output = json.dumps(metrics, indent=2)
    Path("artifacts/agent").mkdir(exist_ok=True)
    Path("artifacts/agent/qasper.json").write_text(output + "\n", encoding="utf8")
    print(output)


if __name__ == "__main__":
    main()
