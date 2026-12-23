"""Post-round-one diagnostic: coordinated claims from different blocks of the dev papers.

Only this script reads the additional labels. Existing labels, models and thresholds
are unchanged. Freeze these cases before running either comparison.
"""

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

from .ground_cases import SOURCE
from .ground_eval import LABELS, sha

PROBES = [
    (
        "jiang23b",
        12,
        "We encode",
        "layers.",
        [
            "The authors use a pre-trained T5 model for multimodal prompts and use cross-attention layers to condition the controller.",
            "The authors use a pre-trained T5 model for multimodal prompts and use a recurrent controller.",
            "The authors use a pre-trained T5 model for multimodal prompts and do not use cross-attention to condition the controller.",
        ],
    ),
    (
        "benbaki23a",
        12,
        "In Section",
        "constraints).",
        [
            "The authors propose a multi-stage framework and optimize a local quadratic approximation under sparsity constraints.",
            "The authors propose a multi-stage framework and use a separate model for each layer.",
            "The authors propose a multi-stage framework but do not optimize the local quadratic approximation.",
        ],
    ),
    (
        "humbert23a",
        8,
        "In the main",
        "nm.",
        [
            "The authors assumed equal data sizes in the main article but the method is generalizable to different data sizes.",
            "The authors assumed equal data sizes in the main article and used equal sample counts in deployment.",
            "The authors assumed equal data sizes in the main article but the method is not generalizable to different data sizes.",
        ],
    ),
    (
        "ma23b",
        11,
        "LIV models",
        "results.",
        [
            "The LIV models improve with increased planning budget while the baselines report mixed results.",
            "The LIV models improve with increased planning budget and the baselines require more planning steps.",
            "The LIV models improve with increased planning budget and all baselines improve consistently as well.",
        ],
    ),
    (
        "nova23a",
        11,
        "We explored",
        "dataset.",
        [
            "The authors explored multiple scenarios and sampled unlabeled data from datasets different from the evaluation dataset.",
            "The authors explored multiple scenarios and used human annotators to validate the samples.",
            "The authors explored multiple scenarios and sampled unlabeled data only from the evaluation dataset itself.",
        ],
    ),
    (
        "seo23a",
        8,
        "Given multi-view",
        "unmasked viewpoints.",
        [
            "The authors mask viewpoints at random and train the autoencoder to reconstruct masked and unmasked viewpoints.",
            "The authors mask viewpoints at random and train the autoencoder on synthetic videos only.",
            "The authors mask viewpoints at random and train the autoencoder to reconstruct only masked viewpoints.",
        ],
    ),
    (
        "gadhikar23a",
        11,
        "The average",
        "independent runs.",
        [
            "The paper reports average test accuracy and reports confidence intervals for 3 independent runs.",
            "The paper reports average test accuracy and reports that the results are statistically significant.",
            "The paper reports average test accuracy but does not report confidence intervals for the runs.",
        ],
    ),
    (
        "bhatnagar23a",
        10,
        "While the two",
        "SF-OGD.",
        [
            "The two methods attain similar local coverage but SAOCP returns smaller prediction sets than SF-OGD.",
            "The two methods attain similar local coverage but SAOCP requires more training data than SF-OGD.",
            "The two methods attain similar local coverage but SF-OGD returns smaller prediction sets than SAOCP.",
        ],
    ),
]


def samples():
    documents = {r["id"]: r for r in map(json.loads, SOURCE.read_text(encoding="utf8").splitlines())}
    for source, index, start, end, claims in PROBES:
        paper = documents[source]
        block = paper["blocks"][index]
        raw = block["text"]
        page = block["page"]
        left = raw.index(start)
        premise = raw[left : raw.index(end, left) + len(end)]
        key = hashlib.sha256(f"{source}\0{page}\0{raw}".encode()).hexdigest()[:24]
        for j, (text, expected) in enumerate(
            zip(claims, ("supported", "insufficient", "conflict"), strict=True), 1
        ):
            yield {
                "id": f"{source}-{j}",
                "expected": expected,
                "page": page,
                "block": index,
                "url": paper["url"],
                "row": {
                    "paper_id": source,
                    "source_id": source,
                    "title": paper["title"],
                    "evidence_id": key,
                    "premise": premise,
                    "text": text,
                },
            }


def main():
    os.environ.update(
        CUDA_VISIBLE_DEVICES="-1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import torch

    from research import grounding, semantics
    from scripts.agent_nli import MODEL, REV

    path = Path(__file__).with_name("ground_compound_results.json")
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(3)
    assert not torch.cuda.is_available()
    _, model = semantics.nli()
    assert model.device.type == "cpu"
    items = list(samples())
    rows = [x["row"] for x in items]
    pairs = [(x["premise"], x["text"]) for x in rows]
    baseline = semantics.predict(pairs)
    # Ablate decomposition only. Keep all source, scope, number and polarity checks.
    with patch.object(grounding, "_facts", lambda text: [text]):
        whole = grounding.ground(rows)
    split = grounding.ground(rows)
    for item, (p, c), scores, one, atoms in zip(items, pairs, baseline, whole, split, strict=True):
        status, reason = semantics.verdict(p, c, scores)
        item.update(
            legacy={"status": status, "reason": reason, "nli": scores[1]},
            whole=one,
            ground=atoms,
            checks=grounding._facts(c),
        )
    summary = {}
    for arm in ("legacy", "whole", "ground"):
        grid = [[0 for _ in LABELS] for _ in LABELS]
        for item in items:
            grid[LABELS.index(item["expected"])][LABELS.index(item[arm]["status"])] += 1
        summary[arm] = grid
        print(arm, grid)
    result = {
        "matrix_order_true_by_pred": LABELS,
        "matrix": summary,
        "model": MODEL,
        "revision": REV,
        "device": str(model.device),
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "sha256": {
            p.name: sha(p)
            for p in (SOURCE, Path(grounding.__file__), Path(semantics.__file__), Path(__file__))
        },
        "rows": items,
    }
    with path.open("x", encoding="utf8", newline="\n") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2)
        fp.write("\n")


if __name__ == "__main__":
    main()
