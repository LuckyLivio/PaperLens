"""Replay both archived diagnostics on CPU without overwriting their first runs."""

import json
import os
from pathlib import Path
from unittest.mock import patch

from .ground_cases import SOURCE, cases
from .ground_compound import samples
from .ground_eval import sha


def main():
    os.environ.update(
        CUDA_VISIBLE_DEVICES="-1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import torch

    from research import grounding, semantics
    from scripts.agent_nli import REV

    torch.set_num_threads(3)
    assert not torch.cuda.is_available()
    for name, dataset in (("ground_round1.json", cases), ("ground_compound_results.json", samples)):
        record = json.loads(Path(__file__).with_name(name).read_text(encoding="utf8"))
        config = record.get("config", record)
        assert config["revision"] == REV
        for file in (SOURCE, Path(grounding.__file__), Path(semantics.__file__)):
            assert config["sha256"][file.name] == sha(file)
        items = record["rows"]
        for case, old in zip(dataset(), items, strict=True):
            assert all(old[k] == v for k, v in case.items())
        rows = [item["row"] for item in items]
        pairs = [(r["premise"], r["text"]) for r in rows]
        scores = semantics.predict(pairs)
        full = grounding.ground(rows)
        ablated = []
        if "whole" in items[0]:
            with patch.object(grounding, "_facts", lambda text: [text]):
                ablated = grounding.ground(rows)
        for i, item in enumerate(items):
            status, _ = semantics.verdict(*pairs[i], scores[i])
            assert status == item["legacy"]["status"], item["id"]
            if ablated:
                assert ablated[i]["status"] == item["whole"]["status"], item["id"]
            else:
                owner = status if rows[i]["source_id"] == rows[i]["paper_id"] else "insufficient"
                assert owner == item["owner_only"]["status"], item["id"]
            assert full[i]["status"] == item["ground"]["status"], item["id"]
        print(f"{name} · {len(rows)} source rows and all arm labels reproduced on CPU")


if __name__ == "__main__":
    main()
