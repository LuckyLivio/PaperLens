"""Independent serialization and per-paper retrieval checks, without model fitting or test data."""

from __future__ import annotations

import json

from paperlens.rank_v26.model import MODELS, predict, read_ensemble

from .ledger import OUT, read, sha
from .statistics import paired
from .train import TAGS, Data


def validate():
    chosen = json.loads((OUT / "ranking_selection.json").read_bytes())
    data = Data("validation")
    _, control = data.report(data.x[:, 7], True)
    summary = {}
    for variant, tag in TAGS.items():
        path = MODELS / variant
        assert sha(path / "manifest.json") == chosen["manifests"][variant]
        raw = predict(data.x, read_ensemble(path))
        stats, rows = data.report(raw, True)
        archived = read(OUT / (tag + "-ranks.jsonl.gz"))
        assert len(rows) == len(archived) == 888
        assert all(
            r["query"] == x["query"] and r["gold_ranks"] == x["gold_ranks"]
            for r, x in zip(rows, archived, strict=True)
        )
        assert all(
            abs(stats[k] - v) < 1e-10 for k, v in chosen["validation"][variant].items()
        )
        groups = [x["paper"] for x in rows]
        metrics = {}
        for metric in stats:
            metrics[metric] = paired(
                groups,
                [[r[metric], 1] for r in control],
                [[r[metric], 1] for r in rows],
            )
        summary[variant] = metrics
        print(
            variant,
            "reproduced",
            len(rows),
            "queries",
            metrics["recall5"]["ci_diff"],
            metrics["mrr"]["ci_diff"],
        )
    (OUT / "ranking_validation_ci.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )


if __name__ == "__main__":
    validate()
