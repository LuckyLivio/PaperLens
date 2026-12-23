"""Development-only parser correction. Reuse logged index calls. Rerun downstream model calls only if input changed."""

import gzip
import json
from time import perf_counter
from unittest.mock import patch

from research import anchor25, compose25
from research import strong_runtime as rt

from .corpus import OUT, inference, rows


def run():
    path = OUT / "corrected-writer.jsonl.gz"
    if path.exists():
        raise FileExistsError(path)
    data = rows(OUT / "sixth-writer.jsonl.gz")
    _, docs, _ = inference("dev")
    original = compose25.Meter.call
    out = []
    with rt.server() as client:
        for row in data:
            assert row["arm"] in ("anchor", "pages") and row["seal"] == "dev"
            cards = row["evidence"]
            raw = row["raw_stages"][0]
            stage = row["usage"]["stages"][0]
            assert stage["name"] == "分项原文定位"
            quotes = anchor25.validate_index(raw, cards)
            if quotes == row["source_drafts"]:
                out.append(row | dict(reuse="unchanged"))
                continue

            def reproduce(meter, name, messages, cap, papers=()):
                if meter.stages:
                    return original(meter, name, messages, cap, papers)
                assert meter.count(messages) == stage["template_tokens"] and name == stage["name"]
                meter.stages.append(stage)
                meter.spent = stage["input"] + stage["output"]
                meter.generated = stage["output"]
                meter.raw_final.append(raw)
                return raw

            with patch.object(compose25.Meter, "call", reproduce):
                started = perf_counter()
                result = compose25.compose(client, row["slot_plan"], docs, cards, row["arm"])
                elapsed = perf_counter() - started
            usage = result["usage"]
            assert quotes == result["source_drafts"]
            budget = row["budget"] | dict(
                tokens=usage["input"] + usage["output"],
                completion_tokens=usage["output"],
                calls=row["budget"]["calls"] - row["usage"]["calls"] + usage["calls"],
            )
            result.update(
                reuse="index",
                budget=budget,
                device_MiB=rt.vram()[0],
                seconds=elapsed
                + stage["seconds"]
                + sum(e["ms"] for e in row["events"]) / 1000
                + usage["load_seconds"],
            )
            out.append(row | result)
            print(row["id"], row["arm"], len(quotes), round(elapsed, 2), flush=True)
    with gzip.open(path, "xt", encoding="utf8", newline="\n") as f:
        for row in out:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


if __name__ == "__main__":
    run()
