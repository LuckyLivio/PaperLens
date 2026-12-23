"""Measure one public development question with an empty encoder cache and then hot."""

import json
from uuid import uuid4
from .run21 import BASE, OUT, ROOT, corpus, run, comparable
from research import ranking
from paperlens.ranking.runtime import create_encoder


def main():
    folder = ROOT / ".local/agent21"
    folder.mkdir(exist_ok=True, parents=True)
    cache = folder / (uuid4().hex + ".sqlite3")
    assert not cache.exists()
    dev = json.loads((BASE / "dev.jsonl").read_text(encoding="utf8").splitlines()[0])
    papers, pool = corpus("dev")
    model = ranking.stable
    model.encoder = create_encoder(model._metadata(), model.model_dir, ranking.EMBED, cache_file=cache)
    model.encoder.batch_size = 12
    results = [run(dev["topic"], "full", papers, pool) for i in range(2)]
    report = dict(
        task=dev["id"],
        dedicated_vector_cache=cache.name,
        matching=comparable(results[0]) == comparable(results[1]),
        runs=[{k: r[k] for k in ("seconds", "budget", "events", "warnings")} for r in results],
    )
    (OUT / "dev-cold-hot.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print([x["seconds"] for x in results], report["matching"])


if __name__ == "__main__":
    main()
