"""Compare cold weights and empty passage cache, warm full execution and warm claim reuse."""

import json
from time import perf_counter
from uuid import uuid4

from general_eval.run21 import BASE, comparable, corpus
from paperlens.ranking.runtime import create_encoder
from research import ranking

from .sealed import LOCAL, OUT
from .trial import invoke


def main():
    LOCAL.mkdir(exist_ok=True, parents=True)
    cache = LOCAL / (uuid4().hex + ".sqlite3")
    if cache.exists():
        raise FileExistsError(cache)
    dev = json.loads((BASE / "dev.jsonl").read_text(encoding="utf8").splitlines()[0])
    papers, pool = corpus("dev")
    model = ranking.stable
    begin = perf_counter()
    model.encoder = create_encoder(model._metadata(), model.model_dir, ranking.EMBED, cache_file=cache)
    model.encoder.batch_size = 12
    first = invoke(dev["topic"], "fixed", papers, pool)
    first["including_encoder_setup"] = perf_counter() - begin
    warm = invoke(dev["topic"], "fixed", papers, pool)
    reuse = invoke(dev["topic"], "fixed", papers, pool, previous=warm)
    runs = {"cold": first, "warm": warm, "reuse": reuse}
    output = {
        "task": dev["id"],
        "dedicated_cache": cache.name,
        "matches": {k: comparable(first) == comparable(v) for k, v in runs.items()},
        "runs": runs,
    }
    with (OUT / "dev-profile.json").open("x", encoding="utf8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(output["matches"], first["including_encoder_setup"])
    for k, row in runs.items():
        print(k, row["seconds"], row["budget"]["tokens"])


if __name__ == "__main__":
    main()
