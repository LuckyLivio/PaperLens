"""Check ICML 2025 browser-only examples. No access to sealed evaluation tasks."""

import json
from fetch_quality22 import HERE, ROOT, fetch, norm


def check_and_fetch(suite, extra=()):
    entries = json.loads((HERE / (suite + "-sources.json")).read_text(encoding="utf8"))
    titles, hashes = {norm(r["title"]) for r in entries}, {r["sha256"] for r in entries}
    if not len(hashes) == len(titles) == len(entries) == 8:
        raise ValueError("Expecting eight distinct examples")
    for entry in entries:
        if entry["license"] != "CC BY 4.0" or entry["source"] != f"https://proceedings.mlr.press/v267/{entry['id']}.html":
            raise ValueError("Check PMLR source and licensing")
    for path in (
        HERE / "sources.json", HERE / "synthesis-sources.json", HERE / "quality22-sources.json",
        ROOT / "general_eval" / "dev_papers.jsonl",
        *extra,
    ):
        raw = path.read_text(encoding="utf8")
        prior = json.loads(raw) if path.suffix == ".json" else [json.loads(line) for line in raw.splitlines()]
        if any(r["sha256"] in hashes or norm(r.get("title", "")) in titles for r in prior):
            raise ValueError(f"Collision with {path.name}")
        print(path.name, len(prior), "records checked")
    fetch(entries, ROOT / ".local" / suite, 267, 25)


if __name__ == "__main__":
    check_and_fetch("quality23")
