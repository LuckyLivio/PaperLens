"""Replay the unchanged old locators/metrics, without generating or fitting on previous tests."""

import json

from eval22.trial import grade
from eval23 import sealed

from .corpus import OUT, ROOT
from .trial import digest, rows


def run():
    if sealed.fingerprint() != json.loads(sealed.SEAL.read_text("utf8")):
        raise ValueError("2.3 changed")
    results = []
    for mode in ("reg60", "reg73", "heldout"):
        path = ROOT / f"artifacts/agent23/{mode}.jsonl.gz"
        old = rows(path)
        with sealed.sources(mode) as (qs, _, __, score):
            questions = {q["id"]: q for q in qs}
            counts = {}
            for row in old:
                assert row["seal"] == digest(sealed.SEAL)
                q = questions[row["id"]]
                new = grade(q, row, score)
                if any(new[key] != row[key] for key in ("metrics", "model_score")):
                    raise ValueError("Archived scores changed")
                arm = counts.setdefault(row["arm"], dict(rows=0, complete=0))
                arm["rows"] += 1
                arm["complete"] += new["metrics"]["complete"]
            assert all(x["rows"] == len(qs) for x in counts.values())
        results.append(dict(path=path.name, sha256=digest(path), verified=len(old), arms=counts))
        print(mode, len(old))
    (OUT / "archive.json").write_text(
        json.dumps(dict(mode="score-replay-only", files=results), indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    run()
