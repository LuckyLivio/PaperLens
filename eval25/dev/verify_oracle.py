"""Reference integrity check only. Does not run any model or write predictions."""

import importlib.util
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from eval22.heldout.audit import require
from eval22.sealed import build_pool, records
from eval22.trial import grade

from .build import BASE, CACHE


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as dirname:
        temp = Path(dirname)
        shutil.copyfile(BASE / "papers.jsonl", temp / "dev_papers.jsonl")
        shutil.copyfile(BASE.parents[1] / "general_eval/metrics.py", temp / "metrics.py")
        spec = importlib.util.spec_from_file_location("development_metrics", temp / "metrics.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        def scorer(q, ev, claims):
            return mod.score(q | dict(id="dev-" + q["id"]), ev, claims)

        papers, pool = build_pool(BASE / "papers.jsonl")
        questions = records(BASE / "questions.jsonl")
        checked = 0
        for q in questions:
            if not q["refs"]:
                require(q["kind"] == "unanswerable", q["id"])
                continue
            ids, claims = {}, []
            for ref in q["refs"]:
                matches = [
                    b
                    for b in pool
                    if b["paper_id"] == ref["paper_id"]
                    and b["page"] == ref["page"]
                    and ref["quote"] in b["text"]
                ]
                require(len(matches) == 1, (q["id"], ref["quote"]))
                b = matches[0]
                ids[b["id"]] = b
                claims.append(
                    {
                        "text": ref["atom"],
                        "status": "supported",
                        "origin": "reference",
                        "evidence_ids": [b["id"]],
                    }
                )
            probe = grade(q, {"evidence": list(ids.values()), "insights": claims}, scorer)
            require(probe["metrics"]["complete"] == 1, (q["id"], probe["metrics"]["hits"]))
            checked += len(claims)
        print(f"Validated {checked} annotation links across {len(papers)} papers using the original scorer.")


if __name__ == "__main__":
    main()
