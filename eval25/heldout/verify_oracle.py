"""Validate the scoring contract using reference annotations only.

No workflow, model, or benchmark predictions are involved. A complete reference
must be scoreable, and a reference missing even one attribution must fail.
"""

import importlib.util
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from eval22.heldout.audit import lines, require
from eval22.sealed import build_pool

from .sources import BASE, CACHE, ROOT


def check(questions):
    source = BASE / "papers.jsonl"
    papers, pool = build_pool(source)
    CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as d:
        local = Path(d)
        shutil.copyfile(source, local / "dev_papers.jsonl")
        shutil.copyfile(ROOT / "general_eval/metrics.py", local / "metrics.py")
        spec = importlib.util.spec_from_file_location("scorer25_oracle", local / "metrics.py")
        scorer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scorer)
        checked = refusals = 0
        for q in questions:
            qid = q["id"]
            item = q | {"id": "dev-" + qid}
            refs = item["refs"]
            if not refs:
                refusal = [{"status": "insufficient", "text": "No matched experiment.", "evidence_ids": []}]
                require(scorer.score(item, [], refusal)["complete"] == 1, qid)
                require(scorer.score(item, [], [])["complete"] == 0, qid)
                refusals += 1
                continue
            claims, blocks = [], {}
            for r in refs:
                hits = [
                    b
                    for b in pool
                    if b["paper_id"] == r["paper_id"] and b["page"] == r["page"] and r["quote"] in b["text"]
                ]
                require(len(hits) == 1, ("Ambiguous span", qid, r["answer"]))
                block = hits[0]
                blocks[block["id"]] = block
                claims.append({"text": r["atom"], "status": "supported", "evidence_ids": [block["id"]]})
            evidence = list(blocks.values())
            metric = scorer.score(item, evidence, claims)
            require(metric["complete"] == 1 and metric["target_precision"] == 1, ("Reference", qid))
            for i, r in enumerate(refs):
                # Even another cited paper from this question cannot substitute
                # for the source of this particular claim.
                bad = next(b for b in evidence if b["paper_id"] != r["paper_id"])
                mismatch = claims.copy()
                mismatch[i] = claims[i] | {"evidence_ids": [bad["id"]]}
                require(not scorer.score(item, evidence, mismatch)["complete"], ("Misattribution", qid, i))
                checked += 1
        print(
            f"Reference consistency only. {len(papers)} papers, {len(pool)} blocks, {checked} links and single-source substitutions, {refusals} refusal controls."
        )


if __name__ == "__main__":
    check(lines(BASE / "questions.jsonl"))
