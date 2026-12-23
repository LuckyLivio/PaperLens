"""Development-only, paired diagnostic of optional aspect writing. No test loader."""

import argparse
import gzip
import json
import time
from collections import Counter

from research.review import attribution, prepare

from .run21 import BASE, OUT, ROOT, corpus, initial, ranking, score, synthesis


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", default="review-dev")
    name = cli.parse_args().name
    if not name.startswith("review-dev") or not name.replace("-", "").isalnum():
        cli.error("development name required")
    dev = [json.loads(t) for t in (BASE / "dev.jsonl").read_text("utf8").splitlines()]
    papers, pool = corpus("dev")
    target = ROOT / ".local/agent21" / (name + ".jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    if (OUT / (name + ".json")).exists():
        cli.error("Use a new name for every run")
    compare(dev, papers, pool, target, OUT / name, score)


def compare(questions, papers, pool, target, dest, scorer):
    rows = []
    with target.open("x", encoding="utf8", newline="\n") as f:
        for j, q in enumerate(questions):
            evidence = ranking.rank(q["topic"], pool, "paperrank")[:12]
            for flag in [True, False] if j % 2 else [False, True]:
                state = initial(
                    {"topic": q["topic"], "papers": papers},
                    {
                        "generative": True,
                        "review": flag,
                        "background": False,
                        "model": False,
                        "online": False,
                    },
                )
                state.update(evidence=evidence)
                start = time.perf_counter()
                state["analysis"] = {"synthesis_plan": synthesis.analyze(state)}
                cmd = prepare(state, "writing")
                if cmd:
                    state.update(cmd.update)
                state.update(synthesis.compose(state))
                state.update(synthesis.verify(state))
                if flag:
                    state.update(attribution(state, state))
                elapsed = time.perf_counter() - start
                assert not state["warnings"], state["warnings"]
                items = state["insights"]
                model = [i for i in items if i["origin"] == "model" and i["status"] == "supported"]
                rec = {
                    "id": q["id"],
                    "review": flag,
                    "topic": q["topic"],
                    "seconds": elapsed,
                    "insights": items,
                    "evidence": evidence,
                    "budget": state["budget"],
                    "model_kept": len(model),
                    "model_score": scorer(q, evidence, model),
                    "score": scorer(q, evidence, items),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                rows.append(rec)
                print(
                    q["id"],
                    flag,
                    len(model),
                    rec["model_score"]["cited_recall"],
                    rec["score"]["complete"],
                    round(elapsed, 2),
                    flush=True,
                )
    report = []
    for flag in [False, True]:
        group = [r for r in rows if r["review"] == flag]
        totals = Counter()
        for r in group:
            totals.update(
                {
                    "questions": 1,
                    "kept": r["model_kept"],
                    "all_complete": r["score"]["complete"],
                    "model_complete": r["model_score"]["complete"],
                    "tokens": r["budget"]["tokens"],
                    "generated": r["budget"].get("completion_tokens", 0),
                    "seconds": r["seconds"],
                }
            )
        for key in ["model_score", "score"]:
            scores = [r[key]["cited_recall"] for r in group if r[key]["cited_recall"] is not None]
            totals[key + "_cited_recall"] = sum(scores) / len(scores)
        report.append(dict(review=flag, **totals))
    dest.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    dest.with_suffix(".jsonl.gz").write_bytes(gzip.compress(target.read_bytes(), mtime=0))
    print(report)


if __name__ == "__main__":
    main()
