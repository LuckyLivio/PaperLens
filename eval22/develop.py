"""Compare factual selection and writing on identical stored development candidates."""

import argparse
import json
from statistics import mean
from time import perf_counter

from research import fact_model, facts

from .diagnose import BASE, OUT, corpus, initial, score


def stats(rows):
    def metric(k, subset):
        return round(mean(r[subset][k] for r in rows if r[subset][k] != None), 5)

    report = {"n": len(rows)}
    for part in ("ledger_score", "draft_score", "model_score", "score"):
        report[part] = {
            k: metric(k, part)
            for k in ("cited_recall", "target_precision", "complete", "correct_refusal")
            if any(r[part][k] != None for r in rows)
        }
        report[part]["grounded"] = sum(r[part]["counts"]["grounded"] for r in rows)
        report[part]["asserted"] = sum(r[part]["counts"]["asserted"] for r in rows)
    report["tokens"] = sum(r["budget"]["tokens"] for r in rows)
    report["generated"] = sum(r["budget"].get("completion_tokens", 0) for r in rows)
    report["seconds"] = round(sum(r["seconds"] for r in rows), 4)
    report["max_memory_mib"] = max(r["peak_mib"] for r in rows)
    return report


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--arm", choices=["paper", "slots", "cross"], default="cross")
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--style", choices=["compact", "direct", "brief"], default="brief")
    args = parser.parse_args()
    assert args.name.isalnum()
    name = fact_model.LARGE if args.large else fact_model.SMALL
    questions = [json.loads(t) for t in (BASE / "dev.jsonl").read_text("utf8").splitlines()]
    records = [json.loads(t) for t in (OUT / "retrieval-dev.jsonl").read_text("utf8").splitlines()]
    papers, _ = corpus("dev")
    rows = []
    torch.cuda.reset_peak_memory_stats()
    path = OUT / ("dev-" + args.name + ".jsonl")
    with path.open("x", encoding="utf8") as f:
        for q in questions:
            ev = next(r for r in records if r["arm"] == args.arm and r["id"] == q["id"])
            plan = ev["plan"]
            evidence = ev["evidence"]
            budget = initial(dict(topic=q["topic"], papers=papers), dict(generative=True))["budget"]
            t = perf_counter()
            phase = facts.extract(plan, papers, evidence, budget, name, fixed=args.fixed)
            ledger = phase["ledger"]
            picked = [
                dict(text=r["premise"], status="supported", evidence_ids=[r["evidence_id"]]) for r in ledger
            ]
            drafts, warn = facts.draft(plan, ledger, budget, name, style=args.style)
            checked = facts.verify(drafts, evidence, papers)
            report = facts.coverage(plan, checked, phase["missing"])
            final = facts.conclude(plan, checked, report)
            kept = [i for i in final if i["origin"] == "model" and i["status"] == "supported"]
            raw = [i | dict(status="supported") for i in drafts if i["origin"] == "model"]
            elapsed = perf_counter() - t
            errors = phase["warnings"] + warn
            row = dict(
                id=q["id"],
                model=name,
                config=vars(args),
                topic=q["topic"],
                phase=phase,
                drafts=drafts,
                insights=final,
                coverage=report,
                budget=budget,
                seconds=elapsed,
                warnings=errors,
                peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
                ledger_score=score(q, evidence, picked),
                draft_score=score(q, evidence, raw),
                model_score=score(q, evidence, kept),
                score=score(q, evidence, final),
            )
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(
                q["id"],
                len(picked),
                len(raw),
                len(kept),
                row["score"]["cited_recall"],
                row["score"]["complete"],
                errors,
                round(elapsed, 2),
                flush=True,
            )
            if errors:
                raise ValueError(errors)
    info = stats(rows)
    info["model"] = name
    info["configured_context"] = fact_model.bundle(name)[1].config.max_position_embeddings
    info["device"] = torch.cuda.get_device_name()
    info["torch"] = str(torch.__version__)
    path.with_suffix(".json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(info)


if __name__ == "__main__":
    main()
