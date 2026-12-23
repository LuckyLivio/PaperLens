"""Factorized development diagnosis. Gold passages never enter the product."""

import json
from time import perf_counter
from general_eval.run21 import BASE, ROOT, corpus, score, initial, ranking, synthesis
from general_eval.review_challenge import locked
from general_eval.metrics import norm, has
from paperlens.ranking.cross_encoder import QwenReranker, REVISION

OUT = ROOT / "artifacts/agent22"


def targets(q, selected):
    return [
        i
        for i, r in enumerate(q["refs"])
        if any(
            r["paper_id"] == pid
            and has(norm(t), r["answer"])
            and (norm(r["quote"]) in norm(t) or norm(t) in norm(r["quote"]))
            for pid, t in selected
        )
    ]


def measure(q, papers, ev):
    state = initial(
        dict(topic=q["topic"], papers=papers),
        dict(generative=True, model=False, online=False, background=False),
    )
    state.update(evidence=ev)
    plan = synthesis.analyze(state)
    state["analysis"] = {"synthesis_plan": plan}
    state.update(synthesis.compose(state))
    pre = [i | dict(status="supported") for i in state["insights"] if i["origin"] == "model"]
    state.update(synthesis.verify(state))
    valid = [i for i in state["insights"] if i["origin"] == "model" and i["status"] == "supported"]
    source = {r["id"]: r["paper_id"] for r in ev}
    sel = [
        (source[eid], text)
        for item in plan["tasks"]
        if item["origin"] == "model"
        for eid, text in zip(item["evidence_ids"], item["passages"])
    ]
    return dict(
        selected=targets(q, sel),
        draft=score(q, ev, pre),
        kept=score(q, ev, valid),
        items=state["insights"],
        tokens=state["budget"],
        warnings=state["warnings"],
    )


def main():
    assert locked() == json.loads((ROOT / "artifacts/agent21/review-freeze.json").read_text())
    qs = [json.loads(t) for t in (BASE / "dev.jsonl").read_text("utf8").splitlines()]
    papers, pool = corpus("dev")
    cross = QwenReranker(ranking.CACHE / "models" / ("Qwen3-Reranker-0.6B-" + REVISION))
    with (OUT / "diagnosis.jsonl").open("x", encoding="utf8") as f:
        for q in qs:
            start = perf_counter()
            topic = q["topic"]
            pr = ranking.rank(topic, pool, "paperrank")
            bm = ranking.rank(topic, pool, "bm25")
            dense = sorted(pr, key=lambda e: -e["cosine"])
            logits = cross.score(topic, [e["text"] for e in pool])
            rr = [e for _, e in sorted(zip(logits, pool), key=lambda x: -x[0])]
            ranks = [{e["id"]: i for i, e in enumerate(x, 1)} for x in (dense, bm, pr)]
            rrf = sorted(pr, key=lambda e: -sum(1 / (60 + order[e["id"]]) for order in ranks))
            order = {"paperrank": pr, "bm25": bm, "embedding": dense, "rrf": rrf, "rerank": rr}
            detail = {k: dict(ids=[e["id"] for e in v], score=score(q, v[:12], [])) for k, v in order.items()}
            actual = measure(q, papers, pr[:12])
            ids = score(q, pr, [])["hits"]["ranks"]
            oracle = [pr[r - 1] for r in sorted(set(ids.values()))]
            assert len(ids) == len(q["refs"])
            gold = measure(q, papers, oracle) if oracle else None
            row = dict(
                id=q["id"],
                topic=topic,
                ref_count=len(q["refs"]),
                retrieval=detail,
                current=actual,
                oracle=gold,
                oracle_ids=[e["id"] for e in oracle],
                seconds=perf_counter() - start,
            )
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(
                q["id"],
                len(ids),
                len(actual["selected"]),
                actual["draft"]["counts"]["grounded"],
                actual["kept"]["counts"]["grounded"],
                round(row["seconds"], 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
